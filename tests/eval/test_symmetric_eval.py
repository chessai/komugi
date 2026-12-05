"""KOM-1299: the symmetric evaluation wrappers (``komugi.eval.symmetric``).

Positions come from an advanced-mode LIGUNGI start, built the way
``tests/selfplay/unit/test_min_placements_worker.py`` builds its drafted game:
a ``Game`` subclass whose ``_START_MODE`` class attribute is ``"advanced"`` (no
``set_start_mode`` call, no environment variable). Each position's mirror is
the engine's own, from ``Game.symmetries()``.

The stub inner net is deliberately NOT mirror-symmetric -- a fixed random
linear map of the flattened observation -- so a wrapper that forgot to flip,
or flipped the wrong axis, or mapped the policy the wrong way, would show.
"""

from __future__ import annotations

from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt
import pytest

from komugi.engine.action_encoding import ACTION_SIZE
from komugi.engine.game import Game, _mirror_action
from komugi.engine.rules import RulesProfile
from komugi.eval.symmetric import (
    MirrorAverage,
    MirrorView,
    mirror_permutation,
    symmetric_evaluator,
)
from komugi.search.gumbel import GumbelConfig, GumbelSearch
from komugi.selfplay.adapter import GameState, make_evaluator
from komugi.selfplay.inference import NetEval, SlotClient

_SEED: Final[int] = 20261203
_FEATURES: Final[int] = 16
_TOL: Final[float] = 1e-6


class _AdvancedGame(Game):
    """Advanced mode via the class attribute, never the shared setter."""

    _START_MODE: str = "advanced"


def _positions(count: int = 12) -> list[Game]:
    """Return ``count`` non-terminal advanced LIGUNGI positions at varied plies."""
    rng = np.random.default_rng(_SEED)
    out: list[Game] = []
    game_index = 0
    while len(out) < count:
        game: Game = _AdvancedGame(rules=RulesProfile.LIGUNGI)
        plies = 3 * game_index
        for _ in range(plies):
            legal = np.flatnonzero(np.asarray(game.valid_moves(), dtype=np.bool_))
            if legal.size == 0:
                break
            game.play_action(int(rng.choice(legal)))
        if np.asarray(game.valid_moves(), dtype=np.bool_).any():
            out.append(game)
        game_index += 1
    return out


def _mirror(game: Game) -> Game:
    """Return the engine's mirror of ``game`` (second entry of ``symmetries``)."""
    pi = np.zeros(ACTION_SIZE, dtype=np.float32)
    return game.symmetries(pi)[1][0]


def _batch(
    games: list[Game],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """Return ``(obs (N, C, 9, 9) float32, legal (N, A) bool)`` for ``games``."""
    obs = np.stack([np.asarray(g.observation(), dtype=np.float32) for g in games])
    legal = np.stack([np.asarray(g.valid_moves(), dtype=np.bool_) for g in games])
    return np.ascontiguousarray(obs), legal


class _LinearStub:
    """A fixed random linear net, NOT mirror-symmetric; ignores ``legal``.

    ``features = flatten(obs) @ W`` (16 features), then ``logits = features @
    V + b``, ``wdl = softmax(features @ U)``, ``moves_left = features @ w + 30``.
    Records every call's row count.
    """

    def __init__(self, seed: int = _SEED) -> None:
        rng = np.random.default_rng(seed)
        planes, rows, cols = Game.observation_size()
        dim = planes * rows * cols
        self._w = rng.standard_normal((dim, _FEATURES)) / np.sqrt(dim)
        self._v = rng.standard_normal((_FEATURES, ACTION_SIZE)) * 0.5
        self._b = rng.standard_normal(ACTION_SIZE) * 0.5
        self._u = rng.standard_normal((_FEATURES, 3))
        self._m = rng.standard_normal(_FEATURES) * 5.0
        self.calls: list[int] = []

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        n = obs.shape[0]
        self.calls.append(n)
        feats = obs.reshape(n, -1).astype(np.float64) @ self._w
        logits = feats @ self._v + self._b
        z = feats @ self._u
        z = np.exp(z - z.max(axis=1, keepdims=True))
        wdl = z / z.sum(axis=1, keepdims=True)
        mlh = feats @ self._m + 30.0
        return NetEval(
            logits.astype(np.float32), wdl.astype(np.float32), mlh.astype(np.float32)
        )


class _SymmetricStub:
    """A mirror-EQUIVARIANT net built from a ``_LinearStub`` (review S4).

    ``wdl = W(x) + W(flip x)`` renormalised, ``logits[a] = L(x)[a] + L(flip
    x)[perm[a]]``, ``moves_left = M(x) + M(flip x)``.
    """

    def __init__(self) -> None:
        self._base = _LinearStub()
        self._perm = mirror_permutation()

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        a = self._base.evaluate(obs, legal)
        b = self._base.evaluate(np.ascontiguousarray(obs[..., ::-1]), legal)
        logits = a.policy_logits.astype(np.float64) + b.policy_logits.astype(
            np.float64
        )[:, self._perm]
        wdl = a.wdl.astype(np.float64) + b.wdl.astype(np.float64)
        wdl = wdl / wdl.sum(axis=1, keepdims=True)
        mlh = a.moves_left.astype(np.float64) + b.moves_left.astype(np.float64)
        return NetEval(
            logits.astype(np.float32), wdl.astype(np.float32), mlh.astype(np.float32)
        )


class _ExtremeStub:
    """Logits spread over ``spread`` nats (default 300) across each row's legal lanes (float32)."""

    def __init__(self, spread: float = 300.0) -> None:
        self._spread = spread

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        n = obs.shape[0]
        logits = np.zeros(legal.shape, dtype=np.float32)
        for i in range(n):
            lanes = np.flatnonzero(legal[i])
            logits[i, lanes] = np.linspace(
                0.0, -self._spread, lanes.size, dtype=np.float32
            )
        wdl = np.full((n, 3), 1.0 / 3.0, dtype=np.float32)
        return NetEval(logits, wdl, np.zeros(n, dtype=np.float32))


class _IllegalBumpStub:
    """A ``_LinearStub`` (NOT mirror-symmetric) that adds +50.0 on every lane
    where its ``legal`` argument is False, so leaking illegal lanes would show."""

    def __init__(self) -> None:
        self._base = _LinearStub()

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        out = self._base.evaluate(obs, legal)
        logits = out.policy_logits + np.where(legal, 0.0, 50.0).astype(np.float32)
        return NetEval(logits.astype(np.float32), out.wdl, out.moves_left)


class _PoisonStub:
    """A ``_LinearStub`` that writes ``value`` into lane ``lane`` of inner row 0."""

    def __init__(self, lane: int, value: float) -> None:
        self._base = _LinearStub()
        self._lane = lane
        self._value = value

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        out = self._base.evaluate(obs, legal)
        logits = out.policy_logits.copy()
        logits[0, self._lane] = self._value
        return NetEval(logits, out.wdl, out.moves_left)


def _legal_probs(
    logits: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float64]:
    """Return the softmax over legal lanes (0 elsewhere), in float64."""
    x = np.where(legal, logits.astype(np.float64), -np.inf)
    x = np.exp(x - x.max(axis=1, keepdims=True))
    return np.asarray(x / x.sum(axis=1, keepdims=True), dtype=np.float64)


def test_perm_matches_mirror_action() -> None:
    perm = mirror_permutation()
    assert perm.shape == (ACTION_SIZE,)
    assert not perm.flags.writeable
    assert mirror_permutation() is perm
    expected = np.array([_mirror_action(a) for a in range(ACTION_SIZE)])
    np.testing.assert_array_equal(perm, expected)
    np.testing.assert_array_equal(perm[perm], np.arange(ACTION_SIZE))


def test_mirror_view_equals_inner_on_the_mirrored_position() -> None:
    games = _positions()
    assert len(games) >= 10
    obs_p, legal_p = _batch(games)
    obs_q, legal_q = _batch([_mirror(g) for g in games])
    perm = mirror_permutation()
    # The exactness premise: the file axis is the last one.
    np.testing.assert_array_equal(obs_q[..., ::-1], obs_p)
    np.testing.assert_array_equal(legal_q[:, perm], legal_p)

    stub = _LinearStub()
    at_p = stub.evaluate(obs_p, legal_p)
    view_q = MirrorView(stub).evaluate(obs_q, legal_q)
    # Lane a at q is lane perm[a] at p.
    mapped = at_p.policy_logits[:, perm]
    np.testing.assert_array_equal(
        np.where(legal_q, view_q.policy_logits, 0.0), np.where(legal_q, mapped, 0.0)
    )
    np.testing.assert_array_equal(view_q.wdl, at_p.wdl)
    np.testing.assert_array_equal(view_q.moves_left, at_p.moves_left)
    # The stub really is asymmetric: the plain view of q differs.
    assert not np.allclose(stub.evaluate(obs_q, legal_q).wdl, at_p.wdl)


def test_mirror_average_is_mirror_invariant() -> None:
    games = _positions()
    obs_p, legal_p = _batch(games)
    obs_q, legal_q = _batch([_mirror(g) for g in games])
    perm = mirror_permutation()
    avg = MirrorAverage(_LinearStub())
    at_p = avg.evaluate(obs_p, legal_p)
    at_q = avg.evaluate(obs_q, legal_q)
    np.testing.assert_allclose(at_q.wdl, at_p.wdl, rtol=_TOL, atol=_TOL)
    np.testing.assert_allclose(at_q.moves_left, at_p.moves_left, rtol=_TOL, atol=_TOL)
    np.testing.assert_allclose(
        np.where(legal_q, at_q.policy_logits, 0.0),
        np.where(legal_q, at_p.policy_logits[:, perm], 0.0),
        rtol=_TOL,
        atol=_TOL,
    )


def test_mirror_average_of_symmetric_net_is_identity() -> None:
    games = _positions()
    obs, legal = _batch(games)
    sym = _SymmetricStub()
    # The stub is equivariant, so averaging must change nothing.
    direct = sym.evaluate(obs, legal)
    avg = MirrorAverage(sym).evaluate(obs, legal)
    np.testing.assert_allclose(avg.wdl, direct.wdl, rtol=_TOL, atol=_TOL)
    np.testing.assert_allclose(avg.moves_left, direct.moves_left, rtol=_TOL)
    np.testing.assert_allclose(
        _legal_probs(avg.policy_logits, legal),
        _legal_probs(direct.policy_logits, legal),
        rtol=_TOL,
        atol=_TOL,
    )


def test_mirror_average_matches_float64_oracle() -> None:
    games = _positions()
    assert len(games) >= 10
    obs, legal = _batch(games)
    perm = mirror_permutation()
    n = obs.shape[0]
    stub = _IllegalBumpStub()
    inner = stub.evaluate(
        np.concatenate([obs, np.ascontiguousarray(obs[..., ::-1])], axis=0),
        np.concatenate([legal, legal[:, perm]], axis=0),
    )
    l1 = inner.policy_logits[:n]
    l2 = inner.policy_logits[n:]
    with np.errstate(divide="ignore"):
        ref = np.log(
            0.5 * (_legal_probs(l1, legal) + _legal_probs(l2[:, perm], legal))
        )
    out = MirrorAverage(_IllegalBumpStub()).evaluate(obs, legal)
    np.testing.assert_allclose(
        out.policy_logits[legal].astype(np.float64), ref[legal], rtol=0.0, atol=1e-5
    )
    # The means are float32 outputs: moves_left ~37 has a float32 spacing of
    # ~3.8e-6, so the 1e-6 bound is taken against the float32-cast mean.
    w = inner.wdl.astype(np.float64)
    m = inner.moves_left.astype(np.float64)
    np.testing.assert_allclose(
        out.wdl, ((w[:n] + w[n:]) / 2.0).astype(np.float32), rtol=0.0, atol=_TOL
    )
    np.testing.assert_allclose(
        out.moves_left,
        ((m[:n] + m[n:]) / 2.0).astype(np.float32),
        rtol=0.0,
        atol=_TOL,
    )


def test_nonfinite_legal_inner_logit_raises() -> None:
    obs, legal = _batch(_positions(3))
    legal_lane = int(np.flatnonzero(legal[0])[0])
    illegal_lane = int(np.flatnonzero(~legal[0])[0])
    for value in (-np.inf, np.nan):
        with pytest.raises(ValueError, match="non-finite"):
            MirrorAverage(_PoisonStub(legal_lane, value)).evaluate(obs, legal)
    out = MirrorAverage(_PoisonStub(illegal_lane, -np.inf)).evaluate(obs, legal)
    assert np.isfinite(out.policy_logits).all()


def test_average_makes_one_inner_call_of_2n_rows() -> None:
    obs, legal = _batch(_positions(5))
    stub = _LinearStub()
    out = MirrorAverage(stub).evaluate(obs, legal)
    assert stub.calls == [10]
    assert out.policy_logits.shape == (5, ACTION_SIZE)
    assert out.wdl.shape == (5, 3)
    assert out.moves_left.shape == (5,)
    view_stub = _LinearStub()
    MirrorView(view_stub).evaluate(obs, legal)
    assert view_stub.calls == [5]


def test_outputs_finite_and_wdl_normalised() -> None:
    obs, legal = _batch(_positions())
    for wrapper in (MirrorView(_LinearStub()), MirrorAverage(_LinearStub())):
        out = wrapper.evaluate(obs, legal)
        assert out.policy_logits.dtype == np.float32
        assert out.wdl.dtype == np.float32
        assert out.moves_left.dtype == np.float32
        assert np.isfinite(out.policy_logits).all()
        assert np.isfinite(out.wdl).all()
        assert np.isfinite(out.moves_left).all()
        assert (out.wdl >= 0.0).all()
        np.testing.assert_allclose(out.wdl.sum(axis=1), 1.0, atol=1e-5)
    avg = MirrorAverage(_LinearStub()).evaluate(obs, legal)
    assert (avg.policy_logits[~legal] == 0.0).all()


def test_average_logits_finite_under_extreme_gaps() -> None:
    games = _positions(4)
    obs, legal = _batch(games)
    assert (legal.sum(axis=1) >= 2).all()
    raw = _ExtremeStub().evaluate(obs, legal)
    # The regime is real: a naive log of float32 softmaxes is -inf here.
    with np.errstate(divide="ignore"):
        naive = np.log(_legal_probs(raw.policy_logits, legal).astype(np.float32))
    assert not np.isfinite(naive[legal]).all()

    out = MirrorAverage(_ExtremeStub()).evaluate(obs, legal)
    assert np.isfinite(out.policy_logits).all()
    wide = MirrorAverage(_ExtremeStub(1000.0)).evaluate(obs, legal)
    assert np.isfinite(wide.policy_logits).all()
    assert np.isfinite(wide.wdl).all()
    assert np.isfinite(wide.moves_left).all()

    state = GameState(games[-1], 0.0, is_root=True)
    evaluator = make_evaluator(MirrorAverage(_ExtremeStub()), 0.0)
    config = GumbelConfig(num_actions=ACTION_SIZE, m=4, n=8, seed=_SEED)
    result = GumbelSearch(evaluator, config).search(state)
    assert bool(state.legal_mask()[int(result.action)])


def test_wrappers_refuse_slot_clients_and_non_evaluators() -> None:
    slot = cast(Any, object.__new__(SlotClient))

    class _NotCallable:
        evaluate = 5

    for bad in (slot, cast(Any, object()), cast(Any, _NotCallable())):
        with pytest.raises(TypeError):
            MirrorView(bad)
        with pytest.raises(TypeError):
            MirrorAverage(bad)
        for mode in ("off", "mirror", "average"):
            with pytest.raises(TypeError):
                symmetric_evaluator(bad, cast(Any, mode))


def test_off_returns_inner() -> None:
    stub = _LinearStub()
    assert symmetric_evaluator(stub, "off") is stub
    assert isinstance(symmetric_evaluator(stub, "mirror"), MirrorView)
    assert isinstance(symmetric_evaluator(stub, "average"), MirrorAverage)


def test_no_legal_row_raises() -> None:
    obs, legal = _batch(_positions(3))
    legal = legal.copy()
    legal[1] = False
    stub = _LinearStub()
    with pytest.raises(ValueError, match="no legal action"):
        MirrorAverage(stub).evaluate(obs, legal)
    assert stub.calls == []
