"""Unit tests for :mod:`komugi.selfplay.random_openings` (KOM-1295).

Advanced-draft positions come from ``Game`` subclasses whose ``_START_MODE``
is a class attribute (the ``_DraftedGame`` pattern of
``tests/selfplay/unit/test_min_placements_worker.py``), never from GUNGI_MODE.
"""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt
import pytest

import komugi.selfplay.random_openings as ro
from komugi.engine.action_encoding import ACTION_SIZE, B_START, C_START
from komugi.engine.game import Game
from komugi.selfplay.adapter import GameState
from komugi.selfplay.book import book_select_rng
from komugi.selfplay.random_openings import (
    RANDOM_OPENING_DOMAIN,
    RandomOpening,
    draw_random_opening,
    play_random_opening,
    random_opening_rng,
    recompute_random_opening,
)

_RUN_SEED: Final[int] = 20261203
_OPENING_PLACEMENTS: Final[int] = 2


class _AdvancedGame(Game):
    """Advanced mode from the start (class attribute, not set_start_mode)."""

    _START_MODE: str = "advanced"


class _DraftedGame(Game):
    """Advanced mode, two draft-continuing placements a side already made."""

    _START_MODE: str = "advanced"

    def __init__(self, board: Any = None, *args: Any, **kwargs: Any) -> None:
        super().__init__(board, *args, **kwargs)
        if board is not None:
            return
        for _ in range(2 * _OPENING_PLACEMENTS):
            mask = np.asarray(self.valid_moves(), dtype=np.bool_)
            legal = np.flatnonzero(mask[:C_START])
            assert legal.size > 0, "no draft-continuing placement is legal"
            self.play_action(int(legal[0]))


def _root(
    game: Game | None = None, min_placements: tuple[int, int] = (0, 0)
) -> GameState:
    return GameState(
        game if game is not None else _AdvancedGame(),
        0.0,
        min_placements=min_placements,
        is_root=True,
    )


def _rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed))


_DRAW: Final[dict[str, Any]] = {
    "prob": 0.3,
    "uniform_share": 0.5,
    "mean_plies": 8.0,
    "max_plies": 30,
}


def test_rng_composition_and_disjoint_domain() -> None:
    assert RANDOM_OPENING_DOMAIN == 0x9292_0002
    a = random_opening_rng(_RUN_SEED, 1, 2, 3).random(8)
    b = random_opening_rng(_RUN_SEED, 1, 2, 3).random(8)
    np.testing.assert_array_equal(a, b)
    book = book_select_rng(_RUN_SEED, 1, 2, 3).random(8)
    assert not np.array_equal(a, book)
    other = random_opening_rng(_RUN_SEED, 1, 2, 4).random(8)
    assert not np.array_equal(a, other)
    assert isinstance(random_opening_rng(_RUN_SEED, 1, 2, 3).bit_generator, np.random.PCG64)
    # The game_seed composition extended by the domain, written out literally
    # so a reordered spawn key or an added-seed composition fails.
    np.testing.assert_array_equal(a, np.random.Generator(np.random.PCG64(np.random.SeedSequence(_RUN_SEED, spawn_key=(1, 2, 3, 0x9292_0002)))).random(8))


def test_draw_order_and_none_consumes_one_draw() -> None:
    rng = random_opening_rng(_RUN_SEED, 0, 0, 7)
    fresh = random_opening_rng(_RUN_SEED, 0, 0, 7)
    assert draw_random_opening(rng, prob=0.0, uniform_share=0.5, mean_plies=4.0, max_plies=10) is None
    fresh.random()
    assert rng.random() == fresh.random()

    # Selected path: u, then kind, then the exponential, in that order.
    seen = {"none": 0, "selected": 0}
    for g in range(40):
        rng = random_opening_rng(_RUN_SEED, 0, 0, g)
        ref = random_opening_rng(_RUN_SEED, 0, 0, g)
        plan = draw_random_opening(
            rng, prob=0.5, uniform_share=0.5, mean_plies=4.0, max_plies=10
        )
        if ref.random() >= 0.5:
            assert plan is None
            seen["none"] += 1
        else:
            kind: Literal["uniform", "policy"] = (
                "uniform" if ref.random() < 0.5 else "policy"
            )
            plies = min(10, max(1, int(round(ref.exponential(4.0)))))
            assert plan == RandomOpening(kind=kind, plies=plies)
            seen["selected"] += 1
        assert rng.random() == ref.random()
    assert seen["none"] > 0 and seen["selected"] > 0


def test_draw_distribution() -> None:
    plans = [
        draw_random_opening(random_opening_rng(_RUN_SEED, 0, 0, g), **_DRAW)
        for g in range(5000)
    ]
    selected = [p for p in plans if p is not None]
    assert 0.27 <= len(selected) / 5000 <= 0.33
    uniform = sum(p.kind == "uniform" for p in selected)
    assert 0.45 <= uniform / len(selected) <= 0.55
    plies = np.array([p.plies for p in selected])
    assert plies.min() >= 1
    assert plies.max() <= _DRAW["max_plies"]
    ref_rng = np.random.Generator(np.random.PCG64(12345))
    ref = np.minimum(
        _DRAW["max_plies"],
        np.maximum(1, np.round(ref_rng.exponential(_DRAW["mean_plies"], 200_000))),
    )
    expected = float(ref.mean())
    assert abs(float(plies.mean()) - expected) <= 0.1 * expected


def test_recompute_matches_draw() -> None:
    hits = 0
    for g in range(300):
        drawn = draw_random_opening(random_opening_rng(_RUN_SEED, 2, 1, g), **_DRAW)
        again = recompute_random_opening(_RUN_SEED, 2, 1, g, **_DRAW)
        assert drawn == again
        hits += drawn is not None
    assert hits > 0


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        RandomOpening(kind="bogus", plies=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RandomOpening(kind="uniform", plies=0)
    with pytest.raises(ValueError):
        RandomOpening(kind="policy", plies=-3)
    assert RandomOpening(kind="policy", plies=1).plies == 1

    good: dict[str, Any] = {
        "prob": 0.3,
        "uniform_share": 0.5,
        "mean_plies": 4.0,
        "max_plies": 10,
    }
    bad: list[tuple[str, float]] = [
        ("prob", -0.01),
        ("prob", 0.51),
        ("prob", math.nan),
        ("uniform_share", -0.01),
        ("uniform_share", 1.01),
        ("uniform_share", math.nan),
        ("mean_plies", 0.99),
        ("mean_plies", 50.01),
        ("mean_plies", math.inf),
        ("max_plies", 0),
        ("max_plies", 61),
        ("max_plies", math.inf),
    ]
    for key, value in bad:
        with pytest.raises(ValueError):
            draw_random_opening(_rng(0), **{**good, key: value})
    for key, value in [("prob", 0.0), ("prob", 0.5), ("uniform_share", 0.0),
                       ("uniform_share", 1.0), ("mean_plies", 1.0),
                       ("mean_plies", 50.0), ("max_plies", 1), ("max_plies", 60)]:
        draw_random_opening(_rng(0), **{**good, key: value})

    plan = RandomOpening(kind="uniform", plies=1)
    for temperature in (0.0, -1.0, 10.01, math.nan, math.inf):
        with pytest.raises(ValueError):
            play_random_opening(_root(), plan, _rng(0), policy_logits=None, temperature=temperature)
    play_random_opening(_root(), plan, _rng(0), policy_logits=None, temperature=10.0)
    with pytest.raises(ValueError):
        play_random_opening(
            _root(), RandomOpening(kind="policy", plies=1), _rng(0),
            policy_logits=None, temperature=1.0,
        )
    with pytest.raises(ValueError):
        play_random_opening(
            GameState(_AdvancedGame(), 0.0), plan, _rng(0),
            policy_logits=None, temperature=1.0,
        )


def test_uniform_prefix_places_only_and_respects_draftmin() -> None:
    min_placements = (10, 12)
    withheld_seen = 0
    for seed in range(3):
        state = _root(min_placements=min_placements)
        moves = play_random_opening(
            state, RandomOpening(kind="uniform", plies=20), _rng(seed),
            policy_logits=None, temperature=1.0,
        )
        assert len(moves) == 20
        replay = _root(min_placements=min_placements)
        for a in moves:
            assert B_START <= a < C_START
            root = replay.legal_mask()
            raw = np.asarray(replay.game.valid_moves(), dtype=np.bool_)
            withheld = raw & ~root
            withheld_seen += int(withheld.any())
            assert root[a]
            assert not withheld[a]
            replay.play(a, keep_root=True)
    assert withheld_seen > 0, "fixture never withheld a finish action"


def test_uniform_prefix_stops_when_no_placement() -> None:
    state = _root()
    moves = play_random_opening(
        state, RandomOpening(kind="uniform", plies=60), _rng(5),
        policy_logits=None, temperature=1.0,
    )
    assert len(moves) < 60
    assert all(B_START <= a < C_START for a in moves)
    block_b_empty = not state.legal_mask()[B_START:C_START].any()
    assert state.is_terminal() or not state.in_draft() or block_b_empty


def _smallest_boost(
    obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float64]:
    assert legal.shape == (ACTION_SIZE,)
    logits = np.zeros(ACTION_SIZE, dtype=np.float64)
    logits[int(np.flatnonzero(legal)[0])] += 50.0
    return logits


def test_policy_prefix_follows_logits() -> None:
    plies = 8
    greedy: list[int] = []
    ref = _root()
    for _ in range(plies):
        a = int(np.flatnonzero(ref.legal_mask())[0])
        greedy.append(a)
        ref.play(a, keep_root=True)
    for seed in range(3):
        moves = play_random_opening(
            _root(), RandomOpening(kind="policy", plies=plies), _rng(seed),
            policy_logits=_smallest_boost, temperature=1.0,
        )
        assert list(moves) == greedy


def test_policy_prefix_ignores_illegal_lanes() -> None:
    boosted: list[int] = []

    def stub(
        obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.float64]:
        logits = np.zeros(ACTION_SIZE, dtype=np.float64)
        illegal = int(np.flatnonzero(~legal)[0])
        logits[illegal] = 1000.0
        boosted.append(illegal)
        return logits

    for seed in range(3):
        boosted.clear()
        # DRAFTMIN keeps 終 off the root, so the draft lasts all six plies.
        moves = play_random_opening(
            _root(min_placements=(10, 10)), RandomOpening(kind="policy", plies=6),
            _rng(seed), policy_logits=stub, temperature=1.0,
        )
        assert len(moves) == 6
        assert len(boosted) == 6
        for a, b in zip(moves, boosted):
            assert a != b


def test_policy_prefix_never_plays_withheld_finish() -> None:
    """A policy prefix never plays a finish DRAFTMIN withholds from the root.

    The stub puts +1000 on every id the RAW engine mask allows but the root
    ``legal`` mask withholds; only legal lanes may be read, so no played
    action is ever one of them, and the state stays root-flagged.
    """
    min_placements = (10, 12)
    for seed in range(3):
        state = _root(min_placements=min_placements)
        live_calls = 0

        def stub(
            obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
        ) -> npt.NDArray[np.float64]:
            nonlocal live_calls
            raw = np.asarray(state._game.valid_moves(), dtype=np.bool_)  # noqa: SLF001
            withheld = raw & ~legal
            live_calls += int(withheld.any())
            logits = np.zeros(ACTION_SIZE, dtype=np.float64)
            logits[withheld] = 1000.0
            return logits

        moves = play_random_opening(
            state, RandomOpening(kind="policy", plies=12), _rng(seed),
            policy_logits=stub, temperature=1.0,
        )
        assert live_calls > 0, "fixture never withheld a finish action"
        assert state.is_root
        replay = _root(min_placements=min_placements)
        for a in moves:
            raw = np.asarray(replay._game.valid_moves(), dtype=np.bool_)  # noqa: SLF001
            withheld = raw & ~replay.legal_mask()
            assert not withheld[a]
            replay.play(a, keep_root=True)


def test_policy_prefix_temperature() -> None:
    base = _root(_DraftedGame())
    legal = base.legal_mask()
    assert int(legal.sum()) >= 100
    legal_ids = np.flatnonzero(legal)

    def flat(
        obs: npt.NDArray[np.float32], lm: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.float64]:
        return np.zeros(ACTION_SIZE, dtype=np.float64)

    firsts = {
        play_random_opening(
            base.clone(), RandomOpening(kind="policy", plies=1), _rng(seed),
            policy_logits=flat, temperature=1.0,
        )[0]
        for seed in range(200)
    }
    assert len(firsts) >= 50

    target = int(legal_ids[len(legal_ids) // 2])

    def peaked(
        obs: npt.NDArray[np.float32], lm: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.float64]:
        logits = np.zeros(ACTION_SIZE, dtype=np.float64)
        logits[target] = 3.0
        return logits

    for seed in range(200):
        moves = play_random_opening(
            base.clone(), RandomOpening(kind="policy", plies=1), _rng(seed),
            policy_logits=peaked, temperature=0.1,
        )
        assert moves == (target,)


def test_play_requires_root_state() -> None:
    state = GameState(_AdvancedGame(), 0.0, min_placements=(10, 10))
    assert not state.is_root
    for plan in (RandomOpening(kind="uniform", plies=3), RandomOpening(kind="policy", plies=3)):
        with pytest.raises(ValueError):
            play_random_opening(
                state, plan, _rng(0), policy_logits=_smallest_boost, temperature=1.0
            )


def test_play_is_deterministic_given_rng() -> None:
    def flat(
        obs: npt.NDArray[np.float32], lm: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.float64]:
        return np.zeros(ACTION_SIZE, dtype=np.float64)

    for plan in (
        RandomOpening(kind="uniform", plies=10),
        RandomOpening(kind="policy", plies=10),
    ):
        # DRAFTMIN keeps 終 off the root, so neither prefix ends early.
        a = play_random_opening(
            _root(min_placements=(10, 10)), plan, _rng(42),
            policy_logits=flat, temperature=1.0,
        )
        b = play_random_opening(
            _root(min_placements=(10, 10)), plan, _rng(42),
            policy_logits=flat, temperature=1.0,
        )
        assert a == b
        assert len(a) == 10
        c = play_random_opening(
            _root(min_placements=(10, 10)), plan, _rng(43),
            policy_logits=flat, temperature=1.0,
        )
        assert c != a


def test_nonfinite_legal_logit_raises() -> None:
    for bad in (math.nan, math.inf, -math.inf):

        def stub(
            obs: npt.NDArray[np.float32],
            legal: npt.NDArray[np.bool_],
            bad: float = bad,
        ) -> npt.NDArray[np.float64]:
            logits = np.zeros(ACTION_SIZE, dtype=np.float64)
            logits[int(np.flatnonzero(legal)[-1])] = bad
            return logits

        with pytest.raises(ValueError, match="non-finite"):
            play_random_opening(
                _root(), RandomOpening(kind="policy", plies=2), _rng(0),
                policy_logits=stub, temperature=1.0,
            )

    def illegal_nan(
        obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.float64]:
        logits = np.zeros(ACTION_SIZE, dtype=np.float64)
        logits[~legal] = math.nan
        return logits

    moves = play_random_opening(
        _root(), RandomOpening(kind="policy", plies=2), _rng(0),
        policy_logits=illegal_nan, temperature=1.0,
    )
    assert len(moves) == 2


def test_module_imports_only_allowed() -> None:
    path = Path(ro.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    allowed_selfplay = {
        "komugi.selfplay.adapter",
        "komugi.selfplay.records",
        "komugi.selfplay.book",
    }
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            assert node.module is not None
            names.append(node.module)
    assert names
    for name in names:
        top = name.split(".")[0]
        ok = (
            top in sys.stdlib_module_names
            or top == "numpy"
            or name.startswith("komugi.engine.")
            or name in allowed_selfplay
        )
        assert ok, f"disallowed import {name}"
