"""Unit tests for :mod:`komugi.selfplay.early_finish` (KOM-1322 unit a).

Advanced-draft positions come from ``Game`` subclasses whose ``_START_MODE``
is a class attribute (the ``_AdvancedGame`` pattern of
``tests/selfplay/unit/test_random_openings.py``), never from GUNGI_MODE.
"""

from __future__ import annotations

import dataclasses
import math
import pickle
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pytest

from komugi.campaign.gauntlet import GAUNTLET_DOMAIN
from komugi.campaign.probe import OOD_DOMAIN, PROBE_DOMAIN
from komugi.config import SelfPlayConfig, _config_getstate
from komugi.engine.action_encoding import ACTION_SIZE, B_START, C_START
from komugi.engine.game import Game, draft_placements
from komugi.engine.rules import RulesProfile
from komugi.selfplay.adapter import GameState
from komugi.selfplay.early_finish import (
    EARLY_FINISH_DOMAIN,
    EarlyFinish,
    draw_early_finish,
    early_finish_rng,
    finish_action,
    recompute_early_finish,
    should_finish,
    uniform_finish_action,
)
from komugi.selfplay.play_temperature import (
    PLAY_TEMPERATURE_DOMAIN,
    play_temperature_rng,
)
from komugi.selfplay.random_openings import RANDOM_OPENING_DOMAIN, random_opening_rng
from komugi.selfplay.records import (
    BOOK_BUILD_DOMAIN,
    BOOK_SELECT_DOMAIN,
    DRAFT_THRESHOLD_DOMAIN,
    game_seed,
)
from komugi.selfplay.seed_openings import SEED_OPENINGS_DOMAIN
from komugi.train.mirror import MIRROR_AUGMENT_DOMAIN, action_mirror_perm

_RUN_SEED: Final[int] = 20261204
_THRESHOLD: Final[int] = 10


class _AdvancedGame(Game):
    """Advanced mode from the start (class attribute, not set_start_mode)."""

    _START_MODE: str = "advanced"


def _root(rules: RulesProfile = RulesProfile.LEGACY) -> GameState:
    return GameState(
        _AdvancedGame(rules=rules), 0.0, min_placements=_THRESHOLD, is_root=True
    )


def _engine_mask(state: GameState) -> npt.NDArray[np.bool_]:
    return np.asarray(state.game.valid_moves(), dtype=np.bool_)


def _first_b(state: GameState) -> int:
    legal = np.flatnonzero(_engine_mask(state)[B_START:C_START])
    assert legal.size > 0, "no draft-continuing placement is legal"
    return B_START + int(legal[0])


def _manual(g: np.random.Generator, prob: float) -> EarlyFinish | None:
    if g.random() >= prob:
        return None
    colour = int(g.integers(2))
    k = int(g.integers(1, 10))
    kind: Any = "uniform" if g.random() < 0.5 else "own"
    return EarlyFinish(colour, k, kind)


def test_draw_order_is_pinned() -> None:
    plans = 0
    for seed in range(200):
        g1 = np.random.Generator(np.random.PCG64(seed))
        g2 = np.random.Generator(np.random.PCG64(seed))
        drawn = draw_early_finish(g1, prob=0.25)
        assert drawn == _manual(g2, 0.25)
        plans += drawn is not None
        assert g1.random() == g2.random(), "both consumed the same draws"
    assert 0 < plans < 200

    for seed in range(200):
        g1 = np.random.Generator(np.random.PCG64(seed))
        g2 = np.random.Generator(np.random.PCG64(seed))
        assert draw_early_finish(g1, prob=0.0) is None
        g2.random()
        assert g1.random() == g2.random(), "prob 0 consumes exactly one draw"


def test_draw_distribution() -> None:
    n = 40_000
    plans = [
        recompute_early_finish(_RUN_SEED, 1, 0, g, prob=0.25) for g in range(n)
    ]
    real = [p for p in plans if p is not None]
    assert 0.24 <= len(real) / n <= 0.26
    assert 0.48 <= sum(p.colour for p in real) / len(real) <= 0.52
    assert 0.48 <= sum(p.kind == "uniform" for p in real) / len(real) <= 0.52
    ks = [p.k for p in real]
    assert set(ks) == set(range(1, 10))
    for k in range(1, 10):
        assert abs(ks.count(k) / len(real) - 1 / 9) <= 0.015, k


def test_recompute_is_the_worker_stream() -> None:
    for g in range(64):
        assert recompute_early_finish(
            _RUN_SEED, 2, 1, g, prob=0.25
        ) == draw_early_finish(early_finish_rng(_RUN_SEED, 2, 1, g), prob=0.25)

    assert EARLY_FINISH_DOMAIN == 0x9320_0001
    assert EARLY_FINISH_DOMAIN < 2**32
    others = {
        BOOK_BUILD_DOMAIN,
        BOOK_SELECT_DOMAIN,
        DRAFT_THRESHOLD_DOMAIN,
        SEED_OPENINGS_DOMAIN,
        RANDOM_OPENING_DOMAIN,
        PLAY_TEMPERATURE_DOMAIN,
        MIRROR_AUGMENT_DOMAIN,
        PROBE_DOMAIN,
        OOD_DOMAIN,
        GAUNTLET_DOMAIN,
    }
    assert len(others) == 10
    assert EARLY_FINISH_DOMAIN not in others

    key = (_RUN_SEED, 3, 0, 17)
    ours = early_finish_rng(*key).integers(0, 2**63, size=4, dtype=np.uint64)
    ro = random_opening_rng(*key).integers(0, 2**63, size=4, dtype=np.uint64)
    pt = play_temperature_rng(*key).integers(0, 2**63, size=4, dtype=np.uint64)
    assert not np.array_equal(ours, ro)
    assert not np.array_equal(ours, pt)

    # UB3 (F1): the composition is pinned, not only "different from siblings".
    seeds = game_seed(*key)
    composed = np.random.Generator(
        np.random.PCG64(
            np.random.SeedSequence(
                entropy=seeds.entropy,
                spawn_key=(*seeds.spawn_key, EARLY_FINISH_DOMAIN),
            )
        )
    ).integers(0, 2**63, size=4, dtype=np.uint64)
    assert np.array_equal(ours, composed)
    plain = np.random.default_rng(game_seed(*key)).integers(
        0, 2**63, size=4, dtype=np.uint64
    )
    assert not np.array_equal(ours, plain)


def test_plan_and_prob_validation() -> None:
    bad: list[tuple[Any, Any]] = [
        (2, 3), (True, 3), (0, 0), (0, 10), (0, True), (0, 2.5)
    ]
    for colour, k in bad:
        field = "colour" if (colour, k) in ((2, 3), (True, 3)) else "k"
        with pytest.raises(ValueError, match=rf"^{field} must be"):
            EarlyFinish(colour, k)
    with pytest.raises(ValueError, match="kind"):
        EarlyFinish(0, 3, "policy")  # type: ignore[arg-type]
    g = np.random.Generator(np.random.PCG64(0))
    for prob in (-0.1, 0.26, math.nan, math.inf):
        with pytest.raises(ValueError, match=r"prob must be finite and in \[0, 0\.25\]"):
            draw_early_finish(g, prob=prob)
    assert EarlyFinish(1, 9, "uniform").kind == "uniform"


def test_uniform_finish_action_draws_a_legal_c_id() -> None:
    legal = (C_START, C_START + 7, C_START + 100, ACTION_SIZE - 2, ACTION_SIZE - 1)
    mask = np.zeros(ACTION_SIZE, dtype=np.bool_)
    mask[list(legal)] = True
    mask[B_START : B_START + 50] = True  # block B is never drawn
    g = np.random.Generator(np.random.PCG64(1323))
    seen = {uniform_finish_action(g, mask) for _ in range(2_000)}
    assert seen == set(legal)

    g1 = np.random.Generator(np.random.PCG64(5))
    g2 = np.random.Generator(np.random.PCG64(5))
    assert uniform_finish_action(g1, mask) == legal[int(g2.integers(len(legal)))]
    assert g1.random() == g2.random(), "exactly one draw consumed"

    no_c = np.zeros(ACTION_SIZE, dtype=np.bool_)
    no_c[B_START] = True
    with pytest.raises(ValueError, match="no legal block-C id"):
        uniform_finish_action(g, no_c)
    with pytest.raises(ValueError, match=r"shape .*\(5,\)"):
        uniform_finish_action(g, np.ones(5, dtype=np.bool_))


def test_finish_action_maps_block_b_to_its_c_twin() -> None:
    assert finish_action(B_START) == C_START
    assert finish_action(C_START - 1) == ACTION_SIZE - 1
    for c in (C_START, C_START + 1, ACTION_SIZE - 1):
        assert finish_action(c) == c
    for bad in (B_START - 1, 0, ACTION_SIZE):
        with pytest.raises(ValueError, match="finish_action needs a placement id"):
            finish_action(bad)
    perm = action_mirror_perm()
    for b in range(B_START, C_START):
        assert int(perm[finish_action(b)]) == finish_action(int(perm[b]))


@pytest.mark.parametrize("rules", [RulesProfile.LEGACY, RulesProfile.LIGUNGI])
def test_the_twin_is_engine_legal_through_a_real_draft(rules: RulesProfile) -> None:
    state = _root(rules)
    checked = 0
    for _ in range(20):
        mover = state.to_play()
        assert state.in_draft()
        placed = draft_placements(state.game._board, mover)  # noqa: SLF001
        engine = _engine_mask(state)
        root = state.legal_mask()
        b_ids = B_START + np.flatnonzero(engine[B_START:C_START])
        assert b_ids.size > 0
        for b in b_ids:
            twin = finish_action(int(b))
            assert engine[twin], (int(b), twin)
            if placed < _THRESHOLD:
                assert not root[twin], (int(b), twin)
            checked += 1
        state.play(_first_b(state), keep_root=True)
    assert checked > 0


def test_should_finish_fires_at_the_kth_placement() -> None:
    # Black, k = 3: Black's 4th own move, ply 7.
    state = _root()
    plan = EarlyFinish(1, 3)
    for ply in range(7):
        assert not should_finish(state, plan), ply
        state.play(_first_b(state), keep_root=True)
    assert should_finish(state, plan)
    state.play(finish_action(_first_b(state)), keep_root=True)
    assert not state.game.in_draft(0)
    assert not state.game.in_draft(1)
    # White's board move, then the finisher's next root.
    state.play(int(np.flatnonzero(state.legal_mask())[0]), keep_root=True)
    assert state.to_play() == 1
    assert not should_finish(state, plan)

    # White, k = 2: White's 3rd own move, ply 4.
    state = _root()
    plan = EarlyFinish(0, 2)
    for ply in range(4):
        assert not should_finish(state, plan), ply
        state.play(_first_b(state), keep_root=True)
    assert should_finish(state, plan)
    state.play(finish_action(_first_b(state)), keep_root=True)
    assert not state.game.in_draft(0)
    assert state.game.in_draft(1)
    assert state.to_play() == 1
    # Black keeps drafting alone until it finishes; White's next root never
    # fires (and does not raise).
    for _ in range(40):
        if state.to_play() == 0:
            break
        assert not should_finish(state, plan)
        legal = np.flatnonzero(state.legal_mask())
        shu = legal[legal >= C_START]
        state.play(int(shu[0] if shu.size else legal[0]), keep_root=True)
    assert state.to_play() == 0
    assert not state.game.in_draft(1)
    assert not should_finish(state, plan)


@pytest.mark.parametrize("value", [-0.1, 0.26, math.nan, math.inf, 0.0, 0.25])
def test_early_finish_config_validation(value: float) -> None:
    if math.isfinite(value) and 0.0 <= value <= 0.25:
        config = SelfPlayConfig(
            workers=1, process_batch_size=1, early_finish_prob=value
        )
        assert config.early_finish_prob == value
    else:
        with pytest.raises(ValueError, match="early_finish_prob"):
            SelfPlayConfig(workers=1, process_batch_size=1, early_finish_prob=value)


def test_pickle_arms_carry_early_finish_prob() -> None:
    source = SelfPlayConfig(workers=1, process_batch_size=1, early_finish_prob=0.1)
    assert pickle.loads(pickle.dumps(source)) == source

    payload = _config_getstate(source)
    assert len(payload) == 45
    restored = SelfPlayConfig.__new__(SelfPlayConfig)
    restored.__setstate__(payload)
    assert restored == source

    pre = SelfPlayConfig.__new__(SelfPlayConfig)
    pre.__setstate__(payload[:39])
    assert pre == dataclasses.replace(source, early_finish_prob=0.0)

    for n in (34, 29, 28, 27, 25, 21, 19):
        legacy = SelfPlayConfig.__new__(SelfPlayConfig)
        legacy.__setstate__(payload[:n])
        assert legacy.early_finish_prob == 0.0, f"length {n}"

    bad = SelfPlayConfig.__new__(SelfPlayConfig)
    with pytest.raises(
        ValueError,
        match=r"expects 45 field values \(or the legacy 42, 41, 40, 39, 34, 29, 28, 27, "
        r"25, 21 or 19\), got 26",
    ):
        bad.__setstate__(payload[:26])
