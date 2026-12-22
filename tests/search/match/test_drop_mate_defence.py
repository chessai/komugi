"""KOM-1355 Unit 3b: ``MatchSearch``'s drop-mate defence -- D4 and the loop.

The "on" and "off" literals are the moves played with the defence on and off.

Shared setup: ``as_match_state(GameState(Game(board_from_fen(FEN),
rules=PROFILE), 0.0, min_placements=10, is_root=True))``, ``MatchConfig(playouts=100)``,
``tactical_provider=GameMarshalCaptureProvider()``, and a stub evaluator with zero
logits over 37341 plus ``+10.0`` on the nominated move(s), flat WDL ``(1/3, 1/3, 1/3)``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pytest

from komugi.engine.cyboard import board_from_fen
from komugi.engine.fen import ADVANCED_POSITION
from komugi.engine.game import Game
from komugi.engine.rules import RulesProfile
from komugi.search.match.adapter import as_match_state
from komugi.search.match.config import MatchConfig
from komugi.search.match.player import MatchPlayer
from komugi.search.match.search import MatchSearch, _drop_mate_select
from komugi.search.match.select import select_action
from komugi.search.match.state import MatchState, WdlEval
from komugi.selfplay.adapter import GameState
from komugi.selfplay.tactical import GameMarshalCaptureProvider

#: The engine's action-space width, and :class:`MatchConfig`'s own default.
NUM_ACTIONS: Final[int] = 37341

#: The drop-mate motif (KOM-1355 design, section 8): White to move and defend, the
#: same turned round with Black to defend, and Black to move and mate.
R_MOTIF_FEN: Final[str] = "7|G:D|M/7|G:D|1/8W/6|d:g|2/9/3F5/9/9/m8 -/d1 w 3 - 40"
R_MOTIF_ROT_FEN: Final[str] = "8M/9/9/5f3/9/2|D:G|6/w8/1|g:d|7/m|g:d|7 D1/- b 3 - 40"
F_MOTIF_FEN: Final[str] = "7|G:D|M/7|G:D|1/8W/6|d:g|2/9/9/9/9/m8 -/d1 b 3 - 40"

#: Three legal moves, every one captured on the reply.
ALL_REFUTED_FEN: Final[str] = "m8/9/9/9/9/9/5g2g/9/8M -/- w 3 - 60"


def _state(fen: str, rules: RulesProfile = RulesProfile.LIGUNGI) -> MatchState:
    """Return `fen` as a :class:`MatchState`, through the production seam."""
    return as_match_state(
        GameState(
            Game(board_from_fen(fen), rules=rules),
            0.0,
            min_placements=10,
            is_root=True,
        )
    )


class _BoostEvaluator:
    """Zero logits over the whole action space, ``+10`` on the nominated ids.

    The flat WDL ``(1/3, 1/3, 1/3)`` and the zero-elsewhere logits are the
    shared setup's stub, restated here rather than imported from
    ``test_kom233_match_discovery.StubEvaluator``: that class also suppresses
    immediate wins, which no fixture in this file needs.
    """

    def __init__(
        self, *, boosted: tuple[int, ...] = (), num_actions: int = NUM_ACTIONS
    ) -> None:
        self._boosted = np.asarray(boosted, dtype=np.int64)
        self._num_actions = num_actions

    def __call__(self, state: MatchState) -> WdlEval:
        logits: npt.NDArray[np.float32] = np.zeros(self._num_actions, dtype=np.float32)
        if self._boosted.size:
            logits[self._boosted] += np.float32(10.0)
        return WdlEval(logits, np.full(3, 1.0 / 3.0, dtype=np.float64))


# ---------------------------------------------------------------------------
# test_provider_required
# ---------------------------------------------------------------------------


class _TacticalOnlyProvider:
    """Satisfies :class:`TacticalProvider` but neither drop-mate method."""

    provider_id: str = "tactical-only-v1"

    def validate_state(self, state: Any) -> None:
        pass

    def terminal_winner(self, terminal_state: Any) -> int | None:
        return None


def test_provider_required() -> None:
    """No provider, or one missing the two drop-mate methods, raises."""
    config = MatchConfig(playouts=100)
    with pytest.raises(ValueError):
        MatchSearch(config, _BoostEvaluator(), drop_mate_defence=True)
    with pytest.raises(ValueError):
        MatchSearch(
            config,
            _BoostEvaluator(),
            tactical_provider=_TacticalOnlyProvider(),
            drop_mate_defence=True,
        )


# ---------------------------------------------------------------------------
# A1: R-MOTIF, R-MOTIF-ROT, F-MOTIF
# ---------------------------------------------------------------------------


def test_r_motif_baseline_and_defended() -> None:
    off = MatchSearch(
        MatchConfig(playouts=100),
        _BoostEvaluator(boosted=(3927,)),
        tactical_provider=GameMarshalCaptureProvider(),
    )
    off_result = off.search(_state(R_MOTIF_FEN))
    assert off_result.action == 3927
    assert off_result.tactical is not None
    assert off_result.tactical.refuted == (2123, 2141)

    on = MatchSearch(
        MatchConfig(playouts=100),
        _BoostEvaluator(boosted=(3927,)),
        tactical_provider=GameMarshalCaptureProvider(),
        drop_mate_defence=True,
    )
    on_result = on.search(_state(R_MOTIF_FEN))
    assert on_result.action == 1321
    assert on_result.tactical is not None
    assert on_result.tactical.refuted == (2123, 2141)
    assert on_result.tactical.drop_mate_refuted == (3927,)


def test_r_motif_rot_multi_refutation() -> None:
    off = MatchSearch(
        MatchConfig(playouts=100),
        _BoostEvaluator(boosted=(2633,)),
        tactical_provider=GameMarshalCaptureProvider(),
    )
    off_result = off.search(_state(R_MOTIF_ROT_FEN))
    assert off_result.action == 2633
    assert off_result.tactical is not None
    assert off_result.tactical.refuted == (4419, 4437)

    on = MatchSearch(
        MatchConfig(playouts=100),
        _BoostEvaluator(boosted=(2633,)),
        tactical_provider=GameMarshalCaptureProvider(),
        drop_mate_defence=True,
    )
    on_result = on.search(_state(R_MOTIF_ROT_FEN))
    assert on_result.action == 5230
    assert on_result.tactical is not None
    assert on_result.tactical.drop_mate_refuted == (2614, 2616, 2623, 2625, 2633)


def test_own_mate_in_three_played_before_playouts() -> None:
    search = MatchSearch(
        MatchConfig(playouts=100),
        _BoostEvaluator(),
        tactical_provider=GameMarshalCaptureProvider(),
        drop_mate_defence=True,
    )
    result = search.search(_state(F_MOTIF_FEN))
    assert result.action == 34280
    assert result.playouts_used == 0
    assert result.tactical is not None
    assert result.tactical.drop_mate_witness == 34280


# ---------------------------------------------------------------------------
# A2: the six realistic roots -- non-interference
# ---------------------------------------------------------------------------

#: ``name -> fen``: six roots where the defence has nothing to change, shared with the
#: TypeScript engine's ``a2_non_interference`` (``packages/engine/test/drop_mate.test.ts``).
_REALISTIC_ROOTS: Final[dict[str, str]] = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "packages" / "engine" / "test" / "fixtures" / "kom1355_realistic.json"
    ).read_text(encoding="utf-8")
)

#: ``h -> {name -> action}``, the move played under each of the two fake leaves.
_A2_EXPECTED: Final[dict[int, dict[str, int]]] = {
    0: {
        "s2p30": 3353,
        "s3p30": 4494,
        "s5p30": 4109,
        "s5p50": 2779,
        "s6p30": 3262,
        "s6p50": 2961,
    },
    1: {
        "s2p30": 3352,
        "s3p30": 4500,
        "s5p30": 5083,
        "s5p50": 3599,
        "s6p30": 3263,
        "s6p50": 3016,
    },
}


def _fake_logits(h: int) -> npt.NDArray[np.float32]:
    """``fakeLogits`` of ``packages/engine/src/fake_evaluator.ts``: 0 on a subset, else -1e4."""
    ids = np.arange(NUM_ACTIONS, dtype=np.int64)
    selected = (((ids * 40503) ^ h) & 0xFFFFFFFF) % 7 == 0
    return np.where(selected, 0.0, -1e4).astype(np.float32)


def _fake_wdl(h: int) -> npt.NDArray[np.float64]:
    """``fakeWdl`` of the same file: a dyadic ``(w, d, l)``."""
    win = ((h >> 3) & 255) / 256.0
    loss = (((h >> 11) & 255) / 256.0) * (1.0 - win)
    return np.array([win, 1.0 - win - loss, loss], dtype=np.float64)


@pytest.mark.parametrize("h", (0, 1))
def test_a2_non_interference(h: int) -> None:
    """Where the move is safe already, the defence changes neither it nor the search.

    The move alone would not show a search that spends fewer playouts with the defence on,
    so the playout count and the root's visit counts are compared as well.
    """
    expected = _A2_EXPECTED[h]
    assert set(expected) == set(_REALISTIC_ROOTS)
    logits = _fake_logits(h)
    wdl = _fake_wdl(h)

    def evaluator(state: MatchState) -> WdlEval:
        return WdlEval(logits, wdl)

    for name, fen in _REALISTIC_ROOTS.items():
        off, on = (
            MatchSearch(
                MatchConfig(playouts=100),
                evaluator,
                tactical_provider=GameMarshalCaptureProvider(),
                drop_mate_defence=defence,
            ).search(_state(fen))
            for defence in (False, True)
        )
        for result in (off, on):
            assert result.action == expected[name], name
            assert result.tactical is not None
            assert result.tactical.drop_mate_refuted == ()
            assert result.tactical.drop_mate_witness is None
        assert (off.playouts_used, on.playouts_used) == (100, 100), name
        np.testing.assert_array_equal(on.visits, off.visits, err_msg=name)


# ---------------------------------------------------------------------------
# LEGACY: self-exposure and the motif under the other profile
# ---------------------------------------------------------------------------


def test_legacy_self_exposure_refuted() -> None:
    off = MatchSearch(
        MatchConfig(playouts=100),
        _BoostEvaluator(boosted=(665,)),
        tactical_provider=GameMarshalCaptureProvider(),
        tactical_transition_cap=1,
    )
    off_result = off.search(_state(R_MOTIF_FEN, RulesProfile.LEGACY))
    assert off_result.action == 665

    on = MatchSearch(
        MatchConfig(playouts=100),
        _BoostEvaluator(boosted=(665,)),
        tactical_provider=GameMarshalCaptureProvider(),
        tactical_transition_cap=1,
        drop_mate_defence=True,
    )
    on_result = on.search(_state(R_MOTIF_FEN, RulesProfile.LEGACY))
    assert on_result.action == 1321
    assert on_result.tactical is not None
    assert on_result.tactical.drop_mate_refuted == (665,)
    assert on_result.tactical.truncated is True
    assert on_result.action not in on_result.tactical.drop_mate_refuted


def test_legacy_motif_defended() -> None:
    off = MatchSearch(
        MatchConfig(playouts=100),
        _BoostEvaluator(boosted=(3927,)),
        tactical_provider=GameMarshalCaptureProvider(),
    )
    off_result = off.search(_state(R_MOTIF_FEN, RulesProfile.LEGACY))
    assert off_result.action == 3927
    assert off_result.tactical is not None
    assert off_result.tactical.refuted == (665, 2123, 2141)

    on = MatchSearch(
        MatchConfig(playouts=100),
        _BoostEvaluator(boosted=(3927,)),
        tactical_provider=GameMarshalCaptureProvider(),
        drop_mate_defence=True,
    )
    on_result = on.search(_state(R_MOTIF_FEN, RulesProfile.LEGACY))
    assert on_result.action == 1321
    assert on_result.tactical is not None
    assert on_result.tactical.drop_mate_refuted == (3927,)


# ---------------------------------------------------------------------------
# The draft, and the all-refuted root
# ---------------------------------------------------------------------------


class _SpyProvider(GameMarshalCaptureProvider):
    """Counts calls to both drop-mate methods, otherwise unchanged."""

    def __init__(self) -> None:
        super().__init__()
        self.drop_mate_verdict_calls = 0
        self.own_mate_calls = 0

    def drop_mate_verdict(
        self, state: Any, action: int, node_budget: int
    ) -> tuple[str, int]:
        self.drop_mate_verdict_calls += 1
        return super().drop_mate_verdict(state, action, node_budget)

    def own_mate(self, state: Any, node_budget: int) -> tuple[int | None, int]:
        self.own_mate_calls += 1
        return super().own_mate(state, node_budget)


def test_draft_skips_check() -> None:
    spy = _SpyProvider()
    search = MatchSearch(
        MatchConfig(playouts=100),
        _BoostEvaluator(),
        tactical_provider=spy,
        drop_mate_defence=True,
    )
    result = search.search(_state(ADVANCED_POSITION))
    assert result.tactical is not None
    assert result.tactical.drop_mate_refuted == ()
    assert spy.drop_mate_verdict_calls == 0
    assert spy.own_mate_calls == 0


def test_all_refuted_no_raise() -> None:
    search = MatchSearch(
        MatchConfig(playouts=100),
        _BoostEvaluator(),
        tactical_provider=GameMarshalCaptureProvider(),
        drop_mate_defence=True,
    )
    result = search.search(_state(ALL_REFUTED_FEN, RulesProfile.LEGACY))
    assert result.action == 6550


# ---------------------------------------------------------------------------
# The selection loop itself, with an injected verify
# ---------------------------------------------------------------------------


def _r_motif_loop_setup() -> tuple[Any, MatchConfig, Any, int, npt.NDArray[np.int32], npt.NDArray[np.bool_]]:
    """Build a real R-MOTIF tree (check off) and return the loop's inputs."""
    search = MatchSearch(
        MatchConfig(playouts=100),
        _BoostEvaluator(boosted=(3927,)),
        tactical_provider=GameMarshalCaptureProvider(),
    )
    result = search.search(_state(R_MOTIF_FEN))
    root = search.tree.root
    assert root is not None
    actions = root.actions
    filtered = int(np.flatnonzero(actions == result.action)[0])
    base = np.ones(root.width, dtype=np.bool_)
    return root, search.config, search.tree, filtered, actions, base


def test_selection_loop_budget_and_all_refuted() -> None:
    root, config, tree, filtered, actions, base = _r_motif_loop_setup()

    # (a) every call MATE at cost 1, budget 2000 left: all refuted, plays filtered.
    def verify_a(i: int, budget: int) -> tuple[str, int]:
        return ("MATE", 1)

    played_a, refuted_a = _drop_mate_select(
        root, config, tree, filtered, actions, base, verify_a, 2000
    )
    assert played_a == filtered
    assert refuted_a == tuple(sorted(int(a) for a in actions))

    # (b) every call MATE at the full cost of the budget passed: the 4th call
    # exhausts move_budget 2000.
    seen_b: list[int] = []

    def verify_b(i: int, budget: int) -> tuple[str, int]:
        seen_b.append(i)
        return ("MATE", budget)

    played_b, refuted_b = _drop_mate_select(
        root, config, tree, filtered, actions, base, verify_b, 2000
    )
    assert len(seen_b) == 4
    struck_b = np.zeros(root.width, dtype=np.bool_)
    struck_b[seen_b] = True
    expected_b = select_action(root, config, bias=tree.bias, allowed=base & ~struck_b)
    assert played_b == expected_b
    assert len(refuted_b) == 4
    assert int(actions[played_b]) not in refuted_b

    # (c) the first call is NO_MATE: plays filtered, refutes nothing.
    def verify_c(i: int, budget: int) -> tuple[str, int]:
        return ("NO_MATE", 7)

    played_c, refuted_c = _drop_mate_select(
        root, config, tree, filtered, actions, base, verify_c, 2000
    )
    assert played_c == filtered
    assert refuted_c == ()

    # (d) costs [195, 195, 195, 300], verdicts [MATE, MATE, MATE, NO_MATE]: the
    # fourth candidate is played and the first three are refuted.
    schedule: list[tuple[str, int]] = [
        ("MATE", 195),
        ("MATE", 195),
        ("MATE", 195),
        ("NO_MATE", 300),
    ]
    seen_d: list[int] = []

    def verify_d(i: int, budget: int) -> tuple[str, int]:
        seen_d.append(i)
        return schedule[len(seen_d) - 1]

    played_d, refuted_d = _drop_mate_select(
        root, config, tree, filtered, actions, base, verify_d, 2000
    )
    assert len(seen_d) == 4
    assert played_d == seen_d[3]
    assert refuted_d == tuple(sorted(int(actions[idx]) for idx in seen_d[:3]))


def test_next_candidate_is_masked_select_action() -> None:
    root, config, tree, filtered, actions, base = _r_motif_loop_setup()
    seen: list[int] = []

    def verify(i: int, budget: int) -> tuple[str, int]:
        seen.append(i)
        return ("MATE", 1)

    _drop_mate_select(root, config, tree, filtered, actions, base, verify, 2000)
    assert len(seen) > 1
    struck = np.zeros(root.width, dtype=np.bool_)
    struck[seen[0]] = True
    for i in seen[1:]:
        expected = select_action(root, config, bias=tree.bias, allowed=base & ~struck)
        assert i == expected
        struck[i] = True


# ---------------------------------------------------------------------------
# MatchPlayer passthrough
# ---------------------------------------------------------------------------


def test_match_player_passthrough() -> None:
    custom = MatchPlayer(
        MatchConfig(),
        None,
        tactical_provider=GameMarshalCaptureProvider(),
        drop_mate_defence=True,
        drop_mate_move_node_budget=1234,
    )
    assert (
        custom.search_engine.drop_mate_defence,
        custom.search_engine.drop_mate_move_node_budget,
    ) == (True, 1234)

    default = MatchPlayer(MatchConfig())
    assert (
        default.search_engine.drop_mate_defence,
        default.search_engine.drop_mate_move_node_budget,
    ) == (False, 2000)


# ---------------------------------------------------------------------------
# KOM-1392: pinning F1-F7 and the non-positive move budget refusal
# ---------------------------------------------------------------------------

#: The engine's action-space width, restated for this block's own helpers.
_N: Final[int] = 37341

#: The R-MOTIF position above.
_R_MOTIF: Final[str] = "7|G:D|M/7|G:D|1/8W/6|d:g|2/9/3F5/9/9/m8 -/d1 w 3 - 40"

#: Three legal moves, every one captured on the reply.
_ALL_REF: Final[str] = "m8/9/9/9/9/9/5g2g/9/8M -/- w 3 - 60"

#: KOM-1392's D4 fixture: an own-mate witness that costs more than F-MOTIF's.
_D4_FEN: Final[str] = (
    "1j7/6g2/2m1|k:i|r2w/9/9/8M/9/1C|A:I|2|J:F|3/5A3 "
    "G1J1W2N3R2S2F1D4K1T1/j1w1n3r1s2f2d4c1a2t1 b 3 - 8"
)


def state(fen: str, rules: RulesProfile = RulesProfile.LIGUNGI) -> MatchState:
    """Return `fen` as a :class:`MatchState`, through the production seam."""
    return as_match_state(
        GameState(
            Game(board_from_fen(fen), rules=rules),
            0.0,
            min_placements=10,
            is_root=True,
        )
    )


def Boost(*ids: int) -> Any:
    """Return an evaluator: zero float32 logits over `_N`, ``+10.0`` at each of `ids`."""
    logits: npt.NDArray[np.float32] = np.zeros(_N, dtype=np.float32)
    for action_id in ids:
        logits[action_id] += np.float32(10.0)

    def evaluator(this_state: MatchState) -> WdlEval:
        return WdlEval(logits, np.full(3, 1.0 / 3.0, dtype=np.float64))

    return evaluator


class Spy(GameMarshalCaptureProvider):
    """Records every ``(action, node_budget, verdict)``; `override` replaces chosen ones.

    ``override`` maps an action id to the ``(verdict, nodes spent)`` pair
    :meth:`drop_mate_verdict` returns for it instead of asking the parent
    class, so a fixture can force ``UNKNOWN`` or ``MATE`` on a candidate the
    real engine would answer differently.
    """

    def __init__(self, override: dict[int, tuple[str, int]] | None = None) -> None:
        super().__init__()
        self._override = override or {}
        self.calls: list[tuple[int, int, str]] = []

    def drop_mate_verdict(
        self, state: Any, action: int, node_budget: int
    ) -> tuple[str, int]:
        if action in self._override:
            verdict, nodes = self._override[action]
        else:
            verdict, nodes = super().drop_mate_verdict(state, action, node_budget)
        self.calls.append((action, node_budget, verdict))
        return verdict, nodes


class OwnSpy(GameMarshalCaptureProvider):
    """Records every ``(node_budget, result)`` passed to :meth:`own_mate`."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[int, tuple[int | None, int]]] = []

    def own_mate(self, state: Any, node_budget: int) -> tuple[int | None, int]:
        result = super().own_mate(state, node_budget)
        self.calls.append((node_budget, result))
        return result


def test_unknown_verdict_is_not_refuted() -> None:
    """F1 / M36: UNKNOWN must not strike a candidate."""
    spy = Spy({3927: ("UNKNOWN", 500)})
    search = MatchSearch(
        MatchConfig(playouts=100),
        Boost(3927),
        tactical_provider=spy,
        drop_mate_defence=True,
    )
    result = search.search(state(_R_MOTIF))
    assert result.action == 3927
    assert result.tactical is not None
    assert result.tactical.drop_mate_refuted == ()
    assert spy.calls == [(3927, 500, "UNKNOWN")]


def test_overridden_ignores_the_drop_mate_loop() -> None:
    """F2 / M13: `overridden` keeps its KOM-233-only meaning with the flag on."""
    spy = Spy()
    search = MatchSearch(
        MatchConfig(playouts=100),
        Boost(3927),
        tactical_provider=spy,
        drop_mate_defence=True,
    )
    result = search.search(state(_R_MOTIF))
    assert result.action == 1321
    assert result.tactical is not None
    assert result.tactical.refuted == (2123, 2141)
    assert result.tactical.overridden is None
    assert result.tactical.drop_mate_refuted == (3927,)
    assert spy.calls == [(3927, 500, "MATE"), (1321, 500, "NO_MATE")]


def test_loop_starts_from_the_kom233_filtered_move() -> None:
    """F3 / M16: the loop starts from `filtered`, not the pre-KOM-233 index."""
    for spy in (Spy(), Spy({2123: ("UNKNOWN", 500)})):
        search = MatchSearch(
            MatchConfig(playouts=100),
            Boost(2123),
            tactical_provider=spy,
            drop_mate_defence=True,
        )
        result = search.search(state(_R_MOTIF))
        assert result.action == 1321
        assert result.tactical is not None
        assert result.tactical.refuted == (2123, 2141)
        assert result.tactical.overridden == 2123
        assert result.tactical.drop_mate_refuted == ()
        assert spy.calls == [(1321, 500, "NO_MATE")]


def test_all_refuted_records_every_strike() -> None:
    """F4 / M06: S5's all-True fallback base records every struck candidate."""
    spy = Spy()
    search = MatchSearch(
        MatchConfig(playouts=100),
        Boost(),
        tactical_provider=spy,
        drop_mate_defence=True,
    )
    result = search.search(state(_ALL_REF, RulesProfile.LEGACY))
    assert result.action == 6550
    assert result.tactical is not None
    assert result.tactical.refuted == (6550, 6551, 6559)
    assert result.tactical.drop_mate_refuted == (6550, 6551, 6559)
    assert spy.calls == [
        (6550, 500, "MATE"),
        (6551, 500, "MATE"),
        (6559, 500, "MATE"),
    ]


def test_candidate_budget_is_capped_by_remaining() -> None:
    """F5 / M01: the per-candidate budget is ``min(500, remaining)``, not a flat 500."""
    s = MatchSearch(
        MatchConfig(playouts=100),
        Boost(3927),
        tactical_provider=GameMarshalCaptureProvider(),
    )
    r = s.search(state(_R_MOTIF, RulesProfile.LIGUNGI))
    root = s.tree.root
    assert root is not None
    filtered = int(np.flatnonzero(root.actions == r.action)[0])
    budgets: list[int] = []

    def verify(i: int, budget: int) -> tuple[str, int]:
        budgets.append(budget)
        return ("MATE", 450)

    _drop_mate_select(
        root,
        s.config,
        s.tree,
        filtered,
        root.actions,
        np.ones(root.width, dtype=np.bool_),
        verify,
        2000,
    )
    assert budgets == [500, 500, 500, 500, 200]


def test_move_budget_reaches_the_loop() -> None:
    """F6 / M24: the search's own `drop_mate_move_node_budget` reaches the loop."""
    spy = Spy()
    search = MatchSearch(
        MatchConfig(playouts=100),
        Boost(3927),
        tactical_provider=spy,
        drop_mate_defence=True,
        drop_mate_move_node_budget=1,
    )
    result = search.search(state(_R_MOTIF))
    assert result.action == 3927
    assert result.tactical is not None
    assert result.tactical.drop_mate_refuted == ()
    assert spy.calls == [(3927, 1, "UNKNOWN")]


def test_d4_budget_is_500() -> None:
    """F7 / M09: D4's own-mate solve runs at `DROP_MATE_OWN_NODE_BUDGET` (500)."""
    game_state = GameState(
        Game(board_from_fen(_D4_FEN), rules=RulesProfile.LIGUNGI),
        0.0,
        min_placements=10,
        is_root=True,
    )
    match_state = as_match_state(game_state)

    own_spy = OwnSpy()
    search = MatchSearch(
        MatchConfig(playouts=100),
        Boost(),
        tactical_provider=own_spy,
        drop_mate_defence=True,
    )
    result = search.search(match_state)
    assert result.action == 1266
    assert result.playouts_used == 0
    assert result.tactical is not None
    assert result.tactical.drop_mate_witness == 1266
    assert result.tactical.root_witness is None
    assert own_spy.calls == [(500, (1266, 176))]

    assert GameMarshalCaptureProvider().own_mate(game_state, 100) == (None, 100)


def test_non_positive_move_budget_refused() -> None:
    """Decision 2: a non-positive `drop_mate_move_node_budget` is refused."""
    config = MatchConfig(playouts=100)
    for budget in (0, -1):
        with pytest.raises(ValueError, match="drop_mate_move_node_budget"):
            MatchSearch(
                config,
                Boost(),
                tactical_provider=GameMarshalCaptureProvider(),
                drop_mate_defence=True,
                drop_mate_move_node_budget=budget,
            )
    MatchSearch(
        config,
        Boost(),
        tactical_provider=GameMarshalCaptureProvider(),
        drop_mate_defence=False,
        drop_mate_move_node_budget=0,
    )
