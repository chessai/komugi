"""KOM-1321: ``root_win_v2`` on real positions -- the stack mate v1 walks into.

KOM-1320 finding 2: the Gumbel search with ``interval_v1 + root_win_v1`` plays a
move that loses to a mate-in-1 delivered by a STACK. The provider lists ordinary
captures only, and interior selection ranks replies by prior, so the mating
stack is never visited at any budget. These fixtures are built from the public
``STACK_MATE`` position (``test_gumbel_root_win_positions.py``) only:

* ``REFUTE_STACK`` is ``STACK_MATE`` after White's ``12085``. Black has 60
  legal moves; 58 lose to a one-move White mate, almost all to A1 stacks, and
  ``SAFE`` are the two that do not;
* ``ALL_REFUTED`` is ``STACK_MATE`` with Black to move, where all 64 moves
  lose at once;
* the draft root is ``ADVANCED_POSITION`` after White's lowest placement, where
  Black's C-block (placement + finish) closes both drafts.

Every fact is recomputed by an independent clone/play oracle that reads the
engine's mover-frame outcome (:func:`_mover_lost`), and asserted. Every v2 test
passes its result through :func:`_v2_diagnostics`, enforced by AST.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pytest

from komugi.engine.action_encoding import B_START, SHU_BLOCK
from komugi.engine.cyboard import board_from_fen, board_to_fen
from komugi.engine.fen import ADVANCED_POSITION
from komugi.engine.game import Game
from komugi.search import GumbelConfig, GumbelSearch, SearchResult, SearchState
from komugi.search import gumbel
from komugi.selfplay.adapter import GameState
from komugi.selfplay.tactical import GameMarshalCaptureProvider


@pytest.fixture(autouse=True, scope="module")
def _advanced_start_mode() -> Iterator[None]:
    """Run this module's tests from the advanced start position, then restore the class-level mode."""
    previous = Game._START_MODE  # noqa: SLF001
    Game.set_start_mode("advanced")
    try:
        yield
    finally:
        Game.set_start_mode(previous)


STACK_MATE: Final[str] = (
    "1|f:s|2d1f|a:d|m/1wr|k:t|1|n:j|1sC/2A3d|n:M|n/J1cgA1a2/1d7/"
    "S1|i:T||I:j:G|1N1D1/2D1N2N1/D1WRW1J1S/F1|K:F:D|1R4 -/- w 3 - 75"
)
REFUTE_STACK: Final[str] = (
    "1|f:s|2d1f|a:d|m/1wr|k:t|1|n:j|1|s:C|1/2A3d|n:M|n/J1cgA1a2/1d7/"
    "S1|i:T||I:j:G|1N1D1/2D1N2N1/D1WRW1J1S/F1|K:F:D|1R4 -/- b 3 - 75"
)
ALL_REFUTED: Final[str] = STACK_MATE.replace(" w 3 - 75", " b 3 - 75")

SAFE: Final[tuple[int, ...]] = (8845, 11113)
WINNING_REPLIES: Final[frozenset[int]] = frozenset({1313, 2042, 14677, 14678, 14687})
ALL_REFUTED_REPLIES: Final[tuple[int, ...]] = (2041, 2042, 14668, 14677, 14678, 14687)
A1_STACKS: Final[tuple[int, int]] = (6561, 32805)

NUM_ACTIONS: Final[int] = 37341
MIN_PLACEMENTS: Final[int] = 10
SUPPRESS: Final[float] = 30.0
V1: Final[str] = "root_win_v1"
V2: Final[str] = "root_win_v2"
CASES: Final[tuple[tuple[int, int, int], ...]] = tuple(
    (m, n, seed) for m, n in ((8, 32), (16, 400)) for seed in range(4)
)


def root_state(fen: str) -> GameState:
    """Return `fen` as the ``GameState`` self-play would search it from."""
    return GameState(
        Game(board_from_fen(fen)), 0.0, min_placements=MIN_PLACEMENTS, is_root=True
    )


def _legal(state: GameState) -> list[int]:
    return [int(action) for action in np.flatnonzero(state.legal_mask())]


def _mover_lost(state: GameState) -> bool:
    """Return whether `state` is decided against the player to move in it."""
    return bool(state.is_terminal() and float(state.terminal_wdl()[2]) == 1.0)


_ORACLE: dict[str, dict[int, tuple[int, ...]]] = {}


def winning_replies(fen: str) -> dict[int, tuple[int, ...]]:
    """Return, for every legal root move of `fen`, every reply that wins at once."""
    cached = _ORACLE.get(fen)
    if cached is not None:
        return cached
    root = root_state(fen)
    answer: dict[int, tuple[int, ...]] = {}
    for action in _legal(root):
        child = root.clone()
        child.play(action)
        assert not _mover_lost(child), "the root mover has an immediate win"
        wins: list[int] = []
        for reply in _legal(child):
            probe = child.clone()
            probe.play(reply)
            if _mover_lost(probe):
                wins.append(reply)
        answer[action] = tuple(wins)
    _ORACLE[fen] = answer
    return answer


def refuted_moves(fen: str) -> frozenset[int]:
    return frozenset(a for a, wins in winning_replies(fen).items() if wins)


class StubEvaluator:
    """Uniform logits and a flat WDL, with `suppressed` at ``-30`` and `boosted` at ``+30``."""

    def __init__(
        self, suppressed: tuple[int, ...] = (), boosted: tuple[int, ...] = ()
    ) -> None:
        self._suppressed = np.asarray(suppressed, dtype=np.int64)
        self._boosted = np.asarray(boosted, dtype=np.int64)
        self.calls = 0

    def __call__(
        self, state: SearchState
    ) -> tuple[npt.NDArray[np.float32], float, npt.NDArray[np.float64]]:
        assert not state.is_terminal(), "the evaluator was handed a terminal state"
        self.calls += 1
        logits: npt.NDArray[np.float32] = np.zeros(NUM_ACTIONS, dtype=np.float32)
        logits[self._suppressed] -= np.float32(SUPPRESS)
        logits[self._boosted] += np.float32(SUPPRESS)
        return logits, 0.0, np.full(3, 1.0 / 3.0, dtype=np.float64)


@dataclass(frozen=True)
class _Run:
    result: SearchResult
    eval_rows: int


def _search(
    state: GameState, evaluator: StubEvaluator, *, m: int, n: int, seed: int, mode: str
) -> _Run:
    search = GumbelSearch(
        evaluator,
        GumbelConfig(
            NUM_ACTIONS, m, n, seed, proof_mode="interval_v1", discovery_mode=mode
        ),
        tactical_provider=GameMarshalCaptureProvider(),
    )
    return _Run(result=search.search(state), eval_rows=evaluator.calls)


_RUNS: dict[tuple[Any, ...], _Run] = {}


def _stack_run(m: int, n: int, seed: int, mode: str) -> _Run:
    key = ("stack", m, n, seed, mode)
    if key not in _RUNS:
        evaluator = StubEvaluator(SAFE + tuple(sorted(WINNING_REPLIES)))
        _RUNS[key] = _search(
            root_state(REFUTE_STACK), evaluator, m=m, n=n, seed=seed, mode=mode
        )
    return _RUNS[key]


def _diagnostics(result: SearchResult) -> gumbel.SearchDiagnostics:
    assert result.diagnostics is not None, "an active layer reported no diagnostics"
    return result.diagnostics


def _v2_diagnostics(result: SearchResult) -> gumbel.SearchDiagnostics:
    """Return a v2 result's diagnostics after asserting the AC4 v2 invariants."""
    diagnostics = _diagnostics(result)
    assert diagnostics.identity.discovery_mode == V2
    assert diagnostics.refutation_truncated == (
        diagnostics.refutation_status == "truncated"
    )
    assert diagnostics.refutation_transitions <= gumbel.REFUTATION_TRANSITION_CAP
    return diagnostics


def _case_id(case: tuple[int, int, int]) -> str:
    return f"m{case[0]}n{case[1]}-seed{case[2]}"


def _draft_root() -> GameState:
    """``ADVANCED_POSITION`` after White's lowest block-B placement, DRAFTMIN off."""
    state = GameState(Game(board_from_fen(ADVANCED_POSITION)), 0.0, min_placements=0)
    first = min(a for a in _legal(state) if B_START <= a < SHU_BLOCK[0])
    state.play(first)
    return state


def _c_block(state: GameState) -> tuple[int, ...]:
    return tuple(a for a in _legal(state) if SHU_BLOCK[0] <= a < SHU_BLOCK[1])


# ---------------------------------------------------------------------------
# The fixtures
# ---------------------------------------------------------------------------


def test_the_refutation_fixtures_are_the_recorded_ones() -> None:
    derived = GameState(Game(board_from_fen(STACK_MATE)), 0.0)
    derived.play(12085)
    assert board_to_fen(derived.game._board) == REFUTE_STACK  # noqa: SLF001

    root = root_state(REFUTE_STACK)
    assert root.to_play() == 1
    assert not root.game.in_draft(0) and not root.game.in_draft(1)
    oracle = winning_replies(REFUTE_STACK)
    assert len(oracle) == 60
    safe = tuple(a for a, wins in oracle.items() if not wins)
    assert safe == SAFE
    refuted = refuted_moves(REFUTE_STACK)
    assert len(refuted) == 58
    assert all(14677 in oracle[a] for a in refuted)
    assert set().union(*(oracle[a] for a in refuted)) <= WINNING_REPLIES
    a1_only = [
        a for a in refuted if all(A1_STACKS[0] <= r < A1_STACKS[1] for r in oracle[a])
    ]
    assert len(a1_only) == 57

    provider = GameMarshalCaptureProvider()
    assert provider.candidate_actions(root, root.legal_mask()) == ()
    named = 0
    for action in oracle:
        child = root.clone()
        child.play(action)
        if set(provider.candidate_actions(child, child.legal_mask())) & set(
            oracle[action]
        ):
            named += 1
    assert named == 1

    all_root = root_state(ALL_REFUTED)
    assert all_root.to_play() == 1
    all_oracle = winning_replies(ALL_REFUTED)
    assert len(all_oracle) == 64
    assert refuted_moves(ALL_REFUTED) == frozenset(all_oracle)
    assert set().union(*all_oracle.values()) <= set(ALL_REFUTED_REPLIES)


# ---------------------------------------------------------------------------
# v1 walks into the stack mate; v2 does not
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_root_win_v1_plays_a_refuted_move(case: tuple[int, int, int]) -> None:
    run = _stack_run(*case, V1)
    assert run.result.action in refuted_moves(REFUTE_STACK)


@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_root_win_v2_plays_a_safe_move(case: tuple[int, int, int]) -> None:
    v1 = _stack_run(*case, V1)
    v2 = _stack_run(*case, V2)
    diagnostics = _v2_diagnostics(v2.result)
    refuted = refuted_moves(REFUTE_STACK)
    target = v2.result.policy_target

    assert v2.result.action in SAFE
    assert diagnostics.refutation_status == "cleared"
    assert diagnostics.refutation_overridden == v1.result.action
    assert v1.result.action in diagnostics.refuted_actions
    assert set(diagnostics.refuted_actions) <= refuted
    assert all(float(target[a]) == 0.0 for a in diagnostics.refuted_actions)
    assert float(target[v2.result.action]) > 0.0
    assert diagnostics.rescue_scope == "full_root"
    assert not diagnostics.refutation_truncated
    assert diagnostics.refutation_transitions <= gumbel.REFUTATION_TRANSITION_CAP

    assert np.array_equal(v2.result.visit_counts, v1.result.visit_counts)
    assert v2.result.sims_used == v1.result.sims_used
    assert v2.result.root_value == v1.result.root_value
    assert np.array_equal(v2.result.root_prior_logits, v1.result.root_prior_logits)
    assert v2.eval_rows == v1.eval_rows
    assert np.array_equal(v2.result.root_wdl, v1.result.root_wdl, equal_nan=True)
    assert np.array_equal(v2.result.played_wdl, v2.result.root_wdl, equal_nan=True)


def test_root_win_v2_keeps_the_v1_result_when_every_move_is_refuted() -> None:
    runs = {
        mode: _search(
            root_state(ALL_REFUTED),
            StubEvaluator(ALL_REFUTED_REPLIES),
            m=8,
            n=32,
            seed=0,
            mode=mode,
        )
        for mode in (V1, V2)
    }
    diagnostics = _v2_diagnostics(runs[V2].result)

    assert runs[V2].result.action == runs[V1].result.action
    assert np.array_equal(runs[V2].result.policy_target, runs[V1].result.policy_target)
    assert diagnostics.refutation_status == "all_lost"
    assert len(diagnostics.refuted_actions) == 64


def test_the_cap_truncates_on_the_regression_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gumbel, "REFUTATION_TRANSITION_CAP", 150)
    evaluator = StubEvaluator(SAFE + tuple(sorted(WINNING_REPLIES)))
    run = _search(root_state(REFUTE_STACK), evaluator, m=8, n=32, seed=0, mode=V2)
    diagnostics = _v2_diagnostics(run.result)

    assert diagnostics.refutation_status == "truncated"
    assert diagnostics.refutation_truncated is True
    assert diagnostics.refutation_transitions == 150
    assert len(diagnostics.refuted_actions) >= 2
    assert run.result.action in refuted_moves(REFUTE_STACK)
    assert run.result.action not in diagnostics.refuted_actions
    assert all(
        float(run.result.policy_target[a]) == 0.0 for a in diagnostics.refuted_actions
    )


# ---------------------------------------------------------------------------
# The draft rule
# ---------------------------------------------------------------------------


def test_a_draft_ending_decision_is_scanned() -> None:
    root = _draft_root()
    c_block = _c_block(root)
    assert len(_legal(root)) == 54
    assert len(c_block) == 27

    run = _search(root, StubEvaluator(boosted=c_block), m=8, n=32, seed=0, mode=V2)
    diagnostics = _v2_diagnostics(run.result)
    action = run.result.action
    child = root.clone()
    child.play(action)

    assert action in c_block
    assert not child.game.in_draft(0) and not child.game.in_draft(1)
    assert diagnostics.refutation_scans == 1
    assert diagnostics.refutation_status == "cleared"
    replies = _legal(child)
    for reply in replies:
        probe = child.clone()
        probe.play(reply)
        assert not _mover_lost(probe), f"White reply {reply} wins"
    assert diagnostics.refutation_transitions == 1 + len(replies)


def test_a_draft_continuing_decision_is_skipped() -> None:
    root = _draft_root()
    c_block = _c_block(root)
    run = _search(root, StubEvaluator(suppressed=c_block), m=8, n=32, seed=0, mode=V2)
    diagnostics = _v2_diagnostics(run.result)

    assert run.result.action not in c_block
    assert diagnostics.refutation_status == "draft_skipped"
    assert diagnostics.refutation_transitions == 1
    assert diagnostics.refutation_scans == 0


def _mentions_v2(node: ast.AST) -> bool:
    """Whether `node` names :data:`V2` or spells the ``root_win_v2`` string (B8)."""
    return any(
        (isinstance(n, ast.Name) and n.id == "V2")
        or (isinstance(n, ast.Constant) and n.value == V2)
        for n in ast.walk(node)
    )


def test_every_v2_test_checks_the_v2_invariant() -> None:
    """R9/B8: every test naming :data:`V2` or its string calls :func:`_v2_diagnostics`."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    checked = 0
    for node in tree.body:
        if not (isinstance(node, ast.FunctionDef) and node.name.startswith("test_")):
            continue
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        if not _mentions_v2(node):
            continue
        checked += 1
        assert "_v2_diagnostics" in names, f"{node.name} skips _v2_diagnostics"
    assert checked >= 5
