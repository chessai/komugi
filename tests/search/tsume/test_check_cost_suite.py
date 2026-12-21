"""KOM-1355 Unit 3a: cost and literal-value suite for the checking-move OR node.

Pins the oracle-partition literals: how many children s5p50 has under each rules profile, the
MATE/NO_MATE split over its rule-1 children, a p95 wall-time ceiling over both rules profiles
(an order-of-magnitude regression bound, not a tight one), the proof-only boundary of a single
named child, and that the OR node really is wired through
``cymovegen.generate_checking_moves`` rather than a hand-rolled filter.

No test here sets ``GUNGI_MODE``: positions are built with ``board_from_fen``, never the game
layer that reads it at import time.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from time import perf_counter
from typing import Final

import pytest

from komugi.engine import cymovegen
from komugi.engine.action_encoding import encode_cython_move
from komugi.engine.cyboard import Board, board_from_fen
from komugi.engine.cyengine import apply_move
from komugi.engine.game import Game
from komugi.engine.rules import RulesProfile
from komugi.search.tsume_check import verify_opponent_mate
from komugi.selfplay.adapter import GameState
from komugi.selfplay.tactical import GameMarshalCaptureProvider

# The public tree keeps realistic.json (same bytes) beside the TS fixtures.
_REALISTIC_PATH: Final[Path] = (
    Path(__file__).resolve().parents[3]
    / "packages" / "engine" / "test" / "fixtures" / "kom1355_realistic.json"
)
#: F9 (Unit 3a FEN list): a mate-in-3 where the proof-only and with-line node costs diverge.
F9: Final[str] = "8M/9/9/9/4|d:a|4/9/2|D:D:D|6/3m1I3/1d7 J1/- w 3 - 40"
#: The p95 ceiling is an order-of-magnitude regression bound (measured: 113.1 ms under rules 1,
#: 238.0 ms under rules 0), not a tight one.
_P95_CEILING_MS: Final[float] = 1500.0
_CHECK_BUDGET: Final[int] = 500


def _s5p50_fen() -> str:
    payload = json.loads(_REALISTIC_PATH.read_text(encoding="utf-8"))
    return str(payload["s5p50"])


def _s5p50_children(rules: int) -> tuple[list[Board], int]:
    """``(children, raised)`` -- the legal children of s5p50 under *rules*.

    A child the defender's own move self-exposes it to check is excluded (R-MOTIF under
    LEGACY's ``665`` is the same shape): ``verify_opponent_mate`` raises on it rather than
    answering, and *raised* counts how many did.
    """
    root = board_from_fen(_s5p50_fen())
    children: list[Board] = []
    raised = 0
    for move in cymovegen.generate_all_moves(root, rules):
        child = root.copy()
        apply_move(child, move)
        try:
            verify_opponent_mate(child, rules, 1, with_line=False)
        except ValueError as exc:
            if "defender is already in check" not in str(exc):
                raise
            raised += 1
            continue
        children.append(child)
    return children, raised


def test_s5p50_refuted_fraction_pinned() -> None:
    """R16/S18, U2: exactly 6 MATE, 244 NO_MATE, 0 UNKNOWN among s5p50's 250 rule-1 children."""
    children, raised = _s5p50_children(1)
    assert raised == 0
    assert len(children) == 250
    counts = {"MATE": 0, "NO_MATE": 0, "UNKNOWN": 0}
    for child in children:
        result = verify_opponent_mate(child, 1, _CHECK_BUDGET, with_line=False)
        counts[result.verdict] += 1
    assert counts == {"MATE": 6, "NO_MATE": 244, "UNKNOWN": 0}


@pytest.mark.parametrize(("rules", "self_exposing"), [(0, 3), (1, 0)])
def test_s5p50_children_counts(rules: int, self_exposing: int) -> None:
    """The p95 test's population, apart from it so that KOMUGI_SKIP_TIMING=1 still checks it.

    Under LEGACY three of s5p50's legal moves expose the mover's own marshal; LIGUNGI has none.
    """
    children, raised = _s5p50_children(rules)
    assert raised == self_exposing
    assert len(children) == 250


@pytest.mark.timing_sensitive  # an absolute wall-time ceiling (pyproject.toml)
@pytest.mark.parametrize("rules", [0, 1])
def test_s5p50_per_check_p95(rules: int) -> None:
    """S8/U8/V5: p95 per-check wall time over s5p50's children at budget 500 <= 1500 ms."""
    children, _ = _s5p50_children(rules)

    durations_ms: list[float] = []
    for child in children:
        start = perf_counter()
        verify_opponent_mate(child, rules, _CHECK_BUDGET, with_line=False)
        durations_ms.append((perf_counter() - start) * 1000.0)

    durations_ms.sort()
    rank = math.ceil(0.95 * len(durations_ms)) - 1
    p95 = durations_ms[rank]
    print(f"check_cost_p95 rules={rules}: {p95:.1f} ms")
    assert p95 <= _P95_CEILING_MS


def test_drop_mate_verdict_proof_only() -> None:
    """V4/W10: the proof-only boundary of s5p50's action 3607, and of F9."""
    provider = GameMarshalCaptureProvider()
    state = GameState(
        Game(board_from_fen(_s5p50_fen()), rules=RulesProfile.LIGUNGI),
        0.0,
        min_placements=10,
        is_root=True,
    )
    assert provider.drop_mate_verdict(state, 3607, 114) == ("MATE", 37)
    assert provider.drop_mate_verdict(state, 3607, 36) == ("UNKNOWN", 36)

    proof_only = verify_opponent_mate(board_from_fen(F9), 1, 500, with_line=False)
    assert (proof_only.verdict, proof_only.nodes) == ("MATE", 21)
    with_line = verify_opponent_mate(board_from_fen(F9), 1, 500, with_line=True)
    assert (with_line.verdict, with_line.nodes) == ("MATE", 65)


def test_or_node_uses_generate_checking_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decision 1: the OR node is wired through ``cymovegen.generate_checking_moves``.

    Patched on the ``cymovegen`` module object itself -- the same object
    ``komugi.search.tsume_check`` imported and calls through -- rather than on a
    re-exported name, so the OR node really has to go through this seam.
    """
    calls: list[int] = []
    real = cymovegen.generate_checking_moves

    def counting(board: Board, rules: int) -> list[dict[str, object]]:
        calls.append(1)
        return real(board, rules)

    monkeypatch.setattr(cymovegen, "generate_checking_moves", counting)
    result = verify_opponent_mate(board_from_fen(F9), 1, 500, with_line=False)
    assert (result.verdict, result.nodes) == ("MATE", 21)
    assert calls, "generate_checking_moves was never called"


def test_s5p50_action_3607_is_unique_among_rules1_children() -> None:
    """W10: action 3607 is the only one of s5p50's 250 rule-1 moves (the literal's premise)."""
    root = board_from_fen(_s5p50_fen())
    action_ids = [
        int(encode_cython_move(move)) for move in cymovegen.generate_all_moves(root, 1)
    ]
    assert len(action_ids) == 250
    assert action_ids.count(3607) == 1
