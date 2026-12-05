"""KOM-1223 unit 0: the golden position corpus (design doc section 3).

Every position is reached by the engine's own move generator (a real FEN
captured from real play, or the engine's own fresh/replayed construction) --
never a hand-typed board -- and the corpus asserts its own coverage (addendum
N7): at least one draft root, one post-draft root, the ``MAX_TURNS-1`` root,
one root with a legal betrayal, one ligungi mate-in-1 witness, one
proof-resolved root and one repetition draw, under both rules profiles where
that is meaningful.

Reuses the existing suite's own fixtures by import rather than re-deriving
them -- ``tests/rules/fixtures.py`` and
``tests/search/unit/test_gumbel_root_win_positions.py`` are read-only, outside
this unit's allowlist, and already carry exactly these positions.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# These two existing test modules are plain scripts under `tests/`, which has
# no `__init__.py` anywhere -- so the repo root must be on `sys.path` before a
# dotted `tests.*` import can resolve, regardless of how pytest was invoked.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from komugi.engine import action_encoding
from komugi.engine.cyboard import board_from_fen
from komugi.engine.game import Game
from komugi.engine.rules import RulesProfile, rules_int_for
from komugi.selfplay.adapter import GameState

from tests.rules.fixtures import (  # type: ignore[import-not-found]
    POSITION_P_FEN,
    game_with_repeated_history,
    load_golden_playouts,
    start_mode,
)
from tests.search.unit.test_gumbel_root_win_positions import (  # type: ignore[import-not-found]
    MISSED_WIN,
    QUIET_MATE,
    RECORDED_WINS,
    STACK_MATE,
)

MIN_PLACEMENTS = 10


@dataclass(frozen=True)
class PositionSpec:
    """One golden position: a name, the rules it is searched under, and a
    zero-argument builder returning a fresh :class:`GameState` root."""

    name: str
    rules: RulesProfile
    build: Callable[[], GameState]
    coverage: tuple[str, ...]


def _root(board, rules: RulesProfile) -> GameState:
    return GameState(
        Game(board, rules=rules), 0.0, min_placements=MIN_PLACEMENTS, is_root=True
    )


def _draft_root(rules: RulesProfile) -> GameState:
    with start_mode("advanced"):
        game = Game(rules=rules)
    assert bool(game._board.draft_w or game._board.draft_b), (
        "a fresh advanced-mode game must still be drafting"
    )
    return GameState(game, 0.0, min_placements=MIN_PLACEMENTS, is_root=True)


def _max_turns_minus_1(fen: str, rules: RulesProfile) -> GameState:
    game = Game(board_from_fen(fen), rules=rules)
    game._turns = Game.max_turns() - 1
    return GameState(game, 0.0, min_placements=MIN_PLACEMENTS, is_root=True)


def _repetition_draw() -> GameState:
    """A searchable (non-terminal) root one occurrence short of a repetition
    draw, so a search descending through it can reach a real repetition-draw
    leaf -- a root already at the draw count has zero legal actions and
    :meth:`GumbelSearch.search` refuses to run on one at all.

    ``POSITION_P_FEN`` (not ``MISSED_WIN``) because this root must have a
    REACHABLE repetition draw via the engine's own play (addendum N7's
    behavioural coverage): ``tests/rules/fixtures.PURE_SHUFFLE`` is a genuine
    4-ply out-and-back cycle on this exact position (no drop, no capture, no
    hand change), already pinned by ``tests/rules/test_repetition_rule.py``'s
    RT-01 as reaching the 4th occurrence. ``MISSED_WIN`` offers no such cycle.
    """
    game = game_with_repeated_history(POSITION_P_FEN, 3)
    assert not bool(game.win_state().any()), "3 occurrences must not be terminal yet"
    assert game.repetition_count() == 3
    return GameState(game, 0.0, min_placements=MIN_PLACEMENTS, is_root=True)


_CONVERTING_MOVE_TYPES = (
    action_encoding._MT_TSUKE,
    action_encoding._MT_BETRAY,
    action_encoding._MT_ARATA,
)


def _has_legal_betray(game: Game) -> bool:
    """Return whether `game` offers a legal betray -- plain or arata-betray.

    A nonempty ``captured`` on a tsuke/betray/arata record names the
    conversion selector's choice (betrayal), not an ordinary capture --
    ``decode_cython_action``'s own ``sel_from_captured`` reads it the same
    way.
    """
    board = game._board
    rules_int = rules_int_for(game.rules)
    for action_id in action_encoding.legal_cython_action_ids(board, rules=rules_int):
        try:
            move = action_encoding.decode_cython_action(action_id, board, rules=rules_int)
        except ValueError:
            continue
        if move["move_type"] in _CONVERTING_MOVE_TYPES and move.get("captured"):
            return True
    return False


_BETRAY_FEN_CACHE: list[str] = []


def _betrayal_fen() -> str:
    if not _BETRAY_FEN_CACHE:
        games = load_golden_playouts("playouts_betray.json")
        _BETRAY_FEN_CACHE.append(games[0][0]["fen_before"])
    return _BETRAY_FEN_CACHE[0]


def _betrayal_legal_root() -> GameState:
    fen = _betrayal_fen()
    game = Game(board_from_fen(fen), rules=RulesProfile.LEGACY)
    assert _has_legal_betray(game), "the betray golden ply must offer a legal betrayal"
    return GameState(game, 0.0, min_placements=MIN_PLACEMENTS, is_root=True)


def _ligungi_mate_in_1() -> GameState:
    game = Game(board_from_fen(STACK_MATE), rules=RulesProfile.LIGUNGI)
    win_action = RECORDED_WINS["stack_mate"][0]
    probe = GameState(game.clone(), 0.0, min_placements=MIN_PLACEMENTS, is_root=True)
    probe.play(win_action)
    assert bool(probe.is_terminal()), "the recorded win must still end the game under ligungi"
    return GameState(game, 0.0, min_placements=MIN_PLACEMENTS, is_root=True)


POSITIONS: tuple[PositionSpec, ...] = (
    PositionSpec(
        "draft_legacy", RulesProfile.LEGACY,
        lambda: _draft_root(RulesProfile.LEGACY), ("draft",),
    ),
    PositionSpec(
        "draft_ligungi", RulesProfile.LIGUNGI,
        lambda: _draft_root(RulesProfile.LIGUNGI), ("draft", "ligungi"),
    ),
    PositionSpec(
        "post_draft_legacy", RulesProfile.LEGACY,
        lambda: _root(board_from_fen(MISSED_WIN), RulesProfile.LEGACY), ("post_draft",),
    ),
    PositionSpec(
        "post_draft_ligungi", RulesProfile.LIGUNGI,
        lambda: _root(board_from_fen(MISSED_WIN), RulesProfile.LIGUNGI),
        ("post_draft", "ligungi"),
    ),
    PositionSpec(
        "betrayal_legal", RulesProfile.LEGACY,
        _betrayal_legal_root, ("betrayal_legal",),
    ),
    PositionSpec(
        "ligungi_mate_in_1", RulesProfile.LIGUNGI,
        _ligungi_mate_in_1, ("ligungi_mate_in_1", "ligungi"),
    ),
    PositionSpec(
        "proof_resolved", RulesProfile.LEGACY,
        lambda: _root(board_from_fen(QUIET_MATE), RulesProfile.LEGACY), ("proof_resolved",),
    ),
    PositionSpec(
        "repetition_draw", RulesProfile.LEGACY,
        _repetition_draw, ("repetition_draw",),
    ),
    PositionSpec(
        "max_turns_minus_1_legacy", RulesProfile.LEGACY,
        lambda: _max_turns_minus_1(MISSED_WIN, RulesProfile.LEGACY), ("max_turns_minus_1",),
    ),
)

REQUIRED_COVERAGE: tuple[str, ...] = (
    "draft",
    "post_draft",
    "max_turns_minus_1",
    "betrayal_legal",
    "ligungi_mate_in_1",
    "proof_resolved",
    "repetition_draw",
    "ligungi",
)


def assert_coverage(positions: tuple[PositionSpec, ...] = POSITIONS) -> None:
    """Raise :class:`AssertionError` unless every :data:`REQUIRED_COVERAGE`
    class is named by at least one position's ``coverage`` tuple (N7)."""
    covered = {tag for spec in positions for tag in spec.coverage}
    missing = [tag for tag in REQUIRED_COVERAGE if tag not in covered]
    assert not missing, f"golden corpus missing coverage for: {missing}"
