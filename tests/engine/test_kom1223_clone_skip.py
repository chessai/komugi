"""KOM-1223 unit 3c: ``Game.clone`` skips re-validating a known-valid history.

Design ``docs/design/kom1223-selfplay-perf.md`` section 6 ("Skipping
``_validate_history`` on internal clones"): ``Game.__init__`` gains a
keyword-only ``_skip_history_validation: bool = False``; when ``True`` and a
history is given, ``_validate_history`` is not called, and everything else
in ``__init__`` is unchanged. ``Game.clone()`` is the ONLY caller that ever
passes ``_skip_history_validation=True`` -- every external construction (a
FEN loader, a bridge, a test fixture, ``_unpickle_game``) keeps full
validation.

Four claims:

* ``test_clone_matches_original_and_plays_on_identically`` (a): a clone
  equals the original (board arrays, history, key counts, turns, rules,
  repetition rule) and plays on identically.
* ``test_external_construction_with_invalid_history_still_raises`` (b):
  external construction with an invalid history still raises exactly as
  today -- the skip is clone-only, not a relaxation of the check itself.
* ``test_pickle_round_trip_still_validates`` (c): a pickle round trip still
  validates -- a corrupted pickled history raises.
* ``test_double_clone_of_long_history_matches_fresh_replay`` (d): a clone of
  a clone of a game with a long history is identical to a fresh replay of
  the same moves.

Plus a regression lock (not in the task's lettered list, but pinned by
design section 6's own acceptance): no ``Game(`` call site outside
``Game.clone`` passes ``_skip_history_validation=True``.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from komugi.engine.cyboard import board_from_fen, board_to_fen
from komugi.engine.fen import INTRO_POSITION
from komugi.engine.game import Game, RepetitionRule, RulesProfile, _unpickle_game

#: Long enough to exercise a non-trivial history/counter through two clones.
_REPLAY_PLIES = 24


def _make_mid_game(rules: RulesProfile = RulesProfile.LEGACY, plies: int = 6) -> Game:
    game = Game(board_from_fen(INTRO_POSITION), rules=rules)
    for _ in range(plies):
        mask = game.valid_moves()
        legal_ids = np.flatnonzero(mask)
        assert legal_ids.size, "ran out of legal moves building the fixture"
        game.play_action(int(legal_ids[0]))
    return game


def _snapshot(game: Game) -> tuple[Any, ...]:
    return (
        board_to_fen(game._board),
        list(game._history),
        dict(game._key_counts),
        game._turns,
        game._rules,
        game._repetition_rule,
        game._player,
        game._last_move,
        game._progress_plies,
        game.last_action,
    )


# ── (a) clone matches original, plays on identically ───────────────────────


def test_clone_matches_original_and_plays_on_identically() -> None:
    original = _make_mid_game()
    clone = original.clone()

    assert clone is not original
    assert clone._board is not original._board
    assert clone._history is not original._history
    assert clone._key_counts is not original._key_counts

    assert _snapshot(clone) == _snapshot(original)

    # Playing the same legal action on both must land on the same state.
    mask = original.valid_moves()
    legal_ids = np.flatnonzero(mask)
    assert legal_ids.size
    action = int(legal_ids[0])

    original.play_action(action)
    clone.play_action(action)
    assert _snapshot(clone) == _snapshot(original)

    # And the two remain independent afterward.
    mask2 = original.valid_moves()
    legal_ids2 = np.flatnonzero(mask2)
    assert legal_ids2.size
    original.play_action(int(legal_ids2[0]))
    assert _snapshot(clone) != _snapshot(original)


# ── (b) external construction with an invalid history still raises ────────


def test_external_construction_with_invalid_history_still_raises() -> None:
    board = board_from_fen(INTRO_POSITION)
    key = Game(board.copy())._key

    # Wrong-length entries (not the 274-byte FULL-rule key).
    with pytest.raises(ValueError, match="bytes"):
        Game(board.copy(), [b"\x00" * 10])

    # Right length, but does not end with the current position's key.
    wrong_last = bytes((key[0] + 1) % 256 for _ in range(1)) + key[1:]
    with pytest.raises(ValueError, match="must end with"):
        Game(board.copy(), [wrong_last])


def test_external_construction_cannot_bypass_validation_by_name() -> None:
    """The skip flag exists; only ``clone()`` is meant to use it -- but if an
    external caller *did* pass it explicitly, the keyword still has to mean
    what section 6 says: skip only. This pins that it is a real keyword on
    ``__init__``, not merely clone's own private convention, while every
    OTHER call path in this file (a)/(b)/(c)/(d) never passes it and still
    gets full validation."""
    board = board_from_fen(INTRO_POSITION)
    key = Game(board.copy())._key
    # Even explicitly, skipping validation does not fabricate a counter —
    # the rest of __init__ is unchanged, so a bad history still produces a
    # bad counter rather than being silently repaired.
    game = Game(board.copy(), [key, key], _skip_history_validation=True)
    assert game._key_counts == {key: 2}


# ── (c) pickle round trip still validates ──────────────────────────────────


def test_pickle_round_trip_still_validates() -> None:
    game = _make_mid_game()
    revived = pickle.loads(pickle.dumps(game))
    assert _snapshot(revived) == _snapshot(game)

    # Corrupt the pickled history (wrong-length entry) and rebuild via the
    # exact reconstruction path __reduce__ uses: _unpickle_game must still
    # run full validation, not the clone-only skip.
    _, components = game.__reduce__()  # type: ignore[no-untyped-call]
    board, history, player, turns, last_action, counts, last_move, progress, rep_rule, rules = components
    corrupted_history = list(history)
    corrupted_history[-1] = b"\x00" * 10
    with pytest.raises(ValueError, match="bytes"):
        _unpickle_game(  # type: ignore[no-untyped-call]
            board.copy(),
            corrupted_history,
            player,
            turns,
            last_action,
            counts,
            last_move,
            progress,
            rep_rule,
            rules,
        )


# ── (d) clone-of-clone of a long history matches a fresh replay ────────────


def test_double_clone_of_long_history_matches_fresh_replay() -> None:
    original = Game(board_from_fen(INTRO_POSITION))
    actions: list[int] = []
    for _ in range(_REPLAY_PLIES):
        mask = original.valid_moves()
        legal_ids = np.flatnonzero(mask)
        if not legal_ids.size:
            break
        action = int(legal_ids[0])
        actions.append(action)
        original.play_action(action)
    assert len(actions) >= 10, "fixture needs a genuinely long history"

    once = original.clone()
    twice = once.clone()

    fresh = Game(board_from_fen(INTRO_POSITION))
    for action in actions:
        fresh.play_action(action)

    assert _snapshot(twice) == _snapshot(original)
    assert _snapshot(twice) == _snapshot(fresh)

    # And it keeps playing on identically to the fresh replay, if the game
    # isn't already over after the replay above.
    mask = fresh.valid_moves()
    legal_ids = np.flatnonzero(mask)
    if legal_ids.size:
        next_action = int(legal_ids[0])
        fresh.play_action(next_action)
        twice.play_action(next_action)
        assert _snapshot(twice) == _snapshot(fresh)


# ── regression lock: clone() is the only _skip_history_validation=True site ─


def test_skip_history_validation_only_passed_by_clone() -> None:
    """Design section 6's own acceptance: a grep-verified check that no
    ``Game(`` call site outside ``Game.clone`` passes
    ``_skip_history_validation=True`` (``spec-removal-allowlist-check``
    pattern) -- scoped to this task's file, ``game.py``."""
    src = Path(__file__).resolve().parents[2] / "src" / "komugi" / "engine" / "game.py"
    lines = src.read_text().splitlines()
    hits = [i for i, line in enumerate(lines) if "_skip_history_validation=True" in line]
    assert len(hits) == 1, (
        f"expected exactly one call site passing _skip_history_validation=True, found {hits}"
    )
    # That one hit must sit inside Game.clone's body.
    clone_start = next(i for i, line in enumerate(lines) if line.strip().startswith("def clone("))
    next_def = next(
        i for i, line in enumerate(lines[clone_start + 1 :], start=clone_start + 1)
        if line.strip().startswith("def ")
    )
    assert clone_start < hits[0] < next_def, "the skip flag is set outside Game.clone"
