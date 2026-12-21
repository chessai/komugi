"""KOM-1131 (U6): seed re-validation -- drop + count, never abort.

docs/design/training-rules-ligungi.md section 6.9. Today an illegal prefix
action raises INSIDE A WORKER (``worker.py``'s pre-flight replay), which is a
restart storm; :func:`~komugi.selfplay.seed_openings.revalidate_seed_entries`
is the offline tool that checks a whole file once, drops what a LIGUNGI
worker cannot replay, and counts why, so the owner's launcher can pre-flight
every entry and refuse on 0 failures by construction.

Every action list here comes from the real engine -- replayed uniformly-
random **legal** moves under a fixed numpy seed, the same technique
``test_seed_openings.py`` uses, so a fixture action id is never invented and
is never rejected for a reason this module did not intend.

**GUNGI_MODE is never touched here** (ticket note): the CLI this unit also
adds is a replay tool the owner runs with ``GUNGI_MODE=advanced`` against a
real campaign's seed files, but these tests run under whatever
``GUNGI_MODE`` is already ambient (unset -> ``intro`` has no archers and no
third stacking tier at all), so the archer-blocked case below cannot be
reached by replaying a line from ply 0 of a bare ``Game()``. It is built
instead as a hand-set ``Board`` carrying ``mode=3`` directly in its FEN
(the construction ``tests/engine/test_ligungi_archer.py`` already uses for
the same reason) and substituted in for the one call
:func:`~komugi.selfplay.seed_openings.revalidate_seed_entries` makes to a
bare ``Game(rules=..., repetition_rule=...)``, via ``monkeypatch`` on the
name the module calls -- never on ``GUNGI_MODE`` itself, and undone
automatically at the end of that one test.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from komugi.engine import move_gen
from komugi.engine.action_encoding import encode_move
from komugi.engine.cyboard import Board, board_from_fen, board_to_fen
from komugi.engine.game import Game
from komugi.engine.repetition import RepetitionRule
from komugi.engine.rules import RulesProfile
from komugi.selfplay import seed_openings
from komugi.selfplay.seed_openings import (
    MIN_CUT,
    MIN_SEED_ENTRIES,
    SeedEntry,
    load_seed_openings,
    revalidate_seed_entries,
    write_seed_openings,
)

_DIVERGENCE_SEARCH_PLIES: Final[int] = 400
"""Cap for the LEGACY-vs-LIGUNGI divergence scan -- generous: seed 0 finds
one at ply 33 (self-exposure is ~0.6%/ply under random play)."""

_CLEAN_LINE_PLIES: Final[int] = 90
"""Length of the LIGUNGI-legal 'clean' line every kept entry replays --
above :data:`~komugi.selfplay.seed_openings.MIN_CUT` (52), comfortably below
the horizon bound, and short enough that many copies of it replay fast."""

_TERMINATING_SEARCH_PLIES: Final[int] = 400
"""Cap for the LIGUNGI-legal line left to terminate on its own; seed 10
reaches a no-legal-move position at 125 plies."""


# ---------------------------------------------------------------------------
# Real-engine fixtures -- every action id is replayed, never invented
# ---------------------------------------------------------------------------


def _legacy_line_with_ligungi_divergence(
    seed: int, *, max_plies: int
) -> tuple[tuple[int, ...], int]:
    """Replay a LEGACY-random line until one action is LIGUNGI-illegal.

    Returns ``(actions, divergence_ply)`` -- `actions` is exactly
    `divergence_ply` legal-under-both actions followed by one action that is
    LEGACY-legal but absent from the LIGUNGI mask (a rule-(1)/(2)/(3) case;
    seed 0's happens to be rule (1), i.e. self-exposure).
    """
    rng = np.random.default_rng(seed)
    legacy = Game(rules=RulesProfile.LEGACY, repetition_rule=RepetitionRule.FULL)
    shadow = Game(rules=RulesProfile.LIGUNGI, repetition_rule=RepetitionRule.FULL)
    actions: list[int] = []
    for ply in range(max_plies):
        if bool(np.asarray(legacy.win_state()).any()):
            raise AssertionError(f"seed {seed} ended at ply {ply} before diverging")
        legal = np.nonzero(np.asarray(legacy.valid_moves()))[0]
        action = int(legal[int(rng.integers(0, legal.size))])
        actions.append(action)
        if not bool(np.asarray(shadow.valid_moves())[action]):
            return tuple(actions), ply
        shadow.play_action(action)
        legacy.play_action(action)
    raise AssertionError(f"seed {seed} produced no divergence in {max_plies} plies")


def _ligungi_random_line(seed: int, *, stop_at: int) -> tuple[int, ...]:
    """Replay up to `stop_at` uniformly-random LIGUNGI-legal actions.

    Stops early, with fewer than `stop_at` actions, iff the engine
    adjudicates the position terminal first.
    """
    rng = np.random.default_rng(seed)
    game = Game(rules=RulesProfile.LIGUNGI, repetition_rule=RepetitionRule.FULL)
    actions: list[int] = []
    while len(actions) < stop_at:
        if bool(np.asarray(game.win_state()).any()):
            break
        legal = np.nonzero(np.asarray(game.valid_moves()))[0]
        action = int(legal[int(rng.integers(0, legal.size))])
        actions.append(action)
        game.play_action(action)
    return tuple(actions)


@pytest.fixture(scope="module")
def self_exposure_line() -> tuple[tuple[int, ...], int]:
    """A LEGACY-random line whose last action self-exposes under LIGUNGI."""
    return _legacy_line_with_ligungi_divergence(
        seed=0, max_plies=_DIVERGENCE_SEARCH_PLIES
    )


@pytest.fixture(scope="module")
def clean_ligungi_line() -> tuple[int, ...]:
    """A :data:`_CLEAN_LINE_PLIES`-ply line, legal and non-terminal under
    both rules profiles throughout (LIGUNGI legality is always a subset of
    LEGACY's, so this replays identically under either)."""
    line = _ligungi_random_line(seed=0, stop_at=_CLEAN_LINE_PLIES)
    assert len(line) == _CLEAN_LINE_PLIES, "seed 0 terminated before the target length"
    return line


@pytest.fixture(scope="module")
def ligungi_terminating_line() -> tuple[int, ...]:
    """A LIGUNGI-legal line that reaches a no-legal-move position on its own."""
    line = _ligungi_random_line(seed=10, stop_at=_TERMINATING_SEARCH_PLIES)
    assert len(line) < _TERMINATING_SEARCH_PLIES, "seed 10 did not terminate in range"
    return line


def seed_entry(
    index: int, actions: Sequence[int], *, cut_min: int, cut_max: int
) -> SeedEntry:
    """Return one :class:`SeedEntry`, actions coerced to a tuple of ints."""
    return SeedEntry(
        id=f"seed-{index:06d}",
        actions=tuple(int(action) for action in actions),
        cut_min=cut_min,
        cut_max=cut_max,
        start_ply=0,
        source_iteration=771,
        source_game_id=1000 + index,
        cls="test",
    )


def seed_entries(
    actions: Sequence[int], *, cut_min: int, cut_max: int, count: int
) -> tuple[SeedEntry, ...]:
    """Return `count` entries over one action list, ids distinct."""
    return tuple(
        seed_entry(index, actions, cut_min=cut_min, cut_max=cut_max)
        for index in range(count)
    )


# ---------------------------------------------------------------------------
# A hand-built archer-blocked position (LIGUNGI rule (2)) -- see the module
# docstring for why this is not a replayed line.
# ---------------------------------------------------------------------------

_SOLDIER_TI: Final[int] = 9
_ARCHER_TI: Final[int] = 11
_MARSHAL_TI: Final[int] = 0
_ARCHER_SYMBOL: Final[str] = "弓"


def _piece_code(type_index: int, color: int) -> int:
    """``cyengine.pyx``'s cell code: ``type_index * 2 + color + 1``."""
    return type_index * 2 + color + 1


def _set_tower(board: Board, rank: int, file: int, codes: Sequence[int]) -> None:
    """Place `codes` (bottom to top) in the tower at 1-based (`rank`, `file`)."""
    r, f = rank - 1, file - 1
    for tier in range(3):
        board.cells[r, f, tier] = 0
    for tier, code in enumerate(codes):
        board.cells[r, f, tier] = code


def _archer_blocked_board() -> Board:
    """A tier-2 white archer at (5,5) whose (2,3) diagonal leap is blocked by
    a 3-high enemy tower at the rule-(2) checkpoint (3,3).

    docs/design/training-rules-ligungi.md 1.1: for a diagonal archer leap
    beyond its first target, the pure-diagonal squares between origin and
    target must also be no taller than the archer. A bare FEN carrying
    ``mode=3`` (advanced tiering) directly, never through ``GUNGI_MODE``
    (module docstring) -- the construction
    ``tests/engine/test_ligungi_archer.py`` already uses for the identical
    reason: an archer does not exist below 'intermediate' mode, and only
    'advanced' mode's 3-tier stacking can ever build a checkpoint taller
    than a tier-2 archer.
    """
    board = board_from_fen("9/9/9/9/9/9/9/9/9 -/- w 3 - 1")
    board.turn = 0
    _set_tower(board, 5, 5, [_piece_code(_SOLDIER_TI, 0), _piece_code(_ARCHER_TI, 0)])
    _set_tower(board, 3, 3, [_piece_code(_SOLDIER_TI, 1)] * 3)
    _set_tower(board, 9, 9, [_piece_code(_MARSHAL_TI, 0)])
    _set_tower(board, 1, 1, [_piece_code(_MARSHAL_TI, 1)])
    return board


def _archer_blocked_action() -> int:
    """The archer's (5,5)->(2,3) route action id -- LEGACY-legal, LIGUNGI-not."""
    fen = board_to_fen(_archer_blocked_board())
    legacy_moves = move_gen.generate_all_moves(fen, rules="gungijs")
    ligungi_ids = {
        encode_move(m) for m in move_gen.generate_all_moves(fen, rules="ligungi")
    }
    match = next(
        m
        for m in legacy_moves
        if m["piece"] == _ARCHER_SYMBOL
        and m["type"] == "route"
        and m["to"].startswith("2-3-")
    )
    action = encode_move(match)
    assert action not in ligungi_ids, "fixture position is not archer-blocked"
    return action


# ---------------------------------------------------------------------------
# Acceptance 1-2: self-exposure, kept/dropped on either side of cut_max
# ---------------------------------------------------------------------------


def test_a_self_exposing_action_before_cut_max_is_dropped_with_its_ply(
    self_exposure_line: tuple[tuple[int, ...], int],
) -> None:
    actions, bad_ply = self_exposure_line
    entry = seed_entry(0, actions, cut_min=0, cut_max=len(actions))

    kept, report = revalidate_seed_entries((entry,), rules=RulesProfile.LIGUNGI)

    assert kept == ()
    assert report["dropped"] == 1
    assert report["reasons"]["illegal:self_exposure"] == 1
    assert report["failures"] == [
        {"id": entry.id, "reason": "illegal:self_exposure", "ply": bad_ply}
    ]


def test_the_same_self_exposing_action_at_or_after_cut_max_is_kept(
    self_exposure_line: tuple[tuple[int, ...], int],
) -> None:
    actions, bad_ply = self_exposure_line
    entry = seed_entry(0, actions, cut_min=0, cut_max=bad_ply)

    kept, report = revalidate_seed_entries((entry,), rules=RulesProfile.LIGUNGI)

    assert kept == (entry,)
    assert report["dropped"] == 0


# ---------------------------------------------------------------------------
# Acceptance 3: a no-legal-move position at or before cut_max is "terminal"
# ---------------------------------------------------------------------------


def test_a_no_legal_move_position_at_or_before_cut_max_is_dropped_as_terminal(
    ligungi_terminating_line: tuple[int, ...],
) -> None:
    # Padded past the natural end (the recorded-game shape
    # ``test_seed_openings.py``'s own terminality nodes use), so the cut
    # names a ply strictly BEFORE the end of the declared action list.
    actions = (*ligungi_terminating_line, 0, 0)
    entry = seed_entry(0, actions, cut_min=MIN_CUT, cut_max=len(ligungi_terminating_line) + 1)

    kept, report = revalidate_seed_entries((entry,), rules=RulesProfile.LIGUNGI)

    assert kept == ()
    assert report["dropped"] == 1
    assert report["reasons"]["terminal"] == 1
    assert report["failures"] == [
        {"id": entry.id, "reason": "terminal", "ply": len(ligungi_terminating_line)}
    ]


# ---------------------------------------------------------------------------
# Acceptance 4: an archer-blocked action is "illegal:archer"
# ---------------------------------------------------------------------------


def test_an_archer_blocked_action_is_dropped_as_illegal_archer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    action = _archer_blocked_action()

    class _ArcherBoardGame(Game):
        """``Game``, but a bare construction starts from the archer-blocked
        board instead of ``GUNGI_MODE``'s default -- see the module
        docstring for why this is substituted in rather than replayed to."""

        def __init__(
            self,
            board: Board | None = None,
            *,
            repetition_rule: RepetitionRule = RepetitionRule.FULL,
            rules: RulesProfile = RulesProfile.LEGACY,
        ) -> None:
            super().__init__(
                board if board is not None else _archer_blocked_board(),
                repetition_rule=repetition_rule,
                rules=rules,
            )

    monkeypatch.setattr(seed_openings, "Game", _ArcherBoardGame)
    entry = seed_entry(0, (action,), cut_min=0, cut_max=1)

    kept, report = revalidate_seed_entries((entry,), rules=RulesProfile.LIGUNGI)

    assert kept == ()
    assert report["dropped"] == 1
    assert report["reasons"]["illegal:archer"] == 1
    assert report["failures"] == [
        {"id": entry.id, "reason": "illegal:archer", "ply": 0}
    ]


# ---------------------------------------------------------------------------
# Acceptance 5-6: the written file loads, order and sha, the floor refusal
# ---------------------------------------------------------------------------


def test_the_written_file_loads_holds_the_kept_entries_in_order_and_a_new_sha(
    tmp_path: Path,
    clean_ligungi_line: tuple[int, ...],
    self_exposure_line: tuple[tuple[int, ...], int],
) -> None:
    clean = seed_entries(
        clean_ligungi_line,
        cut_min=MIN_CUT,
        cut_max=_CLEAN_LINE_PLIES - 1,
        count=MIN_SEED_ENTRIES,
    )
    bad_actions, _bad_ply = self_exposure_line
    dirty = seed_entry(999, bad_actions, cut_min=0, cut_max=len(bad_actions))
    # The dirty entry sits in the MIDDLE of file order, so a kept-order
    # assertion that only checked "sorted by id" would pass by accident.
    mixed = (*clean[:16], dirty, *clean[16:])

    kept, report = revalidate_seed_entries(mixed, rules=RulesProfile.LIGUNGI)
    assert [entry.id for entry in kept] == [entry.id for entry in clean]
    assert report["dropped"] == 1

    path = tmp_path / "gen_fm2_lig.json"
    written_sha = write_seed_openings(path, kept)

    loaded_entries, loaded_sha = load_seed_openings(path)
    assert loaded_sha == written_sha
    assert loaded_entries == kept


def test_fewer_than_min_seed_entries_kept_refuses_to_write(
    tmp_path: Path, clean_ligungi_line: tuple[int, ...]
) -> None:
    entries = seed_entries(
        clean_ligungi_line,
        cut_min=MIN_CUT,
        cut_max=_CLEAN_LINE_PLIES - 1,
        count=MIN_SEED_ENTRIES - 1,
    )
    path = tmp_path / "too_thin.json"

    with pytest.raises(ValueError, match="MIN_SEED_ENTRIES"):
        write_seed_openings(path, entries)

    assert not path.exists()


# ---------------------------------------------------------------------------
# Acceptance 7: LEGACY revalidation of a LEGACY-valid file keeps everything
# ---------------------------------------------------------------------------


def test_legacy_revalidation_of_a_legacy_valid_file_keeps_every_entry(
    clean_ligungi_line: tuple[int, ...],
) -> None:
    # A LIGUNGI-legal line is LEGACY-legal too (rule (1)/(2)/(3) only ever
    # remove actions from the pseudo-legal set), so this is also a
    # LEGACY-valid file -- the entries LEGACY revalidation must keep whole.
    entries = seed_entries(
        clean_ligungi_line,
        cut_min=MIN_CUT,
        cut_max=_CLEAN_LINE_PLIES - 1,
        count=MIN_SEED_ENTRIES,
    )

    kept, report = revalidate_seed_entries(entries, rules=RulesProfile.LEGACY)

    assert kept == entries
    assert report["dropped"] == 0
    assert report["reasons"] == {
        "illegal:self_exposure": 0,
        "illegal:archer": 0,
        "illegal:betrayal": 0,
        "illegal:other": 0,
        "terminal": 0,
        "cut_in_draft": 0,
    }
