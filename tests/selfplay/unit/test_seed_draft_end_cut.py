"""Change C1 (KOM-1360, KOM-1349 Stage 2 U5): seed cuts at the draft end.

docs/design/draft-study-20261212/stage2/design.md section 4, C1. The static
``MIN_CUT`` floor (52) was a draft-length-independent stand-in for "past both
drafts"; a block-C id places a piece and finishes a draft in one action, so
the real earliest draft end is ply 2, and the loader's floor is now
``MIN_DRAFT_CUT`` (T14). Whether a *particular* entry's cut actually lands
past both drafts is answered by replaying it in
:func:`~komugi.selfplay.seed_openings.revalidate_seed_entries`, which drops
an entry as ``cut_in_draft`` if either side is still drafting right after
``actions[:cut_min]``.

**GUNGI_MODE is never touched here** (the project-wide rule): the fixtures
that need the advanced start set ``Game._START_MODE`` through
``monkeypatch.setattr`` (the pattern ``tools/kom1331/tests/test_draftprobe.py``
uses, ~l.203), restored automatically at the end of the test, never the
environment.

The driven fixtures (W5, KOM-1352, and the earliest-draft-end line, T14) are
walked through the real engine rather than invented -- the literals asserted
below are the driver's own record, never a value the module under test
produced.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

from komugi.engine.action_encoding import ACTION_SIZE, B_START, C_START
from komugi.engine.game import Game, draft_placements
from komugi.engine.repetition import RepetitionRule
from komugi.engine.rules import RulesProfile
from komugi.selfplay.book import running_gungi_mode
from komugi.selfplay.records import num_actions
from komugi.selfplay.seed_openings import (
    MIN_CUT,
    MIN_DRAFT_CUT,
    MIN_SEED_ENTRIES,
    SEED_OPENINGS_VERSION,
    SeedEntry,
    load_seed_openings,
    revalidate_seed_entries,
)

_CLEAN_LINE_PLIES: Final[int] = 90
"""Length of the legacy-unchanged LIGUNGI-legal 'clean' line -- above
:data:`MIN_CUT` (52), the cut the pre-existing suite pins for this case."""

_DIVERGENCE_SEARCH_PLIES: Final[int] = 400
"""Cap for the LEGACY-vs-LIGUNGI divergence scan (matches
``test_seed_revalidate.py``'s own)."""


@pytest.fixture
def advanced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Advanced start position for this test only (a class attribute, not the
    env) -- tools/kom1331/tests/test_draftprobe.py's own pattern (~l.203)."""
    monkeypatch.setattr(Game, "_START_MODE", "advanced")


# ---------------------------------------------------------------------------
# Driven fixtures -- every action id is replayed, never invented
# ---------------------------------------------------------------------------


def _drive_w5() -> tuple[int, ...]:
    """Fixture W5 (KOM-1352): each side plays the lowest legal block-B id
    until 14 placements, then the lowest block-C id, under the advanced
    start; then 4 more plies at the lowest legal id overall.

    ``RulesProfile.LEGACY``, not LIGUNGI: the post-draft "lowest legal id"
    differs between the two profiles (LIGUNGI's rule (1)/(2)/(3) filtering
    removes some LEGACY-pseudo-legal ids from the mask), and the literals
    this fixture is pinned to (``s17_w5_startmode.py``) are LEGACY's.
    """
    game = Game(rules=RulesProfile.LEGACY, repetition_rule=RepetitionRule.FULL)
    actions: list[int] = []
    while game.in_draft(0) or game.in_draft(1):
        side: int = game._board.turn  # noqa: SLF001 -- Game publishes no turn accessor
        mask = np.asarray(game.valid_moves())
        legal = np.nonzero(mask)[0]
        if draft_placements(game._board, side) < 14:
            block = legal[(legal >= B_START) & (legal < C_START)]
        else:
            block = legal[(legal >= C_START) & (legal < ACTION_SIZE)]
        action = int(block.min())
        actions.append(action)
        game.play_action(action)
    for _ in range(4):
        mask = np.asarray(game.valid_moves())
        legal = np.nonzero(mask)[0]
        action = int(legal.min())
        actions.append(action)
        game.play_action(action)
    return tuple(actions)


def _drive_earliest_draft_end(*, extra_plies: int) -> tuple[int, ...]:
    """The earliest possible draft end (T14, ``s19_literals3.json``): each
    side plays the lowest legal block-C id from its very first move, under
    the advanced start; then `extra_plies` more at the lowest legal id.
    """
    game = Game(rules=RulesProfile.LEGACY, repetition_rule=RepetitionRule.FULL)
    actions: list[int] = []
    while game.in_draft(0) or game.in_draft(1):
        mask = np.asarray(game.valid_moves())
        legal = np.nonzero(mask)[0]
        block = legal[(legal >= C_START) & (legal < ACTION_SIZE)]
        action = int(block.min())
        actions.append(action)
        game.play_action(action)
    for _ in range(extra_plies):
        mask = np.asarray(game.valid_moves())
        legal = np.nonzero(mask)[0]
        action = int(legal.min())
        actions.append(action)
        game.play_action(action)
    return tuple(actions)


def _ligungi_random_line(seed: int, *, stop_at: int) -> tuple[int, ...]:
    """Replay up to `stop_at` uniformly-random LIGUNGI-legal actions.

    Duplicated from ``test_seed_revalidate.py`` rather than imported (a test
    module is put on ``sys.path`` only once something in it is collected, so
    a cross-module import would tie this file's importability to collection
    order).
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


def _legacy_line_with_ligungi_divergence(
    seed: int, *, max_plies: int
) -> tuple[tuple[int, ...], int]:
    """Replay a LEGACY-random line until one action is LIGUNGI-illegal.

    Duplicated from ``test_seed_revalidate.py`` for the same reason
    :func:`_ligungi_random_line` is. Returns ``(actions, divergence_ply)``.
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


# ---------------------------------------------------------------------------
# Entry builders
# ---------------------------------------------------------------------------


def _entry(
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


def _payload(
    index: int, actions: Sequence[int], *, cut_min: int, cut_max: int
) -> dict[str, Any]:
    """Return one entry payload, the loader's own JSON shape."""
    return {
        "id": f"seed-{index:06d}",
        "actions": [int(action) for action in actions],
        "cut_min": cut_min,
        "cut_max": cut_max,
        "start_ply": 0,
        "source_iteration": 771,
        "source_game_id": 1000 + index,
        "class": "test",
    }


def _payloads(
    actions: Sequence[int], *, cut_min: int, cut_max: int, count: int
) -> list[dict[str, Any]]:
    """Return `count` entry payloads over one action list, ids distinct."""
    return [
        _payload(index, actions, cut_min=cut_min, cut_max=cut_max)
        for index in range(count)
    ]


def _write_seed_file(path: Path, entries: Sequence[dict[str, Any]]) -> Path:
    """Write a seed-openings file holding `entries`, and return its path."""
    payload: dict[str, Any] = {
        "version": SEED_OPENINGS_VERSION,
        "gungi_mode": running_gungi_mode(),
        "action_size": num_actions(),
        "entries": list(entries),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# U5 tests
# ---------------------------------------------------------------------------


def test_cut_at_draft_end_kept(advanced: None, tmp_path: Path) -> None:
    """Fixture W5: d = 30, cut 30/30 -- exactly at the draft end -- is kept."""
    actions = _drive_w5()
    assert len(actions) == 34
    assert actions[:4] == (32859, 32805, 33022, 32968)
    assert actions[28] == 36428
    assert actions[29] == 36374
    assert actions[30:] == (4419, 9, 3681, 81)

    path = _write_seed_file(
        tmp_path / "seeds.json",
        _payloads(actions, cut_min=30, cut_max=30, count=MIN_SEED_ENTRIES),
    )
    loaded, _sha = load_seed_openings(path)
    assert len(loaded) == MIN_SEED_ENTRIES

    entry = _entry(0, actions, cut_min=30, cut_max=30)
    kept, report = revalidate_seed_entries((entry,), rules=RulesProfile.LEGACY)

    assert kept == (entry,)
    assert report["kept"] == 1
    assert report["dropped"] == 0
    assert report["reasons"]["cut_in_draft"] == 0


def test_cut_29_dropped(advanced: None) -> None:
    """Fixture W5 at cut 29/29: Black is still drafting -- dropped."""
    actions = _drive_w5()
    entry = _entry(0, actions, cut_min=29, cut_max=29)

    kept, report = revalidate_seed_entries((entry,), rules=RulesProfile.LEGACY)

    assert kept == ()
    assert report["dropped"] == 1
    assert report["reasons"]["cut_in_draft"] == 1
    assert report["failures"] == [
        {"id": entry.id, "reason": "cut_in_draft", "ply": 29}
    ]


def test_cut_28_dropped(advanced: None) -> None:
    """Fixture W5 at cut 28/28: both sides are still drafting -- dropped."""
    actions = _drive_w5()
    entry = _entry(0, actions, cut_min=28, cut_max=28)

    kept, report = revalidate_seed_entries((entry,), rules=RulesProfile.LEGACY)

    assert kept == ()
    assert report["dropped"] == 1
    assert report["reasons"]["cut_in_draft"] == 1
    assert report["failures"] == [
        {"id": entry.id, "reason": "cut_in_draft", "ply": 28}
    ]


def test_loader_floor(tmp_path: Path) -> None:
    """T14: cut_min below :data:`MIN_DRAFT_CUT` raises, naming it; at it, kept."""
    assert MIN_DRAFT_CUT == 2
    actions = tuple(range(10))

    too_low = _write_seed_file(
        tmp_path / "too_low.json",
        _payloads(
            actions,
            cut_min=MIN_DRAFT_CUT - 1,
            cut_max=MIN_DRAFT_CUT - 1,
            count=MIN_SEED_ENTRIES,
        ),
    )
    with pytest.raises(ValueError) as raised:
        load_seed_openings(too_low)
    message = str(raised.value)
    assert "MIN_DRAFT_CUT" in message
    assert str(MIN_DRAFT_CUT) in message
    assert str(MIN_DRAFT_CUT - 1) in message

    at_floor = _write_seed_file(
        tmp_path / "at_floor.json",
        _payloads(
            actions, cut_min=MIN_DRAFT_CUT, cut_max=MIN_DRAFT_CUT, count=MIN_SEED_ENTRIES
        ),
    )
    loaded, _sha = load_seed_openings(at_floor)
    assert len(loaded) == MIN_SEED_ENTRIES


def test_cut_at_ply2_draft_end_kept(advanced: None, tmp_path: Path) -> None:
    """T14/s19: the earliest possible draft end, cut 2/2, is kept."""
    actions = _drive_earliest_draft_end(extra_plies=1)
    assert actions == (35127, 35073, 4419)

    path = _write_seed_file(
        tmp_path / "seeds.json",
        _payloads(actions, cut_min=2, cut_max=2, count=MIN_SEED_ENTRIES),
    )
    loaded, _sha = load_seed_openings(path)
    assert len(loaded) == MIN_SEED_ENTRIES

    entry = _entry(0, actions, cut_min=2, cut_max=2)
    kept, report = revalidate_seed_entries((entry,), rules=RulesProfile.LEGACY)

    assert kept == (entry,)
    assert report["kept"] == 1
    assert report["dropped"] == 0
    assert report["reasons"]["cut_in_draft"] == 0


def test_legacy_entries_unchanged() -> None:
    """Every entry kept by the existing ``test_seed_revalidate.py`` tests is
    still kept, with the same report counts (plus the new ``cut_in_draft``
    key at 0): those fixtures never touch ``GUNGI_MODE``, so under the
    ambient default start the draft never begins (d = 0) and no cut can ever
    land mid-draft (design review T14)."""
    clean_line = _ligungi_random_line(seed=0, stop_at=_CLEAN_LINE_PLIES)
    assert len(clean_line) == _CLEAN_LINE_PLIES
    clean_entries = tuple(
        _entry(index, clean_line, cut_min=MIN_CUT, cut_max=_CLEAN_LINE_PLIES - 1)
        for index in range(MIN_SEED_ENTRIES)
    )
    kept, report = revalidate_seed_entries(clean_entries, rules=RulesProfile.LEGACY)
    assert kept == clean_entries
    assert report["dropped"] == 0
    assert report["reasons"] == {
        "illegal:self_exposure": 0,
        "illegal:archer": 0,
        "illegal:betrayal": 0,
        "illegal:other": 0,
        "terminal": 0,
        "cut_in_draft": 0,
    }

    bad_actions, bad_ply = _legacy_line_with_ligungi_divergence(
        seed=0, max_plies=_DIVERGENCE_SEARCH_PLIES
    )
    bad_entry = _entry(0, bad_actions, cut_min=0, cut_max=len(bad_actions))
    kept, report = revalidate_seed_entries((bad_entry,), rules=RulesProfile.LIGUNGI)
    assert kept == ()
    assert report["dropped"] == 1
    assert report["reasons"]["illegal:self_exposure"] == 1
    assert report["reasons"]["cut_in_draft"] == 0
    assert report["failures"] == [
        {"id": bad_entry.id, "reason": "illegal:self_exposure", "ply": bad_ply}
    ]
