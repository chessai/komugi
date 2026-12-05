"""Ligungi rule-(1) filter, has_legal_move, differentials + fuzz (KOM-1128,
unit U3b).

docs/design/training-rules-ligungi.md section 4: the rule-(1) self-check
filter wired into ``generate_all_moves``/``fill_legal_mask`` for
``RULES_LIGUNGI`` (play phase only; the draft is exempt, section 1.2), plus
``has_legal_move``. This unit's tests are every U3b item of section 4.3: the
naive-filter differential (slow attack path), the ``ligungi_ref``
differential, the oracle fixture (0 mismatches outside stand-alone-done
records), the twins, the decision-path coverage floors, the seeded fuzz, the
P0 raise, fixtures a..m (each red without the filter), and draft unfiltered.
"""

from __future__ import annotations

import random
import time
from typing import Any

import numpy as np
import pytest

from conftest import load_golden
from ligungi_fixture import (
    canonical_move_to_action_id,
    oracle_play_positions,
    play_phase_positions,
    rule1_oracle_position_records,
)

from komugi.engine import cyengine
from komugi.engine.action_encoding import (
    A0_START,
    A1_START,
    B_START,
    C_START,
    decode_cython_action,
    encode_cython_move,
)
from komugi.engine import ligungi_ref
from komugi.engine.action_encoding import sq_index as _sq
from komugi.engine.cyboard import Board, board_from_fen, board_to_fen as _fen
from komugi.engine.cymovegen import (
    ACTION_SIZE,
    RULES_LEGACY,
    RULES_LIGUNGI,
    RULES_LIGUNGI_PSEUDO,
    _debug_context,
    _debug_set_checker_cap,
    fill_legal_mask,
    generate_all_moves,
    has_legal_move,
    in_check_rules,
)


import komugi.engine.fen as _fen_module
from komugi.engine.cyboard import board_from_fen as _checked_board_from_fen


def _board_from_fen_unchecked(fen: str) -> Board:
    """Parse `fen` with the consistency half of ``validate_fen`` switched off.

    The public ``parse_fen`` refuses inconsistent states (two Marshals, a
    Marshal under another piece, a Marshal in hand after the draft). These
    tests build such positions on purpose, to pin the engine's own refusals
    and legality, so the check is bypassed for this parse only and restored
    afterwards. The syntax checks still run.
    """
    original = getattr(_fen_module, "_inconsistent_state")
    setattr(_fen_module, "_inconsistent_state", lambda *args, **kwargs: {"ok": True})
    try:
        return _checked_board_from_fen(fen)
    finally:
        setattr(_fen_module, "_inconsistent_state", original)

MARSHAL_TI = 0
GENERAL_TI = 1
SOLDIER_TI = 9
CANNON_TI = 10
ARCHER_TI = 11
MUSKETEER_TI = 12
TACTICIAN_TI = 13
SPY_TI = 7


def _code(type_index: int, color: int) -> int:
    return type_index * 2 + color + 1


def _empty_board(mode: int = 3, turn: int = 0) -> Board:
    b = board_from_fen(f"9/9/9/9/9/9/9/9/9 -/- w {mode} - 1")
    b.turn = turn
    return b


def _hand_board(white_hand: str, mode: int = 3, turn: int = 0) -> Board:
    """A board with no pieces placed and a white hand of *white_hand*
    (e.g. ``"D1"`` for one soldier), built via FEN so ``_hand_order`` is
    populated correctly (``set_tower`` alone cannot do this -- the hand is
    not part of ``cells``).
    """
    b = board_from_fen(f"9/9/9/9/9/9/9/9/9 {white_hand}/- w {mode} - 1")
    b.turn = turn
    return b


def _set_tower(b: Board, rank: int, file: int, codes: list[int]) -> None:
    """Place *codes* (bottom to top) in the tower at 1-based (rank, file)."""
    r, f = rank - 1, file - 1
    for t in range(3):
        b.cells[r, f, t] = 0
    for t, code in enumerate(codes):
        b.cells[r, f, t] = code


def _mask_ids(b: Board, rules: int) -> set[int]:
    mask = np.zeros(ACTION_SIZE, dtype=np.uint8)
    fill_legal_mask(b, mask, rules)
    return set(np.flatnonzero(mask).tolist())


def _record_ids(b: Board, rules: int) -> set[int]:
    return {encode_cython_move(m) for m in generate_all_moves(b, rules)}


# ---------------------------------------------------------------------------
# Corpora (mirrors test_ligungi_archer.py / test_ligungi_reach.py conventions)
# ---------------------------------------------------------------------------

_GOLDEN_PLAYOUT_FILES = [
    "playouts_intro.json",
    "playouts_beginner.json",
    "playouts_intermediate.json",
    "playouts_advanced.json",
]
_GOLDEN_BETRAY_FILE = "playouts_betray.json"


def _playout_fens() -> list[str]:
    fens: list[str] = []
    for name in _GOLDEN_PLAYOUT_FILES:
        data = load_golden(name)
        for game in data["games"]:
            for ply in game:
                fens.append(ply["fen_before"])
    return fens


def _betray_fens() -> list[str]:
    fens: list[str] = []
    data = load_golden(_GOLDEN_BETRAY_FILE)
    for game in data["games"]:
        for ply in game:
            fens.append(ply["fen_before"])
    return fens


def _all_golden_fens() -> list[str]:
    return _playout_fens() + _betray_fens()


def _non_draft_oracle_and_sample_rows() -> list[dict[str, Any]]:
    return oracle_play_positions() + play_phase_positions()


def _is_draft(b: Board) -> bool:
    return bool(b.draft_w != 0 or b.draft_b != 0)


# ---------------------------------------------------------------------------
# The naive filter (design 4.3: "after rule1_cost.py:50-62, but over
# generate_all_moves(b, 2), with the attack test cyengine.in_check(copy,
# mover, 2)"). Shares no attack code with cymovegen (review F6): it copies
# the board, applies the move with cyengine.apply_move, and asks the SLOW
# list-based cyengine.in_check oracle whether the mover is left in check.
# ---------------------------------------------------------------------------


def _naive_filtered_ids(b: Board) -> set[int]:
    pseudo = generate_all_moves(b, RULES_LIGUNGI_PSEUDO)
    out: set[int] = set()
    for m in pseudo:
        captured = m["captured"] or ()
        if any(cap[0] == MARSHAL_TI for cap in captured):
            out.add(encode_cython_move(m))
            continue
        bp = b.copy()
        cyengine.apply_move(bp, m)
        if not cyengine.in_check(bp, m["color"], RULES_LIGUNGI_PSEUDO):
            out.add(encode_cython_move(m))
    return out


# ---------------------------------------------------------------------------
# 1. Naive-filter differential (acceptance: the naive-filter differential)
# ---------------------------------------------------------------------------


class TestNaiveFilterDifferential:
    """0 mismatches between fill_legal_mask(b, mask, 1) and the naive
    copy+apply_move+cyengine.in_check(.., 2) filter, over every corpus
    position (play phase only -- the draft has no self-check to compare)."""

    def test_over_full_corpus(self) -> None:
        checked = 0
        for fen in _all_golden_fens():
            b = board_from_fen(fen)
            if _is_draft(b):
                continue
            checked += 1
            assert _naive_filtered_ids(b) == _mask_ids(b, RULES_LIGUNGI), fen
        for row in _non_draft_oracle_and_sample_rows():
            checked += 1
            b = board_from_fen(row["fen"])
            assert _naive_filtered_ids(b) == _mask_ids(b, RULES_LIGUNGI), row["id"]
        assert checked > 5000


# ---------------------------------------------------------------------------
# 2. ligungi_ref differential (acceptance: the ligungi_ref differential)
#
# "a deterministic sample (every 7th golden ply, 300 rules_c_sample rows,
# every targeted fixture)" -- the fixtures a..m below are folded in via
# TARGETED_FIXTURE_FENS, populated as each fixture class defines its board.
# ---------------------------------------------------------------------------

TARGETED_FIXTURE_FENS: list[str] = []


class TestLigungiRefDifferential:
    def test_stride_sample(self) -> None:
        checked = 0
        golden = _all_golden_fens()[::7]
        for fen in golden:
            b = board_from_fen(fen)
            if _is_draft(b):
                continue
            checked += 1
            assert ligungi_ref.legal_action_ids(fen) == _mask_ids(b, RULES_LIGUNGI), fen

        rc_rows = play_phase_positions()[::7][:300]
        for row in rc_rows:
            checked += 1
            b = board_from_fen(row["fen"])
            assert ligungi_ref.legal_action_ids(row["fen"]) == _mask_ids(
                b, RULES_LIGUNGI
            ), row["id"]
        assert checked > 300


# ---------------------------------------------------------------------------
# 3. Oracle fixture differential (acceptance: the oracle fixture, 0
# mismatches, outside stand-alone-done records)
# ---------------------------------------------------------------------------


class TestOracleFixtureDifferential:
    def test_zero_mismatches(self) -> None:
        records = rule1_oracle_position_records()
        assert len(records) > 1000
        draft_checked = 0
        play_checked = 0
        for rec in records:
            b = board_from_fen(rec["komugiFen"])
            expected = {
                canonical_move_to_action_id(mv) for mv in rec["ligungi"]["legal"]
            }
            actual = _mask_ids(b, RULES_LIGUNGI)
            assert actual == expected, rec["id"]
            if _is_draft(b):
                draft_checked += 1
            else:
                play_checked += 1
        assert draft_checked > 0
        assert play_checked > 0


# ---------------------------------------------------------------------------
# 4. Twins (acceptance: the twins)
# ---------------------------------------------------------------------------


class TestTwins:
    def test_has_legal_move_equals_mask_any(self) -> None:
        checked = 0
        for fen in _all_golden_fens():
            b = board_from_fen(fen)
            for rules in (RULES_LEGACY, RULES_LIGUNGI, RULES_LIGUNGI_PSEUDO):
                checked += 1
                mask_nonempty = bool(_mask_ids(b, rules))
                assert has_legal_move(b, rules) == mask_nonempty, (fen, rules)
        for row in _non_draft_oracle_and_sample_rows():
            b = board_from_fen(row["fen"])
            for rules in (RULES_LEGACY, RULES_LIGUNGI, RULES_LIGUNGI_PSEUDO):
                checked += 1
                mask_nonempty = bool(_mask_ids(b, rules))
                assert has_legal_move(b, rules) == mask_nonempty, (row["id"], rules)
        assert checked > 5000

    def test_mask_ids_equal_record_ids_rules1(self) -> None:
        for fen in _all_golden_fens():
            b = board_from_fen(fen)
            assert _mask_ids(b, RULES_LIGUNGI) == _record_ids(b, RULES_LIGUNGI), fen
        for row in _non_draft_oracle_and_sample_rows():
            b = board_from_fen(row["fen"])
            assert _mask_ids(b, RULES_LIGUNGI) == _record_ids(
                b, RULES_LIGUNGI
            ), row["id"]

    def test_rules1_mask_is_subset_of_rules2_mask(self) -> None:
        for fen in _all_golden_fens():
            b = board_from_fen(fen)
            ids1 = _mask_ids(b, RULES_LIGUNGI)
            ids2 = _mask_ids(b, RULES_LIGUNGI_PSEUDO)
            assert ids1 <= ids2, fen
        for row in _non_draft_oracle_and_sample_rows():
            b = board_from_fen(row["fen"])
            ids1 = _mask_ids(b, RULES_LIGUNGI)
            ids2 = _mask_ids(b, RULES_LIGUNGI_PSEUDO)
            assert ids1 <= ids2, row["id"]


# ---------------------------------------------------------------------------
# 5. Draft unfiltered (acceptance: draft unfiltered)
# ---------------------------------------------------------------------------


class TestDraftUnfiltered:
    """rule (1) never applies during the draft (design 1.2): rules=1 masks
    and records must equal rules=2's over every draft-phase position."""

    def test_rules1_equals_rules2_over_draft_positions(self) -> None:
        records = rule1_oracle_position_records()
        draft_checked = 0
        for rec in records:
            b = board_from_fen(rec["komugiFen"])
            if not _is_draft(b):
                continue
            draft_checked += 1
            assert _mask_ids(b, RULES_LIGUNGI) == _mask_ids(b, RULES_LIGUNGI_PSEUDO), (
                rec["id"]
            )
            assert _record_ids(b, RULES_LIGUNGI) == _record_ids(
                b, RULES_LIGUNGI_PSEUDO
            ), rec["id"]
        # Most draft-phase oracle records are standaloneDone (KOM-1105 m1
        # non-goal, excluded by rule1_oracle_position_records) -- only a
        # handful survive; the hand-built test below covers the rest.
        assert draft_checked > 0

    @pytest.mark.parametrize("drafting", ["wb", "w"])
    def test_hand_built_both_draft_flag_variations(self, drafting: str) -> None:
        b = _board_from_fen_unchecked(f"9/9/9/9/9/9/9/9/9 G1/- w 3 {drafting} 1")
        b.turn = 0
        _set_tower(b, 9, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 1, 5, [_code(GENERAL_TI, 1)])
        assert in_check_rules(b, 0, RULES_LIGUNGI) is True
        assert _mask_ids(b, RULES_LIGUNGI) == _mask_ids(b, RULES_LIGUNGI_PSEUDO)
        assert _record_ids(b, RULES_LIGUNGI) == _record_ids(b, RULES_LIGUNGI_PSEUDO)
        assert _mask_ids(b, RULES_LIGUNGI)


# ---------------------------------------------------------------------------
# 6. P0: buried marshal raises under RULES_LIGUNGI for every U3b entry point
# (in_check_rules is already covered by test_ligungi_reach.py's P0 class;
# this adds fill_legal_mask / generate_all_moves / has_legal_move).
# ---------------------------------------------------------------------------


class TestP0BuriedMarshal:
    def _buried_board(self) -> Board:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0), _code(SOLDIER_TI, 0)])
        _set_tower(b, 1, 1, [_code(MARSHAL_TI, 1)])
        b.turn = 0
        return b

    def test_fill_legal_mask_raises(self) -> None:
        b = self._buried_board()
        with pytest.raises(ValueError, match="buried marshal"):
            fill_legal_mask(b, np.zeros(ACTION_SIZE, dtype=np.uint8), RULES_LIGUNGI)

    def test_generate_all_moves_raises(self) -> None:
        b = self._buried_board()
        with pytest.raises(ValueError, match="buried marshal"):
            generate_all_moves(b, RULES_LIGUNGI)

    def test_has_legal_move_raises(self) -> None:
        b = self._buried_board()
        with pytest.raises(ValueError, match="buried marshal"):
            has_legal_move(b, RULES_LIGUNGI)

    def test_rules_0_and_2_do_not_raise(self) -> None:
        b = self._buried_board()
        fill_legal_mask(b, np.zeros(ACTION_SIZE, dtype=np.uint8), RULES_LEGACY)
        generate_all_moves(b, RULES_LEGACY)
        has_legal_move(b, RULES_LEGACY)
        # rules=2 (LIGUNGI_PSEUDO) never runs the rule-(1) filter (D1), so it
        # never builds the filter context and never checks P0 for
        # generate_all_moves/fill_legal_mask; only in_check_rules/
        # has_legal_move do (both route through the context builder).
        generate_all_moves(b, RULES_LIGUNGI_PSEUDO)
        fill_legal_mask(b, np.zeros(ACTION_SIZE, dtype=np.uint8), RULES_LIGUNGI_PSEUDO)


# ---------------------------------------------------------------------------
# 6b. P0 fix-ups (review F4/F5, KOM-1145): two more FEN-only states where the
# rule-(1) oracles would otherwise disagree -- a marshal in hand during the
# play phase (F4: the filter would "apply no filter" to the absent marshal's
# colour and accept a drop that attacks the square it would have occupied),
# and two top marshals of the same colour (F5: the context and
# cyengine/_in_check_fast would pick a different one as "the" king). Neither
# is reachable by playing moves; both are raised as a named precondition,
# exactly like the existing buried-marshal P0.
# ---------------------------------------------------------------------------


class TestP0MarshalInHandDuringPlay:
    """F4: FEN `4g3m/9/9/9/9/9/9/9/D8 M1/- w 3 - 1` -- White's marshal is in
    hand while the position is NOT in draft. Before the fix, fill_legal_mask
    wrongly accepted dropping the marshal onto 9-5 into the black general's
    ray (id 32881)."""

    _FEN = "4g3m/9/9/9/9/9/9/9/D8 M1/- w 3 - 1"

    def test_fill_legal_mask_raises(self) -> None:
        b = _board_from_fen_unchecked(self._FEN)
        with pytest.raises(ValueError, match="marshal in hand"):
            fill_legal_mask(b, np.zeros(ACTION_SIZE, dtype=np.uint8), RULES_LIGUNGI)

    def test_generate_all_moves_raises(self) -> None:
        b = _board_from_fen_unchecked(self._FEN)
        with pytest.raises(ValueError, match="marshal in hand"):
            generate_all_moves(b, RULES_LIGUNGI)

    def test_has_legal_move_raises(self) -> None:
        b = _board_from_fen_unchecked(self._FEN)
        with pytest.raises(ValueError, match="marshal in hand"):
            has_legal_move(b, RULES_LIGUNGI)

    def test_in_check_rules_raises_rules1_and_2(self) -> None:
        b = _board_from_fen_unchecked(self._FEN)
        with pytest.raises(ValueError, match="marshal in hand"):
            in_check_rules(b, 0, RULES_LIGUNGI)
        with pytest.raises(ValueError, match="marshal in hand"):
            in_check_rules(b, 0, RULES_LIGUNGI_PSEUDO)

    def test_rules_0_does_not_raise(self) -> None:
        b = _board_from_fen_unchecked(self._FEN)
        fill_legal_mask(b, np.zeros(ACTION_SIZE, dtype=np.uint8), RULES_LEGACY)
        generate_all_moves(b, RULES_LEGACY)
        has_legal_move(b, RULES_LEGACY)
        in_check_rules(b, 0, RULES_LEGACY)


class TestP0DuplicateMarshal:
    """F5: FEN `4g3m/9/9/9/4M4/9/4D4/9/M8 -/- w 3 - 1` -- White has two top
    marshals. Before the fix, _mask_ids(b, RULES_LIGUNGI) reported 11 legal
    moves against the naive filter's 6, because the context kept the LAST
    marshal seen in row-major scan order while cyengine/_in_check_fast keep
    the FIRST in SQUARES order."""

    _FEN = "4g3m/9/9/9/4M4/9/4D4/9/M8 -/- w 3 - 1"

    def test_fill_legal_mask_raises(self) -> None:
        b = _board_from_fen_unchecked(self._FEN)
        with pytest.raises(ValueError, match="multiple marshals"):
            fill_legal_mask(b, np.zeros(ACTION_SIZE, dtype=np.uint8), RULES_LIGUNGI)

    def test_generate_all_moves_raises(self) -> None:
        b = _board_from_fen_unchecked(self._FEN)
        with pytest.raises(ValueError, match="multiple marshals"):
            generate_all_moves(b, RULES_LIGUNGI)

    def test_has_legal_move_raises(self) -> None:
        b = _board_from_fen_unchecked(self._FEN)
        with pytest.raises(ValueError, match="multiple marshals"):
            has_legal_move(b, RULES_LIGUNGI)

    def test_in_check_rules_raises_rules1_and_2(self) -> None:
        b = _board_from_fen_unchecked(self._FEN)
        with pytest.raises(ValueError, match="multiple marshals"):
            in_check_rules(b, 0, RULES_LIGUNGI)
        with pytest.raises(ValueError, match="multiple marshals"):
            in_check_rules(b, 0, RULES_LIGUNGI_PSEUDO)

    def test_rules_0_does_not_raise(self) -> None:
        b = _board_from_fen_unchecked(self._FEN)
        fill_legal_mask(b, np.zeros(ACTION_SIZE, dtype=np.uint8), RULES_LEGACY)
        generate_all_moves(b, RULES_LEGACY)
        has_legal_move(b, RULES_LEGACY)
        in_check_rules(b, 0, RULES_LEGACY)


# ---------------------------------------------------------------------------
# 7. Targeted fixtures a..m (acceptance: fixtures a..m, each red without the
# filter). Each hand-built board is verified against the naive filter too
# (not just a hand-derived expectation) so a fixture cannot silently encode
# the wrong story.
# ---------------------------------------------------------------------------


def _check_move_naive_and_rules(
    b: Board, action_id: int, *, expect_legal_under_filter: bool
) -> None:
    naive_ids = _naive_filtered_ids(b)
    ids1 = _mask_ids(b, RULES_LIGUNGI)
    ids2 = _mask_ids(b, RULES_LIGUNGI_PSEUDO)
    assert naive_ids == ids1
    assert (action_id in ids1) == expect_legal_under_filter
    # "red without the filter": rules=2 (no self-check) must disagree when
    # the fixture is meant to be illegal under rules=1.
    if not expect_legal_under_filter:
        assert action_id in ids2


def _assert_decision_path(b: Board, *keys: str) -> None:
    """Review F3: fixtures must assert the decision path TAKEN, not just
    agreement with the naive filter -- design 4.3's "the decision path
    taken". Replays every pseudo-legal move at *b* through
    ``_rule1_move_legal_from_record`` (the same hot-path function
    ``fill_legal_mask``/``generate_all_moves`` run) via ``_debug_context``,
    and asserts each counter in *keys* fired at least once.
    """
    _P_K, _C, _R, counters = _debug_context(b)
    for key in keys:
        assert counters.get(key, 0) >= 1, (key, counters)


class TestFixtureA_Reveal:
    """a. Reveal: an X top moves off a tower whose next piece is an O
    general on K's file."""

    def test_reveal(self) -> None:
        b = _empty_board()
        _set_tower(b, 3, 5, [_code(GENERAL_TI, 1), _code(SOLDIER_TI, 0)])
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        from_sq = _sq("3-5")
        to_sq = _sq("2-5")
        aid = A0_START + from_sq * 81 + to_sq
        _check_move_naive_and_rules(b, aid, expect_legal_under_filter=False)
        _assert_decision_path(b, "exact_candidates_reveal")

        # A move that leaves the general blocked (route onto the file
        # itself) must stay legal.
        to_sq_safe = _sq("4-5")
        aid_safe = A0_START + from_sq * 81 + to_sq_safe
        assert aid_safe in _mask_ids(b, RULES_LIGUNGI)


class TestFixtureAPrime_RevealWhileInCheck:
    """a'. Reveal while already in check from another piece: a soldier move
    looks legal by the L5 quick-reject (its destination is on the existing
    checker's readset, along rank 5 between the general and K), but moving
    the soldier also reveals a second general buried underneath it, one
    diagonal step from K -- illegal. Review F3: distinct from fixture a
    (which reveals when NOT in check) and red under mutant M9, which drops
    the revealed-origin candidate from the in-check EXACT -- no fixture
    covered that before this one; only the corpus differentials did."""

    def test_reveal_while_in_check(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 5, 1, [_code(GENERAL_TI, 1)])
        _set_tower(b, 4, 4, [_code(GENERAL_TI, 1), _code(SOLDIER_TI, 0)])
        _set_tower(b, 1, 9, [_code(MARSHAL_TI, 1)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        assert in_check_rules(b, 0, RULES_LIGUNGI) is True
        aid = A0_START + _sq("4-4") * 81 + _sq("5-4")
        ids1 = _mask_ids(b, RULES_LIGUNGI)
        assert _naive_filtered_ids(b) == ids1
        assert aid not in ids1
        assert aid in _mask_ids(b, RULES_LIGUNGI_PSEUDO)
        _assert_decision_path(b, "exact_candidates_in_check")


class TestFixtureB_DiscoveredSlider:
    """b. Discovered slider: an X piece leaves a general/lt-general ray to
    K (a lone blocker, not a stacking reveal)."""

    def test_discovered_slider(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 1, [_code(GENERAL_TI, 1)])
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 5, 3, [_code(SOLDIER_TI, 0)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        from_sq = _sq("5-3")
        for dest in ("4-3", "6-3"):
            aid = A0_START + from_sq * 81 + _sq(dest)
            _check_move_naive_and_rules(b, aid, expect_legal_under_filter=False)


class TestFixtureC_LeaperLaneHeightDrop:
    """c. Leaper lane via height drop at o: an O cannon (tier 1) whose lane
    is blocked by a 2-high X tower. X moves the top off; height 1 <= tier,
    so check."""

    def test_leaper_lane(self) -> None:
        b = _empty_board()
        _set_tower(b, 3, 5, [_code(CANNON_TI, 1)])
        _set_tower(b, 6, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 5, 5, [_code(SOLDIER_TI, 0), _code(SOLDIER_TI, 0)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        aid = A0_START + _sq("5-5") * 81 + _sq("4-5")
        _check_move_naive_and_rules(b, aid, expect_legal_under_filter=False)


class TestFixtureCPrime_ArcherDiscoveredHeightDrop:
    """c'. Archer discovered via height drop: a tier-2 O archer whose (2,3)
    jump onto K is blocked only by a 3-high tower at (2,2). X moves that
    tower's top off (3 -> 2): illegal."""

    def test_archer_discovered(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(SOLDIER_TI, 1), _code(ARCHER_TI, 1)])
        _set_tower(b, 8, 3, [_code(MARSHAL_TI, 0)])
        _set_tower(
            b, 7, 3,
            [_code(SOLDIER_TI, 0), _code(SOLDIER_TI, 0), _code(SOLDIER_TI, 0)],
        )
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        aid = A0_START + _sq("7-3") * 81 + _sq("6-3")
        _check_move_naive_and_rules(b, aid, expect_legal_under_filter=False)


class TestFixtureD_CaptureOpensLane:
    """d. Lane opened by a CAPTURE at d: tower [X, O, O] (3 high) under a
    tier-2 musketeer lane. X captures and the height becomes 2: illegal."""

    def test_capture_opens_lane(self) -> None:
        b = _empty_board()
        _set_tower(b, 7, 5, [_code(SOLDIER_TI, 0), _code(MUSKETEER_TI, 0)])
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 1)])
        _set_tower(b, 6, 5, [_code(GENERAL_TI, 1), _code(SPY_TI, 0), _code(SPY_TI, 0)])
        _set_tower(
            b, 6, 3,
            [_code(SOLDIER_TI, 1), _code(SOLDIER_TI, 1), _code(GENERAL_TI, 1)],
        )
        b.turn = 1
        TARGETED_FIXTURE_FENS.append(_fen(b))

        assert in_check_rules(b, 1, RULES_LIGUNGI) is False
        aid = A0_START + _sq("6-3") * 81 + _sq("6-5")
        _check_move_naive_and_rules(b, aid, expect_legal_under_filter=False)
        _assert_decision_path(b, "exact_capture_d_in_r")


class TestFixtureE_MarshalMoves:
    """e. The marshal steps into a covered square (illegal). The marshal
    tsukes onto a tower so its new height exceeds a low-tier attacker's
    tier (legal). The marshal captures a defended piece (illegal)."""

    def test_steps_into_covered_square(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 3, 3, [_code(GENERAL_TI, 1)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        aid = A0_START + _sq("5-5") * 81 + _sq("4-4")
        _check_move_naive_and_rules(b, aid, expect_legal_under_filter=False)
        _assert_decision_path(b, "exact_full")

    def test_tsuke_raises_height_above_attacker_tier(self) -> None:
        b = _empty_board()
        _set_tower(b, 7, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 6, 5, [_code(SOLDIER_TI, 0)])
        _set_tower(b, 5, 5, [_code(SOLDIER_TI, 1)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        aid = A1_START + (_sq("7-5") * 4 + 0) * 81 + _sq("6-5")
        naive_ids = _naive_filtered_ids(b)
        ids1 = _mask_ids(b, RULES_LIGUNGI)
        assert naive_ids == ids1
        assert aid in ids1  # stays legal: height 2 > attacker's tier 1

    def test_captures_defended_piece(self) -> None:
        b = _empty_board()
        _set_tower(b, 7, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 6, 5, [_code(SOLDIER_TI, 1)])
        _set_tower(b, 4, 5, [_code(GENERAL_TI, 1)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        aid = A0_START + _sq("7-5") * 81 + _sq("6-5")
        _check_move_naive_and_rules(b, aid, expect_legal_under_filter=False)


class TestFixtureF_DropInCheck:
    """f. In check: a drop that blocks a slider is legal; a drop elsewhere
    is illegal; any drop when not in check is legal."""

    def test_drop_blocks_vs_elsewhere(self) -> None:
        b = _hand_board("D1")
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 1, 5, [_code(GENERAL_TI, 1)])
        _set_tower(b, 2, 9, [_code(SOLDIER_TI, 0)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        assert in_check_rules(b, 0, RULES_LIGUNGI) is True
        ids1 = _mask_ids(b, RULES_LIGUNGI)
        assert _naive_filtered_ids(b) == ids1
        block_aid = B_START + (SOLDIER_TI * 2 + 0) * 81 + _sq("3-5")
        elsewhere_aid = B_START + (SOLDIER_TI * 2 + 0) * 81 + _sq("5-7")
        assert block_aid in ids1
        assert elsewhere_aid not in ids1
        assert elsewhere_aid in _mask_ids(b, RULES_LIGUNGI_PSEUDO)
        _assert_decision_path(b, "drop_rejected_in_check")

    def test_any_drop_legal_when_not_in_check(self) -> None:
        b = _hand_board("D1")
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        b.turn = 0
        assert in_check_rules(b, 0, RULES_LIGUNGI) is False
        aid = B_START + (SOLDIER_TI * 2 + 0) * 81 + _sq("5-7")
        assert aid in _mask_ids(b, RULES_LIGUNGI)


class TestFixtureFPlus_DropVsLeaperLane:
    """f+. In check from a forward cannon: a drop onto an OWN tower on the
    lane, raising it above the leaper's tier, blocks (legal); a drop onto
    an EMPTY lane square does not block (illegal)."""

    def test_drop_vs_leaper_lane(self) -> None:
        b = _hand_board("D1")
        _set_tower(b, 3, 5, [_code(CANNON_TI, 1)])
        _set_tower(b, 6, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 5, 5, [_code(SOLDIER_TI, 0)])
        _set_tower(b, 1, 9, [_code(SOLDIER_TI, 0)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        assert in_check_rules(b, 0, RULES_LIGUNGI) is True
        ids1 = _mask_ids(b, RULES_LIGUNGI)
        assert _naive_filtered_ids(b) == ids1
        empty_lane_aid = B_START + (SOLDIER_TI * 2 + 0) * 81 + _sq("4-5")
        own_tower_aid = B_START + (SOLDIER_TI * 2 + 0) * 81 + _sq("5-5")
        assert empty_lane_aid not in ids1
        assert empty_lane_aid in _mask_ids(b, RULES_LIGUNGI_PSEUDO)
        assert own_tower_aid in ids1
        _assert_decision_path(b, "drop_accepted_in_check")


class TestFixtureG_MarshalCaptureException:
    """g. Exception: X captures O's marshal while X's marshal stays
    attacked: legal."""

    def test_marshal_capture_exception(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 1, 5, [_code(GENERAL_TI, 1)])
        _set_tower(b, 5, 9, [_code(GENERAL_TI, 0)])
        _set_tower(b, 5, 7, [_code(MARSHAL_TI, 1)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        assert in_check_rules(b, 0, RULES_LIGUNGI) is True
        aid = A0_START + _sq("5-9") * 81 + _sq("5-7")
        ids1 = _mask_ids(b, RULES_LIGUNGI)
        assert _naive_filtered_ids(b) == ids1
        assert aid in ids1


class TestFixtureH_DraftPlacementStaysLegal:
    """h. Draft: a placement leaving X's marshal attacked stays legal (both
    draft-flag variations)."""

    @pytest.mark.parametrize("drafting", ["wb", "w"])
    def test_draft_placement_stays_legal(self, drafting: str) -> None:
        b = _board_from_fen_unchecked(f"9/9/9/9/9/9/9/9/9 G1/- w 3 {drafting} 1")
        _set_tower(b, 9, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 1, 5, [_code(GENERAL_TI, 1)])
        b.turn = 0
        assert in_check_rules(b, 0, RULES_LIGUNGI) is True
        ids1 = _mask_ids(b, RULES_LIGUNGI)
        ids2 = _mask_ids(b, RULES_LIGUNGI_PSEUDO)
        assert ids1 == ids2
        assert ids1


class TestFixtureI_DoubleCheck:
    """i. Double check: only marshal moves remain.

    The optional "capture of one checker that also blocks the other"
    variant is not constructed here -- design 4.3 marks it "if
    constructible", and review F6 argues it is NOT constructible: a capture
    never raises the destination's height (L3), the captured checker's
    square is occupied before the move (by the checker itself), and if that
    square lay on the OTHER checker's line, the other checker could not
    have been giving check in the first place (something would already be
    blocking it). A simpler double check already exercises the
    ``double_check`` decision-path counter.
    """

    def test_double_check_only_marshal_moves(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 5, 1, [_code(GENERAL_TI, 1)])
        _set_tower(b, 1, 5, [_code(GENERAL_TI, 1)])
        _set_tower(b, 9, 9, [_code(SOLDIER_TI, 0)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        _P_K, C, _R, _counters = _debug_context(b)
        assert len(C) == 2
        ids1 = _mask_ids(b, RULES_LIGUNGI)
        assert _naive_filtered_ids(b) == ids1
        marshal_from = _sq("5-5")
        assert ids1
        for aid in ids1:
            assert A0_START + marshal_from * 81 <= aid < A0_START + (marshal_from + 1) * 81
        _assert_decision_path(b, "double_check")


class TestFixtureJ_TsukeBetraySelectorsTogether:
    """j. Tsuke and every betray selector at the same (o,d) are accepted or
    rejected together."""

    def test_selectors_travel_together(self) -> None:
        b = _hand_board("D1")
        _set_tower(b, 3, 5, [_code(GENERAL_TI, 1), _code(TACTICIAN_TI, 0)])
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 2, 6, [_code(SOLDIER_TI, 1)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        ids1 = _mask_ids(b, RULES_LIGUNGI)
        ids2 = _mask_ids(b, RULES_LIGUNGI_PSEUDO)
        assert _naive_filtered_ids(b) == ids1

        from_sq = _sq("3-5")
        to_sq = _sq("2-6")
        tsuke_aid = A1_START + (from_sq * 4 + 0) * 81 + to_sq
        betray_aid = A1_START + (from_sq * 4 + 1) * 81 + to_sq
        assert tsuke_aid not in ids1
        assert betray_aid not in ids1
        assert tsuke_aid in ids2
        assert betray_aid in ids2


class TestFixtureK_ArcherAttacker:
    """k. The archer as attacker: a tier-2 archer whose (2,3) jump onto K
    is blocked by a 3-high (2,2). Not in check under LIGUNGI, in check
    under LEGACY. Review F6 adds a move-legality variant below -- the
    in_check boolean alone passes without the rule-(1) filter wired in at
    all, so no drill mutant turned it red."""

    def test_archer_attacker_blocked_under_ligungi(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(SOLDIER_TI, 1), _code(ARCHER_TI, 1)])
        _set_tower(b, 7, 3, [
            _code(SOLDIER_TI, 0), _code(SOLDIER_TI, 0), _code(SOLDIER_TI, 0),
        ])
        _set_tower(b, 8, 3, [_code(MARSHAL_TI, 0)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        assert in_check_rules(b, 0, RULES_LEGACY) is True
        assert in_check_rules(b, 0, RULES_LIGUNGI) is False
        assert cyengine.in_check(b, 0, RULES_LEGACY) is True
        assert cyengine.in_check(b, 0, RULES_LIGUNGI) is False

    def test_move_legal_only_because_archer_blocked_under_ligungi(self) -> None:
        """Review F6: a move-legality case, not just the in_check boolean
        above. White is not in check under LIGUNGI (the archer's diagonal
        jump is blocked by the LIGUNGI lane rule), so a hand drop far from
        the action is legal under rules=1. A naive filter using LEGACY's
        attack definition instead would wrongly see White still in check
        after that same drop (the archer DOES check under LEGACY) and
        reject it -- the drop's legality genuinely depends on recognizing
        the archer is blocked, not on a coincidence shared by both
        definitions."""
        b = _hand_board("D1")
        _set_tower(b, 5, 5, [_code(SOLDIER_TI, 1), _code(ARCHER_TI, 1)])
        _set_tower(b, 7, 3, [
            _code(SOLDIER_TI, 0), _code(SOLDIER_TI, 0), _code(SOLDIER_TI, 0),
        ])
        _set_tower(b, 8, 3, [_code(MARSHAL_TI, 0)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        assert in_check_rules(b, 0, RULES_LIGUNGI) is False
        ids1 = _mask_ids(b, RULES_LIGUNGI)
        assert _naive_filtered_ids(b) == ids1
        drop_aid = B_START + (SOLDIER_TI * 2 + 0) * 81 + _sq("9-9")
        assert drop_aid in ids1

        bp = b.copy()
        move = decode_cython_action(drop_aid, b)
        cyengine.apply_move(bp, move)
        assert cyengine.in_check(bp, 0, RULES_LEGACY) is True


class TestFixtureL_FirstPlayPhasePly:
    """l. First play-phase ply: White can capture Black's marshal, left
    attacked by draft placements."""

    def test_white_captures_exposed_black_marshal(self) -> None:
        b = _empty_board()
        _set_tower(b, 7, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 5, 7, [_code(GENERAL_TI, 0)])
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 1)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        assert in_check_rules(b, 1, RULES_LIGUNGI) is True
        aid = A0_START + _sq("5-7") * 81 + _sq("5-5")
        ids1 = _mask_ids(b, RULES_LIGUNGI)
        assert _naive_filtered_ids(b) == ids1
        assert aid in ids1
        assert has_legal_move(b, RULES_LIGUNGI) is True


class TestFixtureM_MarshalStandingOnEnemy:
    """m. The marshal stands on an enemy piece. It steps off, and the
    revealed enemy attacks the destination: illegal. Tests that EXACT(full)
    applies the origin before scanning."""

    def test_marshal_steps_off_revealed_enemy(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(GENERAL_TI, 1), _code(MARSHAL_TI, 0)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))

        assert in_check_rules(b, 0, RULES_LIGUNGI) is False
        ids1 = _mask_ids(b, RULES_LIGUNGI)
        assert _naive_filtered_ids(b) == ids1

        from_sq = _sq("5-5")
        unsafe_aid = A0_START + from_sq * 81 + _sq("5-7")
        safe_aid = A0_START + from_sq * 81 + _sq("7-7")
        assert unsafe_aid not in ids1
        assert unsafe_aid in _mask_ids(b, RULES_LIGUNGI_PSEUDO)
        assert safe_aid in ids1
        _assert_decision_path(b, "exact_full")


# ---------------------------------------------------------------------------
# 2b. ligungi_ref differential, continued: every targeted fixture (acceptance
# item 2's "every targeted fixture"). Placed after the fixture classes above
# (pytest's default collection order is file order) so TARGETED_FIXTURE_FENS
# is fully populated by the time this runs.
# ---------------------------------------------------------------------------


class TestLigungiRefDifferentialOnFixtures:
    def test_targeted_fixtures(self) -> None:
        assert len(TARGETED_FIXTURE_FENS) >= 10
        for fen in TARGETED_FIXTURE_FENS:
            b = board_from_fen(fen)
            if _is_draft(b):
                continue
            assert ligungi_ref.legal_action_ids(fen) == _mask_ids(b, RULES_LIGUNGI), fen


# ---------------------------------------------------------------------------
# 8. Decision-path coverage floors (acceptance: the decision-path coverage
# floors) + the checker-overflow fallback (>= 1 via _debug_set_checker_cap)
# ---------------------------------------------------------------------------


class TestDecisionPathCoverage:
    def test_floors_over_corpus_and_fixtures(self) -> None:
        totals: dict[str, int] = {}

        def accumulate(fen: str) -> None:
            b = board_from_fen(fen)
            if _is_draft(b):
                return
            try:
                _P_K, _C, _R, counters = _debug_context(b)
            except ValueError:
                return
            for key, value in counters.items():
                if isinstance(value, bool):
                    continue
                totals[key] = totals.get(key, 0) + value

        for fen in _all_golden_fens():
            accumulate(fen)
        for row in _non_draft_oracle_and_sample_rows():
            accumulate(row["fen"])
        for fen in TARGETED_FIXTURE_FENS:
            accumulate(fen)

        required = [
            "fast_accept",
            "l5_reject",
            "exact_candidates_reveal",
            "exact_capture_d_in_r",
            "exact_full",
            "drop_accepted_in_check",
            "drop_rejected_in_check",
            "double_check",
        ]
        print("decision-path coverage:", totals)
        for key in required:
            assert totals.get(key, 0) >= 5, (key, totals)

    def test_checker_overflow_fallback(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 5, 1, [_code(GENERAL_TI, 1)])
        _set_tower(b, 1, 5, [_code(GENERAL_TI, 1)])
        b.turn = 0
        try:
            _debug_set_checker_cap(1)
            _P_K, _C, _R, counters = _debug_context(b)
            assert counters["checker_overflow"] is True
            # Overflow must not break correctness: still matches the naive
            # filter (point 3: "on overflow every move takes the exact
            # path").
            assert _naive_filtered_ids(b) == _mask_ids(b, RULES_LIGUNGI)
        finally:
            _debug_set_checker_cap(16)

    def test_checker_overflow_fallback_with_drop_in_hand(self) -> None:
        """Review F3: the overflow test above has no hand, so the arata
        (drop) branch under ``ctx.overflow`` (``_rule1_move_legal_from_record``'s
        ``elif`` that re-scans ``ctx.n_pk`` candidates instead of the
        checker-slot readsets) was never exercised. This double check with
        a soldier in hand forces overflow (cap 1 < checker_count 2) on the
        drop path too: no drop can block two simultaneous checkers, so
        every drop id must be absent, matching the naive filter."""
        b = _hand_board("D1")
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 5, 1, [_code(GENERAL_TI, 1)])
        _set_tower(b, 1, 5, [_code(GENERAL_TI, 1)])
        b.turn = 0
        TARGETED_FIXTURE_FENS.append(_fen(b))
        try:
            _debug_set_checker_cap(1)
            _P_K, _C, _R, counters = _debug_context(b)
            assert counters["checker_overflow"] is True
            ids1 = _mask_ids(b, RULES_LIGUNGI)
            assert _naive_filtered_ids(b) == ids1
            drop_ids = {aid for aid in ids1 if B_START <= aid < C_START}
            assert not drop_ids
        finally:
            _debug_set_checker_cap(16)


# ---------------------------------------------------------------------------
# 9. Seeded LIGUNGI fuzz (acceptance: the seeded fuzz; review F2 MERGE
# CONDITION), capped at 3 minutes wall. Review F2: the original single
# never-ending game degenerated to bare marshals by ply ~4,000 and saw only
# 44 in-check plies in 19,998 -- it missed 4 of the 10 non-equivalent filter
# mutants. The fix is many SHORT seeded games from the ADVANCED start, each
# restarting with a full army, so in-check positions stay common: stop a
# game on no legal move, marshal capture / fourfold / insufficient material
# (cheap, no movegen -- ``cyengine.is_terminal_nonmate``), or a per-game ply
# cap. Floors: >= 50 games, >= 500 in-check plies (both red before the fix).
# ---------------------------------------------------------------------------

_ADVANCED_START_FEN = (
    "9/9/9/9/9/9/9/9/9 "
    "M1G1I1J2W2N3R2S2F2D4C1A2K1T1/m1g1i1j2w2n3r2s2f2d4c1a2k1t1 w 3 wb 1"
)
_FUZZ_SEED = 1128
_FUZZ_WALL_CAP_S = 180.0
_FUZZ_MAX_GAMES = 5000
_FUZZ_PLIES_PER_GAME = 200
_FUZZ_MIN_GAMES = 50
_FUZZ_MIN_IN_CHECK_PLIES = 500


def _play_one_fuzz_game(rng: random.Random) -> tuple[int, int]:
    """Play one seeded game from the ADVANCED start, mask == naive filter on
    every non-draft ply. Returns ``(plies_played, in_check_plies)``."""
    b = board_from_fen(_ADVANCED_START_FEN)
    rep_counts: dict[bytes, int] = {}
    plies = 0
    in_check_plies = 0
    while plies < _FUZZ_PLIES_PER_GAME:
        if not _is_draft(b):
            key = cyengine.repetition_key(b)
            rep_counts[key] = rep_counts.get(key, 0) + 1
            if cyengine.is_terminal_nonmate(b, rep_counts[key]):
                break
        ids = _mask_ids(b, RULES_LIGUNGI)
        if not ids:
            break
        if not _is_draft(b):
            assert ids == _naive_filtered_ids(b), (plies, _fen(b))
            if in_check_rules(b, b.turn, RULES_LIGUNGI):
                in_check_plies += 1
        action_id = rng.choice(sorted(ids))
        move = decode_cython_action(action_id, b)
        cyengine.apply_move(b, move)
        plies += 1
    return plies, in_check_plies


@pytest.mark.timing_sensitive  # plays until a wall-clock cap, then asserts game and ply floors
class TestSeededFuzz:
    def test_many_short_games_match_naive_filter(self) -> None:
        deadline = time.monotonic() + _FUZZ_WALL_CAP_S
        games_played = 0
        total_plies = 0
        total_in_check_plies = 0
        game_idx = 0
        while time.monotonic() < deadline and games_played < _FUZZ_MAX_GAMES:
            rng = random.Random(_FUZZ_SEED + game_idx)
            plies, in_check_plies = _play_one_fuzz_game(rng)
            games_played += 1
            total_plies += plies
            total_in_check_plies += in_check_plies
            game_idx += 1
        print(
            "seeded fuzz:", games_played, "games,", total_plies, "plies,",
            total_in_check_plies, "in-check plies",
        )
        assert games_played >= _FUZZ_MIN_GAMES
        assert total_in_check_plies >= _FUZZ_MIN_IN_CHECK_PLIES


# ---------------------------------------------------------------------------
# 10. Seeded random-position differential (review F2 merge condition): the
# naive filter against the fast filter over randomly generated adversarial
# positions (reconstructed from the review's randfuzz generator description
# -- mixed-colour towers, marshals sometimes standing on enemy pieces, lane
# and archer-corner geometry from dense random placement, drops in hand,
# ~5% draft), at the normal checker cap AND again at cap 0 (the overflow
# fallback, review F2's "same positions re-run with the cap forced to 0").
# ---------------------------------------------------------------------------

_NON_MARSHAL_TI = [ti for ti in range(14) if ti != MARSHAL_TI]
_RANDPOS_SEED = 1128
_RANDPOS_COUNT = 2500
_RANDPOS_DRAFT_PROB = 0.05


def _random_adversarial_position(rng: random.Random) -> Board:
    """One reviewer-style random adversarial position. By construction each
    colour has at most one marshal and it is never buried (the marshal, if
    placed, is always the LAST code appended to its tower), so this never
    exercises the P0 raises in ``TestP0MarshalInHandDuringPlay``/
    ``TestP0DuplicateMarshal`` -- those are hand-built FEN-only states, not
    something a legal-looking random generator should ever produce."""
    is_draft = rng.random() < _RANDPOS_DRAFT_PROB
    turn = rng.randint(0, 1)
    b = _empty_board(mode=3, turn=turn)

    draft_w = draft_b = 0
    if is_draft:
        if rng.random() < 0.5:
            draft_w = draft_b = 1
        elif turn == 0:
            draft_w = 1
        else:
            draft_b = 1
    b.draft_w = draft_w
    b.draft_b = draft_b

    squares = [(r, f) for r in range(1, 10) for f in range(1, 10)]
    rng.shuffle(squares)
    si = 0

    marshal_on_board = [False, False]
    for color in (0, 1):
        drafting_this_color = draft_w if color == 0 else draft_b
        if drafting_this_color and rng.random() < 0.5:
            continue  # marshal stays in hand -- a legitimate draft state
        r, f = squares[si]
        si += 1
        below: list[int] = []
        if rng.random() < 0.5:
            # Marshal standing on 1-2 enemy (or mixed-colour) pieces.
            for _ in range(rng.randint(1, 2)):
                below.append(_code(rng.choice(_NON_MARSHAL_TI), 1 - color))
        _set_tower(b, r, f, below + [_code(MARSHAL_TI, color)])
        marshal_on_board[color] = True

    n_extra_towers = rng.randint(3, 12)
    for _ in range(n_extra_towers):
        if si >= len(squares):
            break
        r, f = squares[si]
        si += 1
        height = rng.randint(1, 3)
        codes = [
            _code(rng.choice(_NON_MARSHAL_TI), rng.randint(0, 1))
            for _ in range(height)
        ]
        _set_tower(b, r, f, codes)

    for color in (0, 1):
        if not marshal_on_board[color]:
            b.hand[MARSHAL_TI, color] = 1
            b._hand_order.append((MARSHAL_TI, color))
        for ti in _NON_MARSHAL_TI:
            if rng.random() < 0.25:
                b.hand[ti, color] = rng.randint(1, 2)
                b._hand_order.append((ti, color))
    rng.shuffle(b._hand_order)
    return b


class TestRandomPositionDifferential:
    def test_random_positions_match_naive_filter(self) -> None:
        rng = random.Random(_RANDPOS_SEED)
        checked = 0
        skipped_draft = 0
        for _ in range(_RANDPOS_COUNT):
            b = _random_adversarial_position(rng)
            if _is_draft(b):
                skipped_draft += 1
                continue
            checked += 1
            assert _naive_filtered_ids(b) == _mask_ids(b, RULES_LIGUNGI), _fen(b)
        assert checked > 2000
        assert skipped_draft > 0

    def test_random_positions_match_naive_filter_at_checker_cap_0(self) -> None:
        rng = random.Random(_RANDPOS_SEED)
        checked = 0
        try:
            _debug_set_checker_cap(0)
            for _ in range(_RANDPOS_COUNT):
                b = _random_adversarial_position(rng)
                if _is_draft(b):
                    continue
                checked += 1
                assert _naive_filtered_ids(b) == _mask_ids(b, RULES_LIGUNGI), _fen(b)
        finally:
            _debug_set_checker_cap(16)
        assert checked > 2000
