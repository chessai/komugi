"""KOM-1129 (design section 6.6, U4): ``Game`` under ``RulesProfile.LIGUNGI``.

Wires the rule-(1) filter (KOM-1128) and the fast in-check/has-legal-move
primitives (KOM-1127) into ``Game.valid_moves``/``win_state``/
``termination_reason``, plus the ``rules=`` keyword threaded through
``clone``/``symmetries``/pickle/``__eq__`` and through
``decode_cython_action`` (design D3/D5/D8).  Each test below is one numbered
acceptance item of design section 6.6; the item number is in the class name.

A few acceptance items read literally at the GAME level disagree with the
oracle/bare-board differentials KOM-1127/1128 already pinned, for a reason
that is NOT a wiring bug: ``Game.valid_moves()`` has always short-circuited to
an empty mask at any ``cyengine.is_terminal_nonmate`` position (marshal
captured, fourfold, insufficient material) regardless of rules profile --
nothing stacks another legal move on a position the engine already considers
over. The oracle's ``ligungi.legal``/``has_legal_move`` are pure rule-(1)
predicates with no such override (a bare marshal always has a safe step, so
``has_legal_move`` is True at an insufficient-material position even though
the game is a draw there -- design 1.5 says so explicitly). AC1 and AC4 below
exclude exactly those positions for that reason, restated at each site.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pytest
from conftest import load_golden
from ligungi_fixture import (
    all_position_records,
    canonical_move_to_action_id,
    oracle_play_positions,
    rule1_oracle_position_records,
    self_exposure_checkmate_claim_records,
    sequence_records,
)

from komugi.engine import cyengine, cymovegen
from komugi.engine.action_encoding import (
    A0_START,
    decode_cython_action,
    encode_cython_move,
    legal_cython_action_ids,
    sq_index,
)
from komugi.engine.rules import is_marshal_captured
from komugi.engine.cyboard import Board, board_from_fen, board_to_fen, make_code
from komugi.engine.game import (
    TERMINATION_CHECKMATE,
    TERMINATION_FOURFOLD_REPETITION,
    TERMINATION_INSUFFICIENT_MATERIAL,
    TERMINATION_MARSHAL_CAPTURED,
    TERMINATION_NO_LEGAL_MOVE,
    TERMINATION_NONE,
    TERMINATION_TURN_CAP,
    Game,
    RulesProfile,
)

MARSHAL_TI = 0
GENERAL_TI = 1


def _code(type_index: int, color: int) -> int:
    return type_index * 2 + color + 1


def _set_tower(b: Board, rank: int, file: int, codes: list[int]) -> None:
    r, f = rank - 1, file - 1
    for t in range(3):
        b.cells[r, f, t] = 0
    for t, code in enumerate(codes):
        b.cells[r, f, t] = code


def _board_of(game: Game) -> Board:
    board: Board = game._board
    return board


def _is_draft(board: Board) -> bool:
    return bool(board.draft_w != 0 or board.draft_b != 0)


# ---------------------------------------------------------------------------
# Corpora (mirrors test_ligungi_filter.py's conventions)
# ---------------------------------------------------------------------------

_GOLDEN_PLAYOUT_FILES = [
    "playouts_intro.json",
    "playouts_beginner.json",
    "playouts_intermediate.json",
    "playouts_advanced.json",
]


def _playout_fens() -> list[str]:
    fens: list[str] = []
    for name in _GOLDEN_PLAYOUT_FILES:
        data = load_golden(name)
        for game in data["games"]:
            for ply in game:
                fens.append(ply["fen_before"])
    return fens


def _non_draft_oracle_fens() -> list[str]:
    return [r["fen"] for r in oracle_play_positions()]


# ---------------------------------------------------------------------------
# Hand-built FENs, restated as literals (tests/engine convention -- see
# test_termination_reason.py's own docstring for why these are not imported
# across test modules).
# ---------------------------------------------------------------------------

#: Black to move, not in check, and every move walks into one (LEGACY
#: stalemate; also a LIGUNGI no-legal-move position -- no archer/tactician
#: involved, so rules (2)/(3) do not move it in or out of the terminal set).
STALEMATE_FEN: Final[str] = "8m/9/7DD/7C1/9/9/9/9/M8 -/- b 3 - 1"

#: Two non-adjacent 帥 and nothing else, both hands empty.
INSUFFICIENT_FEN: Final[str] = "m8/9/9/9/9/9/9/9/8M -/- w 3 - 1"

#: A real position from a v1 playout in which a 帥 has been captured.
MARSHAL_CAPTURED_FEN: Final[str] = (
    "1|g:N|2|W:N|Ad1f/7r1/1nd2Adfr/2|c:G|j2K2/6s1D/1w|W:T|6"
    "/2F4J|F:D|/i8/2|S:w||R:M|3C1 -/- b 3 - 164"
)

#: White to move, no legal move under LIGUNGI. Black's tier-2 archer on 5-5
#: reaches White's marshal on 8-3 under LEGACY, but rule (2) blocks it at the
#: 3-tower on 7-3 (White-topped: moving that top piece would unblock the
#: archer, so rule (1) forbids it). Found by search, verified in the test.
BLOCKED_ARCHER_NO_MOVE_FEN: Final[str] = (
    "m8/9/9/9/4|g:a|4/9/6|g:g:G||g:d|1/5|g:d|M2/5|g:j|3 -/- w 3 - 1"
)


# ===========================================================================
# AC1: Oracle position records -- valid_moves() ids == ligungi legal
# ===========================================================================


class TestAC1_ValidMovesMatchesOracle:
    """0 mismatches between ``Game(..., rules=LIGUNGI).valid_moves()`` and
    the oracle's ``ligungi.legal``, over the rules=1 differential's eligible
    set (``rule1_oracle_position_records``) -- EXCLUDING the handful of
    records whose position is already ``is_terminal_nonmate`` (insufficient
    material: a bare marshal has moves under rule (1), but ``Game`` reports
    none there regardless of profile; see the module docstring)."""

    def test_zero_mismatches(self) -> None:
        records = rule1_oracle_position_records()
        assert len(records) > 1000
        checked = 0
        for rec in records:
            board = board_from_fen(rec["komugiFen"])
            if cyengine.is_terminal_nonmate(board, 1):
                continue
            checked += 1
            game = Game(board, rules=RulesProfile.LIGUNGI)
            actual = set(np.flatnonzero(np.asarray(game.valid_moves())).tolist())
            expected = {
                canonical_move_to_action_id(mv) for mv in rec["ligungi"]["legal"]
            }
            assert actual == expected, rec["id"]
        assert checked > 1000


# ===========================================================================
# AC2: Every oracle position record with a ligungi terminal
# ===========================================================================


class TestAC2_OracleTerminalVerdicts:
    """mate -> checkmate/no_legal_move win for the opponent; insufficient ->
    insufficient_material draw; every other record -> win_state all-zero."""

    def test_every_position_record(self) -> None:
        records = all_position_records()
        assert len(records) > 1400  # the public oracle has 1442 records (KOM-1325)
        mate_checked = 0
        insufficient_checked = 0
        none_checked = 0
        stalemate_scoring_checked = 0
        for rec in records:
            board = board_from_fen(rec["komugiFen"])
            game = Game(board, rules=RulesProfile.LIGUNGI)
            win = np.asarray(game.win_state())
            reason = game.termination_reason()
            terminal = rec["ligungi"]["terminal"]

            if terminal is None:
                none_checked += 1
                assert int(win.sum()) == 0, rec["id"]
                continue

            t_reason = terminal["reason"]
            winner = terminal["winner"]
            if t_reason == "mate":
                mate_checked += 1
                if "stalemate_scoring" in rec["classes"]:
                    stalemate_scoring_checked += 1
                # KOM-1147 F3: the label's expectation comes from the
                # independent slow oracle (design D2), not the fast
                # in_check_rules the code under test calls.
                in_check = cyengine.in_check(board, board.turn, cyengine.RULES_LIGUNGI)
                expected_reason = (
                    TERMINATION_CHECKMATE if in_check else TERMINATION_NO_LEGAL_MOVE
                )
                assert reason == expected_reason, rec["id"]
                assert int(win.sum()) == 1, rec["id"]
                expected_idx = 0 if winner == "white" else 1
                assert int(win[expected_idx]) == 1, rec["id"]
            elif t_reason == "insufficient":
                insufficient_checked += 1
                assert reason == TERMINATION_INSUFFICIENT_MATERIAL, rec["id"]
                assert win.tolist() == [0, 0, 1], rec["id"]
            else:
                raise AssertionError(
                    f"{rec['id']}: unexpected ligungi terminal reason {t_reason!r}"
                )

        counts = (mate_checked, insufficient_checked, none_checked)
        assert counts == (25, 4, 1379), counts  # public oracle (KOM-1325: bot-match records dropped)
        # "All 27 stalemate_scoring records are red on main" (design 6.6
        # AC2): pin that this general loop really does exercise all 27, not
        # a subset that happened to pass for an unrelated reason.
        assert stalemate_scoring_checked == 25  # public oracle: 25 stalemate_scoring records (KOM-1325)

    def test_rule2_blocked_archer_is_no_legal_move_not_checkmate(self) -> None:
        """KOM-1147 F3: White to move with no legal move, and the only
        "checker" is Black's tier-2 archer on 5-5 whose reach to White's
        marshal on 8-3 is blocked under rule (2) by the 3-tower on 7-3. The
        LEGACY reach sees a check; LIGUNGI does not, so the label is
        ``no_legal_move`` (still a loss for White) -- red under the reviewer
        mutant M10 (label from the rules=0 reach)."""
        board = board_from_fen(BLOCKED_ARCHER_NO_MOVE_FEN)
        assert board.turn == 0
        assert not _is_draft(board)
        assert not cyengine.is_terminal_nonmate(board, 1)
        assert not cymovegen.has_legal_move(board, cymovegen.RULES_LIGUNGI)
        # Independent: the slow oracle disagrees across the two reaches.
        assert cyengine.in_check(board, 0, cyengine.RULES_LEGACY)
        assert not cyengine.in_check(board, 0, cyengine.RULES_LIGUNGI)
        # The rule-(2) blocker is load-bearing: lowered to two pieces, the
        # archer's reach is open and LIGUNGI sees the check too.
        lowered = board.copy()
        lowered.cells[7 - 1, 3 - 1, 2] = 0
        assert cyengine.in_check(lowered, 0, cyengine.RULES_LIGUNGI)

        game = Game(board, rules=RulesProfile.LIGUNGI)
        assert game.termination_reason() == TERMINATION_NO_LEGAL_MOVE
        assert game.win_state().tolist() == [0, 1, 0]
        assert not np.asarray(game.valid_moves()).any()


# ===========================================================================
# AC3: Rule (5) proof -- the 34 sequence records under BOTH profiles
# ===========================================================================


class TestAC3_RepetitionProofBothProfiles:
    """All 34 ``sequence`` records end at ligungi's terminalPly with
    fourfold_repetition, replayed through a real ``Game`` under both
    ``RulesProfile.LEGACY`` and ``RulesProfile.LIGUNGI`` (design 1.4)."""

    @pytest.mark.parametrize("profile", [RulesProfile.LEGACY, RulesProfile.LIGUNGI])
    def test_sequences_end_at_terminal_ply(self, profile: RulesProfile) -> None:
        records = sequence_records()
        assert len(records) == 34
        for rec in records:
            game = Game(board_from_fen(rec["komugiFen"]), rules=profile)
            moves = rec["moves"]
            terminal_ply = rec["ligungi"]["terminalPly"]
            assert len(moves) == terminal_ply, rec["id"]
            for ply, move in enumerate(moves, start=1):
                action = canonical_move_to_action_id(move)
                mask = np.asarray(game.valid_moves())
                assert mask[action] == 1, (rec["id"], profile, ply)
                game.play_action(action)
                if ply < terminal_ply:
                    assert game.termination_reason() == TERMINATION_NONE, (
                        rec["id"],
                        profile,
                        ply,
                    )
            assert game.repetition_count() == 4, rec["id"]
            assert game.termination_reason() == TERMINATION_FOURFOLD_REPETITION, (
                rec["id"],
                profile,
            )
            assert game.win_state().tolist() == [0, 0, 1], rec["id"]
            # KOM-1147 F2: terminal => empty mask (design 6.6 AC4) at the
            # fourfold ply, under both profiles (reviewer mutant M11).
            assert not np.asarray(game.valid_moves()).any(), (rec["id"], profile)


# ===========================================================================
# AC4: Invariant over corpora + oracle
# ===========================================================================


class TestAC4_NoLegalMoveInvariant:
    """``valid_moves().any() <=> win_state all-zero <=> has_legal_move`` for
    every non-draft corpus/oracle position that is NOT already
    ``is_terminal_nonmate`` (design 1.5: insufficient material always has a
    legal move, so ``has_legal_move`` alone cannot see that draw; see the
    module docstring)."""

    def test_over_corpora_and_oracle(self) -> None:
        fens = _playout_fens() + _non_draft_oracle_fens()
        checked = 0
        for fen in fens:
            board = board_from_fen(fen)
            if _is_draft(board):
                continue
            if cyengine.is_terminal_nonmate(board, 1):
                continue
            checked += 1
            game = Game(board, rules=RulesProfile.LIGUNGI)
            a = bool(np.asarray(game.valid_moves()).any())
            b = not bool(np.asarray(game.win_state()).any())
            c = cymovegen.has_legal_move(board, cymovegen.RULES_LIGUNGI)
            assert a == b == c, fen
        assert checked > 1000


# ===========================================================================
# AC5 + AC6: False-mate rows / play_action validation
# ===========================================================================


def _marshal_capturing_replies(board: Board) -> list[dict[str, Any]]:
    """Pseudo-legal LEGACY replies of the side to move that capture the
    opponent's marshal -- reconstructed from the public board state, the
    same technique ``test_false_mate.py`` uses (``_marshal_captured`` is a
    ``cdef`` with no Python binding)."""
    mover = int(board.turn)
    target_code = make_code(0, 1 - mover)
    before = int((board.cells_arr == target_code).sum())
    replies = []
    for move in cymovegen.generate_all_moves(board):
        child = board.copy()
        cyengine.apply_move(child, move)
        after = int((child.cells_arr == target_code).sum())
        if after < before:
            replies.append(move)
    return replies


class TestAC5AC6_FalseMateClaims:
    """The 41 ``self_exposure_checkmate_claim`` oracle records: the claim id
    is absent from the LIGUNGI mask, LIGUNGI raises on it (state unchanged --
    DEVIATION N1), LEGACY plays it, and the opponent can then capture the
    marshal, which a LIGUNGI game also scores correctly."""

    def test_false_mate_claims(self) -> None:
        records = self_exposure_checkmate_claim_records()
        assert len(records) == 34  # public oracle (KOM-1325: bot-match records dropped)
        for rec in records:
            fen = rec["komugiFen"]
            # The claim: the first LEGACY-legal, LIGUNGI-illegal move at this
            # position (every entry in komugiOnly leaves the mover's own
            # marshal attacked afterward -- that is rule (1)'s exclusion
            # criterion, not specific to whichever entry "looks like" mate).
            claim_str = rec["komugi"]["komugiOnly"][0]
            claim_action = canonical_move_to_action_id(claim_str)
            assert claim_str not in rec["ligungi"]["legal"], rec["id"]

            ligungi_game = Game(board_from_fen(fen), rules=RulesProfile.LIGUNGI)
            mask = np.asarray(ligungi_game.valid_moves())
            assert mask[claim_action] == 0, rec["id"]

            board_before = board_to_fen(_board_of(ligungi_game))
            history_before = list(ligungi_game._history)
            last_action_before = ligungi_game.last_action
            count_before = dict(ligungi_game._key_counts)

            with pytest.raises(ValueError):
                ligungi_game.play_action(claim_action)

            # DEVIATION N1: the refused action leaves everything unchanged.
            assert board_to_fen(_board_of(ligungi_game)) == board_before, rec["id"]
            assert ligungi_game._history == history_before, rec["id"]
            assert ligungi_game.last_action == last_action_before, rec["id"]
            assert ligungi_game._key_counts == count_before, rec["id"]

            # LEGACY plays the same id without complaint (AC6).
            legacy_game = Game(board_from_fen(fen), rules=RulesProfile.LEGACY)
            assert np.asarray(legacy_game.valid_moves())[claim_action] == 1, rec["id"]
            capturer = 1 - _board_of(legacy_game).turn
            legacy_game.play_action(claim_action)

            post_claim_board = _board_of(legacy_game)
            replies = _marshal_capturing_replies(post_claim_board)
            assert replies, rec["id"]
            capture_action = encode_cython_move(replies[0])

            # The exception (design 1.2/D5): capturing the opponent's
            # marshal is legal under LIGUNGI even though it leaves the
            # capturer's own marshal attacked.
            post_claim_ligungi = Game(
                post_claim_board.copy(), rules=RulesProfile.LIGUNGI
            )
            post_mask = np.asarray(post_claim_ligungi.valid_moves())
            assert post_mask[capture_action] == 1, rec["id"]
            post_claim_ligungi.play_action(capture_action)

            assert (
                post_claim_ligungi.termination_reason() == TERMINATION_MARSHAL_CAPTURED
            ), rec["id"]
            win = post_claim_ligungi.win_state()
            assert int(win.sum()) == 1, rec["id"]
            assert int(win[capturer]) == 1, rec["id"]


# ===========================================================================
# AC7: Fixture l (the first-ply exception) at the Game level
# ===========================================================================


class TestAC7_FirstPlayPhasePlyException:
    """l. First play-phase ply: White captures Black's marshal, left attacked
    by draft placements -- legal under LIGUNGI despite leaving White's own
    marshal attacked too (same board as
    ``test_ligungi_filter.TestFixtureL_FirstPlayPhasePly``, rebuilt here to
    exercise it through ``Game``)."""

    def test_white_captures_exposed_black_marshal(self) -> None:
        board = board_from_fen("9/9/9/9/9/9/9/9/9 -/- w 3 - 1")
        board.turn = 0
        _set_tower(board, 7, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(board, 5, 7, [_code(GENERAL_TI, 0)])
        _set_tower(board, 5, 5, [_code(MARSHAL_TI, 1)])

        game = Game(board, rules=RulesProfile.LIGUNGI)
        action = A0_START + sq_index("5-7") * 81 + sq_index("5-5")
        mask = np.asarray(game.valid_moves())
        assert mask[action] == 1

        game.play_action(action)
        assert game.termination_reason() == TERMINATION_MARSHAL_CAPTURED
        assert game.win_state().tolist() == [1, 0, 0]


# ===========================================================================
# AC8: Precedence via hand-built histories
# ===========================================================================


class TestAC8_Precedence:
    """marshal_captured > no-legal-move > fourfold > insufficient (design
    1.5), each pair pinned by a position handed a 4x-repeated history (per
    ply adjudication would have ended the game at the 1st occurrence, so
    these are reachable only through a hand-built history -- the same shape
    ``test_termination_reason.test_checkmate_outranks_a_fourth_occurrence``
    uses for the LEGACY F8 precedence pin)."""

    def test_marshal_captured_outranks_fourfold(self) -> None:
        board = board_from_fen(MARSHAL_CAPTURED_FEN)
        key = cyengine.repetition_key(board)
        game = Game(board, [key] * 4, rules=RulesProfile.LIGUNGI)
        assert game.repetition_count() == 4
        assert game.termination_reason() == TERMINATION_MARSHAL_CAPTURED
        assert int(game.win_state().sum()) == 1
        assert int(game.win_state()[2]) == 0
        # KOM-1147 F2: terminal => empty mask (reviewer mutant M11).
        assert not np.asarray(game.valid_moves()).any()

    def test_turn_cap_outranks_no_legal_move(self) -> None:
        """KOM-1147 F1: the turn cap is the TOP of LIGUNGI precedence (design
        1.5; training keeps MAX_TURNS 512), in BOTH win_state and
        termination_reason -- red under the reviewer mutant M14 (LIGUNGI
        terminals evaluated before the cap)."""
        board = board_from_fen(STALEMATE_FEN)
        assert not cymovegen.has_legal_move(board, cymovegen.RULES_LIGUNGI)
        game = Game(board, rules=RulesProfile.LIGUNGI)
        game._turns = Game.max_turns()
        assert game.win_state().tolist() == [0, 0, 1]
        assert game.termination_reason() == TERMINATION_TURN_CAP

    def test_turn_cap_outranks_the_draft_gate(self) -> None:
        """KOM-1147 F1, draft variant: a capped LIGUNGI game still drafting
        is a turn-cap draw, not ``none``."""
        from komugi.engine.fen import ADVANCED_POSITION

        board = board_from_fen(ADVANCED_POSITION)
        assert _is_draft(board)
        game = Game(board, rules=RulesProfile.LIGUNGI)
        game._turns = Game.max_turns()
        assert game.win_state().tolist() == [0, 0, 1]
        assert game.termination_reason() == TERMINATION_TURN_CAP

    def test_no_legal_move_outranks_fourfold(self) -> None:
        board = board_from_fen(STALEMATE_FEN)
        assert not cymovegen.has_legal_move(board, cymovegen.RULES_LIGUNGI)
        assert not cymovegen.in_check_rules(board, board.turn, cymovegen.RULES_LIGUNGI)
        key = cyengine.repetition_key(board)
        game = Game(board, [key] * 4, rules=RulesProfile.LIGUNGI)
        assert game.repetition_count() == 4
        assert game.termination_reason() == TERMINATION_NO_LEGAL_MOVE
        winner = 1 - board.turn
        assert int(game.win_state()[winner]) == 1

    def test_fourfold_outranks_insufficient(self) -> None:
        board = board_from_fen(INSUFFICIENT_FEN)
        assert cymovegen.has_legal_move(board, cymovegen.RULES_LIGUNGI)
        assert cyengine.is_insufficient_material(board)
        key = cyengine.repetition_key(board)
        game = Game(board, [key] * 4, rules=RulesProfile.LIGUNGI)
        assert game.repetition_count() == 4
        assert game.termination_reason() == TERMINATION_FOURFOLD_REPETITION
        assert game.win_state().tolist() == [0, 0, 1]
        # KOM-1147 F2: terminal => empty mask (reviewer mutant M11).
        assert not np.asarray(game.valid_moves()).any()

    def test_insufficient_material_mask_is_empty(self) -> None:
        """KOM-1147 F2: at a (first-occurrence) insufficient-material
        position rule (1) leaves moves, but LIGUNGI ``valid_moves`` reports
        none -- red under the reviewer mutant M11."""
        board = board_from_fen(INSUFFICIENT_FEN)
        assert cymovegen.has_legal_move(board, cymovegen.RULES_LIGUNGI)
        game = Game(board, rules=RulesProfile.LIGUNGI)
        assert game.termination_reason() == TERMINATION_INSUFFICIENT_MATERIAL
        assert not np.asarray(game.valid_moves()).any()


# ===========================================================================
# AC9: Mirror commutation under LIGUNGI on the corpora
# ===========================================================================


class TestAC9_MirrorCommutation:
    """Mirroring the legal-move mask of a position equals the legal-move
    mask of the mirrored position (and win_state/termination_reason agree),
    over a stride sample of the corpora + oracle (the same "every 7th" style
    KOM-1128's ligungi_ref differential uses)."""

    def test_stride_sample(self) -> None:
        fens = _playout_fens()[::7] + _non_draft_oracle_fens()[::7]
        checked = 0
        for fen in fens:
            board = board_from_fen(fen)
            if _is_draft(board):
                continue
            checked += 1
            game = Game(board, rules=RulesProfile.LIGUNGI)
            mask = np.asarray(game.valid_moves())
            (_identity, _pi), (mirrored_game, mirrored_mask) = game.symmetries(mask)
            actual_mirrored_mask = np.asarray(mirrored_game.valid_moves())
            assert np.array_equal(actual_mirrored_mask, mirrored_mask), fen
            assert np.array_equal(game.win_state(), mirrored_game.win_state()), fen
            assert game.termination_reason() == mirrored_game.termination_reason(), fen
        assert checked > 300


# ===========================================================================
# AC10: clone/symmetries/pickle carry rules; 9-component pickle refused
# ===========================================================================


class TestAC10_RulesCarriedAndCompared:
    def test_clone_carries_rules(self) -> None:
        game = Game(board_from_fen(STALEMATE_FEN), rules=RulesProfile.LIGUNGI)
        clone = game.clone()
        assert clone.rules is RulesProfile.LIGUNGI
        assert clone is not game

    def test_symmetries_carry_rules(self) -> None:
        from komugi.engine.fen import ADVANCED_POSITION

        game = Game(board_from_fen(ADVANCED_POSITION), rules=RulesProfile.LIGUNGI)
        mask = np.asarray(game.valid_moves())
        (identity, _pi1), (mirrored_game, _mirrored_mask) = game.symmetries(mask)
        assert identity.rules is RulesProfile.LIGUNGI
        assert mirrored_game.rules is RulesProfile.LIGUNGI

    def test_pickle_round_trip_carries_rules(self) -> None:
        import pickle

        game = Game(board_from_fen(STALEMATE_FEN), rules=RulesProfile.LIGUNGI)
        revived = pickle.loads(pickle.dumps(game))
        assert revived.rules is RulesProfile.LIGUNGI
        assert revived == game

    def test_eq_distinguishes_rules_profile(self) -> None:
        from komugi.engine.fen import ADVANCED_POSITION

        legacy = Game(board_from_fen(ADVANCED_POSITION), rules=RulesProfile.LEGACY)
        ligungi = Game(board_from_fen(ADVANCED_POSITION), rules=RulesProfile.LIGUNGI)
        assert legacy != ligungi


# ===========================================================================
# AC11: No cross-call state
# ===========================================================================


class TestAC11_NoCrossCallState:
    def test_external_board_mutation_is_reflected(self) -> None:
        from komugi.engine.fen import ADVANCED_POSITION

        game = Game(board_from_fen(ADVANCED_POSITION), rules=RulesProfile.LIGUNGI)
        mask_before = np.asarray(game.valid_moves())
        assert mask_before.sum() > 0

        board = _board_of(game)
        decoded = decode_cython_action(
            int(np.flatnonzero(mask_before)[0]), board, rules=1
        )
        cyengine.apply_move(board, decoded)

        mask_after = np.asarray(game.valid_moves())
        assert not np.array_equal(mask_before, mask_after)

    def test_two_consecutive_calls_are_equal_but_distinct(self) -> None:
        from komugi.engine.fen import ADVANCED_POSITION

        game = Game(board_from_fen(ADVANCED_POSITION), rules=RulesProfile.LIGUNGI)
        mask1 = game.valid_moves()
        mask2 = game.valid_moves()
        assert np.array_equal(mask1, mask2)
        assert mask1 is not mask2

        win1 = game.win_state()
        win2 = game.win_state()
        assert np.array_equal(win1, win2)
        assert win1 is not win2


# ===========================================================================
# AC12: Never calls the LEGACY-only escape-scan predicates
# ===========================================================================


class TestAC12_NeverCallsLegacyPredicates:
    """``Game(rules=LIGUNGI)`` never calls ``cyengine.is_checkmate``,
    ``is_stalemate``, ``is_game_over`` or ``is_draw`` -- monkeypatched to
    raise, replayed over the corpora + oracle (design T2)."""

    def test_monkeypatched_to_raise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _boom(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("a LEGACY-only predicate was called under LIGUNGI")

        for name in ("is_checkmate", "is_stalemate", "is_game_over", "is_draw"):
            monkeypatch.setattr(cyengine, name, _boom)

        fens = _playout_fens() + _non_draft_oracle_fens()
        checked = 0
        for fen in fens:
            board = board_from_fen(fen)
            game = Game(board, rules=RulesProfile.LIGUNGI)
            game.valid_moves()
            game.win_state()
            game.termination_reason()
            checked += 1
        assert checked > 1000


# ===========================================================================
# AC13: LEGACY default is unaffected
# ===========================================================================


class TestAC13_LegacyUnaffected:
    def test_default_is_legacy(self) -> None:
        from komugi.engine.fen import ADVANCED_POSITION

        game = Game(board_from_fen(ADVANCED_POSITION))
        assert game.rules is RulesProfile.LEGACY

    def test_decode_at_rules_legacy_is_byte_identical_to_the_old_call(self) -> None:
        from komugi.engine.fen import ADVANCED_POSITION

        board = board_from_fen(ADVANCED_POSITION)
        game = Game(board, rules=RulesProfile.LEGACY)
        action = int(np.flatnonzero(np.asarray(game.valid_moves()))[0])
        old_style = decode_cython_action(action, board)
        new_style = decode_cython_action(action, board, rules=0)
        assert old_style == new_style

    def test_legacy_decode_matches_the_legacy_mask_over_the_corpus(self) -> None:
        """KOM-1147 F4: over the playout corpus, the default and rules=0
        legal id sets equal the LEGACY ``Game`` mask at every non-terminal
        position, and (on a stride sample) the default decode of every id is
        the very ``generate_all_moves(board)`` record that encodes to it --
        so a default flipped to LIGUNGI in either helper alone goes red."""
        fens = _playout_fens()
        checked = 0
        decoded = 0
        for i, fen in enumerate(fens):
            board = board_from_fen(fen)
            game = Game(board.copy())
            if np.asarray(game.win_state()).any():
                continue
            checked += 1
            mask_ids = set(np.flatnonzero(np.asarray(game.valid_moves())).tolist())
            default_ids = legal_cython_action_ids(board)
            legacy_ids = legal_cython_action_ids(board, rules=0)
            assert default_ids == legacy_ids == mask_ids, fen
            if i % 7:
                continue
            moves = cymovegen.generate_all_moves(board)
            by_id = {encode_cython_move(m): m for m in moves}
            assert set(by_id) == default_ids, fen
            for action, record in by_id.items():
                assert decode_cython_action(action, board) == record, (fen, action)
                decoded += 1
        assert checked > 2000
        assert decoded > 10000


# ===========================================================================
# KOM-1147 F5: is_marshal_captured == the compiled predicate
# ===========================================================================


class TestIsMarshalCapturedMatchesCompiled:
    """``rules.is_marshal_captured`` equals cyengine's cdef
    ``_marshal_captured``, read through ``is_terminal_nonmate(board, 1)`` on
    play-phase boards that are not insufficient material (repetition count 1 rules out
    fourfold, so marshal-captured is the only remaining disjunct)."""

    def test_over_corpora(self) -> None:
        fens = (
            _playout_fens()
            + [r["komugiFen"] for r in all_position_records()]
            + [MARSHAL_CAPTURED_FEN, STALEMATE_FEN]
        )
        outcomes = {True: 0, False: 0}
        for fen in fens:
            board = board_from_fen(fen)
            # is_terminal_nonmate is False throughout the draft; Game never
            # asks is_marshal_captured there either (win_state's draft gate).
            if _is_draft(board) or cyengine.is_insufficient_material(board):
                continue
            captured = is_marshal_captured(board)
            assert captured == cyengine.is_terminal_nonmate(board, 1), fen
            outcomes[captured] += 1
        assert outcomes[False] > 2000
        assert outcomes[True] > 0
