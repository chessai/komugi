"""KOM-1355 Unit 1: the Python reference, the rules profile threaded through solve_tsume /
CyTsumeProblem, and the D4 own-mate witness (tsume_check.py). Literal fixtures and expected
values are contract text, copied from the design (docs/design/kom1355-drop-mate-defence.md,
sections 3, 4, 8, 9) and the review-5 amendments (docs/reviews/kom1355-design-review-5.md).

No test here sets ``GUNGI_MODE``: positions are built with ``board_from_fen``, never the game
layer that reads it at import time.
"""

from __future__ import annotations

import pytest

from komugi.engine import cyengine, cymovegen
from komugi.engine.action_encoding import encode_cython_move
from komugi.engine.cyboard import Board, board_from_fen
from komugi.search.tsume import CyTsumeProblem, TsumeTable, solve_tsume
from komugi.search.tsume_check import own_mate_witness, verify_opponent_mate

RULES_LEGACY = cymovegen.RULES_LEGACY
RULES_LIGUNGI = cymovegen.RULES_LIGUNGI

# Section 8 fixtures, copied verbatim (FEN only; the prose is the design's).
F_MOTIF = "7|G:D|M/7|G:D|1/8W/6|d:g|2/9/9/9/9/m8 -/d1 b 3 - 40"
F3 = "9/9/9/9/9/9/1w7/1|G:D|7/M|G:D|6m -/j1 b 0 - 20"
F4 = "7|G:D|M/7|G:D|1/7|d:s|1/9/9/9/9/9/m8 -/f1 b 3 - 40"
F5 = "7|G:D|M/7|G:D|1/9/9/9/9/9/9/m8 -/j1 b 3 - 40"
F6 = "6j1M/6jj1/9/8w/9/9/9/m8/D8 -/- b 0 - 40"
F8 = "M|G:D|7/1|G:D|7/9/9/9/9/9/9/8m -/j1 b 3 - 40"
F9 = "8M/9/9/9/4|d:a|4/9/2|D:D:D|6/3m1I3/1d7 J1/- w 3 - 40"
F9B = "8M/9/9/9/4|d:a|4/9/2|D:D:D|2S3/3m1I3/1d7 J1/- w 3 - 40"
F10 = "M|G:D|7/1|G:D|7/W8/2|d:g|6/5F3/9/9/9/8m -/d1 b 3 - 40"
F11 = "8M/9/9/9/5f3/2|D:G|6/w8/1|g:d|7/m|g:d|7 D1/- w 3 - 41"
F12 = "M8/9/9/9/3f5/6|D:G|2/8w/7|g:d|1/7|g:d|m D1/- w 3 - 41"
R_MOTIF = "7|G:D|M/7|G:D|1/8W/6|d:g|2/9/3F5/9/9/m8 -/d1 w 3 - 40"

# Section 8's motif lines, pairwise distinct, unchanged between rules profiles (U1).
F_MOTIF_LINE = ("新兵(2-1-1)", "侍(3-1-1)(2-1-2)付", "大(4-3-2)(2-1-3)付")
F10_LINE = ("新兵(2-9-1)", "侍(3-9-1)(2-9-2)付", "大(4-7-2)(2-9-3)付")
F11_LINE = ("新兵(8-9-1)", "侍(7-9-1)(8-9-2)付", "大(6-7-2)(8-9-3)付")
F12_LINE = ("新兵(8-1-1)", "侍(7-1-1)(8-1-2)付", "大(6-3-2)(8-1-3)付")

# The real rules-threaded divergence (R10): F9's ligungi line.
F9_LIGUNGI_LINE = ("新小(8-7-1)", "帥(8-6-1)(9-6-1)", "小(8-7-1)(9-7-1)")

# S15: F9B's rules-1 line.
F9B_LIGUNGI_LINE = ("新小(8-7-1)",)


def test_f9_ligungi_divergence() -> None:
    legacy = solve_tsume(F9, 3)
    assert legacy.verdict == "NO_MATE"
    assert legacy.nodes == 78

    ligungi = solve_tsume(F9, 3, rules=RULES_LIGUNGI)
    assert ligungi.verdict == "MATE"
    assert ligungi.nodes == 65
    assert ligungi.line == F9_LIGUNGI_LINE


@pytest.mark.parametrize("rules", [RULES_LEGACY, RULES_LIGUNGI])
@pytest.mark.parametrize(
    ("fen", "line"),
    [
        (F_MOTIF, F_MOTIF_LINE),
        (F10, F10_LINE),
        (F11, F11_LINE),
        (F12, F12_LINE),
    ],
)
def test_motif_fixtures_mate_both_profiles(
    fen: str, line: tuple[str, ...], rules: int
) -> None:
    result = solve_tsume(fen, 3, rules=rules)
    assert result.verdict == "MATE"
    assert result.nodes == 16
    assert result.line == line


def test_motif_fixtures_four_lines_pairwise_distinct() -> None:
    assert len({F_MOTIF_LINE, F10_LINE, F11_LINE, F12_LINE}) == 4


@pytest.mark.parametrize("rules", [RULES_LEGACY, RULES_LIGUNGI])
@pytest.mark.parametrize(
    ("fen", "line"),
    [
        (F_MOTIF, F_MOTIF_LINE),
        (F10, F10_LINE),
        (F11, F11_LINE),
        (F12, F12_LINE),
    ],
)
def test_verify_opponent_mate_motif_both_profiles(
    fen: str, line: tuple[str, ...], rules: int
) -> None:
    result = verify_opponent_mate(board_from_fen(fen), rules, 500)
    assert result.verdict == "MATE"
    assert result.nodes == 16
    assert result.line == line


@pytest.mark.parametrize("rules", [RULES_LEGACY, RULES_LIGUNGI])
@pytest.mark.parametrize("fen", [F4, F5, F6, F8])
def test_f4_f5_f6_f8_no_mate_both_profiles(fen: str, rules: int) -> None:
    result = verify_opponent_mate(board_from_fen(fen), rules, 500)
    assert result.verdict == "NO_MATE"


def test_verify_opponent_mate_raises_defender_in_check() -> None:
    """R-MOTIF's 665 child (帥(1-1-1)(2-1-1)): the defender is already in check
    at the solve root -- the same guard ``solve_tsume`` applies at its own
    root (V3)."""
    root = board_from_fen(R_MOTIF)
    candidates = [
        move
        for move in cymovegen.generate_all_moves(root, RULES_LEGACY)
        if int(encode_cython_move(move)) == 665
    ]
    assert len(candidates) == 1
    move = candidates[0]
    assert str(move["san"]) == "帥(1-1-1)(2-1-1)"
    child = root.copy()
    cyengine.apply_move(child, move)

    with pytest.raises(
        ValueError, match=r"not a tsume position \(the defender is already in check\)"
    ):
        verify_opponent_mate(child, RULES_LEGACY, 500)


def test_verify_checkmate_rules1_no_raise() -> None:
    ligungi = solve_tsume(F9B, 3, rules=RULES_LIGUNGI, verify_checkmate=True)
    assert ligungi.verdict == "MATE"
    assert ligungi.nodes == 52
    assert ligungi.line == F9B_LIGUNGI_LINE

    legacy = solve_tsume(F9B, 3)
    assert legacy.verdict == "NO_MATE"
    assert legacy.nodes == 98


def test_own_mate_witness_f_motif() -> None:
    assert own_mate_witness(board_from_fen(F_MOTIF), RULES_LIGUNGI, 500) == (34280, 13)


def test_own_mate_witness_f_motif_legacy() -> None:
    assert own_mate_witness(board_from_fen(F_MOTIF), RULES_LEGACY, 500) == (34280, 13)


@pytest.mark.parametrize("rules", [RULES_LEGACY, RULES_LIGUNGI])
def test_verify_opponent_mate_options(rules: int) -> None:
    f3_line = ("新小(8-9-1)",)

    mp1 = verify_opponent_mate(board_from_fen(F3), rules, 500, max_plies=1)
    assert (mp1.verdict, mp1.nodes, mp1.line) == ("MATE", 6, f3_line)

    mp3 = verify_opponent_mate(board_from_fen(F3), rules, 500)
    assert (mp3.verdict, mp3.nodes, mp3.line) == ("MATE", 14, f3_line)

    motif_proof_only = verify_opponent_mate(
        board_from_fen(F_MOTIF), rules, 500, with_line=False
    )
    assert (motif_proof_only.verdict, motif_proof_only.nodes, motif_proof_only.line) == (
        "MATE",
        8,
        (),
    )

    if rules == RULES_LIGUNGI:
        f9_proof_only = verify_opponent_mate(
            board_from_fen(F9), rules, 500, with_line=False
        )
        assert (f9_proof_only.verdict, f9_proof_only.nodes, f9_proof_only.line) == (
            "MATE",
            21,
            (),
        )

        f9_with_line = verify_opponent_mate(board_from_fen(F9), rules, 500)
        assert f9_with_line.verdict == "MATE"
        assert f9_with_line.nodes == 65


# --- KOM-1380: the KOM-1367 review's proposed tests (docs/reviews/kom1367-impl-review.md), verbatim ---
# Constructed (review): black is in check under the LEGACY attack set only (tier-2 archer, height-3 tower off-path).
W6_ROOT = "9/2m6/2|d:d:d|6/9/4|D:A|4/9/9/9/8M -/- w 3 - 40"
# Constructed (review): F2 with black's marshal beside the drop square; 帥(3-1-1)(2-1-1) (2123) checks but hangs it.
ENDER_TRAP = "7|G:D|M/7|G:D|1/7|d:s|m/9/9/9/9/9/9 -/j1 b 3 - 40"
# Review 5 W1's row: s2p30's rules-0 child after 新小(4-8-2)付 (33319).
W1_ROW = ("|a:n|s4j1c/jw|r:w|1|k:m|1|f:f|2/2|r:i|4d|g:a|/1|N:J|t2d3/5J3/4|W:M|1A2/2N3I2/W|F:S|2|K:S|1N2/"
          "A|R:C:G|1F2R2 D4T1/n2s1d2 b 3 - 31")
# Constructed (review): rules-1 stalemate after any quiet white move (black: no rule-1 move, legacy-only check).
ALL_MODE_PARENT = "m8/|d:d:S|8/9/2|D:A|6/9/9/9/9/7M1 -/- w 3 - 40"


def _child(fen: str, rules: int, action: int) -> Board:
    root = board_from_fen(fen)
    moves = [m for m in cymovegen.generate_all_moves(root, rules) if int(encode_cython_move(m)) == action]
    assert len(moves) == 1
    child = root.copy()
    cyengine.apply_move(child, moves[0])
    return child


def _r(result: object) -> tuple[object, ...]:
    return (result.verdict, result.nodes, result.line)  # type: ignore[attr-defined]


def test_leaf_resolves_f9_legacy_in_58() -> None:  # kills M04, M31, M32 (full expansion gives 78)
    assert _r(verify_opponent_mate(board_from_fen(F9), RULES_LEGACY, 500)) == ("NO_MATE", 58, ())
    assert _r(verify_opponent_mate(board_from_fen(F9), RULES_LEGACY, 500, with_line=False)) == ("NO_MATE", 58, ())


def test_leaf_rules1_predicate_f9b_at_one_ply() -> None:  # kills M30 (legacy is_checkmate leaf: NO_MATE 11)
    assert _r(verify_opponent_mate(board_from_fen(F9B), RULES_LIGUNGI, 500, max_plies=1)) == ("MATE", 20, ("新小(8-7-1)",))
    assert _r(verify_opponent_mate(board_from_fen(F9B), RULES_LIGUNGI, 500, max_plies=1, with_line=False)) == ("MATE", 10, ())


def test_w6_guard_is_the_profile_in_check() -> None:  # kills M08 (verify) and M09 (solve_tsume)
    board = board_from_fen(W6_ROOT)
    assert cyengine.in_check(board, 1, RULES_LEGACY) and not cyengine.in_check(board, 1, RULES_LIGUNGI)
    with pytest.raises(ValueError, match=r"the defender is already in check"):
        verify_opponent_mate(board_from_fen(W6_ROOT), RULES_LEGACY, 500)
    assert _r(verify_opponent_mate(board_from_fen(W6_ROOT), RULES_LIGUNGI, 500)) == ("NO_MATE", 1, ())
    with pytest.raises(ValueError, match=r"the defender is already in check"):
        solve_tsume(W6_ROOT, 3)
    assert _r(solve_tsume(W6_ROOT, 3, rules=RULES_LIGUNGI)) == ("NO_MATE", 1, ())


def test_own_mate_witness_ender_reply_fails_the_candidate() -> None:  # kills M12 (returns 2123, which hangs the marshal)
    assert own_mate_witness(board_from_fen(ENDER_TRAP), RULES_LEGACY, 500) == (33308, 3)
    assert own_mate_witness(board_from_fen(ENDER_TRAP), RULES_LIGUNGI, 500) == (33308, 2)


@pytest.mark.parametrize("rules", [RULES_LEGACY, RULES_LIGUNGI])
def test_own_mate_witness_replies_solved_at_one_ply(rules: int) -> None:  # kills M11 (max_plies=3 per reply: 18)
    assert own_mate_witness(board_from_fen(F3), rules, 500) == (33354, 11)


def test_own_mate_witness_lowest_passing_action_id() -> None:  # kills M13 (generation order: (17288, 2))
    assert own_mate_witness(_child(R_MOTIF, RULES_LEGACY, 2141), RULES_LEGACY, 500) == (2708, 3)


@pytest.mark.parametrize("rules", [RULES_LEGACY, RULES_LIGUNGI])
def test_own_mate_witness_shares_one_budget(rules: int) -> None:  # kills M28 (budget 12 -> (34280, 13))
    assert own_mate_witness(board_from_fen(F_MOTIF), rules, 12) == (None, 12)
    assert own_mate_witness(board_from_fen(F_MOTIF), rules, 13) == (34280, 13)


def test_shared_table_is_partitioned_by_rules() -> None:  # kills M18 (rules byte dropped from the digest)
    table = TsumeTable()
    assert _r(solve_tsume(F9, 3, table=table)) == ("NO_MATE", 78, ())
    assert _r(solve_tsume(F9, 3, rules=RULES_LIGUNGI, table=table)) == (
        "MATE", 65, ("新小(8-7-1)", "帥(8-6-1)(9-6-1)", "小(8-7-1)(9-7-1)"))
    other = TsumeTable()
    assert solve_tsume(F9, 3, rules=RULES_LIGUNGI, table=other).verdict == "MATE"
    assert _r(solve_tsume(F9, 3, table=other)) == ("NO_MATE", 78, ())


def test_rules0_reply_order_is_tsume_py_in_place() -> None:  # kills M15 (enders-last split under rules 0: 17)
    assert _r(verify_opponent_mate(board_from_fen(W1_ROW), RULES_LEGACY, 500)) == ("NO_MATE", 12, ())


def test_rules1_oracle_is_consulted() -> None:  # kills M29 (rules-1 verify_checkmate never runs)
    calls: list[int] = []

    class Spy(CyTsumeProblem):
        def _assert_checkmate_agreement(self, node: Board, replies: int) -> None:
            calls.append(replies)
            super()._assert_checkmate_agreement(node, replies)

    after_drop = _child(F9B, RULES_LIGUNGI, next(
        int(encode_cython_move(m)) for m in cymovegen.generate_all_moves(board_from_fen(F9B), RULES_LIGUNGI)
        if str(m["san"]) == "新小(8-7-1)"))
    problem = Spy(board_from_fen(F9B), rules=RULES_LIGUNGI, verify_checkmate=True)
    assert problem.children(after_drop) == ()
    assert calls == [0]


def test_all_mode_rules1_stalemate_is_not_mate() -> None:  # red on the branch (terminal() reads legacy in-check)
    assert _r(solve_tsume(ALL_MODE_PARENT, 1, 20000, rules=RULES_LIGUNGI, attacker_moves="all")) == ("NO_MATE", 14, ())


@pytest.mark.parametrize("rules", [RULES_LEGACY, RULES_LIGUNGI])
def test_verify_opponent_mate_refuses_draft_and_missing_marshal(rules: int) -> None:  # kills M19, M20
    drafting = board_from_fen(F_MOTIF)
    drafting.draft_w = 1
    with pytest.raises(ValueError, match=r"not a tsume position \(the position is still in the draft\)"):
        verify_opponent_mate(drafting, rules, 500)
    with pytest.raises(ValueError, match=r"not a tsume position \(a marshal is off the board\)"):
        verify_opponent_mate(board_from_fen("9/4g4/9/9/9/9/9/9/M3G4 -/- w 3 - 1"), rules, 500)
