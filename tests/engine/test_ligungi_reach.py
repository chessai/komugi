"""Ligungi rule-(1) filter primitives (KOM-1127, unit U3a).

docs/design/training-rules-ligungi.md section 4: ``_ray_reaches``, the fast
in-check ``in_check_rules``, the per-position filter context (P_K, C, R of
section 4.2) and the test hooks. This unit does NOT wire any filter into
``generate_all_moves``/``fill_legal_mask`` (that is KOM-1128, U3b) — only the
primitives are exercised here.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from conftest import load_golden
from ligungi_fixture import (
    oracle_play_positions,
    play_phase_positions,
    targeted_archer_records,
    targeted_betrayal_records,
)

from komugi.engine import cyengine
from komugi.engine.cyboard import PIECE_TYPES, Board, board_from_fen
from komugi.engine.cymovegen import (
    RULES_LEGACY,
    RULES_LIGUNGI,
    RULES_LIGUNGI_PSEUDO,
    _debug_context,
    _debug_ray_reaches,
    _debug_reach_list,
    _debug_set_checker_cap,
    in_check_rules,
)
from komugi.engine.move_gen import dirs as _MOVEGEN_DIRS
from komugi.engine.move_gen import piece_probes as _MOVEGEN_PROBES

ALL_RULES = (RULES_LEGACY, RULES_LIGUNGI, RULES_LIGUNGI_PSEUDO)

MARSHAL_TI = 0
GENERAL_TI = 1
SOLDIER_TI = 9
CANNON_TI = 10
ARCHER_TI = 11
MUSKETEER_TI = 12


def _code(type_index: int, color: int) -> int:
    return type_index * 2 + color + 1


def _empty_board(mode: int = 3, turn: int = 0) -> Board:
    b = board_from_fen(f"9/9/9/9/9/9/9/9/9 -/- w {mode} - 1")
    b.turn = turn
    return b


def _set_tower(b: Board, rank: int, file: int, codes: list[int]) -> None:
    """Place *codes* (bottom to top) in the tower at 1-based (rank, file)."""
    r, f = rank - 1, file - 1
    for t in range(3):
        b.cells[r, f, t] = 0
    for t, code in enumerate(codes):
        b.cells[r, f, t] = code


def _find_marshal(b: Board, color: int) -> tuple[int, int] | None:
    """Independently locate *color*'s top marshal (test-side, not reused
    from the implementation under test)."""
    for r in range(9):
        for f in range(9):
            h = 0
            for t in range(3):
                if b.cells[r, f, t] != 0:
                    h = t + 1
            if h == 0:
                continue
            top = int(b.cells[r, f, h - 1])
            ti = (top - 1) >> 1
            col = (top - 1) & 1
            if ti == MARSHAL_TI and col == color:
                return (r + 1, f + 1)
    return None


def _has_any_marshal(b: Board, color: int) -> bool:
    """Whether *color* has a marshal anywhere on the board, buried or not
    (distinguishes "no marshal at all" -- no filter applies, F4 -- from
    "marshal exists but buried" -- P0 raises)."""
    for r in range(9):
        for f in range(9):
            for t in range(3):
                code = int(b.cells[r, f, t])
                if code == 0:
                    continue
                ti = (code - 1) >> 1
                col = (code - 1) & 1
                if ti == MARSHAL_TI and col == color:
                    return True
    return False


def _all_tops(b: Board) -> list[tuple[int, int]]:
    """Every occupied square's 1-based (rank, file)."""
    out = []
    for r in range(9):
        for f in range(9):
            if b.cells[r, f, 0] or b.cells[r, f, 1] or b.cells[r, f, 2]:
                out.append((r + 1, f + 1))
    return out


def _top_and_tier(b: Board, rank: int, file: int) -> tuple[int, int]:
    """(top piece code, tower height) at 1-based (rank, file); (0, 0) if empty."""
    r, f = rank - 1, file - 1
    code = 0
    tier = 0
    for t in range(3):
        v = int(b.cells[r, f, t])
        if v:
            tier = t + 1
            code = v
    return code, tier


def _direction_admits_py(sy: int, sx: int, dy: int, dx: int, length: int,
                          tr: int, tf: int) -> bool:
    y, x, steps = sy, sx, 0
    while steps < length:
        if y < 1 or y > 9 or x < 1 or x > 9:
            return False
        if y == tr and x == tf:
            return True
        y += dy
        x += dx
        steps += 1
    return False


def _walk_readset_py(
    b: Board, dy: int, dx: int, sy: int, sx: int, py: int, px: int,
    ti: int, color: int, tier: int, length: int, rules: int, tr: int, tf: int,
) -> tuple[bool, set[tuple[int, int]]]:
    """Independent (Python, ``move_gen.piece_probes``-table-based) walk of
    ONE direction, re-derived from design 4.1's readset definition rather
    than reused from ``cymovegen._walk_reaches`` — the twin this feeds
    exists to catch a Cython readset-recording regression (e.g. a dropped
    LIGUNGI extra-square record), not to re-validate the walk geometry
    itself (that is the ``_debug_reach_list`` twin).
    """
    readset: set[tuple[int, int]] = set()

    if ti == ARCHER_TI and abs(dy) == 1 and abs(dx) == 1:
        wing_rank, wing_file = py + dy, px + dx
        if 1 <= wing_rank <= 9 and 1 <= wing_file <= 9:
            readset.add((wing_rank, wing_file))
            wing_code, wing_tier = _top_and_tier(b, wing_rank, wing_file)
            if wing_code != 0 and wing_tier > tier:
                return False, readset

    rx, ry = sx, sy
    while rx != px or ry != py:
        rx -= dx
        ry -= dy
        if not (1 <= ry <= 9 and 1 <= rx <= 9):
            break
        readset.add((ry, rx))
        code, rtier = _top_and_tier(b, ry, rx)
        if code != 0 and rtier > tier:
            return False, readset
        side = -1 if color == 1 else 1
        if 1 <= ry + side <= 9 and 1 <= rx <= 9 and ry + side == py and rx == px:
            break

    fx, fy, step = sx, sy, 0
    while step < length:
        if fx < 1 or fx > 9 or fy < 1 or fy > 9:
            break

        if (rules != RULES_LEGACY and ti == ARCHER_TI
                and abs(dy) == 1 and abs(dx) == 1 and step >= 1):
            diag_blocked = False
            for m in range(2, step + 2):
                chk_y, chk_x = py + m * dy, px + m * dx
                if 1 <= chk_y <= 9 and 1 <= chk_x <= 9:
                    readset.add((chk_y, chk_x))
                    _, chk_tier = _top_and_tier(b, chk_y, chk_x)
                    if chk_tier > tier:
                        diag_blocked = True
                        break
            if diag_blocked:
                break

        code, ftier = _top_and_tier(b, fy, fx)
        readset.add((fy, fx))
        if code != 0 and ftier > tier:
            break

        if fy == tr and fx == tf:
            return True, readset

        if code != 0:
            if ti not in (CANNON_TI, MUSKETEER_TI, ARCHER_TI):
                break
            moving_forward = (dy < 0) if color == 0 else (dy > 0)
            if not moving_forward:
                break

        fx += dx
        fy += dy
        step += 1

    return False, readset


def _geom_readset(
    b: Board, pr: int, pf: int, tr: int, tf: int, rules: int,
) -> tuple[bool, frozenset[tuple[int, int]]]:
    """Independent (Python) twin of ``_ray_reaches``' readset, built from
    ``move_gen.piece_probes``/``dirs`` (a separate module, a separate
    language, predates this unit) rather than cymovegen's own tables.
    """
    top_code, tier = _top_and_tier(b, pr, pf)
    if top_code == 0:
        return False, frozenset()
    ti = (top_code - 1) >> 1
    color = (top_code - 1) & 1
    kanji = PIECE_TYPES[ti]
    probes = _MOVEGEN_PROBES[kanji]

    for i in range(8):
        dy, dx = _MOVEGEN_DIRS[i]
        entry = probes[i]
        if entry == 0:
            continue
        if entry is math.inf:
            pval, pcarry = 99, 1
        elif isinstance(entry, list):
            pval, pcarry = entry[0], entry[1]
        else:
            pval, pcarry = entry, 1
        if color == 1:
            dy, dx = -dy, -dx

        if pval == 99:
            sy, sx, length = pr + dy, pf + dx, 99
        else:
            sy, sx, length = pr + pval * dy, pf + dx, tier + pcarry - 1

        if not _direction_admits_py(sy, sx, dy, dx, length, tr, tf):
            continue

        reaches, extra = _walk_readset_py(
            b, dy, dx, sy, sx, pr, pf, ti, color, tier, length, rules, tr, tf
        )
        extra.add((pr, pf))
        extra.add((tr, tf))
        return reaches, frozenset(extra)

    return False, frozenset({(pr, pf), (tr, tf)})


# ---------------------------------------------------------------------------
# Corpora (mirrors ligungi_fixture / test_ligungi_archer conventions)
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


def _all_corpus_fens() -> list[str]:
    """Every FEN across playouts_*, playouts_betray, the oracle fixture's
    play-phase positions and rules_c_sample — the corpora named by 4.3."""
    fens = list(_playout_fens())
    fens += _betray_fens()
    fens += [r["fen"] for r in oracle_play_positions()]
    fens += [r["fen"] for r in play_phase_positions()]
    return fens


# ---------------------------------------------------------------------------
# 1. _ray_reaches twins: hand-built geometry (exact readset == path)
# ---------------------------------------------------------------------------


class TestRayReachesHandBuilt:
    """Exact readset checks (L1 "the readset ... is that direction's fixed
    geometric path") for one example each of a slider, a short-range leaper
    and an archer's diagonal wing-gated leap.
    """

    def test_slider_general_horizontal(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(GENERAL_TI, 0)])
        _set_tower(b, 5, 9, [_code(MARSHAL_TI, 1)])
        reaches, readset = _debug_ray_reaches(b, 5, 5, 5, 9, RULES_LEGACY)
        assert reaches
        assert readset == frozenset(
            {(5, 5), (5, 6), (5, 7), (5, 8), (5, 9)}
        )

    def test_slider_blocked_by_taller_piece(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(GENERAL_TI, 0)])
        _set_tower(b, 5, 7, [_code(SOLDIER_TI, 0), _code(SOLDIER_TI, 1)])
        _set_tower(b, 5, 9, [_code(MARSHAL_TI, 1)])
        reaches, readset = _debug_ray_reaches(b, 5, 5, 5, 9, RULES_LEGACY)
        assert not reaches
        # The walk reads up to and including the blocker, then stops.
        assert readset == frozenset({(5, 5), (5, 9), (5, 6), (5, 7)})

    def test_leaper_soldier_forward_step(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(SOLDIER_TI, 0)])
        _set_tower(b, 4, 5, [_code(MARSHAL_TI, 1)])
        reaches, readset = _debug_ray_reaches(b, 5, 5, 4, 5, RULES_LEGACY)
        assert reaches
        assert readset == frozenset({(5, 5), (4, 5)})

    def test_archer_wing_gated_diagonal(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(ARCHER_TI, 0)])
        _set_tower(b, 3, 6, [_code(MARSHAL_TI, 1)])
        reaches, readset = _debug_ray_reaches(b, 5, 5, 3, 6, RULES_LEGACY)
        assert reaches
        assert readset == frozenset({(5, 5), (3, 6), (4, 6), (4, 5)})

    def test_archer_wing_blocks(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(ARCHER_TI, 0)])
        _set_tower(b, 4, 6, [_code(SOLDIER_TI, 0), _code(SOLDIER_TI, 1)])
        _set_tower(b, 3, 6, [_code(MARSHAL_TI, 1)])
        reaches, _readset = _debug_ray_reaches(b, 5, 5, 3, 6, RULES_LEGACY)
        assert not reaches

    def test_empty_origin_square_never_reaches(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 1)])
        reaches, readset = _debug_ray_reaches(b, 1, 1, 5, 5, RULES_LEGACY)
        assert not reaches
        assert readset == frozenset()

    @pytest.mark.parametrize(
        "rules,extra",
        [(RULES_LEGACY, set()), (RULES_LIGUNGI, {(3, 7)})],
    )
    def test_archer_tier2_leap_readset(
        self, rules: int, extra: set[tuple[int, int]]
    ) -> None:
        """F3: the LIGUNGI rule-(2) diagonal-leap extra square (3,7) must be
        in the readset, not just checked for blocking — mutant M2 (dropping
        that ``readset_out.add``) must go red here.
        """
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(SOLDIER_TI, 0), _code(ARCHER_TI, 0)])
        _set_tower(b, 2, 7, [_code(MARSHAL_TI, 1)])
        reaches, rs = _debug_ray_reaches(b, 5, 5, 2, 7, rules)
        assert reaches
        assert rs == frozenset({(5, 5), (2, 7), (4, 6), (4, 5), (3, 6)} | extra)


# ---------------------------------------------------------------------------
# 2. _ray_reaches twin over the corpora: reaches <=> t in the A1 list;
#    readset of a reaching walk == the geometric path (F3)
# ---------------------------------------------------------------------------


class TestRayReachesCorpusTwin:
    @pytest.mark.parametrize("rules", ALL_RULES)
    def test_targeted_archer_records(self, rules: int) -> None:
        for rec in targeted_archer_records():
            self._check_position(rec["komugiFen"], rules)

    @pytest.mark.parametrize("rules", ALL_RULES)
    def test_targeted_betrayal_records(self, rules: int) -> None:
        for rec in targeted_betrayal_records():
            self._check_position(rec["komugiFen"], rules)

    @pytest.mark.parametrize("rules", ALL_RULES)
    def test_full_corpus(self, rules: int) -> None:
        # F2: every corpus position, no stride sample (full run costs well
        # under a minute per rules value).
        for fen in _all_corpus_fens():
            self._check_position(fen, rules)

    @staticmethod
    def _check_position(fen: str, rules: int) -> None:
        b = board_from_fen(fen)
        for pr, pf in _all_tops(b):
            reach_list = set(_debug_reach_list(b, pr, pf, rules))
            for tr in range(1, 10):
                for tf in range(1, 10):
                    reaches, readset = _debug_ray_reaches(b, pr, pf, tr, tf, rules)
                    expected = (tr, tf) in reach_list
                    assert reaches == expected, (fen, pr, pf, tr, tf, rules)
                    if reaches:
                        assert (pr, pf) in readset
                        assert (tr, tf) in readset
                        # F3: the readset of a reaching walk must equal the
                        # geometric path (L1), checked against an
                        # independent (move_gen.py-table-based) oracle.
                        _, geom = _geom_readset(b, pr, pf, tr, tf, rules)
                        assert readset == geom, (fen, pr, pf, tr, tf, rules)


# ---------------------------------------------------------------------------
# 3. in_check_rules == cyengine.in_check, over the FULL corpus
# ---------------------------------------------------------------------------


class TestInCheckRulesTwin:
    @pytest.mark.parametrize("rules", ALL_RULES)
    def test_targeted_archer_records(self, rules: int) -> None:
        for rec in targeted_archer_records():
            self._check(rec["komugiFen"], rules)

    @pytest.mark.parametrize("rules", ALL_RULES)
    def test_targeted_betrayal_records(self, rules: int) -> None:
        for rec in targeted_betrayal_records():
            self._check(rec["komugiFen"], rules)

    @pytest.mark.parametrize("rules", ALL_RULES)
    def test_full_corpus(self, rules: int) -> None:
        for fen in _all_corpus_fens():
            self._check(fen, rules)

    @staticmethod
    def _check(fen: str, rules: int) -> None:
        b = board_from_fen(fen)
        for color in (0, 1):
            fast = in_check_rules(b, color, rules)
            slow = cyengine.in_check(b, color, rules)
            assert fast == slow, (fen, color, rules)


# ---------------------------------------------------------------------------
# 4. in_check_rules input validation
# ---------------------------------------------------------------------------


class TestInCheckRulesValidation:
    @pytest.mark.parametrize("bad_rules", [-1, 3, 100])
    def test_rejects_unknown_rules(self, bad_rules: int) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 1, 1, [_code(MARSHAL_TI, 1)])
        with pytest.raises(ValueError):
            in_check_rules(b, 0, bad_rules)


# ---------------------------------------------------------------------------
# 5. P0: buried marshal raises under LIGUNGI/LIGUNGI_PSEUDO, not LEGACY
# ---------------------------------------------------------------------------


class TestP0BuriedMarshal:
    def _buried_board(self) -> Board:
        b = _empty_board()
        # White marshal buried under a soldier -- P0 violation.
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0), _code(SOLDIER_TI, 0)])
        _set_tower(b, 1, 1, [_code(MARSHAL_TI, 1)])
        return b

    @pytest.mark.parametrize("rules", [RULES_LIGUNGI, RULES_LIGUNGI_PSEUDO])
    def test_in_check_rules_raises(self, rules: int) -> None:
        b = self._buried_board()
        with pytest.raises(ValueError, match="buried marshal"):
            in_check_rules(b, 0, rules)

    def test_in_check_rules_legacy_does_not_raise(self) -> None:
        b = self._buried_board()
        # LEGACY is unchanged: same top-only blind spot as every oracle.
        in_check_rules(b, 0, RULES_LEGACY)

    def test_debug_context_raises_on_buried(self) -> None:
        b = self._buried_board()
        b.turn = 0
        with pytest.raises(ValueError, match="buried marshal"):
            _debug_context(b)

    def test_buried_enemy_marshal_also_raises(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 1, 1, [_code(MARSHAL_TI, 1), _code(SOLDIER_TI, 1)])
        with pytest.raises(ValueError, match="buried marshal"):
            in_check_rules(b, 0, RULES_LIGUNGI)


# ---------------------------------------------------------------------------
# 6. _debug_context: P_K / C / R consistency with the twins
# ---------------------------------------------------------------------------


class TestDebugContextConsistency:
    def _check_consistency(self, fen: str) -> None:
        b = board_from_fen(fen)
        color = b.turn
        kr_kf = _find_marshal(b, color)
        if kr_kf is None:
            if _has_any_marshal(b, color):
                # Own marshal exists but is buried: P0 raises.
                with pytest.raises(ValueError, match="buried marshal"):
                    _debug_context(b)
            else:
                # F4 / design 4.2 step 1: no marshal at all for the side to
                # move (marshal-captured) -> no filter applies, and
                # _build_filter_context does NOT raise.
                P_K, C, R, _counters = _debug_context(b)
                assert P_K == [] and C == [] and R == frozenset(), (
                    fen, "no-marshal position must get the empty no-filter context"
                )
            return
        kr, kf = kr_kf

        try:
            P_K, C, R, counters = _debug_context(b)
        except ValueError:
            # The OPPOSITE colour's marshal is buried; nothing further to
            # check on this position (P0 test covers the raise itself).
            return

        assert isinstance(counters, dict)
        assert "checker_overflow" in counters

        p_k_squares = {(pr, pf) for (pr, pf, _ti, _tier) in P_K}
        c_squares = {(pr, pf) for (pr, pf, _rs) in C}
        assert c_squares <= p_k_squares, (fen, "checkers must be a subset of P_K")

        # F1: R must be the union of EVERY P_K walk's readset (design 4.2
        # step 3, lemma L6), not only the checkers' -- L6's fast-accept
        # runs when NOT in check, where C is empty but R must still
        # certify the result.
        union_r: set[tuple[int, int]] = set()
        checkers_found: set[tuple[int, int]] = set()
        for pr, pf, _ti, _tier in P_K:
            reaches, rs = _debug_ray_reaches(b, pr, pf, kr, kf, RULES_LIGUNGI)
            union_r |= rs
            if reaches:
                checkers_found.add((pr, pf))
        assert checkers_found == c_squares, (
            fen, "checkers must be exactly the reaching P_K members"
        )
        for pr, pf, rs in C:
            reaches, rs2 = _debug_ray_reaches(b, pr, pf, kr, kf, RULES_LIGUNGI)
            assert reaches
            assert rs2 == rs
        assert R == frozenset(union_r), (
            fen, "R must be the union of every P_K walk's readset"
        )

        # Every opposite-colour top NOT in P_K must not reach K (P_K is a
        # safe superset, section 4.2 point 2).
        opposite = 1 - color
        for pr, pf in _all_tops(b):
            if (pr, pf) in p_k_squares:
                continue
            top = int(b.cells[pr - 1, pf - 1, 0])
            for t in range(3):
                v = int(b.cells[pr - 1, pf - 1, t])
                if v:
                    top = v
            col = (top - 1) & 1
            if col != opposite:
                continue
            reaches, _rs = _debug_ray_reaches(b, pr, pf, kr, kf, RULES_LIGUNGI)
            assert not reaches, (fen, pr, pf, "outside P_K but reaches K")

        # Every checker must actually put color's king in check per the fast
        # in-check, and C non-empty <=> in_check_rules is True.
        in_check = in_check_rules(b, color, RULES_LIGUNGI)
        assert in_check == (len(C) > 0), (fen, "checker-set/in-check mismatch")

    def test_targeted_archer_records(self) -> None:
        for rec in targeted_archer_records():
            self._check_consistency(rec["komugiFen"])

    def test_targeted_betrayal_records(self) -> None:
        for rec in targeted_betrayal_records():
            self._check_consistency(rec["komugiFen"])

    def test_full_corpus(self) -> None:
        # F2/F4: every corpus position, no stride sample -- the stride
        # sample used to hide 12 "no marshal at all" positions wrongly
        # expected to raise (F4).
        for fen in _all_corpus_fens():
            self._check_consistency(fen)

    def test_hand_built_single_checker(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 5, 9, [_code(GENERAL_TI, 1)])
        b.turn = 0
        P_K, C, R, counters = _debug_context(b)
        assert len(C) == 1
        assert C[0][0] == 5 and C[0][1] == 9
        assert R == frozenset({(5, 5), (5, 6), (5, 7), (5, 8), (5, 9)})
        assert counters["checker_overflow"] is False

    def test_hand_built_no_checkers(self) -> None:
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 1, 1, [_code(GENERAL_TI, 1)])
        b.turn = 0
        P_K, C, R, counters = _debug_context(b)
        assert C == []
        assert R == frozenset()

    def test_R_covers_non_checking_candidates(self) -> None:
        """F1 repro: a P_K walk that is blocked (not a checker) must still
        contribute its readset to R -- without the fix, R stays empty in
        every not-in-check position, exactly where lemma L6's fast-accept
        needs it as a certificate. White marshal 5-5, White soldier 5-7
        (the blocker), Black general 5-9: moving the soldier off 5-7
        exposes the marshal, so 5-7 must be in R.
        """
        b = _empty_board()
        b.turn = 0
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 5, 7, [_code(SOLDIER_TI, 0)])
        _set_tower(b, 5, 9, [_code(GENERAL_TI, 1)])
        _set_tower(b, 1, 1, [_code(MARSHAL_TI, 1)])
        P_K, C, R, _counters = _debug_context(b)
        assert C == []
        assert [(p[0], p[1]) for p in P_K] == [(5, 9)]
        assert R == frozenset({(5, 9), (5, 8), (5, 7), (5, 5)})  # today: frozenset()


# ---------------------------------------------------------------------------
# 7. _debug_set_checker_cap: forces the overflow fallback
# ---------------------------------------------------------------------------


class TestCheckerCapOverflow:
    def test_overflow_flag_forced_and_reset(self) -> None:
        """U3b (KOM-1128) rebuilds ``_debug_context`` on the real fixed
        16-slot checker array (review F5), replacing U3a's allocating
        Python-list ``C`` whose length never actually respected the cap
        (the cap was compared against ``len(C)`` only for the flag, so a
        forced cap of 0 still reported every checker). Now the array
        genuinely stops storing once the cap is hit -- "on overflow every
        move takes the exact path" (design 4.2 point 3) means the debug
        hook, which reflects what the hot path actually stored, sees
        ``len(C) == 0`` here, not 1.
        """
        b = _empty_board()
        _set_tower(b, 5, 5, [_code(MARSHAL_TI, 0)])
        _set_tower(b, 5, 9, [_code(GENERAL_TI, 1)])
        b.turn = 0
        try:
            _debug_set_checker_cap(0)
            _P_K, C, _R, counters = _debug_context(b)
            assert len(C) == 0
            assert counters["checker_overflow"] is True
        finally:
            _debug_set_checker_cap(16)

        # Cap restored: the same position no longer reports overflow.
        _P_K, C, _R, counters = _debug_context(b)
        assert len(C) == 1
        assert counters["checker_overflow"] is False
