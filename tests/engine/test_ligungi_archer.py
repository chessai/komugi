"""Ligungi rule (2) — archer diagonal blocking (KOM-1125, unit U1).

docs/design/training-rules-ligungi.md section 1.1: for a diagonal archer
leap beyond its first target, the pure-diagonal squares between origin and
target must also be no taller than the archer, same test as every other
archer square. Effectively only a tier-2 archer's (+-2,3) target can ever be
blocked (a tier-3 archer can never be height-blocked — max tower height is 3
— and in a max-height-2 mode a tier-2 archer cannot be blocked either).

This unit threads a ``rules`` parameter through cymovegen, cyengine and
move_gen but implements only rule (2): rules LIGUNGI and LIGUNGI_PSEUDO
behave identically here (no rule-(1) self-check filter yet), so tests
compare RULES_LEGACY against RULES_LIGUNGI_PSEUDO throughout.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from conftest import load_golden
from ligungi_fixture import (
    canonical_move_to_action_id,
    load_ligungi_oracle,
    oracle_play_positions,
    play_phase_positions,
    targeted_archer_records,
)

from komugi.engine import cyengine, move_gen
from komugi.engine.action_encoding import encode_cython_move
from komugi.engine.cyboard import Board, board_from_fen, board_to_fen
from komugi.engine.cymovegen import (
    ACTION_SIZE,
    RULES_LEGACY,
    RULES_LIGUNGI,
    RULES_LIGUNGI_PSEUDO,
    fill_legal_mask,
    generate_all_moves,
)
from komugi.engine.fen import parse_fen

ARCHER_TI = 11
SOLDIER_TI = 9
MARSHAL_TI = 0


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


def _archer_tower(color: int, tier: int) -> list[int]:
    """A *tier*-high tower topped by an archer of *color*."""
    filler = [_code(SOLDIER_TI, color)] * (tier - 1)
    return filler + [_code(ARCHER_TI, color)]


def _diag(color: int, sign: int) -> tuple[int, int]:
    """Physical (dy, dx) for one of the two archer diagonal probes.

    *sign* selects which of the two pre-flip diagonal directions (NW, +1;
    NE, -1); *color* applies the same flip cymovegen applies for black.
    """
    dy, dx = -1, sign
    if color == 1:
        dy, dx = -dy, -dx
    return dy, dx


def _step_square(py: int, px: int, dy: int, dx: int, k: int) -> tuple[int, int]:
    """The forward-loop step-*k* target: lateral k+1, forward k+2."""
    sy, sx = py + 2 * dy, px + dx
    return sy + k * dy, sx + k * dx


def _checkpoint_square(
    py: int, px: int, dy: int, dx: int, m: int
) -> tuple[int, int]:
    """The rule-(2) pure-diagonal checkpoint square for step m (m >= 2)."""
    return py + m * dy, px + m * dx


def _san_for(
    b: Board, rules: int, from_rf: tuple[int, int], to_rf: tuple[int, int]
) -> str | None:
    """Return the SAN of the move from *from_rf* to *to_rf*, or None if absent."""
    for m in generate_all_moves(b, rules):
        if (
            (m["from_r"] + 1, m["from_f"] + 1) == from_rf
            and (m["to_r"] + 1, m["to_f"] + 1) == to_rf
        ):
            san = m["san"]
            assert isinstance(san, str)
            return san
    return None


# ---------------------------------------------------------------------------
# Shared corpora: the four legacy playouts, the betrayal playouts, the
# oracle fixture's non-draft records, and the real-campaign rules_c_sample
# play-phase positions.  Used by the mask/record twin (F1b/F5), the
# rules=1-vs-2 identity check (F2) and the legacy identity check (F4).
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


def _all_corpus_positions() -> list[dict[str, Any]]:
    """Every FEN across every corpus, as ``{'id', 'fen'}`` rows."""
    out: list[dict[str, Any]] = [
        {"id": f"playout:{i}", "fen": fen} for i, fen in enumerate(_playout_fens())
    ]
    out += [{"id": f"betray:{i}", "fen": fen} for i, fen in enumerate(_betray_fens())]
    out += oracle_play_positions()
    out += play_phase_positions()
    return out


# ---------------------------------------------------------------------------
# 1. The 18 oracle targeted-archer/* records (acceptance 1)
# ---------------------------------------------------------------------------

class TestTargetedArcherRecords:
    """Every komugiOnly move made BY the archer must vanish under rules=2,
    and remain present under rules=0 (LEGACY).  A record may carry other
    komugiOnly moves caused by rule (1) self-exposure (not implemented in
    this unit) — those are filtered out by checking the piece on the
    'from' square, not blanket-asserted over the whole komugiOnly list.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def records(cls) -> list[dict[str, Any]]:
        recs = targeted_archer_records()
        assert len(recs) == 18
        return recs

    @staticmethod
    def _archer_only_moves(b: Board, canonical_moves: list[str]) -> list[str]:
        out: list[str] = []
        for mv in canonical_moves:
            fr = mv.split(":")[1].split(">")[0]
            r, f = (int(x) for x in fr.split("-"))
            top = 0
            for t in range(3):
                if b.cells[r - 1, f - 1, t] != 0:
                    top = int(b.cells[r - 1, f - 1, t])
            if top != 0 and (top - 1) >> 1 == ARCHER_TI:
                out.append(mv)
        return out

    def test_archer_moves_absent_under_ligungi_present_under_legacy(
        self, records: list[dict[str, Any]]
    ) -> None:
        for rec in records:
            b = board_from_fen(rec["komugiFen"])
            archer_only = self._archer_only_moves(b, rec["komugi"]["komugiOnly"])

            legacy_ids = {
                encode_cython_move(m) for m in generate_all_moves(b, RULES_LEGACY)
            }
            ligungi_ids = {
                encode_cython_move(m)
                for m in generate_all_moves(b, RULES_LIGUNGI_PSEUDO)
            }

            for mv in archer_only:
                aid = canonical_move_to_action_id(mv)
                assert aid in legacy_ids, (rec["id"], mv, "missing under rules=0")
                assert aid not in ligungi_ids, (
                    rec["id"], mv, "still present under rules=2"
                )

    def test_mask_matches_records(self, records: list[dict[str, Any]]) -> None:
        """Acceptance 6 (scoped to the oracle set): rules=2 mask ids == record ids."""
        for rec in records:
            b = board_from_fen(rec["komugiFen"])
            for rules in (RULES_LEGACY, RULES_LIGUNGI_PSEUDO):
                record_ids = {
                    encode_cython_move(m) for m in generate_all_moves(b, rules)
                }
                mask = np.zeros(ACTION_SIZE, dtype=np.uint8)
                fill_legal_mask(b, mask, rules)
                mask_ids = set(np.flatnonzero(mask).tolist())
                assert mask_ids == record_ids, (rec["id"], rules)


# ---------------------------------------------------------------------------
# 2. Live case: tier-2 archer, both colours, both lateral signs (acceptance 2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("color", [0, 1])
@pytest.mark.parametrize("sign", [1, -1])
class TestLiveCase:
    PY, PX = 5, 5

    def _board(
        self, color: int, sign: int, checkpoint_height: int
    ) -> tuple[Board, int, int]:
        b = _empty_board(mode=3, turn=color)
        dy, dx = _diag(color, sign)
        _set_tower(b, self.PY, self.PX, _archer_tower(color, tier=2))
        cy, cx = _checkpoint_square(self.PY, self.PX, dy, dx, 2)
        _set_tower(b, cy, cx, [_code(SOLDIER_TI, 1 - color)] * checkpoint_height)
        return b, dy, dx

    def test_target_2_3_blocked_by_3_high_checkpoint(
        self, color: int, sign: int
    ) -> None:
        b, dy, dx = self._board(color, sign, checkpoint_height=3)
        target = _step_square(self.PY, self.PX, dy, dx, 1)

        san_legacy = self._san_at(b, RULES_LEGACY, target)
        san_ligungi = self._san_at(b, RULES_LIGUNGI_PSEUDO, target)
        assert san_legacy is not None, "legacy must reach (2,3)"
        assert san_ligungi is None, "ligungi must block (2,3) behind a 3-high (2,2)"

    def test_2_high_checkpoint_does_not_block(
        self, color: int, sign: int
    ) -> None:
        b, dy, dx = self._board(color, sign, checkpoint_height=2)
        target = _step_square(self.PY, self.PX, dy, dx, 1)

        san_legacy = self._san_at(b, RULES_LEGACY, target)
        san_ligungi = self._san_at(b, RULES_LIGUNGI_PSEUDO, target)
        assert san_legacy is not None
        assert san_ligungi is not None, "a 2-high (2,2) must not block"

    def test_step0_target_unaffected(self, color: int, sign: int) -> None:
        b, dy, dx = self._board(color, sign, checkpoint_height=3)
        near_target = _step_square(self.PY, self.PX, dy, dx, 0)

        assert self._san_at(b, RULES_LEGACY, near_target) is not None
        assert self._san_at(b, RULES_LIGUNGI_PSEUDO, near_target) is not None, (
            "(1,2) must be unaffected by a blocked (2,2)/(2,3)"
        )

    @classmethod
    def _san_at(cls, b: Board, rules: int, target_rf: tuple[int, int]) -> str | None:
        return _san_for(b, rules, (cls.PY, cls.PX), target_rf)


# ---------------------------------------------------------------------------
# 3. Vacuity pins (acceptance 3)
# ---------------------------------------------------------------------------

class TestVacuity:
    PY, PX = 5, 5

    def test_tier3_archer_never_blocked(self) -> None:
        """A tier-3 archer reaches (2,3) and (3,4) whatever the checkpoint
        heights (all <= 3): max tower height is 3, never > tier 3."""
        dy, dx = _diag(color=0, sign=-1)
        b = _empty_board(mode=3)
        _set_tower(b, self.PY, self.PX, _archer_tower(color=0, tier=3))
        for m in (2, 3):
            cy, cx = _checkpoint_square(self.PY, self.PX, dy, dx, m)
            _set_tower(b, cy, cx, [_code(SOLDIER_TI, 1)] * 3)

        target_2_3 = _step_square(self.PY, self.PX, dy, dx, 1)
        target_3_4 = _step_square(self.PY, self.PX, dy, dx, 2)

        for target in (target_2_3, target_3_4):
            assert _san_for(b, RULES_LEGACY, (self.PY, self.PX), target) is not None
            assert _san_for(
                b, RULES_LIGUNGI_PSEUDO, (self.PY, self.PX), target
            ) is not None, f"tier-3 archer must still reach {target}"

    def test_tier1_archer_unchanged(self) -> None:
        """A tier-1 archer only ever reaches (1,2) (length = tier = 1); there
        is no step >= 1, so rule (2) can never apply."""
        b = _empty_board(mode=3)
        _set_tower(b, self.PY, self.PX, _archer_tower(color=0, tier=1))

        legacy = sorted(m["san"] for m in generate_all_moves(b, RULES_LEGACY))
        ligungi = sorted(
            m["san"] for m in generate_all_moves(b, RULES_LIGUNGI_PSEUDO)
        )
        assert legacy == ligungi

    def test_max_height_2_mode_never_blocks(self) -> None:
        """In a max-height-2 mode, a tier-2 archer's (2,3) is never blocked:
        the tallest the checkpoint can be is 2, never > tier 2."""
        dy, dx = _diag(color=0, sign=-1)
        b = _empty_board(mode=1)  # not advanced -> max_tier = 2
        _set_tower(b, self.PY, self.PX, _archer_tower(color=0, tier=2))
        cy, cx = _checkpoint_square(self.PY, self.PX, dy, dx, 2)
        _set_tower(b, cy, cx, [_code(SOLDIER_TI, 1)] * 2)

        target = _step_square(self.PY, self.PX, dy, dx, 1)
        assert _san_for(b, RULES_LEGACY, (self.PY, self.PX), target) is not None
        assert _san_for(
            b, RULES_LIGUNGI_PSEUDO, (self.PY, self.PX), target
        ) is not None


# ---------------------------------------------------------------------------
# 4. Attack detection (acceptance 4)
#
# Parametrized over colour x lateral sign (KOM-1140 review F1a): the
# review found 3 cyengine (A2) mutants — a wrong lateral sign for dx=+1, a
# hard-coded White frame, and rule (2) applied to White archers only — that
# all survive when this case is White-only and sign=-1 only. Also asserted
# at rules=RULES_LIGUNGI (1), not just RULES_LIGUNGI_PSEUDO (2) (review F2):
# in U1 the two behave identically (no rule-(1) self-check filter yet); a
# guard mutant that collapses rules=1 to LEGACY would survive otherwise.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("color", [0, 1])
@pytest.mark.parametrize("sign", [1, -1])
class TestAttackDetection:
    PY, PX = 5, 5

    def _board(self, color: int, sign: int, checkpoint_height: int) -> Board:
        defender = 1 - color
        dy, dx = _diag(color, sign)
        b = _empty_board(mode=3)
        _set_tower(b, self.PY, self.PX, _archer_tower(color, tier=2))
        cy, cx = _checkpoint_square(self.PY, self.PX, dy, dx, 2)
        _set_tower(b, cy, cx, [_code(SOLDIER_TI, defender)] * checkpoint_height)
        ky, kx = _step_square(self.PY, self.PX, dy, dx, 1)
        _set_tower(b, ky, kx, [_code(MARSHAL_TI, defender)])
        return b

    def test_3_high_checkpoint_blocks_the_attack(
        self, color: int, sign: int
    ) -> None:
        b = self._board(color, sign, checkpoint_height=3)
        defender = 1 - color
        assert cyengine.in_check(b, defender, RULES_LEGACY) is True
        assert cyengine.in_check(b, defender, RULES_LIGUNGI) is False
        assert cyengine.in_check(b, defender, RULES_LIGUNGI_PSEUDO) is False

        fen = board_to_fen(b)
        defender_str = "w" if defender == 0 else "b"
        assert move_gen.in_check(defender_str, fen) is True
        assert move_gen.in_check(defender_str, fen, rules="ligungi") is False

    def test_2_high_checkpoint_does_not_block_the_attack(
        self, color: int, sign: int
    ) -> None:
        b = self._board(color, sign, checkpoint_height=2)
        defender = 1 - color
        assert cyengine.in_check(b, defender, RULES_LEGACY) is True
        assert cyengine.in_check(b, defender, RULES_LIGUNGI) is True
        assert cyengine.in_check(b, defender, RULES_LIGUNGI_PSEUDO) is True

        fen = board_to_fen(b)
        defender_str = "w" if defender == 0 else "b"
        assert move_gen.in_check(defender_str, fen) is True
        assert move_gen.in_check(defender_str, fen, rules="ligungi") is True


# ---------------------------------------------------------------------------
# 4b. N2: the "2-high (2,2) does not block" claim, cited against the oracle
# corpus (KOM-1140 review F3).
#
# Scan every non-draft oracle record for a side-to-move tier-2 archer with
# a (2,2) checkpoint of height 2 or 3: with height 2, the (2,3) target is
# ligungi-legal in 15/15 real records (e.g. pos:soak-advanced-s7/g016/p055,
# pos:soak-advanced-s7/g024/p043); with height 3, it is legal in 0/35.
# ---------------------------------------------------------------------------

def _n2_checkpoint_hits() -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]]:
    """Return (two_high_hits, three_high_hits) as (record id, is_legal)."""
    two_high: list[tuple[str, bool]] = []
    three_high: list[tuple[str, bool]] = []
    for rec in load_ligungi_oracle()["records"]:
        if rec["kind"] != "position":
            continue
        b = board_from_fen(rec["komugiFen"])
        color = b.turn
        for r in range(1, 10):
            for f in range(1, 10):
                top = b.top(r - 1, f - 1)
                if top == 0:
                    continue
                ti = (top - 1) >> 1
                col = (top - 1) & 1
                if ti != ARCHER_TI or col != color or b.height(r - 1, f - 1) != 2:
                    continue
                for sign in (1, -1):
                    dy, dx = _diag(color, sign)
                    cy, cx = _checkpoint_square(r, f, dy, dx, 2)
                    if not (1 <= cy <= 9 and 1 <= cx <= 9):
                        continue
                    ch = b.height(cy - 1, cx - 1)
                    if ch not in (2, 3):
                        continue
                    ty, tx = _step_square(r, f, dy, dx, 1)
                    if not (1 <= ty <= 9 and 1 <= tx <= 9):
                        continue
                    prefix = f"M:{r}-{f}>{ty}-{tx}:"
                    legal = any(
                        m.startswith(prefix) for m in rec["ligungi"]["legal"]
                    )
                    (two_high if ch == 2 else three_high).append(
                        (rec["id"], legal)
                    )
    return two_high, three_high


class TestN2CheckpointHeightOracle:
    def test_two_high_checkpoint_is_never_blocking_on_real_positions(
        self,
    ) -> None:
        two_high, _ = _n2_checkpoint_hits()
        assert len(two_high) >= 2
        ids = {rec_id for rec_id, _legal in two_high}
        assert "pos:soak-advanced-s7/g016/p055" in ids
        assert "pos:soak-advanced-s7/g024/p043" in ids
        for rec_id, legal in two_high:
            assert legal, (rec_id, "2-high (2,2) must not block the (2,3) move")

    def test_three_high_checkpoint_always_blocks_on_real_positions(self) -> None:
        _, three_high = _n2_checkpoint_hits()
        assert len(three_high) >= 2
        for rec_id, legal in three_high:
            assert not legal, (rec_id, "3-high (2,2) must block the (2,3) move")


# ---------------------------------------------------------------------------
# 5. Twin: in_check(b, c, 2) vs "some O capture lands on K" (acceptance 5)
# ---------------------------------------------------------------------------

class TestInCheckGenerateAllMovesTwin:
    @staticmethod
    def _check_twin(fen: str, row_id: str) -> None:
        b = board_from_fen(fen)
        for color in (0, 1):
            checked = cyengine.in_check(b, color, RULES_LIGUNGI_PSEUDO)

            bp = b.copy()
            bp.turn = 1 - color
            moves = generate_all_moves(bp, RULES_LIGUNGI_PSEUDO)
            marshal_captured = any(
                any(cap[0] == MARSHAL_TI for cap in (m["captured"] or ()))
                for m in moves
            )
            assert checked == marshal_captured, (row_id, color)

    def test_twin_over_every_play_phase_position(self) -> None:
        positions = play_phase_positions()
        assert len(positions) > 0
        for row in positions:
            self._check_twin(row["fen"], row["id"])

    def test_twin_over_oracle_play_positions(self) -> None:
        """KOM-1140 review F1b: rules_c_sample has 0 rule-(2) in_check diffs,
        so it cannot see an A2-only bug; the oracle's 1639 non-draft records
        do (2 of them, per the review's probe)."""
        positions = oracle_play_positions()
        assert len(positions) == 1349  # public oracle (KOM-1325: bot-match records dropped)
        for row in positions:
            self._check_twin(row["fen"], row["id"])


# ---------------------------------------------------------------------------
# 6. Rules=2 mask ids == record ids, over the full corpora (acceptance 6)
# ---------------------------------------------------------------------------

class TestMaskRecordParityCorpus:
    @staticmethod
    def _check_mask_matches_records(fen: str, row_id: str) -> None:
        b = board_from_fen(fen)
        for rules in (RULES_LEGACY, RULES_LIGUNGI_PSEUDO):
            record_ids = {
                encode_cython_move(m) for m in generate_all_moves(b, rules)
            }
            mask = np.zeros(ACTION_SIZE, dtype=np.uint8)
            fill_legal_mask(b, mask, rules)
            mask_ids = set(np.flatnonzero(mask).tolist())
            assert mask_ids == record_ids, (row_id, rules)

    def test_mask_matches_records_over_play_phase_positions(self) -> None:
        positions = play_phase_positions()
        for row in positions:
            self._check_mask_matches_records(row["fen"], row["id"])

    def test_mask_matches_records_over_oracle_play_positions(self) -> None:
        """KOM-1140 review F5: item 6 must cover every play-phase corpus,
        not rules_c_sample only."""
        positions = oracle_play_positions()
        for row in positions:
            self._check_mask_matches_records(row["fen"], row["id"])


# ---------------------------------------------------------------------------
# 7. Parity: Cython rules=2 vs move_gen(rules="ligungi") (acceptance 7)
#
# NOT run on playouts_betray: move_gen mirrors gungi.js betrayal until U2
# (KOM-170, review F5), so it is deliberately excluded here.
# ---------------------------------------------------------------------------

class TestCythonMoveGenParity:
    @staticmethod
    def _check_parity(fen: str) -> None:
        b = board_from_fen(fen)
        cy_sans = sorted(
            m["san"] for m in generate_all_moves(b, RULES_LIGUNGI_PSEUDO)
        )
        py_sans = sorted(
            m["san"] for m in move_gen.generate_all_moves(fen, rules="ligungi")
        )
        assert cy_sans == py_sans, fen

        for color, color_str in ((0, "w"), (1, "b")):
            cy_check = cyengine.in_check(b, color, RULES_LIGUNGI_PSEUDO)
            py_check = move_gen.in_check(color_str, fen, rules="ligungi")
            assert cy_check == py_check, (fen, color_str)

    def test_san_sets_and_in_check_agree(self) -> None:
        fens = _playout_fens() + [row["fen"] for row in play_phase_positions()]
        assert len(fens) > 0
        for fen in fens:
            self._check_parity(fen)

    def test_targeted_archer_parity(self) -> None:
        """KOM-1140 review F1c: the 18 oracle targeted-archer records are
        built specifically to exercise rule (2); add them to the parity
        corpus (not playouts_betray — the known move_gen betrayal
        divergence, review F5 of the KOM-1125 review, is orthogonal)."""
        records = targeted_archer_records()
        assert len(records) == 18
        for rec in records:
            self._check_parity(rec["komugiFen"])


# ---------------------------------------------------------------------------
# 8. Legacy identity: rules=0 output == no-kwarg output (acceptance 8)
# ---------------------------------------------------------------------------

class TestLegacyIdentity:
    """KOM-1140 review F4: item 8 ("on every corpus position") was checked
    against rules_c_sample only, by sorted SAN rather than the full
    ordered record list, and move_gen was capped at the first 200
    positions. All three gaps are closed here: every corpus
    (``_all_corpus_positions``, which includes the oracle and the
    betrayal playouts), full ordered ``generate_all_moves`` output, no cap.
    """

    def test_cymovegen_records_and_mask(self) -> None:
        positions = _all_corpus_positions()
        assert len(positions) > 0
        for row in positions:
            b = board_from_fen(row["fen"])

            default_records = generate_all_moves(b)
            legacy_records = generate_all_moves(b, RULES_LEGACY)
            assert default_records == legacy_records, row["id"]

            mask_default = np.zeros(ACTION_SIZE, dtype=np.uint8)
            fill_legal_mask(b, mask_default)
            mask_legacy = np.zeros(ACTION_SIZE, dtype=np.uint8)
            fill_legal_mask(b, mask_legacy, RULES_LEGACY)
            assert np.array_equal(mask_default, mask_legacy), row["id"]

    def test_cyengine_in_check(self) -> None:
        positions = _all_corpus_positions()
        for row in positions:
            b = board_from_fen(row["fen"])
            for color in (0, 1):
                assert cyengine.in_check(b, color) == cyengine.in_check(
                    b, color, RULES_LEGACY
                ), (row["id"], color)

    def test_move_gen_default_matches_gungijs(self) -> None:
        positions = _all_corpus_positions()
        assert len(positions) > 0
        for row in positions:
            fen = row["fen"]
            default_records = move_gen.generate_all_moves(fen)
            gungijs_records = move_gen.generate_all_moves(fen, rules="gungijs")
            assert default_records == gungijs_records, row["id"]


# ---------------------------------------------------------------------------
# 9. RULES_LIGUNGI (1) vs RULES_LIGUNGI_PSEUDO (2) (review F2, rescoped by
# KOM-1128/U3b)
#
# U1 pinned "rules=1 == rules=2" over the FULL corpus because this unit
# implemented only rule (2) (no rule-(1) self-check filter yet). KOM-1128
# wires the rule-(1) filter into generate_all_moves/fill_legal_mask for
# rules=1 in the play phase, so that half of the old pin is false BY DESIGN
# now (e.g. playout:61 above: a soldier capture that self-exposes is in the
# rules=2 set and correctly absent from rules=1) — generate_all_moves/
# fill_legal_mask are rescoped to the draft phase only, where rule (1) is
# exempt (design 1.2) and the two profiles must still agree exactly; that
# is also the "draft unfiltered" acceptance item of KOM-1128.
#
# cyengine.in_check keeps the FULL-corpus comparison: it is the slow attack
# oracle (D2), which rule (1) never touches (rule (1) filters which MOVES
# are legal, it does not redefine "in check") -- rules 1 and 2 must agree
# on it everywhere, play phase included.
# ---------------------------------------------------------------------------

class TestRulesProfileIdentity:
    def test_rules1_equals_rules2_during_draft(self) -> None:
        positions = _all_corpus_positions()
        assert len(positions) > 0
        draft_checked = 0
        for row in positions:
            b = board_from_fen(row["fen"])
            if not (b.draft_w != 0 or b.draft_b != 0):
                continue
            draft_checked += 1

            records_1 = generate_all_moves(b, RULES_LIGUNGI)
            records_2 = generate_all_moves(b, RULES_LIGUNGI_PSEUDO)
            assert records_1 == records_2, row["id"]

            mask_1 = np.zeros(ACTION_SIZE, dtype=np.uint8)
            fill_legal_mask(b, mask_1, RULES_LIGUNGI)
            mask_2 = np.zeros(ACTION_SIZE, dtype=np.uint8)
            fill_legal_mask(b, mask_2, RULES_LIGUNGI_PSEUDO)
            assert np.array_equal(mask_1, mask_2), row["id"]
        assert draft_checked > 0

    def test_in_check_rules1_equals_rules2_everywhere(self) -> None:
        positions = _all_corpus_positions()
        assert len(positions) > 0
        for row in positions:
            b = board_from_fen(row["fen"])
            for color in (0, 1):
                assert cyengine.in_check(b, color, RULES_LIGUNGI) == cyengine.in_check(
                    b, color, RULES_LIGUNGI_PSEUDO
                ), (row["id"], color)


# ---------------------------------------------------------------------------
# 10. Unknown rules values raise ValueError (review F6)
# ---------------------------------------------------------------------------

class TestInvalidRulesRejected:
    def test_cymovegen_rejects_unknown_rules(self) -> None:
        b = _empty_board(mode=3)
        for bad in (-1, 3, 99):
            with pytest.raises(ValueError):
                generate_all_moves(b, bad)
            with pytest.raises(ValueError):
                fill_legal_mask(b, np.zeros(ACTION_SIZE, dtype=np.uint8), bad)

    def test_cyengine_rejects_unknown_rules(self) -> None:
        b = _empty_board(mode=3)
        for bad in (-1, 3, 99):
            with pytest.raises(ValueError):
                cyengine.in_check(b, 0, bad)

    def test_move_gen_rejects_unknown_rules(self) -> None:
        fen = board_to_fen(_empty_board(mode=3))
        for bad in ("legacy", "foo", ""):
            with pytest.raises(ValueError):
                move_gen.generate_all_moves(fen, rules=bad)
            with pytest.raises(ValueError):
                move_gen.generate_moves_for_square("5-5", fen, rules=bad)
            with pytest.raises(ValueError):
                move_gen.generate_arata(None, fen, rules=bad)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                move_gen.in_check("w", fen, rules=bad)
            with pytest.raises(ValueError):
                move_gen.is_square_attacked(
                    "5-5", "b", parse_fen(fen)["board"], rules=bad
                )
