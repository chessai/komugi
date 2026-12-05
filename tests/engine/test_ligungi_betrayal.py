"""Ligungi rule (3) — betrayal all-or-nothing (KOM-1126, unit U2).

docs/design/training-rules-ligungi.md section 3.2: under rules 1/2 (and
move_gen ``rules="ligungi"``) a tactician betrayal onto a tower offers
exactly ONE conversion — every enemy piece in the target tower — and only
if every enemy type in it qualifies under the existing hand test. If any
enemy type fails, no conversion is offered at all (only the plain stack /
arata). LEGACY (rules=0, move_gen ``"gungijs"``) is unchanged byte for byte.

This unit threads ``rules`` into ``_get_betrayal_combos`` (both engines) and
``_qualifying_tier_mask``'s selector loop (cymovegen's mask path only); U1's
rules plumbing and archer blocking are reused as-is.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import load_golden
from ligungi_fixture import (
    cython_record_to_canonical,
    exact_match_position_records,
    load_ligungi_oracle,
    move_gen_move_to_canonical,
    play_phase_positions,
    targeted_betrayal_records,
)

from komugi.engine import move_gen
from komugi.engine.action_encoding import (
    B_START,
    PIECE_INDEX,
    decode_cython_action,
    encode_cython_move,
    sel_from_captured,
    sq_index,
)
from komugi.engine.cyboard import Board, board_from_fen
from komugi.engine.cymovegen import (
    ACTION_SIZE,
    RULES_LEGACY,
    RULES_LIGUNGI_PSEUDO,
    fill_legal_mask,
    generate_all_moves,
)
from komugi.engine.utils import TACTICIAN

_MT_TSUKE = 1
_MT_BETRAY = 3
_MT_ARATA = 4

TACTICIAN_TI = PIECE_INDEX[TACTICIAN]


def _enemy_tier_mask(b: Board, rank: int, file: int, color: int) -> int:
    """Tier-mask of every enemy piece in the tower at 1-based (rank, file)."""
    mask = 0
    for t in range(3):
        code = int(b.cells[rank - 1, file - 1, t])
        if code != 0 and ((code - 1) & 1) != color:
            mask |= 1 << t
    return mask


# ---------------------------------------------------------------------------
# Shared corpora
# ---------------------------------------------------------------------------

_GOLDEN_BETRAY_FILE = "playouts_betray.json"


def _betray_fens() -> list[str]:
    """``playouts_betray.json`` ply-before FENs (223 plies, random gungi.js
    playouts) — NOT to be confused with ``tests/encoding/goldens/
    betrayal_dumps.json`` (F6), the 14 hand-built same-type-pair / multi-
    type-hand dumps, covered separately by ``_betrayal_dump_fens``."""
    fens: list[str] = []
    data = load_golden(_GOLDEN_BETRAY_FILE)
    for game in data["games"]:
        for ply in game:
            fens.append(ply["fen_before"])
    return fens


_BETRAYAL_DUMPS_PATH = (
    Path(__file__).resolve().parent.parent / "encoding" / "goldens" / "betrayal_dumps.json"
)


def _betrayal_dump_fens() -> list[tuple[str, str]]:
    """``(name, fen)`` for every one of the 14 hand-built dumps in
    ``tests/encoding/goldens/betrayal_dumps.json`` (F6): same-type-pair and
    multi-type-hand-rich towers the 32-record targeted-betrayal oracle
    corpus never exercises (it only ever pairs DIFFERENT enemy types, one
    of each)."""
    data = json.loads(_BETRAYAL_DUMPS_PATH.read_text())
    return [(name, dump["fen"]) for name, dump in data["dumps"].items()]


# ---------------------------------------------------------------------------
# 1. The 32 oracle targeted-betrayal/* records (acceptance 1)
# ---------------------------------------------------------------------------


class TestTargetedBetrayalRecords:
    """Filtered to the stack/betray move(s) landing on the tower the record
    was built around (has >=1 enemy piece) — a record may carry other
    diverging moves caused by rule 1 (self-exposure, not implemented in
    this unit), exactly like U1's targeted-archer filter."""

    @pytest.fixture(scope="class")
    @classmethod
    def records(cls) -> list[dict[str, Any]]:
        recs = targeted_betrayal_records()
        assert len(recs) == 32
        return recs

    @staticmethod
    def _stacks_onto_enemy_tower(
        canonical_moves: Any, b: Board, color: int
    ) -> set[str]:
        out: set[str] = set()
        for mv in canonical_moves:
            if not mv.startswith("M:") or ":stack" not in mv:
                continue
            to_part = mv.split(">")[1].split(":")[0]
            r, f = (int(x) for x in to_part.split("-"))
            if _enemy_tier_mask(b, r, f, color):
                out.add(mv)
        return out

    def test_rules2_matches_oracle_no_partial(
        self, records: list[dict[str, Any]]
    ) -> None:
        for rec in records:
            b = board_from_fen(rec["komugiFen"])
            color = b.turn

            oracle_stacks = self._stacks_onto_enemy_tower(
                rec["ligungi"]["legal"], b, color
            )
            engine_canonical = {
                cython_record_to_canonical(m)
                for m in generate_all_moves(b, RULES_LIGUNGI_PSEUDO)
            }
            engine_stacks = self._stacks_onto_enemy_tower(
                engine_canonical, b, color
            )
            assert engine_stacks == oracle_stacks, rec["id"]

            for mv in engine_stacks:
                if "^" not in mv:
                    continue
                to_part = mv.split(">")[1].split(":")[0]
                r, f = (int(x) for x in to_part.split("-"))
                full = _enemy_tier_mask(b, r, f, color)
                tiers = mv.split("^")[1]
                sel = 0
                for digit in tiers:
                    sel |= 1 << (int(digit) - 1)
                assert sel == full, (
                    rec["id"], mv, "partial betray selector survived under rules=2"
                )

    def test_rules0_unchanged(self, records: list[dict[str, Any]]) -> None:
        """LEGACY is cross-checked against the untouched move_gen "gungijs"
        reference rather than re-derived from the fixture: the oracle's
        ``komugi`` side only lists *diffs* against ligungi, not a full
        legal set, and move_gen's gungijs path is code this unit never
        edits."""
        for rec in records:
            fen = rec["komugiFen"]
            b = board_from_fen(fen)
            cy_canonical = {
                cython_record_to_canonical(m)
                for m in generate_all_moves(b, RULES_LEGACY)
            }
            py_canonical = {
                move_gen_move_to_canonical(m)
                for m in move_gen.generate_all_moves(fen, rules="gungijs")
            }
            assert cy_canonical == py_canonical, rec["id"]


# ---------------------------------------------------------------------------
# 2. Betray-id selector invariant + arata rules=0/2 identity (acceptance 2)
# ---------------------------------------------------------------------------


class TestBetrayIdSelectorInvariant:
    @staticmethod
    def _check(fen: str, row_id: str) -> None:
        b = board_from_fen(fen)

        legacy_arata_ids = {
            encode_cython_move(m)
            for m in generate_all_moves(b, RULES_LEGACY)
            if m["move_type"] == _MT_ARATA
        }
        ligungi_arata_ids = set()

        for m in generate_all_moves(b, RULES_LIGUNGI_PSEUDO):
            if m["move_type"] == _MT_BETRAY:
                aid = encode_cython_move(m)
                enemy_mask = _enemy_tier_mask(
                    b, m["to_r"] + 1, m["to_f"] + 1, m["color"]
                )
                assert sel_from_captured(m["captured"]) == enemy_mask, (
                    row_id, aid
                )
            elif m["move_type"] == _MT_ARATA:
                ligungi_arata_ids.add(encode_cython_move(m))

        assert ligungi_arata_ids == legacy_arata_ids, row_id

    def test_targeted_betrayal_records(self) -> None:
        for rec in targeted_betrayal_records():
            self._check(rec["komugiFen"], rec["id"])

    def test_playouts_betray(self) -> None:
        fens = _betray_fens()
        assert len(fens) > 0
        for i, fen in enumerate(fens):
            self._check(fen, f"betray:{i}")

    def test_play_phase_positions(self) -> None:
        for row in play_phase_positions():
            self._check(row["fen"], row["id"])

    def test_betrayal_dumps(self) -> None:
        """F6: the 14 hand-built same-type-pair / multi-type-hand dumps."""
        for name, fen in _betrayal_dump_fens():
            self._check(fen, f"betrayal_dumps:{name}")


# ---------------------------------------------------------------------------
# 3. KOM-170 under rules=2 (acceptance 3)
# ---------------------------------------------------------------------------

#: Same fixture as tests/rules/test_betrayal_hand_invariant.py's
#: SAME_TYPE_DROP_FEN: a lone BLACK tactician under a WHITE soldier at
#: 5-5, White's hand holding exactly one tactician (not two).
_SAME_TYPE_DROP_FEN = "4m4/9/9/9/4|t:D|4/9/9/9/4M4 T1/- w 3 - 1"


class TestKom170UnderLigungi:
    """The last tactician dropped onto an enemy tactician is refused under
    rules=2 too, in Cython AND in move_gen(rules="ligungi") — KOM-170's
    drop-copy accounting is unaffected by all-or-nothing, since there is
    ever at most one enemy (and one type) at an arata target (tier 1)."""

    def test_cython_refuses_the_conversion(self) -> None:
        b = board_from_fen(_SAME_TYPE_DROP_FEN)
        assert int(b.hand[TACTICIAN_TI, 0]) == 1

        records = generate_all_moves(b, RULES_LIGUNGI_PSEUDO)
        drops = [
            m
            for m in records
            if m["move_type"] == _MT_ARATA
            and m["piece_type_index"] == TACTICIAN_TI
            and (m["to_r"], m["to_f"]) == (4, 4)
        ]
        assert any(not m["captured"] for m in drops), (
            "the plain drop must remain offered"
        )
        assert not any(m["captured"] for m in drops), (
            "the converting drop costs two tactician from a hand holding "
            "one; it must not be offered under rules=2 (KOM-170)"
        )

        to_sq = sq_index("5-5")
        plain_id = B_START + (TACTICIAN_TI * 2) * 81 + to_sq
        converting_id = B_START + (TACTICIAN_TI * 2 + 1) * 81 + to_sq

        mask = np.zeros(ACTION_SIZE, dtype=np.uint8)
        fill_legal_mask(b, mask, RULES_LIGUNGI_PSEUDO)
        assert mask[plain_id] == 1
        assert mask[converting_id] == 0

    def test_move_gen_ligungi_refuses_the_conversion(self) -> None:
        moves = move_gen.generate_all_moves(_SAME_TYPE_DROP_FEN, rules="ligungi")
        drops = [
            m
            for m in moves
            if m["type"] == "arata"
            and m["piece"] == TACTICIAN
            and m["to"].startswith("5-5-")
        ]
        assert any(not m["captured"] for m in drops), (
            "the plain drop must remain offered"
        )
        assert not any(m["captured"] for m in drops), (
            "the converting drop must not be offered under ligungi (KOM-170)"
        )


# ---------------------------------------------------------------------------
# 4. Rules=2 mask == records, scoped to the betrayal corpora (acceptance 4)
# ---------------------------------------------------------------------------


class TestMaskRecordParityBetrayalCorpus:
    @staticmethod
    def _check(fen: str, row_id: str) -> None:
        b = board_from_fen(fen)
        for rules in (RULES_LEGACY, RULES_LIGUNGI_PSEUDO):
            record_ids = {
                encode_cython_move(m) for m in generate_all_moves(b, rules)
            }
            mask = np.zeros(ACTION_SIZE, dtype=np.uint8)
            fill_legal_mask(b, mask, rules)
            mask_ids = set(np.flatnonzero(mask).tolist())
            assert mask_ids == record_ids, (row_id, rules)

    def test_targeted_betrayal_records(self) -> None:
        for rec in targeted_betrayal_records():
            self._check(rec["komugiFen"], rec["id"])

    def test_playouts_betray(self) -> None:
        fens = _betray_fens()
        assert len(fens) > 0
        for i, fen in enumerate(fens):
            self._check(fen, f"betray:{i}")

    def test_betrayal_dumps(self) -> None:
        """F6: the 14 hand-built same-type-pair / multi-type-hand dumps."""
        for name, fen in _betrayal_dump_fens():
            self._check(fen, f"betrayal_dumps:{name}")


# ---------------------------------------------------------------------------
# 5. Parity vs move_gen("ligungi"), including playouts_betray (acceptance 5)
# ---------------------------------------------------------------------------


class TestCythonMoveGenParityIncludingBetray:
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

    def test_playouts_betray_parity(self) -> None:
        """The 新謀(9-9-3)返謀 ply (tests/rules/test_betrayal_hand_invariant.py
        KOM-170) now agrees between the two engines under rules=2: both
        refuse it, where U1 excluded this corpus from parity precisely
        because it did not yet."""
        fens = _betray_fens()
        assert len(fens) > 0
        for fen in fens:
            self._check_parity(fen)

    def test_targeted_betrayal_parity(self) -> None:
        for rec in targeted_betrayal_records():
            self._check_parity(rec["komugiFen"])

    def test_betrayal_dumps_parity(self) -> None:
        """F6: the 14 hand-built same-type-pair / multi-type-hand dumps."""
        for _name, fen in _betrayal_dump_fens():
            self._check_parity(fen)


# ---------------------------------------------------------------------------
# 6. D5 twin: decode_cython_action (LEGACY-regenerated) == the rules=2
#    record it was encoded from (acceptance 6)
# ---------------------------------------------------------------------------


class TestD5DecodeTwin:
    """``decode_cython_action`` regenerates moves under LEGACY internally;
    it still finds — and returns a record identical to — every rules=2
    betray id, because the full-tower selector rules=2 ever emits is always
    one of LEGACY's submask options whenever every enemy type qualifies."""

    @staticmethod
    def _check(fen: str, row_id: str) -> None:
        b = board_from_fen(fen)
        for m in generate_all_moves(b, RULES_LIGUNGI_PSEUDO):
            if m["move_type"] != _MT_BETRAY:
                continue
            aid = encode_cython_move(m)
            decoded = decode_cython_action(aid, b)
            assert decoded == m, (row_id, aid)

    def test_targeted_betrayal_records(self) -> None:
        for rec in targeted_betrayal_records():
            self._check(rec["komugiFen"], rec["id"])

    def test_playouts_betray(self) -> None:
        fens = _betray_fens()
        assert len(fens) > 0
        for i, fen in enumerate(fens):
            self._check(fen, f"betray:{i}")


# ---------------------------------------------------------------------------
# 7. EXTRA ACCEPTANCE (owner): exact legal-set match against the oracle,
#    over every record whose divergence is within this unit's + U1's reach.
#    RED on the base (no observed-count pins, KOM-1106 lesson).
# ---------------------------------------------------------------------------


class TestExactMatchAgainstOracle:
    @pytest.fixture(scope="class")
    @classmethod
    def records(cls) -> list[dict[str, Any]]:
        recs = exact_match_position_records()
        assert len(recs) == 1317  # public oracle (KOM-1325: bot-match records dropped)
        return recs

    def test_cython_records_match_exactly(
        self, records: list[dict[str, Any]]
    ) -> None:
        for rec in records:
            b = board_from_fen(rec["komugiFen"])
            oracle_legal = set(rec["ligungi"]["legal"])
            engine_legal = {
                cython_record_to_canonical(m)
                for m in generate_all_moves(b, RULES_LIGUNGI_PSEUDO)
            }
            assert engine_legal == oracle_legal, rec["id"]

    def test_cython_mask_matches_records(
        self, records: list[dict[str, Any]]
    ) -> None:
        for rec in records:
            b = board_from_fen(rec["komugiFen"])
            record_ids = {
                encode_cython_move(m)
                for m in generate_all_moves(b, RULES_LIGUNGI_PSEUDO)
            }
            mask = np.zeros(ACTION_SIZE, dtype=np.uint8)
            fill_legal_mask(b, mask, RULES_LIGUNGI_PSEUDO)
            mask_ids = set(np.flatnonzero(mask).tolist())
            assert mask_ids == record_ids, rec["id"]

    def test_move_gen_ligungi_matches_exactly(
        self, records: list[dict[str, Any]]
    ) -> None:
        for rec in records:
            oracle_legal = set(rec["ligungi"]["legal"])
            engine_legal = {
                move_gen_move_to_canonical(m)
                for m in move_gen.generate_all_moves(
                    rec["komugiFen"], rules="ligungi"
                )
            }
            assert engine_legal == oracle_legal, rec["id"]


# ---------------------------------------------------------------------------
# Sanity: the oracle itself is non-vacuous for this unit
# ---------------------------------------------------------------------------


def test_oracle_has_betrayal_partial_and_archer_blocking_classes() -> None:
    oracle = load_ligungi_oracle()
    assert oracle["counts"]["betrayal_partial"] == 32  # public oracle (KOM-1325)
    assert oracle["counts"]["archer_blocking"] == 32  # public oracle (KOM-1325)
