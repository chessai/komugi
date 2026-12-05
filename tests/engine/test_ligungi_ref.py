"""Differential tests for ``komugi.engine.ligungi_ref`` (KOM-1144).

Checks the pure-Python LIGUNGI oracle against ``tests/engine/goldens/
ligungi_oracle.json`` (owned by ``ligungi_fixture.py``, KOM-1128; reused here
by import, never edited): exact legal-action-id sets and the terminal
verdict, over every ``kind == "position"`` record whose ``ligungi`` set is
not a stand-alone draft-finish (KOM-1105 m1 non-goal — ``standaloneDone``
records have exactly one legal move, the forced 終, which is a degenerate
case this unit does not need to prove anything about).

Runtime: ``ligungi_ref`` is deliberately slow (section D6 of the design doc)
-- each non-draft position reruns ``move_gen.generate_all_moves`` plus one
``move_gen.in_check`` per pseudo-legal move to filter rule (1). Measured at
~0.35s/position for the combined legal-set + outcome check, so the full
1608-record eligible set would take ~9.4 minutes, over the ticket's 8-minute
budget. A deterministic stride (every other record, sorted by id) cuts that
to ~4.7 minutes while keeping every oracle divergence class represented
(checked once while writing this test: none of archer_blocking,
betrayal_partial, false_checkmate, self_exposure,
self_exposure_checkmate_claim, stalemate_scoring drops to zero records under
the stride).
"""

from __future__ import annotations

import ast
import inspect
import re
from typing import Any

import pytest
from ligungi_fixture import (
    canonical_move_to_action_id,
    load_ligungi_oracle,
)

from komugi.engine import ligungi_ref
from komugi.engine.action_encoding import B_START, C_START, sq_index

# ---------------------------------------------------------------------------
# Drop-move canonical string -> action id.
#
# ligungi_fixture.canonical_move_to_action_id only handles the board-move
# "M:" form (its docstring: "Only the board-move M: form is needed by the
# archer-blocking tests" -- KOM-1128 never needed drops). ligungi_ref's
# legal sets include arata, so this unit adds the "D:role@sq[^tiers][+done]"
# half of the oracle's canonicalMoveFormat itself, mirroring
# action_encoding.encode_move's arata branch exactly (piece_idx*2+bsel
# plane, block C iff +done).
# ---------------------------------------------------------------------------

#: Oracle drop role names, Komugi type-index order (same order as
#: action_encoding.PIECE_TYPES / ligungi_fixture._ORACLE_ROLE_NAMES).
_ROLE_NAMES: list[str] = [
    "marshal",
    "general",
    "lieutenant",
    "major",
    "samurai",
    "lancer",
    "rider",
    "spy",
    "fortress",
    "soldier",
    "cannon",
    "archer",
    "musketeer",
    "tactician",
]
_ROLE_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(_ROLE_NAMES)}

_DROP_RE = re.compile(
    r"^D:(?P<role>[a-z]+)@(?P<sq>\d-\d)(?:\^(?P<tier>\d+))?(?P<done>\+done)?$"
)


def _drop_to_action_id(move: str) -> int:
    m = _DROP_RE.match(move)
    if m is None:
        raise ValueError(f"unsupported canonical drop form: {move!r}")
    piece_idx = _ROLE_TO_INDEX[m.group("role")]
    to_sq = sq_index(m.group("sq"))
    bsel = 1 if m.group("tier") else 0
    plane = piece_idx * 2 + bsel
    base = C_START if m.group("done") else B_START
    return base + plane * 81 + to_sq


def _canonical_to_action_id(move: str) -> int:
    if move.startswith("D:"):
        return _drop_to_action_id(move)
    return canonical_move_to_action_id(move)


# ---------------------------------------------------------------------------
# Eligible oracle records: kind == "position", ligungi set not a stand-alone
# done, every other one (by id, for determinism) to stay under the runtime
# budget.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def eligible_records() -> list[dict[str, Any]]:
    oracle = load_ligungi_oracle()
    records = [
        r
        for r in oracle["records"]
        if r["kind"] == "position" and not r["ligungi"]["standaloneDone"]
    ]
    assert len(records) > 1300  # the public oracle has 1442 records (KOM-1325 dropped the 317 bot-match ones)
    records.sort(key=lambda r: r["id"])
    return records[::2]


class TestOracleDifferential:
    def test_legal_action_ids_exact_match(
        self, eligible_records: list[dict[str, Any]]
    ) -> None:
        for rec in eligible_records:
            fen = rec["komugiFen"]
            expected = {
                _canonical_to_action_id(mv) for mv in rec["ligungi"]["legal"]
            }
            actual = ligungi_ref.legal_action_ids(fen)
            assert actual == expected, rec["id"]

    def test_terminal_verdict_matches(
        self, eligible_records: list[dict[str, Any]]
    ) -> None:
        for rec in eligible_records:
            fen = rec["komugiFen"]
            expected = rec["ligungi"]["terminal"]
            actual = ligungi_ref.outcome(fen)

            if expected is None:
                assert actual is None, rec["id"]
                continue

            assert actual is not None, rec["id"]
            if expected["reason"] == "mate":
                assert actual["reason"] in ("checkmate", "no_legal_move"), rec["id"]
            elif expected["reason"] == "insufficient":
                assert actual["reason"] == "insufficient_material", rec["id"]
            else:
                raise AssertionError(
                    f"{rec['id']}: unexpected oracle terminal reason "
                    f"{expected['reason']!r}"
                )
            assert actual["winner"] == expected["winner"], rec["id"]


class TestImportGuard:
    def test_ligungi_ref_imports_no_cy_module(self) -> None:
        source = inspect.getsource(ligungi_ref)
        tree = ast.parse(source)
        imported_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_names.add(node.module)

        banned = ("cymovegen", "cyengine", "cyboard", "cygame")
        for name in imported_names:
            assert not any(name.endswith(b) for b in banned), (
                f"ligungi_ref.py must not import {name} "
                "(it must stay independent of every Cython primitive)"
            )
