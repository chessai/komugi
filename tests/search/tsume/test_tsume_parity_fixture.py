"""KOM-1355 Unit 5a (KOM-1381): the TS parity fixture's Python reproduction test (U3, V2).

``kom1355_tsume_parity.json`` is its generator's output, reused here read-only: every row must
reproduce exactly against ``verify_opponent_mate``, the same reference the generator ran. This is
the fixture's other half of the ``--check`` integrity story -- ``--check`` catches drift in the
file against the generator; this test catches drift in the generator's own reference
(``tsume_check.py``) against the committed file.

No test here sets ``GUNGI_MODE``: positions are built with ``board_from_fen``, never the game
layer that reads it at import time.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from komugi.engine.cyboard import board_from_fen
from komugi.search.tsume_check import verify_opponent_mate

_FIXTURE_PATH = (
    Path(__file__).resolve().parents[3]
    / "packages"
    / "engine"
    / "test"
    / "fixtures"
    / "kom1355_tsume_parity.json"
)


def _load_rows() -> list[dict[str, Any]]:
    payload = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = payload["rows"]
    return rows


def test_python_reproduces_parity_fixture() -> None:
    rows = _load_rows()
    assert len(rows) == 338
    for row in rows:
        result = verify_opponent_mate(
            board_from_fen(row["fen"]),
            row["rules"],
            row["budget"],
            max_plies=row["plies"],
        )
        assert (result.verdict, result.nodes, list(result.line)) == (
            row["verdict"],
            row["nodes"],
            row["line"],
        ), row["fen"]
