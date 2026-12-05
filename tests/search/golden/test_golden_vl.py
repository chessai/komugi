"""KOM-1224 unit 2ii: the flag-on golden harness's test (F1).

Loads ``kom1224_vl_digests.json`` once, re-runs every recorded (position,
full-search case, ``B``) triple through the **current** code via
``recorder_vl.py``, and asserts equality against the recorded digests -- no
``pytest.approx`` anywhere, matching ``test_golden.py``'s own bit-identity
discipline. One parametrized case per triple, so a failure names the exact
position, case and ``B``.

**Rule version.** These digests pin ``vl1`` (design doc
``docs/design/kom1224-virtual-loss.md`` §3, §5, F11). Re-recording this file
-- running ``recorder_vl.py`` again and committing a changed
``kom1224_vl_digests.json`` -- is allowed ONLY alongside a rule-version bump
(``vl1`` -> ``vl2`` in ``modes.py``'s identity token, in ``recorder_vl.py``'s
``RULE_VERSION`` and in this docstring). A digest that moved with no such
bump is a regression, not a re-record, and this file's
``test_rule_version_is_pinned`` fails loudly either way the two drift apart.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from .recorder_vl import (  # relative: see recorder_vl.py's own note on why
    # this and `positions.py`/`recorder.py` (re-exported here as `POSITIONS`/
    # `SEARCH_CASES`, so this file never imports them a second way itself)
    # are reached through `recorder_vl.py` rather than a second, independent
    # `tests.search.golden.X` absolute import of each.
    JSON_PATH,
    POSITIONS,
    RULE_VERSION,
    SEARCH_CASES,
    _run_one_vl,
    load_vl_goldens,
)

_POSITIONS_BY_NAME = {spec.name: spec for spec in POSITIONS}
_CASES_BY_ID = {case["id"]: case for case in SEARCH_CASES}

#: Kept in lockstep with `recorder_vl.py`'s own mapping -- this file does not
#: import it directly only because `recorder_vl.py` keeps it private
#: (`_FULL_CASE_IDS`); `test_the_recorded_cases_match_recorder_vl` below
#: checks the two never drift by re-deriving the key set `recorder_vl.py`
#: actually wrote and comparing it to this file's.
_FULL_CASE_IDS: dict[str, str] = {
    "full": "off_off_full",
    "full_campaign": "interval_rootwin_full",
}
_B_VALUES: tuple[int, ...] = (4, 8)


def _case_keys() -> list[str]:
    golden = load_vl_goldens(JSON_PATH)
    return sorted(golden["cases"])


def test_rule_version_is_pinned() -> None:
    """The committed digests must say which overlay rule version they pin."""
    golden = load_vl_goldens(JSON_PATH)
    assert golden["rule_version"] == RULE_VERSION


def test_the_recorded_cases_match_recorder_vl() -> None:
    """The committed key set equals exactly what `recorder_vl.py` would write
    today (every position x `{full, full_campaign}` x `B in {4, 8}`), so an
    added/removed golden position or case cannot silently narrow coverage."""
    golden = load_vl_goldens(JSON_PATH)
    expected = {
        f"{position.name}__{design_name}__b{b}"
        for position in POSITIONS
        for design_name in _FULL_CASE_IDS
        for b in _B_VALUES
    }
    assert set(golden["cases"]) == expected


@pytest.mark.parametrize("case_key", _case_keys())
def test_flag_on_search_is_pinned(case_key: str) -> None:
    golden = load_vl_goldens(JSON_PATH)
    recorded = golden["cases"][case_key]

    position_name, design_name, b_token = case_key.rsplit("__", 2)
    position = _POSITIONS_BY_NAME[position_name]
    case = _CASES_BY_ID[_FULL_CASE_IDS[design_name]]
    b = int(b_token[len("b") :])

    recomputed = _run_one_vl(position, case, b)

    for field, value in recomputed.items():
        assert value == recorded[field], (
            f"{case_key}.{field} drifted: recorded={recorded[field]!r} "
            f"value={value!r} -- if this is a deliberate rule change, bump "
            f"the rule version (vl1 -> vl2) in modes.py, recorder_vl.py and "
            f"this file before re-recording"
        )
