"""KOM-1224 unit 2ii: the flag-on golden recorder (F1, throwaway tooling).

``docs/design/kom1224-virtual-loss.md`` section 9 unit 2's "Flag-on goldens"
bullet: for every golden position (``tests/search/golden/positions.py``)
crossed with the two full-search cases of ``recorder.py``'s ``SEARCH_CASES``
-- renamed here to the design doc's own names, ``"full"`` (``off_off_full``:
no proof, no discovery) and ``"full_campaign"`` (``interval_rootwin_full``:
``proof_mode="interval_v1"``, ``discovery_mode="root_win_v1"``, the
combination production campaigns actually run full searches under) -- at
``virtual_loss_batch in (4, 8)``, this records:

* the SHA-256 of the root's ``child_visits_c`` (the compact per-edge visit
  count the effective rule reads and the while-owed loop's budget argument
  is about, design §3);
* the SHA-256 of ``result.policy_target``;
* ``result.action``;
* the wave count (how many times ``_run_waves_vl`` submitted a nonempty wave
  to ``_evaluate_wave``);
* the collision count (how many ``_descend_vl`` calls returned ``"collision"``
  across the whole search, design §4);
* ``result.sims_used``.

to ``kom1224_vl_digests.json``. ``test_golden_vl.py`` asserts equality against
the current code.

**Rule version.** These digests pin ``vl1`` (design §3, F11: ``v = 1``,
stop-on-collision, real ``v_mix``, the while-owed loop) -- the identity
suffix a flag-on search's ``decision_id``/``target_id`` carry
(``modes.py``). Re-recording this file -- running this script again and
committing a changed ``kom1224_vl_digests.json`` -- is allowed ONLY alongside
a rule-version bump (``vl1`` -> ``vl2`` in ``modes.py``'s token and in this
docstring and ``test_golden_vl.py``'s). A digest that moved with no such bump
is a regression, not a re-record.

Run as a script to (re)generate the ``.json`` on **today's unmodified
code**::

  nix develop -c bash -c \
    'export PYTHONPATH=$PWD/src; python tests/search/golden/recorder_vl.py'
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from komugi.engine.action_encoding import ACTION_SIZE  # type: ignore[import-untyped]
from komugi.search.gumbel import GumbelConfig, GumbelSearch  # type: ignore[import-untyped]
from komugi.selfplay.tactical import GameMarshalCaptureProvider  # type: ignore[import-untyped]

# Loaded dynamically, not via `from tests.search.golden.X import Y`: this file
# is itself one of mypy's command-line arguments in KOM-1224's narrow unit-2ii
# check, which (with no `tests/search/__init__.py`) names it "golden.recorder_vl";
# a static absolute import of a sibling here would make mypy analyze that
# sibling too and report it as found twice ("golden.X" from this file's own
# package, "tests.search.golden.X" from `recorder.py`'s own absolute imports
# of it) -- a real conflict, not a false positive, since the two names really
# would otherwise both resolve to the same file in the same run.
_positions_module = importlib.import_module("tests.search.golden.positions")
_recorder_module = importlib.import_module("tests.search.golden.recorder")
_test_golden_wave_module = importlib.import_module("tests.search.golden.test_golden_wave")

POSITIONS: tuple[Any, ...] = _positions_module.POSITIONS
SEARCH_CASES: tuple[dict[str, Any], ...] = _recorder_module.SEARCH_CASES
SEED: int = _recorder_module.SEED
_SharedObsHashWave: Any = _test_golden_wave_module._SharedObsHashWave

JSON_PATH = Path(__file__).resolve().parent / "kom1224_vl_digests.json"

#: The rule version these digests pin (design §5, §9 unit 2, F11). Bump this,
#: and the matching token in `modes.py`, before re-recording.
RULE_VERSION = "vl1"

#: The design doc's own names for the two full-search `SEARCH_CASES`
#: (`recorder.py`) this unit covers. Full searches only (design §1): the
#: fast-search cases (`off_off_fast`, `interval_off_fast`) never run with the
#: flag on (`_gumbel_config` forwards `virtual_loss_batch=0` on every fast
#: move, design §5) and are out of scope here.
_FULL_CASE_IDS: dict[str, str] = {
    "full": "off_off_full",
    "full_campaign": "interval_rootwin_full",
}

#: F1's two treatment widths.
B_VALUES: tuple[int, ...] = (4, 8)

_CASES_BY_ID = {case["id"]: case for case in SEARCH_CASES}


def _run_one_vl(position: Any, case: dict[str, Any], b: int) -> dict[str, Any]:
    """Run one (position, case, B) search with the virtual-loss flag on.

    Mirrors `recorder.py`'s `_run_one` and `test_golden_wave.py`'s
    `_run_one_waved` (same config fields, same seed, same provider wiring):
    the only differences are `virtual_loss_batch=b` and the fields recorded,
    which is the whole point of this unit.
    """
    stub = _SharedObsHashWave(with_wdl=bool(case["with_wdl"]))
    cfg = GumbelConfig(
        num_actions=ACTION_SIZE,
        m=case["m"],
        n=case["n"],
        seed=SEED,
        proof_mode=case["proof_mode"],
        discovery_mode=case["discovery_mode"],
        virtual_loss_batch=b,
    )
    provider = GameMarshalCaptureProvider() if case["discovery_mode"] != "off" else None
    search = GumbelSearch(
        stub.root,
        cfg,
        wave_evaluator=stub.wave,
        tactical_provider=provider,
    )
    state = position.build()

    root_box: list[Any] = []
    wave_count = 0
    collision_count = 0

    original_make_node = GumbelSearch._make_node
    original_evaluate_wave = GumbelSearch._evaluate_wave
    original_descend_vl = GumbelSearch._descend_vl

    def capturing_make_node(self: GumbelSearch, state: Any, *, want_wdl: bool = False) -> Any:
        node = original_make_node(self, state, want_wdl=want_wdl)
        if not root_box:
            # `search()`'s very first `_make_node` call builds the root
            # (`gumbel.py:1762`, before any descent exists), so the first
            # node returned here is always it.
            root_box.append(node)
        return node

    def counting_evaluate_wave(
        self: GumbelSearch, wave_evaluator: Any, states: Any, masks: Any
    ) -> Any:
        nonlocal wave_count
        wave_count += 1
        return original_evaluate_wave(self, wave_evaluator, states, masks)

    def counting_descend_vl(
        self: GumbelSearch, root: Any, root_state: Any, action: int, pending: Any
    ) -> Any:
        nonlocal collision_count
        kind, path, descended_state, leaf = original_descend_vl(
            self, root, root_state, action, pending
        )
        if kind == "collision":
            collision_count += 1
        return kind, path, descended_state, leaf

    GumbelSearch._make_node = capturing_make_node
    GumbelSearch._evaluate_wave = counting_evaluate_wave
    GumbelSearch._descend_vl = counting_descend_vl
    try:
        result = search.search(state)
    finally:
        GumbelSearch._make_node = original_make_node
        GumbelSearch._evaluate_wave = original_evaluate_wave
        GumbelSearch._descend_vl = original_descend_vl

    assert root_box, "the search must have built at least the root node"
    root = root_box[0]

    return {
        "root_child_visits_sha256": hashlib.sha256(
            root.child_visits_c.tobytes()
        ).hexdigest(),
        "policy_target_sha256": hashlib.sha256(
            result.policy_target.tobytes()
        ).hexdigest(),
        "action": int(result.action),
        "wave_count": wave_count,
        "collision_count": collision_count,
        "sims_used": int(result.sims_used),
    }


def record_vl_goldens() -> dict[str, dict[str, Any]]:
    """Run every (position, full-search case, B) triple and return its digest."""
    digests: dict[str, dict[str, Any]] = {}
    for position in POSITIONS:
        for design_name, case_id in _FULL_CASE_IDS.items():
            case = _CASES_BY_ID[case_id]
            for b in B_VALUES:
                key = f"{position.name}__{design_name}__b{b}"
                digests[key] = _run_one_vl(position, case, b)
    return digests


def save_vl_goldens(path: Path = JSON_PATH) -> None:
    payload = {
        "rule_version": RULE_VERSION,
        "cases": record_vl_goldens(),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_vl_goldens(path: Path = JSON_PATH) -> dict[str, Any]:
    with path.open() as handle:
        return cast("dict[str, Any]", json.load(handle))


if __name__ == "__main__":
    save_vl_goldens()
    size = JSON_PATH.stat().st_size
    print(f"wrote {JSON_PATH} ({size} bytes)")
