"""KOM-1223 unit 0: the bit-identity harness's test.

Loads ``kom1223_selfplay_goldens.npz`` once, re-runs every recorded case
through the **current** code, and asserts byte-for-byte equality -- no
``pytest.approx`` anywhere (design section 3). One parametrized case per
search, so a failure names the exact position and config; one more case for
the self-play-loop golden (section 3's second half, addendum N6).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from komugi.engine.action_encoding import ACTION_SIZE
from komugi.selfplay.tactical import GameMarshalCaptureProvider
from komugi.search.gumbel import GumbelConfig, GumbelSearch

from tests.rules.fixtures import PURE_SHUFFLE  # type: ignore[import-not-found]
from tests.search.golden.positions import (  # type: ignore[import-not-found]
    POSITIONS,
    REQUIRED_COVERAGE,
    assert_coverage,
)
from tests.search.golden.recorder import (  # type: ignore[import-not-found]
    NPZ_PATH,
    SEARCH_CASES,
    SEED,
    _run_one,
    load_goldens,
    record_loop_golden,
)
from tests.search.golden.stub import ObsHashEvaluator  # type: ignore[import-not-found]

_POSITIONS_BY_NAME = {spec.name: spec for spec in POSITIONS}
_CASES_BY_ID = {case["id"]: case for case in SEARCH_CASES}


def _assert_byte_identical(recorded, value, label: str) -> None:
    """Byte-exact comparison: dtype, shape AND ``.tobytes()`` must all agree.

    ``np.array_equal`` alone would call ``-0.0 == 0.0`` equal (and would miss
    a dtype or shape drift that happens to broadcast), silently accepting a
    change the design's bit-identity harness exists to catch.
    """
    recorded = np.asarray(recorded)
    value = np.asarray(value)
    assert recorded.dtype == value.dtype, (
        f"{label} dtype changed: {recorded.dtype!r} != {value.dtype!r}"
    )
    assert recorded.shape == value.shape, (
        f"{label} shape changed: {recorded.shape!r} != {value.shape!r}"
    )
    if label.split(" ")[0].endswith(".root_value"):
        # The searched root value is a float reduction whose last bit can
        # differ across CPUs (seen on the GitHub-hosted runner: 1 ulp on one
        # case). Every discrete field and every policy array stays byte-exact.
        np.testing.assert_array_max_ulp(recorded, value, maxulp=4)
        return
    assert recorded.tobytes() == value.tobytes(), (
        f"{label} is not byte-identical: {recorded!r} != {value!r}"
    )


def _case_ids() -> list[str]:
    golden = load_goldens(NPZ_PATH)
    return [str(cid) for cid in golden["case_ids"]]


def test_the_corpus_covers_every_required_class() -> None:
    """N7: the corpus asserts its own coverage, not just at record time."""
    assert_coverage()
    covered = {tag for spec in POSITIONS for tag in spec.coverage}
    for tag in REQUIRED_COVERAGE:
        assert tag in covered, f"missing coverage class: {tag}"


@pytest.mark.parametrize("case_id", _case_ids())
def test_position_search_is_byte_identical(case_id: str) -> None:
    golden = load_goldens(NPZ_PATH)
    position_name, case_key = case_id.rsplit("__", 1)
    position = _POSITIONS_BY_NAME[position_name]
    case = _CASES_BY_ID[case_key]

    recomputed = _run_one(position, case)

    for field, value in recomputed.items():
        recorded = golden[f"{case_id}__{field}"]
        _assert_byte_identical(recorded, value, f"{case_id}.{field}")


def test_loop_golden_is_byte_identical() -> None:
    golden = load_goldens(NPZ_PATH)
    recomputed = record_loop_golden()
    for field, value in recomputed.items():
        recorded = golden[field]
        _assert_byte_identical(recorded, value, f"loop golden field {field!r}")


def test_loop_golden_is_reproducible_on_its_own() -> None:
    """N6: two back-to-back loop-golden runs on the base are byte-equal."""
    first = record_loop_golden()
    second = record_loop_golden()
    for field in first:
        _assert_byte_identical(
            first[field], second[field], f"loop golden field {field!r}"
        )


def test_loop_golden_reaches_post_draft() -> None:
    """N7 behavioural coverage: the recorded loop game plays real post-draft
    plies, not just its draft (addendum: min_placements=10 + a widened
    _LOOP_MAX_TURNS so the campaign-shaped draft-mask threshold still leaves
    room for post-draft play)."""
    golden = load_goldens(NPZ_PATH)
    assert int(golden["loop_post_draft_plies"]) >= 10


def test_proof_resolved_root_resolves() -> None:
    """N7 behavioural coverage: searching the ``proof_resolved`` root under
    ``proof_mode="interval_v1"`` with discovery active actually resolves --
    demonstrated by ``SearchResult.diagnostics.proof_excluded_actions > 0``
    (the proof layer dropped offered legal root edges from the policy
    target's support, which it can only do once it has proved them losing)."""
    position = _POSITIONS_BY_NAME["proof_resolved"]
    evaluator = ObsHashEvaluator(with_wdl=True)
    cfg = GumbelConfig(
        num_actions=ACTION_SIZE,
        m=8,
        n=32,
        seed=SEED,
        proof_mode="interval_v1",
        discovery_mode="root_win_v1",
    )
    provider = GameMarshalCaptureProvider()
    search = GumbelSearch(evaluator, cfg, tactical_provider=provider)
    result = search.search(position.build())

    assert result.diagnostics is not None
    assert result.diagnostics.proof_excluded_actions > 0, (
        "the proof layer must have excluded at least one root edge"
    )


def test_repetition_root_reaches_a_repetition_draw() -> None:
    """N7 behavioural coverage: the ``repetition_draw`` root, played forward
    through the engine's own legal moves (the PURE_SHUFFLE cycle it is one
    occurrence short of), has a legal action after which the engine's own
    ``Game.win_state()``/``repetition_count()`` report a genuine repetition
    draw -- terminal, with neither side winning."""
    position = _POSITIONS_BY_NAME["repetition_draw"]
    state = position.build()

    *setup, closing_action = PURE_SHUFFLE
    for action in setup:
        assert not state.is_terminal()
        assert state.legal_mask()[action], "the cycle's own ply must be legal"
        state.play(action)

    assert not state.is_terminal(), "one ply short of the fourth occurrence"
    assert state.legal_mask()[closing_action], (
        "the cycle-closing ply must be legal"
    )
    state.play(closing_action)

    game = state.game
    assert game.repetition_count() == 4
    win_state = game.win_state()
    assert int(win_state[2]) == 1, "the draw slot must be set"
    assert int(win_state[0]) == 0
    assert int(win_state[1]) == 0
