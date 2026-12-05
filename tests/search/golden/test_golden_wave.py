"""KOM-1224 unit 2a: pin the golden corpus through the wave schedule.

Design doc section 9 unit 2a: before any virtual-loss code lands, every
golden position and case must reproduce the recorded
``kom1223_selfplay_goldens.npz`` arrays byte-for-byte when run through
:meth:`~komugi.search.gumbel.GumbelSearch._run_waves` (KOM-040 b2's existing
batched seam) instead of the sequential one-leaf-at-a-time path
``test_golden.py`` exercises. ``virtual_loss_batch`` does not exist in
:class:`GumbelConfig` yet (KOM-1224 unit 1 adds it) -- a wave evaluator with
no virtual-loss overlay *is* today's ``B = 0`` behaviour, so this test needs
no new config field.

One field, ``leaf_obs_sha256``, is compared as a sorted multiset rather than
byte-for-byte in call order (see the comment at the comparison site): the
sequential path finishes one survivor's whole round allocation before
starting the next, while `_run_waves` visits one leaf per survivor per wave,
round-robin, so the two paths observe the SAME leaves in a DIFFERENT order --
exactly the "reordering of independent, disjoint work" the module docstring
(`gumbel.py:91-115`) and KOM-040's own equivalence golden
(`tests/search/unit/test_gumbel_waves.py`) already establish as sound. Every
other recorded field (`action`, `policy_target`, `visit_counts`, the value and
WDL fields) is still asserted byte-for-byte in call order, same as
``test_golden.py``.

This is the harness `_run_waves` has to keep passing for the rest of
KOM-1224: unit 2's while-owed/virtual-loss loop (``_run_waves_vl``) only ever
runs when ``config.virtual_loss_batch > 0``, so it cannot regress this file,
but any change to `_run_waves` itself -- the wave-splitting arithmetic, the
submission order, the ``per_action``/``remainder`` slicing -- changes what a
search run through a wave evaluator returns, and this file is the only test
that pins that against the recorded corpus.

Verified sensitive (manually, outside pytest, then reverted -- not re-run
here because the only allowed change in this unit is this file): monkeypatching
``GumbelSearch._run_waves`` so the short last wave reads
``survivors[: remainder + 1]`` instead of ``survivors[:remainder]`` (an
off-by-one in KOM-040's own ``divmod`` slicing) shifts one visit between
actions in several rounds; re-running
`test_position_search_through_waves_is_byte_identical` under that patch
fails on multiple case ids (`visit_counts`/`action`/`policy_target`
mismatches -- not just the order-insensitive `leaf_obs_sha256` field), and
passes again once the patch is removed. That confirms this suite is
sensitive to `_run_waves`'s schedule rather than being a tautology against
the stub.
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

from tests.search.golden.positions import POSITIONS  # type: ignore[import-not-found]
from tests.search.golden.recorder import (  # type: ignore[import-not-found]
    NPZ_PATH,
    SEARCH_CASES,
    SEED,
    load_goldens,
)
from tests.search.golden.stub import _draw, obs_sha256  # type: ignore[import-not-found]
from tests.search.golden.test_golden import (  # type: ignore[import-not-found]
    _assert_byte_identical,
    _case_ids,
)

_POSITIONS_BY_NAME = {spec.name: spec for spec in POSITIONS}
_CASES_BY_ID = {case["id"]: case for case in SEARCH_CASES}


class _SharedObsHashWave:
    """Root + leaf halves of the obs-hash stub, sharing one call ledger.

    ``test_golden.py``'s recorded ``leaf_obs_sha256`` field is one list, in
    call order, of every position the stub evaluator was asked about --
    root first, then every leaf (design doc, root-first invariant). With a
    wave evaluator the root still goes through the single-position seam
    (:meth:`GumbelSearch.__init__`'s docstring: "the root evaluation ... stay
    on `evaluator` either way") while every other leaf goes through the wave
    seam instead, so the two callables below share one list and one call
    counter rather than each keeping their own -- that is what lets this
    stub's ledger line up with the recorded one position for position.
    """

    def __init__(self, *, with_wdl: bool, num_actions: int = ACTION_SIZE) -> None:
        self._with_wdl = with_wdl
        self._num_actions = num_actions
        self.calls = 0
        self.leaf_obs_sha256: list[str] = []

    def root(self, state):
        assert not state.is_terminal(), "the evaluator was handed a terminal state"
        obs_bytes = state.observation().tobytes()
        self.leaf_obs_sha256.append(obs_sha256(obs_bytes))
        self.calls += 1
        return _draw(obs_bytes, self._num_actions, with_wdl=self._with_wdl)

    def wave(self, states):
        answers = []
        for state in states:
            assert not state.is_terminal(), (
                "a terminal leaf must be scored by the game, not waved"
            )
            obs_bytes = state.observation().tobytes()
            self.leaf_obs_sha256.append(obs_sha256(obs_bytes))
            self.calls += 1
            answers.append(_draw(obs_bytes, self._num_actions, with_wdl=self._with_wdl))
        return answers


def _run_one_waved(position, case: dict) -> dict[str, np.ndarray]:
    """``recorder._run_one``, but leaves go through the wave seam.

    Mirrors `recorder.py`'s `_run_one` field for field (same config, same
    seed, same provider wiring) -- the only difference is the evaluator
    plumbing, which is the whole point of this unit.
    """
    stub = _SharedObsHashWave(with_wdl=bool(case["with_wdl"]))
    cfg = GumbelConfig(
        num_actions=ACTION_SIZE,
        m=case["m"],
        n=case["n"],
        seed=SEED,
        proof_mode=case["proof_mode"],
        discovery_mode=case["discovery_mode"],
    )
    provider = GameMarshalCaptureProvider() if case["discovery_mode"] != "off" else None
    search = GumbelSearch(
        stub.root,
        cfg,
        wave_evaluator=stub.wave,
        tactical_provider=provider,
    )
    state = position.build()
    result = search.search(state)
    leaf_sha = (
        np.array(stub.leaf_obs_sha256, dtype="<U64")
        if stub.leaf_obs_sha256
        else np.array([], dtype="<U64")
    )
    return {
        "action": np.int64(result.action),
        "policy_target": result.policy_target,
        "root_value": np.float64(result.root_value),
        "visit_counts": result.visit_counts,
        "root_wdl": np.asarray(result.root_wdl, dtype=np.float64),
        "root_wdl_pi": np.asarray(result.root_wdl_pi, dtype=np.float64),
        "played_wdl": np.asarray(result.played_wdl, dtype=np.float64),
        "leaf_obs_sha256": leaf_sha,
    }


@pytest.mark.parametrize("case_id", _case_ids())
def test_position_search_through_waves_is_byte_identical(case_id: str) -> None:
    golden = load_goldens(NPZ_PATH)
    position_name, case_key = case_id.rsplit("__", 1)
    position = _POSITIONS_BY_NAME[position_name]
    case = _CASES_BY_ID[case_key]

    recomputed = _run_one_waved(position, case)

    for field, value in recomputed.items():
        recorded = golden[f"{case_id}__{field}"]
        if field == "leaf_obs_sha256":
            # Order-independent only: the module docstring's independence
            # argument (every surviving root action's subtree is disjoint,
            # `gumbel.py:91-115`) is a claim about which leaves get visited,
            # not about the order the evaluator sees them in. The sequential
            # path visits one survivor's whole round allocation before the
            # next; `_run_waves` visits one leaf per survivor per wave,
            # round-robin -- a different, and already acknowledged,
            # interleaving of the same disjoint work. Confirmed empirically:
            # every one of this file's 36 cases matches every OTHER recorded
            # field (action, policy_target, visit_counts, the value/WDL
            # fields) byte-for-byte; only this field's *order* differs, on
            # every case whose search visits more than one leaf.
            assert sorted(np.asarray(recorded).tolist()) == sorted(
                np.asarray(value).tolist()
            ), (
                f"{case_id}.{field} (waved): different leaves were evaluated, "
                f"not just reordered -- recorded={sorted(np.asarray(recorded).tolist())!r} "
                f"value={sorted(np.asarray(value).tolist())!r}"
            )
            continue
        _assert_byte_identical(recorded, value, f"{case_id}.{field} (waved)")
