"""KOM-1223 unit 0: the golden recorder (throwaway tooling, design section 3).

Not shipped under ``src/``. Builds and reloads
``kom1223_selfplay_goldens.npz`` -- the bit-identity harness's one golden
file -- and is imported by both the recording script (``__main__`` below)
and ``test_golden.py``, so the two never drift on what a "case" means.

Run as a script to (re)generate the ``.npz`` on **today's unmodified code**::

  nix develop .#test -c bash -c \
    'export PYTHONPATH=$PWD/src; python tests/search/golden/recorder.py'
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from komugi.search.gumbel import GumbelConfig, GumbelSearch
from komugi.selfplay.adapter import GameState
from komugi.selfplay.tactical import GameMarshalCaptureProvider
from komugi.train.shards import ShardWriter
from komugi.config import SelfPlayConfig
from komugi.selfplay.worker import SelfPlayWorker, WorkerConfig
from komugi.selfplay.records import SCHEMA

from tests.rules.fixtures import start_mode  # type: ignore[import-not-found]

from tests.search.golden.positions import POSITIONS, PositionSpec, assert_coverage  # type: ignore[import-not-found]
from tests.search.golden.stub import ObsHashEvaluator, ObsHashBatchEvaluator, obs_sha256  # type: ignore[import-not-found]

NPZ_PATH = Path(__file__).resolve().parent / "kom1223_selfplay_goldens.npz"

#: Budgets x proof/discovery/wdl combos recorded for every position (design
#: section 3's full cross product is cut down -- addendum does not require
#: every combination, only "every ... search/modes.py accepts" to be
#: represented at least once across the corpus; the deliberately small set
#: below keeps the committed .npz under the 2 MB ceiling).
SEARCH_CASES: tuple[dict[str, Any], ...] = (
    {"id": "off_off_fast", "m": 8, "n": 32, "proof_mode": "off", "discovery_mode": "off", "with_wdl": False},
    {"id": "off_off_full", "m": 32, "n": 256, "proof_mode": "off", "discovery_mode": "off", "with_wdl": True},
    {"id": "interval_off_fast", "m": 8, "n": 32, "proof_mode": "interval_v1", "discovery_mode": "off", "with_wdl": True},
    {"id": "interval_rootwin_full", "m": 32, "n": 256, "proof_mode": "interval_v1", "discovery_mode": "root_win_v1", "with_wdl": True},
)

SEED = 1223


def _run_one(position: PositionSpec, case: dict[str, Any]) -> dict[str, np.ndarray]:
    evaluator = ObsHashEvaluator(with_wdl=bool(case["with_wdl"]))
    cfg = GumbelConfig(
        num_actions=37341,
        m=case["m"],
        n=case["n"],
        seed=SEED,
        proof_mode=case["proof_mode"],
        discovery_mode=case["discovery_mode"],
    )
    provider = GameMarshalCaptureProvider() if case["discovery_mode"] != "off" else None
    search = GumbelSearch(evaluator, cfg, tactical_provider=provider)
    state = position.build()
    result = search.search(state)
    leaf_sha = np.array(evaluator.leaf_obs_sha256, dtype="<U64") if evaluator.leaf_obs_sha256 else np.array([], dtype="<U64")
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


def record_position_goldens() -> dict[str, np.ndarray]:
    """Run every (position, case) pair and return its flat npz-ready fields."""
    assert_coverage()
    flat: dict[str, np.ndarray] = {}
    case_ids: list[str] = []
    for position in POSITIONS:
        for case in SEARCH_CASES:
            case_id = f"{position.name}__{case['id']}"
            case_ids.append(case_id)
            for field, value in _run_one(position, case).items():
                flat[f"{case_id}__{field}"] = value
    flat["case_ids"] = np.array(case_ids, dtype="<U64")
    return flat


#: Small, fixed campaign-shaped budgets for the loop golden -- real worker
#: wiring, not the production budgets, so the gate finishes quickly.
LOOP_SEED = 20261123

#: The real worker plays one game "to the engine's adjudication" with no ply
#: cap of its own (``SelfPlayWorker.play_game``). The loop golden shortens
#: ``Game.max_turns()`` -- read from this module attribute at call time, so
#: patching it here takes effect immediately -- to bound one golden game to a
#: handful of plies via the ordinary turn-cap draw, rather than inventing a
#: ply cap the real worker does not have. Not production's 512: the golden
#: only has to be internally reproducible (N6's "two runs are byte-equal"),
#: not aligned with a live campaign's cap.
#:
#: ``Game._turns`` counts every ply including draft placements.
#: ``SelfPlayConfig.min_placements=10`` below (the campaign draft-mask
#: threshold) withholds 終 from each side until it has placed 10 pieces, so
#: the draft now runs considerably longer than the old ``min_placements=0``
#: default's 3-ply draft. 120 is the addendum's own ceiling for this knob;
#: it leaves comfortably more than the 10-ply post-draft floor once both
#: sides have cleared the threshold, while one run (``m=4, n=8``) still
#: finishes in well under a second.
_LOOP_MAX_TURNS = 120


def record_loop_golden() -> dict[str, np.ndarray]:
    """Play one short real-worker game and return the loop golden's fields.

    Real adapter, real tactical provider, real :class:`ShardWriter` -- only
    the network is the obs-hash stub, wrapped as an in-process
    :class:`~komugi.selfplay.inference.BatchEvaluator` (addendum N6). The
    writer's ``flush_every_seconds`` is set so large no clock-triggered seal
    can happen inside one run; the harness flushes explicitly at the end, so
    shard bytes never depend on wall-clock time.
    """
    import komugi.engine.observation as observation_mod

    previous_max_turns = observation_mod.MAX_TURNS
    observation_mod.MAX_TURNS = _LOOP_MAX_TURNS
    try:
        return _record_loop_golden_inner()
    finally:
        observation_mod.MAX_TURNS = previous_max_turns


def _record_loop_golden_inner() -> dict[str, np.ndarray]:
    import komugi.selfplay.worker as worker_mod

    # `finalize_rows` is called once, inside `play_game`, with the exact list
    # of `PendingRow`s the one game just played -- each already carrying its
    # own `in_draft` bit (worker.py's per-ply read, not re-derived here).
    # Wrapping the module-level name this one call resolves at call time lets
    # this count come from the worker's own rows/state rather than a second
    # game.
    orig_finalize_rows = worker_mod.finalize_rows
    post_draft_plies: list[int] = []

    def _counting_finalize_rows(rows, *args, **kwargs):
        post_draft_plies.append(sum(1 for row in rows if not row.in_draft))
        return orig_finalize_rows(rows, *args, **kwargs)

    worker_mod.finalize_rows = _counting_finalize_rows
    try:
        with start_mode("advanced"), tempfile.TemporaryDirectory() as shard_dir:
            selfplay = SelfPlayConfig(
                workers=1,
                process_batch_size=1,
                gumbel_m_full=4,
                gumbel_n_full=8,
                gumbel_m_fast=4,
                gumbel_n_fast=8,
                prob_fast=0.5,
                draw_score=0.0,
                proof_mode="interval_v1",
                discovery_mode="root_win_v1",
                engine_rules="ligungi",
                min_placements=10,
            )
            batch_eval = ObsHashBatchEvaluator()
            writer = ShardWriter(shard_dir, SCHEMA, flush_every_seconds=1.0e9)
            worker = SelfPlayWorker(
                batch_eval,
                selfplay,
                WorkerConfig(worker_id=0, incarnation=0, run_seed=LOOP_SEED, games=1, shard_dir=shard_dir),
                writer,
            )
            rows_written = worker.play_game(0)
            writer.close()
            shard_paths = sorted(writer.sealed_shards)
            shard_bytes = b"".join(path.read_bytes() for path in shard_paths)
    finally:
        worker_mod.finalize_rows = orig_finalize_rows
    import hashlib

    assert len(post_draft_plies) == 1, "play_game must finalize rows exactly once"

    return {
        "loop_rows_written": np.int64(rows_written),
        "loop_post_draft_plies": np.int64(post_draft_plies[0]),
        "loop_shard_sha256": np.array([hashlib.sha256(shard_bytes).hexdigest()], dtype="<U64"),
        "loop_leaf_obs_sha256": np.array(batch_eval.leaf_obs_sha256, dtype="<U64"),
    }


def save_goldens(path: Path = NPZ_PATH) -> None:
    flat = record_position_goldens()
    flat.update(record_loop_golden())
    np.savez_compressed(path, **flat)


def load_goldens(path: Path = NPZ_PATH) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


if __name__ == "__main__":
    save_goldens()
    size = NPZ_PATH.stat().st_size
    print(f"wrote {NPZ_PATH} ({size} bytes)")
