"""Behaviour suite for KOM-1240 U2b's ``SelfPlaySupervisor`` (spawned, CPU).

``SelfPlaySupervisor`` (``komugi.selfplay.orchestrate``) drives the per-lane
bucket async loop: non-blocking ``start``/``poll``/``publish``/``stop`` over
real spawned processes, ordered bucket closure (it is the single CLOSED
writer), and crash-safe resume across both a restarted incarnation and a
restarted supervisor *process*. Every test here monkeypatches
``orchestrate.worker_main``/``orchestrate.serve_shard`` to the module-level
stubs in ``supervisor_rig.py`` (same pattern as ``test_multi_shard.py``), so
no model, no real search and no GPU is ever involved -- the subject matter is
process supervision, not inference.
"""

from __future__ import annotations

import json
import multiprocessing
import time
from pathlib import Path
from typing import Any

import pytest

import orchestrate_rig as rig
import supervisor_rig as srig
from komugi.config import SelfPlayConfig
from komugi.selfplay.asyncloop import (
    BucketSpec,
    bucket_shard_root,
    closed_path,
    is_closed,
    lane_done_path,
    read_lane_dones,
    write_bucket_spec,
)
from komugi.selfplay.inference import InferenceConfig
from komugi.selfplay.orchestrate import (
    OrchestratorConfig,
    SelfPlaySupervisor,
    SupervisorConfig,
)
from komugi.selfplay.records import SCHEMA
from komugi.train.shards import ShardReader


@pytest.fixture(autouse=True)
def _kill_leftover_children() -> Any:
    """Safety net: a failed assertion must not leak a child into the next test."""
    yield
    for proc in multiprocessing.active_children():
        proc.kill()
        proc.join(10.0)


def make_orchestrator(tmp_path: Path, **overrides: Any) -> OrchestratorConfig:
    """A valid ``OrchestratorConfig``; ``shard_root`` is replaced per incarnation
    by the supervisor, so the value here is never actually read.
    """
    fields: dict[str, Any] = {
        "run_seed": 20261126,
        "workers": 1,
        "games_per_worker": 2,
        "shard_root": str(tmp_path / "unused-shard-root"),
        "liveness_timeout_s": 10.0,
        "drain_timeout_s": 10.0,
        "first_shard_grace_s": 10.0,
        "max_shard_restarts": 2,
        "restart_window_s": 3600.0,
    }
    fields.update(overrides)
    return OrchestratorConfig(**fields)


def make_selfplay(**overrides: Any) -> SelfPlayConfig:
    return SelfPlayConfig(**srig.tiny_selfplay_fields(**overrides))


def make_inference(**overrides: Any) -> InferenceConfig:
    return InferenceConfig(**srig.tiny_inference_fields(**overrides))


def _game_ids_in_bucket(root: str, bucket: int) -> list[int]:
    """Every ``game_id`` written under bucket `bucket`'s shards, across lanes."""
    ids: list[int] = []
    shards_root = bucket_shard_root(root, bucket)
    if not shards_root.is_dir():
        return ids
    for leaf in sorted(shards_root.iterdir()):
        if not leaf.is_dir():
            continue
        reader = ShardReader(leaf, schema=SCHEMA)
        for row in reader:
            ids.append(int(row["game_id"].item()))
    return ids


def _patch_stubs(monkeypatch: pytest.MonkeyPatch, worker_main: Any) -> None:
    import komugi.selfplay.orchestrate as orchestrate

    monkeypatch.setattr(orchestrate, "worker_main", worker_main)
    monkeypatch.setattr(orchestrate, "serve_shard", srig.recording_stub_server)


# ---------------------------------------------------------------------------
# 1. ordered bucket closure, clean stop
# ---------------------------------------------------------------------------


def test_supervisor_closes_buckets_in_order_and_stops_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_stubs(monkeypatch, srig.bucket_stub_worker_main)
    root = tmp_path / "root"
    write_bucket_spec(str(root), BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0))
    write_bucket_spec(str(root), BucketSpec(bucket=1, run_seed=2, book_path="", book_fraction=0.0))

    before_shm = rig.shm_snapshot()
    config = SupervisorConfig(
        root=str(root),
        first_bucket=0,
        end_bucket=2,
        orchestrator=make_orchestrator(tmp_path, workers=1, games_per_worker=2),
    )
    supervisor = SelfPlaySupervisor(srig.stub_factory, config, make_selfplay(), make_inference())
    supervisor.start()
    try:
        assert srig.wait_until(lambda: not supervisor.poll().running, timeout_s=30.0)
    finally:
        supervisor.stop(timeout_s=5.0)

    status = supervisor.poll()
    assert status.fatal is None
    assert status.closed == (0, 1)
    assert is_closed(str(root), 0)
    assert is_closed(str(root), 1)
    assert not multiprocessing.active_children()
    assert rig.new_shm_survivors(before_shm) == set()


# ---------------------------------------------------------------------------
# 2. a killed worker restarts the shard; game ids stay unique per bucket
# ---------------------------------------------------------------------------


def test_a_killed_worker_restarts_the_shard_and_buckets_stay_unique(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_stubs(monkeypatch, srig.bucket_stub_worker_main)
    monkeypatch.setenv(srig.SLOW_WORKER_ENV, "1")
    root = tmp_path / "root"
    write_bucket_spec(str(root), BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0))
    write_bucket_spec(str(root), BucketSpec(bucket=1, run_seed=2, book_path="", book_fraction=0.0))

    config = SupervisorConfig(
        root=str(root),
        first_bucket=0,
        end_bucket=2,
        orchestrator=make_orchestrator(tmp_path, workers=2, games_per_worker=12),
    )
    supervisor = SelfPlaySupervisor(
        srig.stub_factory, config, make_selfplay(workers=2), make_inference()
    )
    supervisor.start()
    done_worker = 0  # worker 0 plays at the default pace; worker 1 is deliberately slow
    victim = 1
    try:
        assert srig.wait_until(
            lambda: lane_done_path(str(root), 0, done_worker, 0).exists(),
            timeout_s=30.0,
            interval_s=0.02,
        )

        victim_proc = srig.find_child(f"komugi-worker-{victim}-r0")
        assert victim_proc is not None, (
            "victim worker already exited before the kill -- widen the "
            "mid-bucket window (games_per_worker / row delay)"
        )
        victim_proc.kill()

        assert srig.wait_until(lambda: supervisor.poll().restarts >= 1, timeout_s=30.0)
        assert srig.wait_until(lambda: not supervisor.poll().running, timeout_s=60.0)
    finally:
        supervisor.stop(timeout_s=5.0)

    status = supervisor.poll()
    assert status.fatal is None
    assert status.restarts == 1
    assert status.closed == (0, 1)

    for bucket in (0, 1):
        ids = _game_ids_in_bucket(str(root), bucket)
        assert len(ids) == len(set(ids)), f"duplicate game_id in bucket {bucket}: {ids}"

    dones = read_lane_dones(str(root), 0)
    done_marker = next(d for d in dones if d.worker_id == done_worker)
    assert done_marker.incarnation == 0  # never replayed: its lane was skipped
    victim_marker = next(d for d in dones if d.worker_id == victim)
    assert victim_marker.incarnation == 1  # replayed under the restarted incarnation


# ---------------------------------------------------------------------------
# 3. restart budget exhaustion is fatal; no PAUSED file
# ---------------------------------------------------------------------------


def test_restart_budget_exhaustion_is_fatal_and_writes_no_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_stubs(monkeypatch, srig.always_failing_worker_main)
    root = tmp_path / "root"
    write_bucket_spec(str(root), BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0))

    config = SupervisorConfig(
        root=str(root),
        first_bucket=0,
        end_bucket=1,
        orchestrator=make_orchestrator(
            tmp_path, workers=1, games_per_worker=1, max_shard_restarts=0
        ),
    )
    supervisor = SelfPlaySupervisor(srig.stub_factory, config, make_selfplay(), make_inference())
    supervisor.start()

    assert srig.wait_until(lambda: not supervisor.poll().running, timeout_s=30.0)

    status = supervisor.poll()
    assert status.fatal is not None
    assert status.restarts == 0
    assert not multiprocessing.active_children()
    assert not (root / "PAUSED").exists()


# ---------------------------------------------------------------------------
# 4. resume: a fresh supervisor regenerates open buckets, keeps closed ones
# ---------------------------------------------------------------------------


def test_resume_regenerates_open_buckets_and_keeps_closed_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_stubs(monkeypatch, srig.bucket_stub_worker_main)
    monkeypatch.setenv(srig.ROW_DELAY_ENV, "0.1")
    root = tmp_path / "root"
    write_bucket_spec(str(root), BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0))

    orchestrator = make_orchestrator(tmp_path, workers=1, games_per_worker=20)
    config1 = SupervisorConfig(
        root=str(root), first_bucket=0, end_bucket=2, orchestrator=orchestrator
    )
    sup1 = SelfPlaySupervisor(srig.stub_factory, config1, make_selfplay(), make_inference())
    sup1.start()
    old_files: dict[Path, bytes] = {}
    try:
        assert srig.wait_until(lambda: is_closed(str(root), 0), timeout_s=30.0)
        closed0_bytes = closed_path(str(root), 0).read_bytes()
        closed0_mtime = closed_path(str(root), 0).stat().st_mtime

        write_bucket_spec(str(root), BucketSpec(bucket=1, run_seed=2, book_path="", book_fraction=0.0))
        assert srig.wait_until(
            lambda: any(bucket_shard_root(str(root), 1).rglob("*.npz")), timeout_s=30.0
        )
        old_files = {
            p: p.read_bytes() for p in bucket_shard_root(str(root), 1).rglob("*.npz")
        }
        assert old_files
        assert not is_closed(str(root), 1)
    finally:
        sup1.stop(timeout_s=10.0)
    assert not multiprocessing.active_children()
    assert not is_closed(str(root), 1)

    config2 = SupervisorConfig(
        root=str(root), first_bucket=0, end_bucket=2, orchestrator=orchestrator
    )
    sup2 = SelfPlaySupervisor(srig.stub_factory, config2, make_selfplay(), make_inference())
    sup2.start()
    try:
        for path in old_files:
            assert not path.exists(), f"{path} should have been wiped by reset_open_buckets"
        assert closed_path(str(root), 0).read_bytes() == closed0_bytes
        assert closed_path(str(root), 0).stat().st_mtime == closed0_mtime

        assert srig.wait_until(lambda: not sup2.poll().running, timeout_s=30.0)
    finally:
        sup2.stop(timeout_s=10.0)

    status = sup2.poll()
    assert status.fatal is None
    assert status.closed == (0, 1)

    ids = _game_ids_in_bucket(str(root), 1)
    assert len(ids) == orchestrator.games_per_worker
    assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# 5. a parked worker is not restarted
# ---------------------------------------------------------------------------


def test_a_parked_worker_is_not_restarted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_stubs(monkeypatch, srig.bucket_stub_worker_main)
    root = tmp_path / "root"
    liveness_timeout_s = 2.0

    config = SupervisorConfig(
        root=str(root),
        first_bucket=0,
        end_bucket=1,
        orchestrator=make_orchestrator(
            tmp_path, workers=1, games_per_worker=1, liveness_timeout_s=liveness_timeout_s
        ),
    )
    supervisor = SelfPlaySupervisor(srig.stub_factory, config, make_selfplay(), make_inference())
    supervisor.start()
    try:
        time.sleep(3 * liveness_timeout_s)
        assert supervisor.poll().restarts == 0

        write_bucket_spec(str(root), BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0))
        assert srig.wait_until(lambda: not supervisor.poll().running, timeout_s=30.0)
    finally:
        supervisor.stop(timeout_s=5.0)

    status = supervisor.poll()
    assert status.fatal is None
    assert status.restarts == 0
    assert status.closed == (0,)


# ---------------------------------------------------------------------------
# 6. a lane that stops beating mid-bucket is restarted; its sibling is parked
# ---------------------------------------------------------------------------


def test_a_lane_that_stops_beating_mid_bucket_is_restarted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_stubs(monkeypatch, srig.bucket_stub_worker_main)
    monkeypatch.setenv(srig.FREEZE_WORKER_ENV, "1")
    root = tmp_path / "root"
    write_bucket_spec(str(root), BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0))
    # bucket 1's gate is withheld: worker 0 parks there once it finishes bucket 0.

    liveness_timeout_s = 2.0
    config = SupervisorConfig(
        root=str(root),
        first_bucket=0,
        end_bucket=2,
        orchestrator=make_orchestrator(
            tmp_path, workers=2, games_per_worker=4, liveness_timeout_s=liveness_timeout_s
        ),
    )
    supervisor = SelfPlaySupervisor(
        srig.stub_factory, config, make_selfplay(workers=2), make_inference()
    )
    supervisor.start()
    try:
        assert srig.wait_until(
            lambda: lane_done_path(str(root), 0, 0, 0).exists(), timeout_s=30.0
        )
        assert srig.wait_until(
            lambda: supervisor.poll().restarts >= 1,
            timeout_s=3 * liveness_timeout_s + 30.0,
        )
    finally:
        supervisor.stop(timeout_s=3.0)

    status = supervisor.poll()
    assert status.restarts >= 1
    assert status.fatal is None


# ---------------------------------------------------------------------------
# 7. publish count survives a restart
# ---------------------------------------------------------------------------


def test_publish_count_survives_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_stubs(monkeypatch, srig.bucket_stub_worker_main)
    record_dir = tmp_path / "server-records"
    record_dir.mkdir()
    monkeypatch.setenv(srig.SERVER_RECORD_DIR_ENV, str(record_dir))

    root = tmp_path / "root"
    write_bucket_spec(str(root), BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0))

    config = SupervisorConfig(
        root=str(root),
        first_bucket=0,
        end_bucket=1,
        orchestrator=make_orchestrator(tmp_path, workers=1, games_per_worker=12),
    )
    supervisor = SelfPlaySupervisor(srig.stub_factory, config, make_selfplay(), make_inference())
    supervisor.start()
    try:
        assert supervisor.publish("/tmp/komugi-checkpoint-a.pt") == 1
        assert supervisor.publish("/tmp/komugi-checkpoint-b.pt") == 2

        assert srig.wait_until(
            lambda: srig.find_child("komugi-worker-0-r0") is not None, timeout_s=10.0
        )
        victim = srig.find_child("komugi-worker-0-r0")
        assert victim is not None
        victim.kill()

        record = record_dir / "komugi-server-0-r1.json"
        assert srig.wait_until(lambda: record.exists(), timeout_s=30.0)
        payload = json.loads(record.read_text(encoding="utf-8"))
        assert payload["swap_cell_count"] == 2
    finally:
        supervisor.stop(timeout_s=5.0)
