"""KOM-1240 U4b: the swap-ack gate against a real ``SelfPlaySupervisor``.

Only ``orchestrate.worker_main`` is monkeypatched (to
``supervisor_rig.bucket_stub_worker_main``); every server shard runs the real
``serve_shard``, built by the real ``factory.small_serving_net``, so a publish
goes through a real ``_HotSwap`` loader and lands a real ack in
``swap_acks/``. This lives under ``tests/selfplay/behavior`` because it needs
``supervisor_rig``, importable only from its own directory (U4b §3.4).

The stub workers never ring a doorbell, so every swap applies at the loader's
own idle poll -- no traffic is added here to provoke one (U4b §3.5 hazard).
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import time
from pathlib import Path
from typing import Any

import pytest

import supervisor_rig as srig
from komugi.campaign import boundary as boundary_checks
from komugi.campaign import factory
from komugi.campaign import pinned
from komugi.campaign.factory import CHECKPOINT_ENV, NET_ENV, SMALL_CONFIG, SMALL_NET
from komugi.config import SelfPlayConfig
from komugi.net import KomugiNet
from komugi.selfplay import orchestrate
from komugi.selfplay.asyncloop import BucketSpec, read_swap_acks, write_bucket_spec
from komugi.selfplay.inference import InferenceConfig
from komugi.selfplay.orchestrate import OrchestratorConfig, SelfPlaySupervisor, SupervisorConfig
from komugi.train.checkpoint import save_checkpoint
from komugi.train.digest import canonical_digest, parameter_keys

ROW_DELAY_S = 0.05
GAMES_PER_WORKER = 400
"""Keeps every lane open for ~20s at :data:`ROW_DELAY_S`: ample slack for a
publish, a kill or a SIGSTOP, an ack wait and a bound wait in one test."""

_STARTUP_GRACE_S = 2.0
"""Wait after ``start()`` before the first publish (an open contract detail,
chosen simplest here): the initial incarnation's servers call
``model_factory`` -- which reads ``CHECKPOINT_ENV`` -- only once they actually
run, some time after ``Process.start()`` returns. Publishing immediately
races that first read: whichever value ``CHECKPOINT_ENV`` holds when the
spawned process gets there wins, not necessarily the one this fixture set
before ``start()``. A real campaign never races this because nothing
publishes before self-play is already up; this fixed grace is this test
suite's stand-in for that ordering."""


@pytest.fixture(autouse=True)
def _kill_leftover_children() -> Any:
    """Safety net: a failed assertion must not leak a real child process."""
    yield
    for proc in multiprocessing.active_children():
        proc.kill()
        proc.join(10.0)


def _publish_checkpoint(directory: Path, step: int) -> tuple[Path, str]:
    """Save a verifying small-net checkpoint; return its path and sha256."""
    net = KomugiNet(SMALL_CONFIG)
    path = save_checkpoint(directory, step, net.state_dict(), {}, {})
    sha256 = canonical_digest(net.state_dict(), parameter_keys(net)).sha256
    return path, sha256


def _make_supervisor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    *,
    shards: int,
    workers: int,
) -> SelfPlaySupervisor:
    """A real supervisor over the real ``serve_shard``, only ``worker_main`` stubbed."""
    monkeypatch.setattr(orchestrate, "worker_main", srig.bucket_stub_worker_main)
    monkeypatch.setenv(srig.ROW_DELAY_ENV, str(ROW_DELAY_S))
    monkeypatch.setenv(NET_ENV, SMALL_NET)
    initial_path, _ = _publish_checkpoint(tmp_path / "initial", 1)
    monkeypatch.setenv(CHECKPOINT_ENV, str(initial_path))

    write_bucket_spec(
        str(root), BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0)
    )
    config = SupervisorConfig(
        root=str(root),
        first_bucket=0,
        end_bucket=1,
        orchestrator=OrchestratorConfig(
            run_seed=20261126,
            workers=workers,
            games_per_worker=GAMES_PER_WORKER,
            shard_root=str(tmp_path / "unused-shard-root"),
            liveness_timeout_s=10.0,
            drain_timeout_s=10.0,
            first_shard_grace_s=10.0,
            max_shard_restarts=2,
            restart_window_s=3600.0,
        ),
    )
    selfplay = SelfPlayConfig(**srig.tiny_selfplay_fields(workers=workers, games_in_flight=1))
    inference = InferenceConfig(**srig.tiny_inference_fields(shards=shards))
    return SelfPlaySupervisor(factory.small_serving_net, config, selfplay, inference)


def _health() -> boundary_checks.SelfPlayHealth:
    return boundary_checks.SelfPlayHealth(fatal=None, finished=False)


def test_a_publish_reaches_every_server_and_passes_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every shard acks the real publish with the real digest; the gate passes."""
    root = tmp_path / "root"
    supervisor = _make_supervisor(tmp_path, monkeypatch, root, shards=2, workers=2)
    supervisor.start()
    time.sleep(_STARTUP_GRACE_S)
    try:
        ack_dir = supervisor.poll().ack_dir
        assert ack_dir

        b_path, expected_sha256 = _publish_checkpoint(tmp_path / "b", 2)
        record = factory.publish_to_server(supervisor, str(b_path), log_dir=ack_dir)
        assert record.count == 1

        evidence = boundary_checks.collect_swap_evidence(
            ack_dir,
            iteration=0,
            publish=record.count,
            path=record.path,
            published_at=record.published_at,
            expected_sha256=expected_sha256,
            shards=2,
            bound_s=30.0,
            health=_health,
        )
        outcome = boundary_checks.BoundaryOutcome()
        boundary_checks.evaluate_swap_acks(evidence, outcome, {})
        assert outcome.tripwire is None
        for shard in range(2):
            (ack,) = [a for a in evidence.acks.get(shard, ()) if a.ok]
            assert ack.sha256 == expected_sha256
    finally:
        supervisor.stop(timeout_s=10.0)


def test_an_unverifiable_publish_fires_swap_stalled_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A publish naming no real checkpoint is refused; the gate fires without waiting."""
    root = tmp_path / "root"
    supervisor = _make_supervisor(tmp_path, monkeypatch, root, shards=1, workers=1)
    supervisor.start()
    time.sleep(_STARTUP_GRACE_S)
    try:
        ack_dir = supervisor.poll().ack_dir
        assert ack_dir

        bogus = str(tmp_path / "does-not-exist.pt")
        record = factory.publish_to_server(supervisor, bogus, log_dir=ack_dir)

        started = time.monotonic()
        evidence = boundary_checks.collect_swap_evidence(
            ack_dir,
            iteration=0,
            publish=record.count,
            path=record.path,
            published_at=record.published_at,
            expected_sha256="",
            shards=1,
            bound_s=30.0,
            health=_health,
        )
        elapsed = time.monotonic() - started
        assert elapsed < 10.0, (
            f"a refusal must fire at once, not wait for the 30s bound "
            f"(took {elapsed:.1f}s)"
        )

        outcome = boundary_checks.BoundaryOutcome()
        boundary_checks.evaluate_swap_acks(evidence, outcome, {})
        assert outcome.tripwire == pinned.SWAP_STALLED
    finally:
        supervisor.stop(timeout_s=10.0)


def test_a_restarted_shard_set_reacks_the_last_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A killed worker restarts the whole shard set; the new server pid re-acks."""
    root = tmp_path / "root"
    supervisor = _make_supervisor(tmp_path, monkeypatch, root, shards=2, workers=2)
    supervisor.start()
    time.sleep(_STARTUP_GRACE_S)
    try:
        ack_dir = supervisor.poll().ack_dir
        assert ack_dir

        b_path, expected_sha256 = _publish_checkpoint(tmp_path / "b", 2)
        record = factory.publish_to_server(supervisor, str(b_path), log_dir=ack_dir)

        def _acked_by(shard: int) -> tuple[int, ...]:
            return tuple(
                a.pid
                for a in read_swap_acks(ack_dir).get(shard, ())
                if a.ok and a.publish == record.count and a.sha256 == expected_sha256
            )

        assert srig.wait_until(lambda: bool(_acked_by(0)), timeout_s=30.0)
        old_pid = _acked_by(0)[0]

        victim = srig.find_child("komugi-worker-0-r0")
        assert victim is not None, "worker 0 already exited before the kill"
        victim.kill()

        assert srig.wait_until(lambda: supervisor.poll().restarts >= 1, timeout_s=30.0)
        assert srig.wait_until(
            lambda: any(pid != old_pid for pid in _acked_by(0)), timeout_s=30.0
        )
    finally:
        supervisor.stop(timeout_s=10.0)


def test_a_frozen_server_trips_swap_stalled_after_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A SIGSTOPped server never acks; the gate fires naming its shard after the bound."""
    root = tmp_path / "root"
    supervisor = _make_supervisor(tmp_path, monkeypatch, root, shards=2, workers=2)
    supervisor.start()
    time.sleep(_STARTUP_GRACE_S)
    frozen = None
    try:
        ack_dir = supervisor.poll().ack_dir
        assert ack_dir

        assert srig.wait_until(
            lambda: srig.find_child("komugi-server-0") is not None, timeout_s=10.0
        )
        frozen = srig.find_child("komugi-server-0")
        assert frozen is not None
        os.kill(frozen.pid, signal.SIGSTOP)

        c_path, _ = _publish_checkpoint(tmp_path / "c", 3)
        record = factory.publish_to_server(supervisor, str(c_path), log_dir=ack_dir)

        evidence = boundary_checks.collect_swap_evidence(
            ack_dir,
            iteration=0,
            publish=record.count,
            path=record.path,
            published_at=record.published_at,
            expected_sha256="",
            shards=2,
            bound_s=3.0,
            health=_health,
        )
        outcome = boundary_checks.BoundaryOutcome()
        boundary_checks.evaluate_swap_acks(evidence, outcome, {})
        assert outcome.tripwire == pinned.SWAP_STALLED
        assert "shard 0" in outcome.detail
    finally:
        if frozen is not None:
            os.kill(frozen.pid, signal.SIGCONT)
        supervisor.stop(timeout_s=10.0)
