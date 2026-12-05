"""Behaviour suite for KOM-1240 U5a's ``SupervisorConfig.child_nice``.

Linux-only: nice values are read from ``/proc/<pid>/task/<tid>/stat`` field
19, which has no portable equivalent. Uses the same ``supervisor_rig`` stubs
and ``monkeypatch`` pattern as ``test_supervisor_buckets.py`` -- the subject
here is the monitor thread's own nice value and what its children inherit,
not inference or search.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

import supervisor_rig as srig
from komugi.config import SelfPlayConfig
from komugi.selfplay.asyncloop import BucketSpec, write_bucket_spec
from komugi.selfplay.inference import InferenceConfig
from komugi.selfplay.orchestrate import (
    OrchestratorConfig,
    SelfPlaySupervisor,
    SupervisorConfig,
)

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="nice values are read from /proc on Linux only"
)


@pytest.fixture(autouse=True)
def _kill_leftover_children() -> Any:
    """Safety net: a failed assertion must not leak a child into the next test."""
    yield
    for proc in multiprocessing.active_children():
        proc.kill()
        proc.join(10.0)


def make_orchestrator(tmp_path: Path, **overrides: Any) -> OrchestratorConfig:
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


def _patch_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    import komugi.selfplay.orchestrate as orchestrate

    monkeypatch.setattr(orchestrate, "worker_main", srig.bucket_stub_worker_main)
    monkeypatch.setattr(orchestrate, "serve_shard", srig.recording_stub_server)


def _task_nice_values(pid: int) -> list[int]:
    """Nice value of every thread (task) of process `pid`.

    ``/proc/<pid>/task/<tid>/stat`` field 19 is nice; field 2 (comm) is
    parenthesised and may itself contain spaces/parens, so split on the
    LAST ``)`` rather than on whitespace from the start.
    """
    values: list[int] = []
    task_dir = Path(f"/proc/{pid}/task")
    for tid_dir in task_dir.iterdir():
        text = (tid_dir / "stat").read_text()
        fields_from_state = text.rsplit(")", 1)[1].split()
        values.append(int(fields_from_state[19 - 3]))
    return values


def _komugi_children() -> list[Any]:
    return [
        proc
        for proc in multiprocessing.active_children()
        if proc.name.startswith("komugi-worker-")
        or proc.name.startswith("komugi-server-")
    ]


def _sample_every_child_nice(timeout_s: float) -> list[int]:
    """Poll until at least one komugi-* child exists, then return every one
    of its tasks' nice values, for every such child alive at that moment.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        children = _komugi_children()
        if children:
            values: list[int] = []
            for proc in children:
                assert proc.pid is not None
                values.extend(_task_nice_values(proc.pid))
            return values
        time.sleep(0.05)
    raise AssertionError("no komugi-worker-/komugi-server- child ever appeared")


# ---------------------------------------------------------------------------
# 1. validation, no spawn
# ---------------------------------------------------------------------------


def test_child_nice_default_and_validation(tmp_path: Path) -> None:
    orch = make_orchestrator(tmp_path)

    default = SupervisorConfig(
        root=str(tmp_path), first_bucket=0, end_bucket=1, orchestrator=orch
    )
    assert default.child_nice == 0

    SupervisorConfig(
        root=str(tmp_path),
        first_bucket=0,
        end_bucket=1,
        orchestrator=orch,
        child_nice=19,
    )

    for bad in (-1, 20, True, False):
        with pytest.raises(ValueError):
            SupervisorConfig(
                root=str(tmp_path),
                first_bucket=0,
                end_bucket=1,
                orchestrator=orch,
                child_nice=bad,
            )


# ---------------------------------------------------------------------------
# 2. children inherit the supervisor's nice; the caller is untouched
# ---------------------------------------------------------------------------


def test_selfplay_children_inherit_the_supervisor_nice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_stubs(monkeypatch)
    monkeypatch.setenv(srig.ROW_DELAY_ENV, "0.2")
    root = tmp_path / "root"
    write_bucket_spec(
        str(root), BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0)
    )

    caller_nice_before = os.getpriority(os.PRIO_PROCESS, 0)
    config = SupervisorConfig(
        root=str(root),
        first_bucket=0,
        end_bucket=1,
        orchestrator=make_orchestrator(tmp_path, workers=1, games_per_worker=2),
        child_nice=10,
    )
    supervisor = SelfPlaySupervisor(
        srig.stub_factory, config, make_selfplay(), make_inference()
    )
    supervisor.start()
    try:
        want = max(caller_nice_before, 10)  # children get max(caller, 10) (orchestrate.py)
        for nice in _sample_every_child_nice(timeout_s=30.0):
            assert nice == want
        srig.wait_until(lambda: not supervisor.poll().running, timeout_s=30.0)
    finally:
        supervisor.stop(timeout_s=5.0)

    assert os.getpriority(os.PRIO_PROCESS, 0) == caller_nice_before


# ---------------------------------------------------------------------------
# 3. child_nice=0 is a no-op: children stay at the caller's nice
# ---------------------------------------------------------------------------


def test_child_nice_zero_leaves_children_at_the_callers_nice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_stubs(monkeypatch)
    monkeypatch.setenv(srig.ROW_DELAY_ENV, "0.2")
    root = tmp_path / "root"
    write_bucket_spec(
        str(root), BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0)
    )

    caller_nice = os.getpriority(os.PRIO_PROCESS, 0)
    config = SupervisorConfig(
        root=str(root),
        first_bucket=0,
        end_bucket=1,
        orchestrator=make_orchestrator(tmp_path, workers=1, games_per_worker=2),
    )
    assert config.child_nice == 0
    supervisor = SelfPlaySupervisor(
        srig.stub_factory, config, make_selfplay(), make_inference()
    )
    supervisor.start()
    try:
        for nice in _sample_every_child_nice(timeout_s=30.0):
            assert nice == caller_nice
        srig.wait_until(lambda: not supervisor.poll().running, timeout_s=30.0)
    finally:
        supervisor.stop(timeout_s=5.0)
