"""Unit tests for KOM-1240 U2's supervision building blocks in orchestrate.py.

Scope is deliberately narrow (U2a): the restart window on
:class:`~komugi.selfplay.orchestrate.OrchestratorConfig`, the pure restart-budget
helper :func:`~komugi.selfplay.orchestrate._restart_allowed`, the two new
:class:`~komugi.selfplay.orchestrate._Incarnation` fields, :func:`_launch`'s
``bucket_plan``/``worker_stop``/``swap_cell``/``ack_dir`` keyword extensions,
and per-lane liveness in :func:`_poll_shard`. The ``SelfPlaySupervisor`` class
that drives all of this is KOM-1240 U2b -- out of scope here.

Everything runs in one process. ``_launch`` is exercised for real (real
directories, real shared-memory segments, real ``StopFlag``/``PublishCell``),
but with the process-spawning context faked out: the point of these tests is
what arguments a child *would* be launched with, not a real child process,
which belongs to the KOM-1240 U2 behaviour suite (``test_supervisor_buckets.py``).
"""

from __future__ import annotations

import multiprocessing
import os
import time
from multiprocessing.context import BaseContext
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, Final, cast

import pytest

from komugi.config import SelfPlayConfig
from komugi.engine.observation import observation_size
from komugi.selfplay.asyncloop import BucketPlan, PublishCell, SwapSpec
from komugi.selfplay.inference import InferenceConfig, serve_shard
from komugi.selfplay.orchestrate import (
    OrchestratorConfig,
    StopFlag,
    _Incarnation,
    _launch,
    _poll_shard,
    _release_all,
    _restart_allowed,
)
from komugi.selfplay.records import num_actions
from komugi.selfplay.worker import worker_main

_RUN_SEED: Final[int] = 20261126


def stub_factory() -> Any:
    """Module-level model factory stand-in -- ``_launch`` never calls it here."""
    raise AssertionError("the fake context never starts a real process")


def _orchestrator(**overrides: Any) -> OrchestratorConfig:
    """A valid config, with the field(s) under test overridden."""
    fields: dict[str, Any] = {
        "run_seed": _RUN_SEED,
        "workers": 2,
        "games_per_worker": 1,
        "shard_root": "/tmp/komugi-supervisor-unit",
    }
    fields.update(overrides)
    return OrchestratorConfig(**fields)


def _selfplay_config(**overrides: Any) -> SelfPlayConfig:
    """A minimal valid self-play config."""
    fields: dict[str, Any] = {
        "workers": 1,
        "process_batch_size": 1,
        "gumbel_m_full": 2,
        "gumbel_n_full": 2,
        "gumbel_m_fast": 2,
        "gumbel_n_fast": 2,
        "prob_fast": 0.5,
        "draw_score": 0.2,
    }
    fields.update(overrides)
    return SelfPlayConfig(**fields)


def _inference_config(**overrides: Any) -> InferenceConfig:
    """The seam at the engine's real shapes."""
    fields: dict[str, Any] = {
        "in_planes": observation_size()[0],
        "num_actions": num_actions(),
    }
    fields.update(overrides)
    return InferenceConfig(**fields)


# ---------------------------------------------------------------------------
# restart_window_s
# ---------------------------------------------------------------------------


def test_restart_window_default_and_validation() -> None:
    """The default is an hour, and it is validated like every other duration."""
    config = _orchestrator()
    assert config.restart_window_s == 3600.0
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            _orchestrator(restart_window_s=bad)


# ---------------------------------------------------------------------------
# _restart_allowed
# ---------------------------------------------------------------------------


def test_restart_budget_counts_only_restarts_inside_the_window() -> None:
    """Only restarts within `window_s` of `now` count against `max_restarts`."""
    now = 10_000.0
    window = 3600.0

    # Two restarts long before the window opened, one just inside it: only
    # the recent one counts, so a budget of 2 still has room.
    history = (now - 7200.0, now - 5000.0, now - 10.0)
    assert _restart_allowed(history, now, window, max_restarts=2) is True

    # Two restarts both inside the window exhausts a budget of 2.
    history_recent = (now - 3000.0, now - 10.0)
    assert _restart_allowed(history_recent, now, window, max_restarts=2) is False

    # The boundary is inclusive: exactly `window_s` old still counts.
    assert _restart_allowed((now - window,), now, window, max_restarts=1) is False

    # No history at all, and a zero budget: never allowed.
    assert _restart_allowed((), now, window, max_restarts=0) is False

    # No history, nonzero budget: allowed.
    assert _restart_allowed((), now, window, max_restarts=1) is True


# ---------------------------------------------------------------------------
# _launch's async kwargs
# ---------------------------------------------------------------------------


class _FakeProcess:
    """A ``ctx.Process()`` stand-in that never actually spawns anything."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._alive = True
        self.exitcode: int | None = None

    def start(self) -> None:
        """Record nothing further; ``Process`` already logged the call."""

    def is_alive(self) -> bool:
        """Report alive until killed, like a real never-exited process."""
        return self._alive

    def kill(self) -> None:
        """SIGKILL stand-in."""
        self._alive = False
        self.exitcode = -9

    def join(self, timeout: float | None = None) -> None:
        """Reaping a fake process costs nothing."""


class _RecordingContext:
    """Delegates everything to a real spawn context except ``Process``.

    ``StopFlag`` and ``PublishCell`` both allocate from the context
    (``ctx.RawValue``/``ctx.RawArray``), so this must still be a real spawn
    context for everything but process creation -- only ``Process`` itself
    needs faking to keep this a unit test.
    """

    def __init__(self, real: BaseContext) -> None:
        self._real = real
        self.calls: list[tuple[Any, tuple[Any, ...], dict[str, Any], str | None]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def Process(
        self,
        *,
        target: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> _FakeProcess:
        """Record the call and return a process that never really runs."""
        self.calls.append((target, args, dict(kwargs or {}), name))
        return _FakeProcess(name or "fake")


def test_launch_without_async_kwargs_passes_todays_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With every async kwarg ``None``, today's ``args`` tuples are unchanged.

    No ``bucket_plan``/``worker_stop``/``swap_cell``/``ack_dir`` is passed:
    the 4-argument server call and the 9-argument worker call -- the shapes
    the standing stubs at ``test_multi_shard.py:83/103`` and
    ``test_failures_are_loud.py:233/249`` pin -- must carry no ``kwargs``.
    """
    import komugi.selfplay.orchestrate as orchestrate_module

    recording = _RecordingContext(multiprocessing.get_context("spawn"))
    monkeypatch.setattr(orchestrate_module, "get_context", lambda name: recording)

    config = _orchestrator(workers=2, shard_root=str(tmp_path / "shards"))
    selfplay = _selfplay_config()
    inference = _inference_config()

    incarnation = _launch(
        stub_factory, 0, config, selfplay, inference, "run0_"
    )
    try:
        server_calls = [c for c in recording.calls if c[0] is serve_shard]
        worker_calls = [c for c in recording.calls if c[0] is worker_main]
        assert len(server_calls) == 1
        assert len(worker_calls) == config.workers

        _, server_args, server_kwargs, _ = server_calls[0]
        assert len(server_args) == 4
        assert server_kwargs == {}

        for _, worker_args, worker_kwargs, _ in worker_calls:
            assert len(worker_args) == 9
            assert worker_kwargs == {}

        assert incarnation.worker_stop is None
        assert incarnation.live_dirs is None
    finally:
        _release_all(incarnation.segments)


def test_launch_with_bucket_plan_passes_plan_stop_and_swap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``bucket_plan``/``worker_stop`` reach every worker; one `SwapSpec` per shard."""
    import komugi.selfplay.orchestrate as orchestrate_module

    recording = _RecordingContext(multiprocessing.get_context("spawn"))
    monkeypatch.setattr(orchestrate_module, "get_context", lambda name: recording)

    shards = 2
    config = _orchestrator(workers=2, shard_root=str(tmp_path / "shards"))
    selfplay = _selfplay_config()
    inference = _inference_config(shards=shards)

    plan = BucketPlan(
        root=str(tmp_path / "root"),
        start_bucket=0,
        end_bucket=2,
        heartbeat_root=str(tmp_path / "hb"),
    )
    real_ctx = multiprocessing.get_context("spawn")
    worker_stop = StopFlag(real_ctx)
    cell = PublishCell(real_ctx)
    ack_dir = str(tmp_path / "acks")

    incarnation = _launch(
        stub_factory,
        0,
        config,
        selfplay,
        inference,
        "run1_",
        bucket_plan=plan,
        worker_stop=worker_stop,
        swap_cell=cell,
        ack_dir=ack_dir,
    )
    try:
        worker_calls = [c for c in recording.calls if c[0] is worker_main]
        server_calls = [c for c in recording.calls if c[0] is serve_shard]
        assert len(worker_calls) == config.workers
        for _, worker_args, worker_kwargs, _ in worker_calls:
            assert len(worker_args) == 9  # today's positional args, unchanged
            assert worker_kwargs == {"bucket_plan": plan, "stop": worker_stop}

        assert len(server_calls) == shards
        seen_cells = set()
        for shard_index, (_, _, server_kwargs, _) in enumerate(server_calls):
            swap = server_kwargs["swap"]
            assert isinstance(swap, SwapSpec)
            assert swap.shard_index == shard_index
            assert swap.ack_dir == ack_dir
            seen_cells.add(id(swap.cell))
        assert seen_cells == {id(cell)}  # the SAME cell object for every shard

        assert incarnation.worker_stop is worker_stop
        assert incarnation.live_dirs is not None
        assert len(incarnation.live_dirs) == config.workers
        for worker_live_dirs in incarnation.live_dirs:
            assert len(worker_live_dirs) == selfplay.games_in_flight
            for directory in worker_live_dirs:
                assert directory.is_dir()
    finally:
        _release_all(incarnation.segments)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bucket_plan": "needs-a-real-plan"},
        {"swap_cell": "needs-a-real-cell"},
    ],
)
def test_launch_rejects_a_half_given_pair(
    kwargs: dict[str, Any], tmp_path: Path
) -> None:
    """Giving one half of a pair without the other is a caller bug, not a mode."""
    config = _orchestrator(workers=1, shard_root=str(tmp_path / "shards"))
    selfplay = _selfplay_config()
    inference = _inference_config()
    with pytest.raises(ValueError):
        _launch(stub_factory, 0, config, selfplay, inference, "run2_", **kwargs)


# ---------------------------------------------------------------------------
# _poll_shard per-lane liveness
# ---------------------------------------------------------------------------


class _FakeStaticProcess:
    """A process stand-in whose exit code is fixed at construction."""

    def __init__(self, name: str, exitcode: int | None) -> None:
        self.name = name
        self.exitcode = exitcode

    def is_alive(self) -> bool:
        """Alive iff no exit code has been recorded."""
        return self.exitcode is None

    def join(self, timeout: float | None = None) -> None:
        """Reaping a process that is already gone costs nothing."""

    def kill(self) -> None:
        """SIGKILL: exits, by convention, on -9."""
        if self.exitcode is None:
            self.exitcode = -9


class _FakeStopFlag:
    """The stop event, reduced to the one method ``_poll_shard`` never calls."""

    def set(self) -> None:
        """Unused by ``_poll_shard``; present only to satisfy the field type."""


def test_poll_judges_each_lane_heartbeat_separately(tmp_path: Path) -> None:
    """One stale lane orders a restart even while its sibling lane is fresh.

    Red under the pre-U2 rule: judging the newest mtime across BOTH lanes
    together would see the fresh lane and call worker 0 alive, masking the
    stale one. With ``live_dirs`` set, each lane is judged on its own.
    """
    fresh_dir = tmp_path / "worker_0" / "lane_0"
    stale_dir = tmp_path / "worker_0" / "lane_1"
    fresh_dir.mkdir(parents=True)
    stale_dir.mkdir(parents=True)
    fresh_beat = fresh_dir / "beat"
    stale_beat = stale_dir / "beat"
    fresh_beat.touch()
    stale_beat.touch()

    now = time.time()
    os.utime(fresh_beat, (now, now))
    os.utime(stale_beat, (now - 10_000.0, now - 10_000.0))

    config = _orchestrator(workers=1, liveness_timeout_s=60.0)
    live_dirs = ((fresh_dir, stale_dir),)
    incarnation = _Incarnation(
        index=0,
        dirs=live_dirs,
        segments=[],
        servers=(cast(BaseProcess, _FakeStaticProcess("server-0", None)),),
        workers=[cast(BaseProcess, _FakeStaticProcess("worker-0", None))],
        stop_event=cast(StopFlag, _FakeStopFlag()),
        started_at=time.monotonic() - 1.0,
        worker_stop=None,
        live_dirs=live_dirs,
    )

    poll = _poll_shard(incarnation, config)

    assert poll.finished is False
    assert poll.restart_reason is not None
    assert "worker 0" in poll.restart_reason


def test_poll_with_live_dirs_none_is_unchanged(tmp_path: Path) -> None:
    """With ``live_dirs=None``, a fresh worker reads as alive -- today's rule."""
    fresh_dir = tmp_path / "worker_0_r0"
    fresh_dir.mkdir(parents=True)
    (fresh_dir / "shard_0.npz").touch()

    config = _orchestrator(workers=1, liveness_timeout_s=60.0)
    dirs = ((fresh_dir,),)
    incarnation = _Incarnation(
        index=0,
        dirs=dirs,
        segments=[],
        servers=(cast(BaseProcess, _FakeStaticProcess("server-0", None)),),
        workers=[cast(BaseProcess, _FakeStaticProcess("worker-0", None))],
        stop_event=cast(StopFlag, _FakeStopFlag()),
        started_at=time.monotonic() - 1.0,
    )

    poll = _poll_shard(incarnation, config)

    assert poll.finished is False
    assert poll.restart_reason is None
