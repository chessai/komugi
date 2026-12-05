"""A relaunch right after a clean stop is never refused as a live orphan
fleet (KOM-1240 U6d, contract section 6.1 step 3 and section 9.1's `finally`).

``bucket_rig.FakeSupervisor`` never writes a heartbeat file on its own (no
process is ever spawned), so every test here wraps it with
:class:`HeartbeatSupervisor`, whose ``poll()`` also touches a lane's beat
under ``<root>/selfplay_heartbeat/i0/worker_0/lane_0/beat`` -- standing in for
a live self-play lane exactly as ``test_bucket_loop.py``'s
``test_a_live_orphan_heartbeat_refuses_the_launch`` does, but on every poll
rather than once, so a beat is always fresh while the fake fleet is "up".

``_refuse_live_orphans`` (bucket_loop.py) raises before anything on disk is
touched if any such beat is younger than ``liveness_timeout_s``.
``_clear_heartbeats`` (also bucket_loop.py, this unit's fix) removes the
whole heartbeat directory right after a ``supervisor.stop()`` call returns
without raising, so an immediate relaunch sees no heartbeat at all. When
``stop()`` raises, the beats must stay -- a lane may still be alive -- and
the next launch is refused exactly as today.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Final

import bucket_rig
import campaign_rig
import pytest

from komugi.campaign import bucket_loop
from komugi.campaign.pause import (
    CRASH_CLASS,
    CRASH_TRIPWIRE,
    CampaignPaused,
    ack_path,
    read_pause,
    stop_path,
    write_json_durably,
)
from komugi.selfplay.asyncloop import HEARTBEAT_DIRNAME, lane_heartbeat_file, touch_heartbeat
from komugi.selfplay.orchestrate import SupervisorStatus

WALL_S: Final[float] = 600.0
"""No game is played and no optimiser step is taken: seconds, not minutes."""

ITERATIONS: Final[int] = 4
"""Enough buckets that a STOP or a crash at bucket 0 still leaves work
(buckets 1-3) for the relaunch to complete, as in ``test_bucket_pause.py``."""

FINITE_HISTORY: Final[tuple[dict[str, float], ...]] = (
    {"total": 1.0},
    {"total": 0.9},
)

PLANTED_FATAL: Final[str] = "planted: self-play crashed"


class HeartbeatSupervisor(bucket_rig.FakeSupervisor):
    """The rig's fake, with a live lane's heartbeat touched on every ``poll()``.

    Standing in for a real incarnation's parked lanes, which touch their beat
    on every gate poll (worker.py:1903-1911) -- the exact liveness signal
    ``_refuse_live_orphans`` reads and ``_clear_heartbeats`` must remove once
    the fleet is genuinely down.
    """

    def poll(self) -> SupervisorStatus:
        status = super().poll()
        touch_heartbeat(lane_heartbeat_file(Path(self.config.root) / HEARTBEAT_DIRNAME / "i0", 0, 0))
        return status


class StopFailsSupervisor(HeartbeatSupervisor):
    """A fleet whose teardown never joins: ``stop()`` always raises.

    The monitor thread in a real supervisor is the sole teardown caller
    (contract HERE, U6d); a `stop()` that raises models it never joining, so
    a lane could still be alive and the heartbeats must not be cleared.
    """

    def stop(self, timeout_s: float | None = None) -> None:
        raise RuntimeError("planted: stop() never joins")


@pytest.fixture
def fake_supervisor(monkeypatch: pytest.MonkeyPatch) -> type[bucket_rig.FakeSupervisor]:
    """Swap in the heartbeat-touching fake and the fast trainer, fresh registry."""
    monkeypatch.setattr(bucket_rig.FakeSupervisor, "instances", [])
    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", HeartbeatSupervisor)
    bucket_rig.install_fast_trainer(monkeypatch, bucket_loop, history=FINITE_HISTORY)
    return bucket_rig.FakeSupervisor


def _run(root: Path, label: str, *, iterations: int = ITERATIONS) -> campaign_rig.WalledRun:
    """Run ``run_bucket_campaign`` over `root` behind the rig's wall."""

    def call() -> object:
        with campaign_rig.small_net_env():
            return bucket_loop.run_bucket_campaign(
                campaign_rig.campaign_config(root, iterations),
                campaign_rig.tiny_selfplay_config(),
                orchestrator_overrides=campaign_rig.orchestrator_overrides(),
                inference=campaign_rig.inference_config(),
                async_config=bucket_loop.AsyncLoopConfig(closed_poll_s=0.01),
            )

    return campaign_rig.walled(call, WALL_S, label)


def _patched(module: Any, name: str) -> Any:
    """Return `module`'s current binding of `name` (possibly already monkeypatched).

    ``bucket_loop`` imports these names for patching but does not re-export
    them, so mypy refuses plain attribute access (the same helper
    ``test_bucket_pause.py`` and ``test_bucket_stop_e2e.py`` use).
    """
    return getattr(module, name)


def _die_inside_boundary(monkeypatch: pytest.MonkeyPatch, flag: dict[str, str], at: int) -> None:
    """Kill self-play from inside ``build_next_book(at)``: after training, before the record."""
    real = _patched(bucket_loop, "build_next_book")

    def build_then_die(root: Any, campaign: Any, g: int, **kwargs: Any) -> Any:
        out = real(root, campaign, g, **kwargs)
        if g == at:
            flag["reason"] = PLANTED_FATAL
        return out

    monkeypatch.setattr(bucket_loop, "build_next_book", build_then_die)


def _plant_stop(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    stop_path(root).write_text("", encoding="utf-8")


def _ack(root: Path, iteration: int, tripwire: str) -> None:
    write_json_durably(ack_path(root), {"acked_iteration": iteration, "tripwire": tripwire})


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #


def test_a_relaunch_right_after_a_clean_stop_is_not_refused(
    tmp_path: Path, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    _plant_stop(root)

    stopped = _run(root, "stop").unwrap()

    assert [r.iteration for r in stopped] == [0], stopped
    assert read_pause(root) is None, "a STOP must leave no PAUSED"
    assert not (root / HEARTBEAT_DIRNAME).exists(), (
        "a clean stop must clear the previous incarnation's heartbeats"
    )

    resumed = _run(root, "relaunch").unwrap()

    assert [r.iteration for r in resumed] == [1, 2, 3], resumed
    assert read_pause(root) is None


def test_a_relaunch_after_an_acked_selfplay_crash_pause_is_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    flag: dict[str, str] = {}
    monkeypatch.setattr(
        bucket_loop,
        "SelfPlaySupervisor",
        functools.partial(HeartbeatSupervisor, fatal_when=lambda sup: flag.get("reason")),
    )
    _die_inside_boundary(monkeypatch, flag, at=0)

    crashed = _run(root, "crash")

    assert isinstance(crashed.error, CampaignPaused), crashed
    pause = read_pause(root)
    assert pause is not None
    assert pause.pause_class == CRASH_CLASS
    assert pause.tripwire == CRASH_TRIPWIRE
    assert pause.detail.startswith("selfplay:"), pause.detail
    assert pause.paused_at_iteration == 0
    assert not (root / HEARTBEAT_DIRNAME).exists(), (
        "the crash path's finally must clear heartbeats once stop() returns cleanly"
    )

    _ack(root, pause.paused_at_iteration, CRASH_TRIPWIRE)
    flag.pop("reason", None)  # the crash already fired; the relaunch must not re-trip it
    resumed = _run(root, "relaunch").unwrap()

    assert [r.iteration for r in resumed] == [1, 2, 3], resumed
    assert read_pause(root) is None


def test_a_supervisor_that_fails_to_stop_keeps_its_heartbeats_and_refuses_the_relaunch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    _plant_stop(root)
    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", StopFailsSupervisor)

    run = _run(root, "stop-fails")

    assert isinstance(run.error, RuntimeError), run
    beat = lane_heartbeat_file(root / HEARTBEAT_DIRNAME / "i0", 0, 0)
    assert beat.is_file(), (
        "a supervisor whose stop() raises must leave its heartbeats in place"
    )

    relaunch = _run(root, "relaunch")

    assert type(relaunch.error) is ValueError, relaunch
    assert str(beat) in str(relaunch.error)
