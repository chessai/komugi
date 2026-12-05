"""Bucket-loop pause discipline, on ``bucket_rig.FakeSupervisor`` (KOM-1240 U6b).

Contract section 9: the trainer thread is the only ``PAUSED`` writer; a
self-play death seen while a boundary is in flight is only *offered* to the
trainer-owned ``DeferredPause`` and applied after the boundary's record (so it
can never leave a checkpoint without its record, which is what
UNFINISHED_BOUNDARY refuses); a death while the trainer waits on ``CLOSED`` is
applied at once; a tripwire at the same boundary keeps its own marker; a
planted ``STOP`` is honoured at the commit point with no gate granted past it;
an interrupt leaves the interrupt marker and stops self-play; and a fleet that
finished cleanly at the tail is not a failure (review R1).

Every self-play death here is a controlled one: ``FakeSupervisor.fatal_when``
reads a flag the test sets at a named point in the loop, never a wall-clock
race.
"""

from __future__ import annotations

import functools
import json
import os
import threading
import types
from pathlib import Path
from typing import Any, Final

import bucket_rig
import campaign_rig
import pytest

from komugi.campaign import boundary as boundary_module
from komugi.campaign import bucket_loop
from komugi.campaign import pause as pause_module
from komugi.campaign.boundary import CAMPAIGN_MARKER
from komugi.campaign.factory import CHECKPOINT_ENV
from komugi.campaign.loop import checkpoint_dir
from komugi.campaign.pause import (
    CRASH_CLASS,
    CRASH_TRIPWIRE,
    INTERRUPT_CLASS,
    TRIPWIRE_CLASS,
    CampaignPaused,
    PauseRecord,
    ack_path,
    pause_path,
    read_pause,
    stop_path,
    write_json_durably,
)
from komugi.campaign.pinned import NON_FINITE_LOSS, UNFINISHED_BOUNDARY
from komugi.selfplay.asyncloop import bucket_shard_root, is_closed, read_bucket_spec
from komugi.selfplay.records import SCHEMA
from komugi.telemetry.journal import read_records
from komugi.telemetry.records import IterationMetrics
from komugi.train.shards import ShardReader

WALL_S: Final[float] = 600.0
"""No game is played and no optimiser step is taken: seconds, not minutes."""

S: Final[int] = campaign_rig.STEPS_PER_ITERATION

FINITE_HISTORY: Final[tuple[dict[str, float], ...]] = (
    {"total": 1.0},
    {"total": 0.9},
)
NON_FINITE_HISTORY: Final[tuple[dict[str, float], ...]] = (
    {"total": 1.0},
    {"total": float("nan")},
)

PLANTED_FATAL: Final[str] = "planted: self-play crashed"


class StopCountingSupervisor(bucket_rig.FakeSupervisor):
    """The rig's fake, counting every ``stop()`` call (registry inherited)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.stop_calls = 0

    def stop(self, timeout_s: float | None = None) -> None:
        self.stop_calls += 1
        super().stop(timeout_s)


@pytest.fixture
def fake_supervisor(monkeypatch: pytest.MonkeyPatch) -> type[bucket_rig.FakeSupervisor]:
    """Swap in the stop-counting fake and the fast trainer, with a fresh registry."""
    monkeypatch.setattr(bucket_rig.FakeSupervisor, "instances", [])
    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", StopCountingSupervisor)
    bucket_rig.install_fast_trainer(monkeypatch, bucket_loop, history=FINITE_HISTORY)
    return bucket_rig.FakeSupervisor


def _run(
    root: Path,
    label: str,
    *,
    iterations: int,
    idents: list[int] | None = None,
) -> campaign_rig.WalledRun:
    """Run ``run_bucket_campaign`` over `root` behind the rig's wall.

    `idents`, when given, receives the ident of the thread the campaign ran
    on (the walled helper thread, never the main thread).
    """

    def call() -> object:
        if idents is not None:
            idents.append(threading.get_ident())
        with campaign_rig.small_net_env():
            return bucket_loop.run_bucket_campaign(
                campaign_rig.campaign_config(root, iterations),
                campaign_rig.tiny_selfplay_config(),
                orchestrator_overrides=campaign_rig.orchestrator_overrides(),
                inference=campaign_rig.inference_config(),
                async_config=bucket_loop.AsyncLoopConfig(closed_poll_s=0.01),
            )

    return campaign_rig.walled(call, WALL_S, label)


def _patched(module: types.ModuleType, name: str) -> Any:
    """Return `module`'s current binding of `name` (possibly already monkeypatched).

    ``bucket_loop`` imports these names for patching but does not re-export
    them, so mypy refuses plain attribute access.
    """
    return getattr(module, name)


def _flagged_supervisor(
    monkeypatch: pytest.MonkeyPatch, flag: dict[str, str], **knobs: Any
) -> None:
    """Install the fake with a ``fatal_when`` that reports ``flag["reason"]`` once set."""

    def fatal_when(sup: bucket_rig.FakeSupervisor) -> str | None:
        return flag.get("reason")

    monkeypatch.setattr(
        bucket_loop,
        "SelfPlaySupervisor",
        functools.partial(StopCountingSupervisor, fatal_when=fatal_when, **knobs),
    )


def _die_inside_boundary(monkeypatch: pytest.MonkeyPatch, flag: dict[str, str], at: int) -> None:
    """Kill self-play from inside ``build_next_book(at)``: after training, before the record."""
    real = _patched(bucket_loop, "build_next_book")

    def build_then_die(root: Any, campaign: Any, g: int, **kwargs: Any) -> Any:
        out = real(root, campaign, g, **kwargs)
        if g == at:
            flag["reason"] = PLANTED_FATAL
        return out

    monkeypatch.setattr(bucket_loop, "build_next_book", build_then_die)


def _die_after_commit(monkeypatch: pytest.MonkeyPatch, flag: dict[str, str], iteration: int) -> None:
    """Kill self-play right after boundary `iteration`'s commit lands.

    KOM-1245 moved bucket ``g + 2``'s grant to right after
    ``build_next_book(g)``, before the boundary even closes, so a kill timed
    off ``grant_bucket`` no longer lands where it used to (right after a
    boundary fully commits). Wrapping ``commit_boundary`` instead keeps that
    same position.
    """
    real = bucket_loop.commit_boundary

    def commit_then_die(root: Any, campaign: Any, b: int, supervisor: Any, ack_dir: Any) -> Any:
        out = real(root, campaign, b, supervisor, ack_dir)
        if b == iteration:
            flag["reason"] = PLANTED_FATAL
        return out

    monkeypatch.setattr(bucket_loop, "commit_boundary", commit_then_die)


def _record_trained(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Wrap the installed trainer stand-in; return the iterations it trained."""
    trained: list[int] = []
    real = _patched(bucket_loop, "training_iteration")

    def train(net: Any, source: Any, step: Any, **kwargs: Any) -> Any:
        trained.append(int(kwargs["iteration"]))
        return real(net, source, step, **kwargs)

    monkeypatch.setattr(bucket_loop, "training_iteration", train)
    return trained


def _checkpoints_at(root: Path, step: int) -> list[Path]:
    return sorted(checkpoint_dir(root).glob(f"checkpoint-{step:09d}-*.pt"))


def _campaign_record_counts(root: Path) -> dict[int, int]:
    """How many campaign (boundary) records the journal holds per iteration."""
    journal = campaign_rig.campaign_loop().journal_path(root)
    counts: dict[int, int] = {}
    for record in read_records(journal, IterationMetrics, missing_ok=True).records:
        if record.extras.get(CAMPAIGN_MARKER) == 1.0:
            counts[record.iteration] = counts.get(record.iteration, 0) + 1
    return counts


def _game_ids(root: Path, b: int) -> list[int]:
    ids: list[int] = []
    shard_root = bucket_shard_root(root, b)
    for directory in sorted(p for p in shard_root.glob("worker_*") if p.is_dir()):
        for row in ShardReader(directory, schema=SCHEMA):
            ids.append(int(row["game_id"]))
    return ids


def _plant_stop(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    stop_path(root).write_text("", encoding="utf-8")


def _ack(root: Path, iteration: int, tripwire: str) -> None:
    write_json_durably(ack_path(root), {"acked_iteration": iteration, "tripwire": tripwire})


def _supervisors() -> list[StopCountingSupervisor]:
    return [s for s in bucket_rig.FakeSupervisor.instances if isinstance(s, StopCountingSupervisor)]


# --------------------------------------------------------------------------- #
# Self-play death
# --------------------------------------------------------------------------- #


def test_selfplay_death_between_checkpoint_and_record_never_trips_unfinished_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    flag: dict[str, str] = {}
    _flagged_supervisor(monkeypatch, flag)
    _die_inside_boundary(monkeypatch, flag, at=1)

    run = _run(root, "death-in-boundary", iterations=4)
    assert isinstance(run.error, CampaignPaused), run
    pause = read_pause(root)
    assert pause is not None
    assert pause.pause_class == CRASH_CLASS
    assert pause.tripwire == CRASH_TRIPWIRE
    assert pause.detail.startswith("selfplay:"), pause.detail
    assert PLANTED_FATAL in pause.detail
    assert pause.paused_at_iteration == 1
    assert pause.written_at_step == 2 * S
    (trained_ckpt,) = _checkpoints_at(root, 2 * S)
    assert pause.newest_checkpoint == str(trained_ckpt)
    loop = campaign_rig.campaign_loop()
    assert loop.boundary_committed(root, 1), "the crash pause landed before boundary 1's record"
    assert len(_supervisors()[0].publish_envs) == 1, (
        "the pause must land after record 1 and before commit 1's publish"
    )

    # Restart without an ACK: the standing crash pause, never UNFINISHED_BOUNDARY.
    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", StopCountingSupervisor)
    refused = _run(root, "no-ack", iterations=4)
    assert isinstance(refused.error, CampaignPaused), refused
    again = read_pause(root)
    assert again is not None
    assert again.tripwire == CRASH_TRIPWIRE, again
    assert again.tripwire != UNFINISHED_BOUNDARY
    assert UNFINISHED_BOUNDARY not in str(refused.error)

    _ack(root, 1, CRASH_TRIPWIRE)
    results = _run(root, "acked", iterations=4).unwrap()
    assert [r.iteration for r in results] == [2, 3], results
    assert read_pause(root) is None
    assert _campaign_record_counts(root) == {0: 1, 1: 1, 2: 1, 3: 1}


def test_selfplay_death_while_waiting_pauses_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    flag: dict[str, str] = {}
    _flagged_supervisor(monkeypatch, flag, hold_partial=frozenset({1}))
    _die_after_commit(monkeypatch, flag, iteration=0)
    trained = _record_trained(monkeypatch)

    run = _run(root, "death-while-waiting", iterations=3)
    assert isinstance(run.error, CampaignPaused), run
    assert not isinstance(run.error, bucket_loop.SelfPlayFailed)
    assert isinstance(run.error.__context__, bucket_loop.SelfPlayFailed), run.error.__context__
    assert trained == [0], f"bucket 1 was trained although self-play died first: {trained}"
    assert not is_closed(root, 1)

    pause = read_pause(root)
    assert pause is not None
    assert pause.pause_class == CRASH_CLASS
    assert pause.tripwire == CRASH_TRIPWIRE
    assert pause.detail.startswith("selfplay:"), pause.detail
    assert "bucket 1" in pause.detail
    assert pause.paused_at_iteration == 1
    assert pause.written_at_step == 1 * S
    (newest,) = _checkpoints_at(root, S)
    assert pause.newest_checkpoint == str(newest)
    assert pause.last_good_checkpoint == str(newest)
    assert _checkpoints_at(root, 2 * S) == []
    assert campaign_rig.campaign_loop().boundary_committed(root, 0)
    sup = _supervisors()[-1]
    assert sup.stop_calls == 1


def test_a_tripwire_at_the_same_boundary_keeps_its_own_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    bucket_rig.install_fast_trainer(monkeypatch, bucket_loop, history=NON_FINITE_HISTORY)
    # Self-play dies on the very first poll, so the post-training poll of
    # boundary 0 offers a crash record; the boundary then fires its own
    # NON_FINITE_LOSS tripwire.
    flag = {"reason": PLANTED_FATAL}
    _flagged_supervisor(monkeypatch, flag)
    warned: list[str] = []

    def warn(message: object, *args: Any, **kwargs: Any) -> None:
        warned.append(str(message))

    monkeypatch.setattr(bucket_loop, "warnings", types.SimpleNamespace(warn=warn))

    run = _run(root, "tripwire-wins", iterations=3)
    assert isinstance(run.error, CampaignPaused), run
    pause = read_pause(root)
    assert pause is not None
    assert pause.pause_class == TRIPWIRE_CLASS, pause
    assert pause.tripwire == NON_FINITE_LOSS, pause
    assert not pause.detail.startswith("selfplay:")
    assert any("discarded the deferred self-play crash pause" in w and PLANTED_FATAL in w for w in warned), warned


def test_every_pause_is_written_by_the_trainer_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    original = pause_module.write_pause
    writes: list[tuple[int, str]] = []

    def recorder(root: Any, record: PauseRecord) -> Path:
        writes.append((threading.get_ident(), record.tripwire))
        return original(root, record)

    loop = campaign_rig.campaign_loop()
    for module in (pause_module, loop, boundary_module, bucket_loop):
        monkeypatch.setattr(module, "write_pause", recorder)

    def scenario(label: str, setup: Any, iterations: int = 3) -> None:
        writes.clear()
        monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", StopCountingSupervisor)
        bucket_rig.install_fast_trainer(monkeypatch, bucket_loop, history=FINITE_HISTORY)
        monkeypatch.setattr(bucket_loop, "build_next_book", loop.build_next_book)
        monkeypatch.setattr(bucket_loop, "grant_bucket", grant_bucket)
        setup()
        idents: list[int] = []
        run = _run(tmp_path / label, label, iterations=iterations, idents=idents)
        assert run.error is not None, f"{label}: expected the run to pause"
        assert read_pause(tmp_path / label) is not None, label
        assert writes, f"{label}: no PAUSED write was recorded"
        (ident,) = idents
        assert ident != threading.main_thread().ident
        assert {w[0] for w in writes} == {ident}, f"{label}: {writes} vs trainer {ident}"

    grant_bucket = bucket_loop.grant_bucket

    def deferred_after_record() -> None:
        flag: dict[str, str] = {}
        _flagged_supervisor(monkeypatch, flag)
        _die_inside_boundary(monkeypatch, flag, at=0)

    def while_waiting() -> None:
        flag: dict[str, str] = {}
        _flagged_supervisor(monkeypatch, flag, hold_partial=frozenset({1}))
        _die_after_commit(monkeypatch, flag, iteration=0)

    def tripwire() -> None:
        bucket_rig.install_fast_trainer(monkeypatch, bucket_loop, history=NON_FINITE_HISTORY)

    def training_crash() -> None:
        def train(net: Any, source: Any, step: Any, **kwargs: Any) -> Any:
            raise RuntimeError("planted training crash")

        monkeypatch.setattr(bucket_loop, "training_iteration", train)

    def interrupt() -> None:
        def train(net: Any, source: Any, step: Any, **kwargs: Any) -> Any:
            raise KeyboardInterrupt("planted interrupt")

        monkeypatch.setattr(bucket_loop, "training_iteration", train)

    scenario("deferred", deferred_after_record)
    scenario("waiting", while_waiting)
    scenario("tripwire", tripwire)
    scenario("training", training_crash)
    scenario("interrupt", interrupt)


def test_owned_write_pause_refuses_a_foreign_thread(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    record = PauseRecord(CRASH_CLASS, 0, CRASH_TRIPWIRE, "x")
    errors: list[BaseException] = []
    owner = threading.get_ident()

    def foreign() -> None:
        try:
            bucket_loop._owned_write_pause(owner, root, record)
        except BaseException as exc:  # noqa: BLE001 -- asserted below
            errors.append(exc)

    thread = threading.Thread(target=foreign)
    thread.start()
    thread.join(30.0)
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError), errors
    assert not pause_path(root).exists()
    bucket_loop._owned_write_pause(owner, root, record)
    assert read_pause(root) == record


# --------------------------------------------------------------------------- #
# STOP
# --------------------------------------------------------------------------- #


def test_stop_at_the_safe_point_grants_no_gate_and_stops_selfplay(
    tmp_path: Path, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    _plant_stop(root)
    env_before = os.environ.get(CHECKPOINT_ENV)

    results = _run(root, "stop", iterations=4).unwrap()

    assert [r.iteration for r in results] == [0], results
    assert read_pause(root) is None, "a STOP must leave no PAUSED"
    assert not stop_path(root).exists(), "STOP was not consumed"
    assert (root / "STOP.0.consumed").is_file()
    assert campaign_rig.campaign_loop().boundary_committed(root, 0)
    assert read_bucket_spec(root, 0) is not None
    assert read_bucket_spec(root, 1) is not None
    assert read_bucket_spec(root, 2) is None, "a gate was granted past the STOP"
    (sup,) = _supervisors()
    assert sup.stop_calls == 1
    assert sup.poll().running is False
    assert len(sup.publish_envs) == 1, "EMA_0 must be published before the STOP"
    assert os.environ.get(CHECKPOINT_ENV) == env_before


def test_stop_then_resume_loses_and_duplicates_no_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    _plant_stop(root)
    monkeypatch.setattr(
        bucket_loop,
        "SelfPlaySupervisor",
        functools.partial(StopCountingSupervisor, hold_partial=frozenset({1})),
    )
    stopped = _run(root, "stop", iterations=4).unwrap()
    assert [r.iteration for r in stopped] == [0]
    assert not is_closed(root, 1), "the resume test needs bucket 1 open at the stop"
    committed_before = campaign_rig.stamp_tree(root / "iter_0")
    assert committed_before

    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", StopCountingSupervisor)
    resumed = _run(root, "resume", iterations=4).unwrap()
    assert [r.iteration for r in resumed] == [1, 2, 3], resumed
    assert read_pause(root) is None

    assert campaign_rig.stamp_tree(root / "iter_0") == committed_before, (
        "a committed bucket's files changed across the stop and resume"
    )
    expected_rows = len(_game_ids(root, 0))
    assert expected_rows > 0
    for b in range(4):
        ids = _game_ids(root, b)
        assert len(ids) == len(set(ids)), f"duplicate game_id in bucket {b}: {ids}"
        assert len(ids) == expected_rows, f"bucket {b} holds {len(ids)} rows, want {expected_rows}"
    assert _campaign_record_counts(root) == {0: 1, 1: 1, 2: 1, 3: 1}


def test_a_stop_keeps_the_committed_buckets_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    _plant_stop(root)
    telemetry = root / bucket_loop.BUCKET_TELEMETRY_NAME
    seen_at_consume: list[str] = []
    real_consume = _patched(bucket_loop, "consume_stop")

    def consume(root_: Any, at_iteration: int) -> Path:
        seen_at_consume.append(telemetry.read_text() if telemetry.exists() else "")
        return Path(real_consume(root_, at_iteration))

    monkeypatch.setattr(bucket_loop, "consume_stop", consume)

    _run(root, "stop-telemetry", iterations=4).unwrap()

    assert len(seen_at_consume) == 1
    lines = [line for line in telemetry.read_text().splitlines() if line]
    assert len(lines) == 1, lines
    assert json.loads(lines[0])["bucket"] == 0
    assert seen_at_consume[0] == telemetry.read_text(), (
        "bucket 0's telemetry was not on disk before the STOP was consumed"
    )


# --------------------------------------------------------------------------- #
# Interrupts and the clean tail
# --------------------------------------------------------------------------- #


def test_an_interrupt_stops_selfplay_and_leaves_an_interrupt_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    real = _patched(bucket_loop, "training_iteration")

    def train(net: Any, source: Any, step: Any, **kwargs: Any) -> Any:
        if int(kwargs["iteration"]) == 1:
            raise KeyboardInterrupt("planted interrupt")
        return real(net, source, step, **kwargs)

    monkeypatch.setattr(bucket_loop, "training_iteration", train)
    env_before = os.environ.get(CHECKPOINT_ENV)

    run = _run(root, "interrupt", iterations=4)
    assert isinstance(run.error, KeyboardInterrupt), run
    pause = read_pause(root)
    assert pause is not None
    assert pause.pause_class == INTERRUPT_CLASS, pause
    assert pause.paused_at_iteration == 1
    (sup,) = _supervisors()
    assert sup.stop_calls == 1, "the supervisor was not stopped after the interrupt"
    assert sup.poll().running is False
    assert os.environ.get(CHECKPOINT_ENV) == env_before


def test_a_finished_fleet_at_the_tail_is_not_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    iterations = 4
    observed: dict[int, tuple[bool, str | None]] = {}
    real = _patched(bucket_loop, "training_iteration")

    def train(net: Any, source: Any, step: Any, **kwargs: Any) -> Any:
        status = bucket_rig.FakeSupervisor.instances[-1].poll()
        observed[int(kwargs["iteration"])] = (status.running, status.fatal)
        return real(net, source, step, **kwargs)

    monkeypatch.setattr(bucket_loop, "training_iteration", train)

    results = _run(root, "finished-tail", iterations=iterations).unwrap()

    assert observed[iterations - 2] == (False, None), (
        f"the fleet had not finished by bucket iterations-2, so the tail is untested: {observed}"
    )
    assert [r.iteration for r in results] == list(range(iterations)), results
    assert read_pause(root) is None
    assert _campaign_record_counts(root) == {b: 1 for b in range(iterations)}
