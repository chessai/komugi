"""``run_bucket_campaign`` in-process, on ``bucket_rig.FakeSupervisor`` (KOM-1240 U5c).

Self-play is the rig's fake supervisor (it closes every granted bucket with
real on-disk shards, lane-done markers and ``CLOSED``, and acks every publish
with the trainer's own digest) and the training step is
``install_fast_trainer``'s stand-in. Everything between them -- the census,
the window, the boundary, the swap gate, the EMA publish, the gate grants --
is the production path.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Final

import bucket_rig
import campaign_rig
import pytest

from komugi.campaign import bucket_loop
from komugi.campaign import pinned as pinned_module
from komugi.campaign.factory import CHECKPOINT_ENV
from komugi.campaign.pause import TRIPWIRE_CLASS, CampaignPaused, PauseRecord, write_pause
from komugi.campaign.telemetry import selfplay_journal_path
from komugi.selfplay.asyncloop import (
    HEARTBEAT_DIRNAME,
    BucketSpec,
    is_closed,
    lane_heartbeat_file,
    read_bucket_spec,
    read_swap_acks,
    touch_heartbeat,
    write_bucket_spec,
)
from komugi.telemetry.journal import read_records
from komugi.telemetry.records import IterationMetrics, NetFingerprint
from komugi.train.checkpoint import load_checkpoint_file

WALL_S: Final[float] = 600.0
"""No game is played and no optimiser step is taken: seconds, not minutes."""

ITERATIONS: Final[int] = 3

FINITE_HISTORY: Final[tuple[dict[str, float], ...]] = (
    {"total": 1.0},
    {"total": 0.9},
)


@pytest.fixture
def fake_supervisor(monkeypatch: pytest.MonkeyPatch) -> type[bucket_rig.FakeSupervisor]:
    """Swap in the fake supervisor and the fast trainer, with a fresh registry."""
    monkeypatch.setattr(bucket_rig.FakeSupervisor, "instances", [])
    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", bucket_rig.FakeSupervisor)
    bucket_rig.install_fast_trainer(monkeypatch, bucket_loop, history=FINITE_HISTORY)
    return bucket_rig.FakeSupervisor


def _run(
    root: Path,
    label: str,
    *,
    iterations: int = ITERATIONS,
    async_config: bucket_loop.AsyncLoopConfig | None = None,
) -> campaign_rig.WalledRun:
    """Run ``run_bucket_campaign`` over `root` behind the rig's wall."""

    def call() -> object:
        with campaign_rig.small_net_env():
            return bucket_loop.run_bucket_campaign(
                campaign_rig.campaign_config(root, iterations),
                campaign_rig.tiny_selfplay_config(),
                orchestrator_overrides=campaign_rig.orchestrator_overrides(),
                inference=campaign_rig.inference_config(),
                async_config=async_config
                if async_config is not None
                else bucket_loop.AsyncLoopConfig(closed_poll_s=0.01),
            )

    return campaign_rig.walled(call, WALL_S, label)


def _spec_paths(root: Path) -> list[Path]:
    return sorted(root.glob("iter_*/bucket.json"))


def test_three_buckets_close_train_and_commit_in_order(
    tmp_path: Path, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    results = _run(root, "three-buckets").unwrap()

    assert [r.iteration for r in results] == [0, 1, 2]
    assert [r.checkpoint_step for r in results] == [
        (g + 1) * campaign_rig.STEPS_PER_ITERATION for g in range(ITERATIONS)
    ]
    assert len(fake_supervisor.instances) == 1
    assert fake_supervisor.instances[0].closed == (0, 1, 2)

    journal = campaign_rig.campaign_loop().journal_path(root)
    records = read_records(journal, IterationMetrics).records
    assert sorted(r.iteration for r in records) == [0, 1, 2], records

    fingerprints = read_records(journal, NetFingerprint).records
    roles = {g: {f.role for f in fingerprints if f.iteration == g} for g in range(ITERATIONS)}
    # Bucket 0 played a fresh net (no EMA served yet), so it has no self_play
    # fingerprint; every later bucket has all three roles.
    assert roles[0] == {"train", "ema"}, roles
    assert roles[1] == roles[2] == {"train", "ema", "self_play"}, roles

    for g in range(ITERATIONS):
        assert is_closed(root, g), f"bucket {g} has no CLOSED"
        assert read_bucket_spec(root, g) is not None, f"bucket {g} has no spec"
        assert results[g].games > 0
        assert results[g].rows > 0

    telemetry = [
        json.loads(line)
        for line in (root / bucket_loop.BUCKET_TELEMETRY_NAME).read_text().splitlines()
    ]
    assert [t["bucket"] for t in telemetry] == [0, 1, 2]
    assert [t["publish"] for t in telemetry] == [1, 2, 2]


def test_a_gate_is_granted_after_training_b_minus_2_before_its_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_supervisor: type[bucket_rig.FakeSupervisor],
) -> None:
    """Bucket ``b + 2``'s gate lands right after training ``b``, before ``b``'s record (KOM-1245).

    ``spec`` for bucket 2 appears between ``start`` and ``commit`` 0: the
    early grant fires right after boundary 0's ``build_next_book``, before
    ``_close_iteration`` writes boundary 0's record. Likewise ``spec`` 3
    lands before ``commit`` 1. No further ``spec`` event follows a later
    ``commit``: the post-commit fallback is a no-op once the early grant
    already landed the gate.
    """
    root = tmp_path / "root"
    events: list[tuple[str, int]] = []
    real_write_spec = write_bucket_spec
    real_commit = bucket_loop.commit_boundary
    real_start = bucket_rig.FakeSupervisor.start

    def write_spec(root_: Any, spec: BucketSpec) -> None:
        events.append(("spec", spec.bucket))
        real_write_spec(root_, spec)

    def commit(root_: Any, campaign: Any, b: int, supervisor: Any, ack_dir: Any) -> Any:
        record = real_commit(root_, campaign, b, supervisor, ack_dir)
        events.append(("commit", b))
        return record

    def start(self: bucket_rig.FakeSupervisor) -> None:
        events.append(("start", -1))
        real_start(self)

    monkeypatch.setattr(bucket_loop, "write_bucket_spec", write_spec)
    monkeypatch.setattr(bucket_loop, "commit_boundary", commit)
    monkeypatch.setattr(bucket_rig.FakeSupervisor, "start", start)
    # Four buckets reach the cadence's first gauntlet (boundary 3): not this
    # test's subject, so it is stood in for.
    monkeypatch.setattr(campaign_rig.campaign_loop(), "_run_gauntlet", lambda *a, **k: None)

    _run(root, "gate-order", iterations=4).unwrap()

    assert events == [
        ("spec", 0),
        ("spec", 1),
        ("start", -1),
        ("spec", 2),
        ("commit", 0),
        ("spec", 3),
        ("commit", 1),
        ("commit", 2),
        ("commit", 3),
    ], events


def test_each_bucket_plays_the_previous_generations_book(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_supervisor: type[bucket_rig.FakeSupervisor],
) -> None:
    root = tmp_path / "root"
    asked: list[tuple[int, int]] = []

    def planted(
        root_: Path, campaign: Any, iteration: int, start: int, *, rules: Any = None
    ) -> Path:
        asked.append((iteration, start))
        return tmp_path / f"planted_gen_{iteration}.json"

    monkeypatch.setattr(bucket_loop, "book_for_iteration", planted)
    _run(root, "books").unwrap()

    # Bucket 1's gate at startup (forcing gen start=0), bucket 2's at boundary 0.
    assert asked == [(0, 0), (1, -1)], asked
    spec0 = read_bucket_spec(root, 0)
    assert spec0 is not None
    assert spec0.book_path == ""
    assert spec0.book_fraction == 0.0
    for b in (1, 2):
        spec = read_bucket_spec(root, b)
        assert spec is not None
        assert spec.book_path == str(tmp_path / f"planted_gen_{b - 1}.json")


def test_every_boundary_publishes_its_ema_with_the_env_set_first(
    tmp_path: Path, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    _run(root, "publish-env").unwrap()

    supervisor = fake_supervisor.instances[0]
    # A fresh root has no EMA at startup (no bootstrap publish); boundaries 0
    # and 1 publish, and the last boundary has nothing left to serve it.
    assert len(supervisor.publish_envs) == ITERATIONS - 1
    acks = read_swap_acks(root / "swap_acks")
    assert acks, "no ack was written"
    for count, env in enumerate(supervisor.publish_envs, start=1):
        paths = {a.path for shard in acks.values() for a in shard if a.publish == count}
        assert len(paths) == 1, paths
        (path,) = paths
        assert env[CHECKPOINT_ENV] == path
        checkpoint = load_checkpoint_file(path)
        assert checkpoint is not None
        assert checkpoint.step == count * campaign_rig.STEPS_PER_ITERATION
        assert Path(path).parent.name == "ema"
    assert os.environ.get(CHECKPOINT_ENV) != supervisor.publish_envs[-1][CHECKPOINT_ENV]


def test_the_trainer_never_deletes_an_iteration_directory(
    tmp_path: Path, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    sentinels = []
    for b in (0, ITERATIONS):  # one bucket that closes, one never granted
        directory = root / f"iter_{b}"
        directory.mkdir(parents=True)
        sentinel = directory / "SENTINEL"
        sentinel.write_text("keep")
        sentinels.append(sentinel)

    _run(root, "no-delete").unwrap()

    assert is_closed(root, 0)
    assert not is_closed(root, ITERATIONS)
    for sentinel in sentinels:
        assert sentinel.read_text() == "keep", f"{sentinel} was removed"
    for b in range(ITERATIONS + 1):
        assert (root / f"iter_{b}").is_dir()


def test_a_live_orphan_heartbeat_refuses_the_launch(
    tmp_path: Path, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    beat = lane_heartbeat_file(root / HEARTBEAT_DIRNAME / "i0", 0, 0)
    touch_heartbeat(beat)

    run = _run(root, "orphan")

    assert type(run.error) is ValueError, run
    assert str(beat) in str(run.error)
    assert fake_supervisor.instances == []
    assert _spec_paths(root) == []


def test_one_selfplay_line_per_closed_bucket(
    tmp_path: Path, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    results = _run(root, "selfplay-lines").unwrap()

    lines = [json.loads(line) for line in selfplay_journal_path(root).read_text().splitlines()]
    assert [line["iteration"] for line in lines] == [0, 1, 2]
    for line, result in zip(lines, results, strict=True):
        closed = bucket_loop.read_closed(root, result.iteration)
        assert line["games"] == closed.games == result.games
        assert line["rows"] == result.rows > 0


def test_async_config_reaches_the_supervisor_and_the_gauntlet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_supervisor: type[bucket_rig.FakeSupervisor],
) -> None:
    root = tmp_path / "root"
    loop_module = campaign_rig.campaign_loop()
    gauntlets: list[tuple[int, Any]] = []

    def run_gauntlet(*args: Any, shard_threads: int | None = None, **kwargs: Any) -> None:
        gauntlets.append((int(args[3]), shard_threads))

    monkeypatch.setattr(
        pinned_module, "gauntlet_iteration", lambda iteration, every=4: iteration == 1
    )
    monkeypatch.setattr(loop_module, "_run_gauntlet", run_gauntlet)

    config = bucket_loop.AsyncLoopConfig(closed_poll_s=0.01, restart_window_s=1234.0)
    _run(root, "async-config", async_config=config).unwrap()

    (supervisor,) = fake_supervisor.instances
    assert supervisor.config.child_nice == 10
    assert supervisor.config.orchestrator.restart_window_s == 1234.0
    assert gauntlets == [(1, 1)], gauntlets


def test_a_refused_root_constructs_no_supervisor(
    tmp_path: Path, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    write_pause(
        root,
        PauseRecord(
            pause_class=TRIPWIRE_CLASS,
            paused_at_iteration=0,
            tripwire="loss_spike",
            detail="planted",
        ),
    )

    run = _run(root, "refused")

    assert isinstance(run.error, CampaignPaused), run
    assert fake_supervisor.instances == []
    assert _spec_paths(root) == []
