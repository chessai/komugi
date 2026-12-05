"""KOM-1240 U5b: :mod:`komugi.campaign.bucket_loop`'s building blocks.

``docs/design/kom1240-u4-u6-contracts.md`` section 5 is the specification.
U5c (the module's entry point, ``run_bucket_campaign``) is a separate unit;
this file exercises only the helpers section 5.1 names, each as a pure
function of its arguments and the files it is pointed at.
"""

from __future__ import annotations

import ast
import inspect
import math
import os
from pathlib import Path
from typing import Any

import pytest

from komugi.campaign import bucket_loop, pinned
from komugi.campaign.factory import CHECKPOINT_ENV, PublishRecord
from komugi.campaign.game_stats import GameStats
from komugi.campaign.loop import CampaignConfig, shard_root
from komugi.campaign.telemetry import SelfPlayTelemetry
from komugi.config import SelfPlayConfig
from komugi.engine.rules import RulesProfile
from komugi.selfplay.asyncloop import (
    LaneDone,
    SwapAck,
    read_bucket_spec,
    write_closed,
    write_lane_done,
)
from komugi.selfplay.orchestrate import SupervisorStatus


def _campaign(root: Path, *, iterations: int = 5, run_seed: int = 7) -> CampaignConfig:
    """A minimal valid campaign rooted at `root`."""
    return CampaignConfig(
        iterations=iterations,
        run_seed=run_seed,
        root=str(root),
        steps_per_iteration=4,
        batch_size=2,
        lr=1e-3,
        workers=1,
        games_per_worker=1,
    )


def _selfplay(*, book_fraction: float = 0.3) -> SelfPlayConfig:
    book_path = "" if book_fraction == 0.0 else "/some/book.jsonl"
    return SelfPlayConfig(
        workers=1, process_batch_size=1, book_path=book_path, book_fraction=book_fraction
    )


def _status(
    *,
    running: bool = True,
    fatal: str | None = None,
    incarnation: int = 0,
    restarts: int = 0,
) -> SupervisorStatus:
    return SupervisorStatus(
        running=running,
        incarnation=incarnation,
        closed=(),
        restarts=restarts,
        restart_history=(),
        fatal=fatal,
        publish_count=0,
        ack_dir="",
    )


def _close(root: Path, b: int, *, workers: int = 1, lanes: int = 1) -> None:
    """Close bucket `b` with one lane-done marker per worker/lane."""
    for worker in range(workers):
        for lane in range(lanes):
            write_lane_done(
                root,
                LaneDone(
                    bucket=b,
                    worker_id=worker,
                    lane=lane,
                    incarnation=0,
                    games=1,
                    rows=1,
                    pid=1000 + worker,
                    opened_at=0.0,
                    finished_at=1.0,
                    game_starts=(0.0,),
                ),
            )
    write_closed(root, b, workers, lanes)


# --------------------------------------------------------------------------- #
# AsyncLoopConfig
# --------------------------------------------------------------------------- #


def test_async_loop_config_defaults_and_validation() -> None:
    config = bucket_loop.AsyncLoopConfig()
    assert config.swap_ack_bound_s == pinned.SWAP_ACK_BOUND_S
    assert config.selfplay_nice == 10
    assert config.gauntlet_threads == 1
    assert config.closed_poll_s == 1.0
    assert config.restart_window_s == 3600.0

    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            bucket_loop.AsyncLoopConfig(swap_ack_bound_s=bad)
    for bad in (-1, 20, True, False):
        with pytest.raises(ValueError):
            bucket_loop.AsyncLoopConfig(selfplay_nice=bad)
    for bad in (0, -1):
        with pytest.raises(ValueError):
            bucket_loop.AsyncLoopConfig(gauntlet_threads=bad)
    assert bucket_loop.AsyncLoopConfig(gauntlet_threads=None).gauntlet_threads is None
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError):
            bucket_loop.AsyncLoopConfig(closed_poll_s=bad)
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            bucket_loop.AsyncLoopConfig(restart_window_s=bad)


# --------------------------------------------------------------------------- #
# Books and gates
# --------------------------------------------------------------------------- #


def test_bucket_b_plays_generation_b_minus_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[int, int]] = []
    planted = tmp_path / "book_gen1.jsonl"

    def fake_book_for_iteration(
        root: Any, campaign: Any, iteration: int, start: int, *, rules: Any
    ) -> Path:
        seen.append((iteration, start))
        return planted

    monkeypatch.setattr(bucket_loop, "book_for_iteration", fake_book_for_iteration)
    campaign = _campaign(tmp_path)

    assert bucket_loop.bucket_book(tmp_path, campaign, 0, start=0, rules=RulesProfile.LEGACY) is None
    assert seen == []

    path = bucket_loop.bucket_book(tmp_path, campaign, 3, start=0, rules=RulesProfile.LEGACY)
    assert path == planted
    assert seen == [(2, 0)]


def test_a_bookless_bucket_has_fraction_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        bucket_loop,
        "book_for_iteration",
        lambda root, campaign, iteration, start, *, rules: None,
    )
    campaign = _campaign(tmp_path)
    selfplay = _selfplay(book_fraction=0.5)

    spec = bucket_loop.bucket_spec(tmp_path, campaign, selfplay, 2, start=0, rules=RulesProfile.LEGACY)

    assert spec.book_path == ""
    assert spec.book_fraction == 0.0
    assert spec.bucket == 2

    # Below bucket 1, no book is ever consulted either.
    spec0 = bucket_loop.bucket_spec(tmp_path, campaign, selfplay, 0, start=0, rules=RulesProfile.LEGACY)
    assert spec0.book_path == ""
    assert spec0.book_fraction == 0.0


def test_grant_writes_the_profile_with_the_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def fake_profile(root: Any, iteration: int) -> None:
        calls.append("profile")

    def fake_write_spec(root: Any, spec: Any) -> Path:
        calls.append("spec")
        return tmp_path / "bucket.json"

    monkeypatch.setattr(bucket_loop, "write_iteration_profile", fake_profile)
    monkeypatch.setattr(bucket_loop, "write_bucket_spec", fake_write_spec)
    campaign = _campaign(tmp_path)
    selfplay = _selfplay()

    spec = bucket_loop.grant_bucket(tmp_path, campaign, selfplay, 0, start=0, rules=RulesProfile.LEGACY)

    assert spec is not None
    assert spec.bucket == 0
    assert calls == ["profile", "spec"]


def test_grant_writes_nothing_past_the_last_bucket_or_over_a_closed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def fake_profile(root: Any, iteration: int) -> None:
        calls.append("profile")

    def fake_write_spec(root: Any, spec: Any) -> Path:
        calls.append("spec")
        return tmp_path / "bucket.json"

    monkeypatch.setattr(bucket_loop, "write_iteration_profile", fake_profile)
    monkeypatch.setattr(bucket_loop, "write_bucket_spec", fake_write_spec)
    campaign = _campaign(tmp_path, iterations=2)
    selfplay = _selfplay()

    assert bucket_loop.grant_bucket(tmp_path, campaign, selfplay, 2, start=0, rules=RulesProfile.LEGACY) is None
    assert calls == []

    _close(tmp_path, 0)
    assert bucket_loop.grant_bucket(tmp_path, campaign, selfplay, 0, start=0, rules=RulesProfile.LEGACY) is None
    assert calls == []


def test_write_open_specs_grants_start_and_start_plus_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        bucket_loop,
        "book_for_iteration",
        lambda root, campaign, iteration, start, *, rules: None,
    )
    campaign = _campaign(tmp_path, iterations=5)
    selfplay = _selfplay()

    bucket_loop.write_open_specs(tmp_path, campaign, selfplay, 2, rules=RulesProfile.LEGACY)

    spec2 = read_bucket_spec(tmp_path, 2)
    spec3 = read_bucket_spec(tmp_path, 3)
    assert spec2 is not None and spec2.bucket == 2
    assert spec3 is not None and spec3.bucket == 3
    assert read_bucket_spec(tmp_path, 1) is None
    assert read_bucket_spec(tmp_path, 4) is None


# --------------------------------------------------------------------------- #
# Startup housekeeping
# --------------------------------------------------------------------------- #


def test_archive_swap_acks_renames_and_never_deletes(tmp_path: Path) -> None:
    assert bucket_loop.archive_swap_acks(tmp_path, 3) is None

    swap_dir = tmp_path / "swap_acks"
    swap_dir.mkdir()
    (swap_dir / "shard_0.jsonl").write_text("hello")

    archived = bucket_loop.archive_swap_acks(tmp_path, 3)

    assert archived is not None
    assert archived.name.startswith("swap_acks.3.")
    assert archived.name.endswith(".archived")
    assert archived.is_dir()
    assert (archived / "shard_0.jsonl").read_text() == "hello"
    assert not swap_dir.exists()

    # A second call with nothing left to archive is a no-op, and the first
    # archive is never touched.
    assert bucket_loop.archive_swap_acks(tmp_path, 3) is None
    assert archived.is_dir()
    assert (archived / "shard_0.jsonl").read_text() == "hello"


# --------------------------------------------------------------------------- #
# Waiting and health
# --------------------------------------------------------------------------- #


def test_await_closed_returns_the_closed_payload(tmp_path: Path) -> None:
    _close(tmp_path, 2)
    expected = bucket_loop.read_closed(tmp_path, 2)

    class _NeverPolled:
        def poll(self) -> SupervisorStatus:
            raise AssertionError("poll() must not be called once already closed")

    clock_values = iter([100.0, 105.0])

    def never_sleeps(_: float) -> None:
        raise AssertionError("sleep() must not be called once already closed")

    closed, waited = bucket_loop.await_closed(
        tmp_path,
        2,
        _NeverPolled(),
        poll_s=0.01,
        clock=lambda: next(clock_values),
        sleep=never_sleeps,
    )

    assert closed == expected
    assert waited == 5.0


def test_await_closed_raises_on_fatal_or_a_vanished_supervisor_but_not_if_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FixedPoll:
        def __init__(self, status: SupervisorStatus) -> None:
            self._status = status

        def poll(self) -> SupervisorStatus:
            return self._status

    def no_sleep(_: float) -> None:
        raise AssertionError("must raise before sleeping")

    with pytest.raises(bucket_loop.SelfPlayFailed, match="boom"):
        bucket_loop.await_closed(
            tmp_path,
            3,
            _FixedPoll(_status(fatal="boom")),
            poll_s=0.01,
            clock=lambda: 0.0,
            sleep=no_sleep,
        )

    with pytest.raises(bucket_loop.SelfPlayFailed, match="bucket 4"):
        bucket_loop.await_closed(
            tmp_path,
            4,
            _FixedPoll(_status(running=False)),
            poll_s=0.01,
            clock=lambda: 0.0,
            sleep=no_sleep,
        )

    # The race: not yet closed on the first check, but closed by the time the
    # failure is re-checked -- returns normally instead of raising.
    _close(tmp_path, 5)
    seen = {"n": 0}

    def flaky_is_closed(root: Any, b: int) -> bool:
        seen["n"] += 1
        return seen["n"] > 1

    monkeypatch.setattr(bucket_loop, "is_closed", flaky_is_closed)

    closed, _waited = bucket_loop.await_closed(
        tmp_path,
        5,
        _FixedPoll(_status(fatal="boom")),
        poll_s=0.01,
        clock=lambda: 0.0,
        sleep=no_sleep,
    )
    assert closed.bucket == 5


# --------------------------------------------------------------------------- #
# Census
# --------------------------------------------------------------------------- #


def test_census_reads_closed_counts_and_lane_walls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = 1
    shard_dir = shard_root(tmp_path, b)
    worker0 = shard_dir / "worker_0"
    worker1 = shard_dir / "worker_1"
    worker0.mkdir(parents=True)
    worker1.mkdir(parents=True)

    stats = GameStats(
        games=4,
        rows=99,
        draws=1,
        turn_cap_games=0,
        mean_plies=50.0,
        median_plies=48.0,
        max_plies=90,
        median_placements_w=6.0,
        median_placements_b=6.0,
        early_shu_games=0,
    )
    monkeypatch.setattr(bucket_loop, "game_stats", lambda shard_dir: stats)
    rows_by_dir = {worker0: 7, worker1: 3}
    monkeypatch.setattr(bucket_loop, "count_rows", lambda p: rows_by_dir[p])

    write_lane_done(
        tmp_path,
        LaneDone(
            bucket=b,
            worker_id=0,
            lane=0,
            incarnation=0,
            games=2,
            rows=7,
            pid=1,
            opened_at=10.0,
            finished_at=40.0,
            game_starts=(10.0,),
        ),
    )
    write_lane_done(
        tmp_path,
        LaneDone(
            bucket=b,
            worker_id=1,
            lane=0,
            incarnation=0,
            games=2,
            rows=3,
            pid=2,
            opened_at=20.0,
            finished_at=60.0,
            game_starts=(20.0,),
        ),
    )

    closed = bucket_loop.ClosedBucket(bucket=b, games=4, rows=10, incarnations=(0,), closed_at=70.0)

    returned_stats, telemetry = bucket_loop.bucket_census(tmp_path, b, closed, restarts=3)

    assert returned_stats is stats
    assert isinstance(telemetry, SelfPlayTelemetry)
    assert telemetry.iteration == b
    assert telemetry.games == 4
    assert telemetry.rows == 10
    assert telemetry.restarts == 3
    assert telemetry.shard_dirs == 2
    assert telemetry.wall_s == 60.0 - 10.0
    assert telemetry.draws == stats.draws
    assert telemetry.turn_cap_games == stats.turn_cap_games
    assert telemetry.mean_plies == stats.mean_plies
    assert telemetry.max_plies == stats.max_plies
    assert telemetry.median_placements_w == stats.median_placements_w
    assert telemetry.median_placements_b == stats.median_placements_b
    assert telemetry.early_shu_games == stats.early_shu_games


# --------------------------------------------------------------------------- #
# Commit
# --------------------------------------------------------------------------- #


class _FakeCheckpoint:
    def __init__(self, path: Path) -> None:
        self.path = path


class _AssertingPublisher:
    """Records every call and asserts the environment is set first."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def publish(self, path: str) -> int:
        assert os.environ.get(CHECKPOINT_ENV) == path
        self.calls.append(path)
        return len(self.calls)


def test_commit_publishes_the_new_ema_with_the_env_set_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CHECKPOINT_ENV, "")  # registers the key: teardown undoes publish_to_server's write
    monkeypatch.delenv(CHECKPOINT_ENV)
    ckpt_path = tmp_path / "ema" / "checkpoint-5.pt"
    monkeypatch.setattr(bucket_loop, "load_checkpoint", lambda directory: _FakeCheckpoint(ckpt_path))

    campaign = _campaign(tmp_path, iterations=3)
    publisher = _AssertingPublisher()
    ack_dir = tmp_path / "swap_acks"

    record0 = bucket_loop.commit_boundary(tmp_path, campaign, 0, publisher, ack_dir)
    assert record0 is not None
    assert record0 == PublishRecord(count=1, path=str(ckpt_path), published_at=record0.published_at, published_mono=record0.published_mono)
    assert publisher.calls == [str(ckpt_path)]

    record1 = bucket_loop.commit_boundary(tmp_path, campaign, 1, publisher, ack_dir)
    assert record1 is not None
    assert publisher.calls == [str(ckpt_path), str(ckpt_path)]

    # b + 1 == campaign.iterations: nothing left to serve the publish.
    record2 = bucket_loop.commit_boundary(tmp_path, campaign, 2, publisher, ack_dir)
    assert record2 is None
    assert publisher.calls == [str(ckpt_path), str(ckpt_path)]


# --------------------------------------------------------------------------- #
# make_swap_gate
# --------------------------------------------------------------------------- #


def test_make_swap_gate_maps_supervisor_status(tmp_path: Path) -> None:
    ack_dir = tmp_path / "swap_acks"
    last = PublishRecord(count=2, path="/ema/p2", published_at=0.0)

    finished_gate = bucket_loop.make_swap_gate(
        ack_dir,
        last,
        shards=1,
        bound_s=10.0,
        status=lambda: _status(running=False, fatal=None),
    )
    evidence = finished_gate(5, "deadbeef")
    assert evidence.health == bucket_loop.health_of(_status(running=False, fatal=None))
    assert evidence.health.finished is True
    assert evidence.health.fatal is None

    fatal_gate = bucket_loop.make_swap_gate(
        ack_dir,
        last,
        shards=1,
        bound_s=10.0,
        status=lambda: _status(fatal="boom"),
    )
    evidence2 = fatal_gate(5, "deadbeef")
    assert evidence2.health.fatal == "boom"

    nothing_published = bucket_loop.make_swap_gate(
        ack_dir,
        None,
        shards=1,
        bound_s=10.0,
        status=lambda: _status(),
    )
    evidence3 = nothing_published(5, "deadbeef")
    assert evidence3.publish == 0


# --------------------------------------------------------------------------- #
# straddle_fraction
# --------------------------------------------------------------------------- #


def test_straddle_fraction_counts_games_started_before_their_shards_ack() -> None:
    ack0 = SwapAck(
        shard=0,
        publish=1,
        path="p",
        ema_step=1,
        sha256="x",
        param_count=1,
        data_ptr_stable=True,
        ok=True,
        error=None,
        applied_at=15.0,
        pid=123,
    )
    acks = {0: (ack0,)}
    dones = (
        LaneDone(
            bucket=5,
            worker_id=0,
            lane=0,
            incarnation=0,
            games=2,
            rows=10,
            pid=1,
            opened_at=0.0,
            finished_at=100.0,
            game_starts=(10.0, 20.0),
        ),
        LaneDone(
            bucket=5,
            worker_id=1,
            lane=0,
            incarnation=0,
            games=3,
            rows=15,
            pid=2,
            opened_at=0.0,
            finished_at=100.0,
            game_starts=(5.0, 15.0, 25.0),
        ),
    )

    fraction = bucket_loop.straddle_fraction(dones, acks, publish=1, shards=2)

    assert fraction == pytest.approx(4 / 5)
    assert bucket_loop.straddle_fraction((), acks, publish=1, shards=2) == 0.0


# --------------------------------------------------------------------------- #
# No deletion, anywhere (AST)
# --------------------------------------------------------------------------- #


def test_bucket_loop_never_names_rmtree() -> None:
    source = inspect.getsource(bucket_loop)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "shutil" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "shutil"
        elif isinstance(node, ast.Name):
            assert node.id != "rmtree"
        elif isinstance(node, ast.Attribute):
            assert node.attr != "rmtree"
