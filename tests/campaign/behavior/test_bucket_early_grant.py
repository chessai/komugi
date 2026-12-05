"""The KOM-1245 early grant of bucket ``g + 2``, on ``bucket_rig.FakeSupervisor``.

Right after ``build_next_book(g)`` -- before boundary ``g`` even closes --
``run_bucket_campaign`` best-effort grants bucket ``g + 2``'s gate, so
self-play need not idle through the boundary's gauntlet. This module pins:

* the early grant actually lands before the boundary closes;
* a ``STOP`` planted inside the boundary still honours today's commit-order
  semantics, and the resume regenerates the bucket the early grant opened;
* a failing early grant only warns, and the post-commit fallback (decided
  from disk, never an in-memory flag) still lands the gate;
* a relaunch revokes a stale gate at ``start + 2`` a dead launch left open;
* a crash inside the boundary, after the early grant landed, keeps today's
  pause/resume semantics (``test_bucket_resume.py``'s own pattern) intact.

``bucket_rig.FakeSupervisor`` closes every bucket whose gate exists on its
very first poll after that gate appears, and a boundary polls it (via the
swap gate) before it closes -- so a bucket the early grant opens is
otherwise closed again almost at once. Every test below that cares whether
a bucket is still open, or gets regenerated, uses ``hold_partial`` to keep
it open long enough to observe; skipping that would make the claim pass
vacuously.
"""

from __future__ import annotations

import functools
import types
from pathlib import Path
from typing import Any, Final

import bucket_rig
import campaign_rig
import pytest

from komugi.campaign import bucket_loop
from komugi.campaign.boundary import CAMPAIGN_MARKER
from komugi.campaign.loop import shard_root
from komugi.campaign.pause import (
    CRASH_CLASS,
    CRASH_TRIPWIRE,
    CampaignPaused,
    ack_path,
    read_pause,
    stop_path,
    write_json_durably,
)
from komugi.campaign.pinned import UNFINISHED_BOUNDARY
from komugi.selfplay.asyncloop import (
    BucketSpec,
    closed_path,
    is_closed,
    read_bucket_spec,
    write_bucket_spec,
)
from komugi.selfplay.records import SCHEMA
from komugi.train.shards import ShardReader

FINITE_HISTORY: Final[tuple[dict[str, float], ...]] = (
    {"total": 1.0},
    {"total": 0.9},
)

QUOTA: Final[int] = campaign_rig.WORKERS * campaign_rig.GAMES_PER_WORKER
"""Games a bucket closes with: one lane per worker, ``games_in_flight`` defaults to 1."""


@pytest.fixture
def fake_supervisor(monkeypatch: pytest.MonkeyPatch) -> type[bucket_rig.FakeSupervisor]:
    """Swap in the rig's fake supervisor and the fast trainer, with a fresh registry."""
    monkeypatch.setattr(bucket_rig.FakeSupervisor, "instances", [])
    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", bucket_rig.FakeSupervisor)
    bucket_rig.install_fast_trainer(monkeypatch, bucket_loop, history=FINITE_HISTORY)
    return bucket_rig.FakeSupervisor


def _run(
    root: Path,
    label: str,
    *,
    iterations: int,
) -> campaign_rig.WalledRun:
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

    return campaign_rig.walled(call, 600.0, label)


def _stub_gauntlet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for the gauntlet (cadence 4): not any test's subject here."""
    monkeypatch.setattr(campaign_rig.campaign_loop(), "_run_gauntlet", lambda *a, **k: None)


def _plant_stop(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    stop_path(root).write_text("", encoding="utf-8")


def _patched(module: types.ModuleType, name: str) -> Any:
    """Return `module`'s current binding of `name` (possibly already monkeypatched).

    ``bucket_loop`` imports these names for patching but does not re-export
    them, so mypy refuses plain attribute access.
    """
    return getattr(module, name)


def _game_ids(root: Path, b: int) -> list[int]:
    ids: list[int] = []
    directory = shard_root(root, b)
    for worker_dir in sorted(p for p in directory.glob("worker_*") if p.is_dir()):
        for row in ShardReader(worker_dir, schema=SCHEMA):
            ids.append(int(row["game_id"]))
    return ids


def _wrap_close_iteration(
    monkeypatch: pytest.MonkeyPatch, on_entry: Any
) -> None:
    """Wrap ``bucket_loop._close_iteration``, calling ``on_entry(root, iteration)`` first."""
    real = _patched(bucket_loop, "_close_iteration")

    def wrapped(root: Any, campaign: Any, selfplay: Any, iteration: int, *args: Any, **kwargs: Any) -> Any:
        on_entry(root, iteration)
        return real(root, campaign, selfplay, iteration, *args, **kwargs)

    monkeypatch.setattr(bucket_loop, "_close_iteration", wrapped)


# --------------------------------------------------------------------------- #
# The early grant itself
# --------------------------------------------------------------------------- #


def test_g_plus_2_is_granted_before_boundary_g_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    _stub_gauntlet(monkeypatch)
    seen: dict[int, BucketSpec | None] = {}

    def on_entry(root_: Path, iteration: int) -> None:
        seen[iteration] = read_bucket_spec(root_, iteration + 2)

    _wrap_close_iteration(monkeypatch, on_entry)

    results = _run(root, "early-grant", iterations=5).unwrap()

    assert [r.iteration for r in results] == [0, 1, 2, 3, 4]
    assert seen[0] is not None, "bucket 2's gate was not granted before boundary 0 closed"
    assert seen[1] is not None, "bucket 3's gate was not granted before boundary 1 closed"
    assert seen[2] is not None, "bucket 4's gate was not granted before boundary 2 closed"


# --------------------------------------------------------------------------- #
# STOP during the boundary, and the resume that follows
# --------------------------------------------------------------------------- #


def test_a_stop_planted_during_the_boundary_commits_then_resume_regenerates_g_plus_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"

    def on_entry(root_: Path, iteration: int) -> None:
        if iteration == 0:
            _plant_stop(root_)

    _wrap_close_iteration(monkeypatch, on_entry)
    monkeypatch.setattr(
        bucket_loop,
        "SelfPlaySupervisor",
        functools.partial(bucket_rig.FakeSupervisor, hold_partial=frozenset({2})),
    )

    stopped = _run(root, "stop", iterations=4).unwrap()
    assert [r.iteration for r in stopped] == [0], stopped
    assert (root / "STOP.0.consumed").is_file()
    assert read_pause(root) is None, "a STOP must leave no PAUSED"
    assert read_bucket_spec(root, 2) is not None, "bucket 2 must have been early-granted"
    assert not is_closed(root, 2), "the resume needs bucket 2 open at the stop"

    committed_before = campaign_rig.stamp_tree(root / "iter_0")
    assert committed_before

    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", bucket_rig.FakeSupervisor)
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


# --------------------------------------------------------------------------- #
# A failing early grant
# --------------------------------------------------------------------------- #


def test_a_failing_early_grant_warns_and_falls_back_to_the_post_commit_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    _stub_gauntlet(monkeypatch)
    real = bucket_loop.grant_bucket
    failed_once = {"done": False}

    def flaky_grant(root_: Any, campaign: Any, selfplay: Any, b: int, **kwargs: Any) -> Any:
        if b == 2 and not failed_once["done"]:
            failed_once["done"] = True
            raise OSError("planted early-grant failure")
        return real(root_, campaign, selfplay, b, **kwargs)

    monkeypatch.setattr(bucket_loop, "grant_bucket", flaky_grant)

    with pytest.warns(RuntimeWarning, match="early grant of bucket 2 failed"):
        results = _run(root, "early-grant-fails", iterations=4).unwrap()

    assert [r.iteration for r in results] == [0, 1, 2, 3], results
    assert read_pause(root) is None
    assert read_bucket_spec(root, 2) is not None, (
        "the post-commit fallback must have granted bucket 2 after the early grant failed"
    )


# --------------------------------------------------------------------------- #
# Stale-gate revocation at launch
# --------------------------------------------------------------------------- #


def test_a_relaunch_revokes_a_stale_gate_at_start_plus_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    _plant_stop(root)

    first = _run(root, "first", iterations=4).unwrap()
    assert [r.iteration for r in first] == [0], first
    assert (root / "STOP.0.consumed").is_file()

    # A stale gate left behind by a dead launch: start == 1 at relaunch, so
    # start + 2 == 3.
    stale = BucketSpec(bucket=3, run_seed=999, book_path="", book_fraction=0.0)
    write_bucket_spec(root, stale)

    seen: dict[str, BucketSpec | None] = {}
    real_start = bucket_rig.FakeSupervisor.start

    def start(self: bucket_rig.FakeSupervisor) -> None:
        seen["bucket_3_at_start"] = read_bucket_spec(root, 3)
        real_start(self)

    monkeypatch.setattr(bucket_rig.FakeSupervisor, "start", start)

    results = _run(root, "relaunch", iterations=4).unwrap()

    assert seen["bucket_3_at_start"] is None, "the stale gate was not revoked before launch"
    revoked = sorted((root / "iter_3").glob("bucket.json.revoked.*"))
    assert len(revoked) == 1, revoked
    assert [r.iteration for r in results] == [1, 2, 3], results

    spec3 = read_bucket_spec(root, 3)
    assert spec3 is not None, "bucket 3 was never re-granted after the revocation"
    assert spec3.run_seed != 999, "bucket 3 carries the stale spec's seed"
    assert is_closed(root, 3)
    closed3 = bucket_loop.read_closed(root, 3)
    assert closed3.games == QUOTA, closed3


def test_revoke_stale_gates_touches_only_open_buckets_at_or_past_start_plus_2(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    start = 1

    # Below start + 2 (== 3): must never be touched, even with a spec.
    write_bucket_spec(root, BucketSpec(bucket=2, run_seed=1, book_path="", book_fraction=0.0))
    # At start + 2, but CLOSED: must never be touched.
    write_bucket_spec(root, BucketSpec(bucket=3, run_seed=1, book_path="", book_fraction=0.0))
    closed_path(root, 3).parent.mkdir(parents=True, exist_ok=True)
    closed_path(root, 3).write_text("{}", encoding="utf-8")
    # Past start + 2, open: must be revoked.
    write_bucket_spec(root, BucketSpec(bucket=4, run_seed=1, book_path="", book_fraction=0.0))

    revoked = bucket_loop.revoke_stale_gates(root, start)

    assert revoked == (4,), revoked
    assert read_bucket_spec(root, 2) is not None, "a bucket below start + 2 was touched"
    assert read_bucket_spec(root, 3) is not None, "a closed bucket was touched"
    assert read_bucket_spec(root, 4) is None, "the stale open gate was not revoked"
    assert list((root / "iter_4").glob("bucket.json.revoked.*")), "the revoked file was not renamed, not deleted"


# --------------------------------------------------------------------------- #
# A crash inside the boundary, after the early grant
# --------------------------------------------------------------------------- #


def test_a_crash_inside_the_boundary_after_the_early_grant_keeps_todays_pause_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    monkeypatch.setattr(
        bucket_loop,
        "SelfPlaySupervisor",
        functools.partial(bucket_rig.FakeSupervisor, hold_partial=frozenset({2})),
    )

    campaign_loop = campaign_rig.campaign_loop()
    real_write_record = campaign_loop.write_record

    def crashing_write_record(path: Any, record: Any) -> Any:
        if record.iteration == 0 and record.extras.get(CAMPAIGN_MARKER) == 1.0:
            raise RuntimeError("planted boundary write failure")
        return real_write_record(path, record)

    monkeypatch.setattr(campaign_loop, "write_record", crashing_write_record)

    crashed_run = _run(root, "boundary-crash", iterations=4)
    assert isinstance(crashed_run.error, RuntimeError), crashed_run
    assert "planted boundary write failure" in str(crashed_run.error)

    pause = read_pause(root)
    assert pause is not None
    assert pause.pause_class == CRASH_CLASS
    assert pause.tripwire == CRASH_TRIPWIRE
    assert pause.detail.startswith("close_iteration:"), pause.detail
    assert pause.paused_at_iteration == 0
    assert read_bucket_spec(root, 2) is not None, "bucket 2's early grant must survive the crash"

    # Restart without an ACK: the standing crash pause, never UNFINISHED_BOUNDARY.
    refused = _run(root, "no-ack", iterations=4)
    assert isinstance(refused.error, CampaignPaused), refused
    again = read_pause(root)
    assert again is not None
    assert again.tripwire == CRASH_TRIPWIRE, again
    assert again.tripwire != UNFINISHED_BOUNDARY
    assert UNFINISHED_BOUNDARY not in str(refused.error)

    write_json_durably(ack_path(root), {"acked_iteration": 0, "tripwire": CRASH_TRIPWIRE})
    before_rollback = campaign_rig.stamp_tree(root / "iter_0")

    # The ACK clears the crash pause; the prologue's very next move is the
    # same `_refuse_unfinished_boundary` sync pins, because iteration 0
    # published a trainer checkpoint (and, since the crash landed after
    # `reconcile_ema`, an EMA sibling) with no campaign record for it.
    refused_run = _run(root, "unfinished", iterations=4)
    assert isinstance(refused_run.error, CampaignPaused), refused_run
    refused_pause = read_pause(root)
    assert refused_pause is not None and refused_pause.tripwire == UNFINISHED_BOUNDARY, refused_pause
    assert campaign_rig.stamp_tree(root / "iter_0") == before_rollback, (
        "the refused relaunch wrote to the root before raising"
    )
