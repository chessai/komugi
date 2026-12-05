"""The swap-ack gate, driven through ``run_bucket_campaign`` (KOM-1240 U5d).

``bucket_rig.FakeSupervisor`` acks every shard of every publish *synchronously*
(:meth:`~bucket_rig.FakeSupervisor.publish` writes every ack before it
returns), and ``FakeSupervisor._advance`` closes every bucket whose gate is
open on every single ``poll()`` -- so a small, vanilla campaign finishes
self-play (``running=False``) within a boundary or two of starting, and from
that point on every later gate "passes" by skipping (contract step 3, "self-
play gone"), never by actually waiting on an ack. A campaign long enough that
self-play has *not yet* finished by the boundary under test is what lets the
missing-ack, wrong-digest and stall-precedence scenarios below actually
exercise the ack-reading code rather than the tail's skip -- each uses
``iterations`` generous enough for that, with the margin explained inline.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Final

import bucket_rig
import campaign_rig
import pytest

from komugi.campaign import bucket_loop
from komugi.campaign import pinned
from komugi.campaign.pause import CampaignPaused, read_pause
from komugi.telemetry.journal import read_records
from komugi.telemetry.records import IterationMetrics

FINITE_HISTORY: Final[tuple[dict[str, float], ...]] = (
    {"total": 1.0},
    {"total": 0.9},
)

SWAP_GATE_SKIPPED: Final[str] = "swap_gate_skipped"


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
    iterations: int,
    async_config: bucket_loop.AsyncLoopConfig | None = None,
    inference: Any | None = None,
) -> campaign_rig.WalledRun:
    """Run ``run_bucket_campaign`` over `root` behind the rig's wall."""

    def call() -> object:
        with campaign_rig.small_net_env():
            return bucket_loop.run_bucket_campaign(
                campaign_rig.campaign_config(root, iterations),
                campaign_rig.tiny_selfplay_config(),
                orchestrator_overrides=campaign_rig.orchestrator_overrides(),
                inference=inference if inference is not None else campaign_rig.inference_config(),
                async_config=async_config
                if async_config is not None
                else bucket_loop.AsyncLoopConfig(closed_poll_s=0.01),
            )

    return campaign_rig.walled(call, 600.0, label)


def test_a_missing_ack_trips_swap_stalled_at_the_next_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    monkeypatch.setattr(
        bucket_loop,
        "SelfPlaySupervisor",
        functools.partial(bucket_rig.FakeSupervisor, drop_acks=frozenset({1})),
    )

    # 6 buckets: self-play (at most ~2 buckets ahead of the gate it is
    # checked against) has not yet closed every bucket by boundary 1, so the
    # "self-play finished" skip (contract step 3) cannot mask the stall this
    # test is about. See the module docstring.
    run = _run(
        root,
        "missing-ack",
        iterations=6,
        async_config=bucket_loop.AsyncLoopConfig(swap_ack_bound_s=0.2, closed_poll_s=0.01),
        inference=campaign_rig.inference_config(shards=2),
    )

    assert isinstance(run.error, CampaignPaused), run
    pause = read_pause(root)
    assert pause is not None and pause.tripwire == pinned.SWAP_STALLED, pause
    assert "1" in pause.detail, pause.detail


def test_a_wrong_digest_ack_trips_cross_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    monkeypatch.setattr(
        bucket_loop,
        "SelfPlaySupervisor",
        functools.partial(bucket_rig.FakeSupervisor, wrong_digest=frozenset({1})),
    )

    run = _run(
        root,
        "wrong-digest",
        iterations=6,
        async_config=bucket_loop.AsyncLoopConfig(closed_poll_s=0.01),
        inference=campaign_rig.inference_config(shards=2),
    )

    assert isinstance(run.error, CampaignPaused), run
    pause = read_pause(root)
    assert pause is not None and pause.tripwire == pinned.CROSS_ROLE, pause


def test_a_stalled_swap_is_never_reported_as_cross_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    real_commit = bucket_loop.commit_boundary

    def commit_then_drop_shard_zero(
        root_: Any, campaign: Any, b: int, supervisor: Any, ack_dir: Any
    ) -> Any:
        """Publish normally, then make shard 0 miss every *later* publish.

        Shard 0's only ack is from publish 1 -- genuinely the "old digest"
        the contract names -- never from publish 2, which the next boundary's
        gate checks. A naive gate that ran the digest comparison before the
        stall check would compare that stale ack's sha256 against publish 2's
        expected one and fire CROSS_ROLE; decision 2 (contract section 0)
        says the stall check runs first, so the right answer is SWAP_STALLED.
        """
        record = real_commit(root_, campaign, b, supervisor, ack_dir)
        if b == 0:
            supervisor.drop_acks = frozenset({0})
        return record

    monkeypatch.setattr(bucket_loop, "commit_boundary", commit_then_drop_shard_zero)

    # 8 buckets: two publishes have to happen (so shard 0 has a real,
    # superseded ack rather than nothing at all) with self-play still short
    # of "finished" by the boundary that checks the second one.
    run = _run(
        root,
        "stalled-not-cross-role",
        iterations=8,
        async_config=bucket_loop.AsyncLoopConfig(swap_ack_bound_s=0.2, closed_poll_s=0.01),
        inference=campaign_rig.inference_config(shards=2),
    )

    assert isinstance(run.error, CampaignPaused), run
    pause = read_pause(root)
    assert pause is not None and pause.tripwire == pinned.SWAP_STALLED, pause
    assert "0" in pause.detail, pause.detail


def test_a_finished_fleet_skips_the_gate_at_the_tail(
    tmp_path: Path, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    iterations = 6

    results = _run(
        root,
        "finished-tail",
        iterations=iterations,
        async_config=bucket_loop.AsyncLoopConfig(closed_poll_s=0.01),
    ).unwrap()

    assert [r.iteration for r in results] == list(range(iterations)), results
    assert read_pause(root) is None

    journal = campaign_rig.campaign_loop().journal_path(root)
    records = {
        record.iteration: record
        for record in read_records(journal, IterationMetrics).records
        if record.iteration in range(iterations)
    }
    tail = records[iterations - 1]
    assert tail.extras.get(SWAP_GATE_SKIPPED) == 1.0, (
        f"the last boundary's record does not say the gate was skipped: {tail.extras}"
    )
    # An early boundary, while self-play is still at most ~2 buckets ahead of
    # training, must not already read as "finished" -- otherwise this test
    # would pass vacuously on a gate that always skips.
    early = records[1]
    assert early.extras.get(SWAP_GATE_SKIPPED) is None, (
        f"boundary 1 already reports the gate skipped: {early.extras}"
    )
