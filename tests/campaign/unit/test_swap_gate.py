"""KOM-1240 U4a: the swap-ack gate -- ``collect_swap_evidence``/``evaluate_swap_acks``.

``docs/design/kom1240-u4-u6-contracts.md`` section 1 is the specification.
Every test plants acks with :func:`append_swap_ack` (or, for the one real
loader-thread test, through a real ``_HotSwap``) and drives the two halves of
the gate with a fake clock and sleep, never the real ones: the bound is
120 s in production and nothing here should take that long to run.
"""

from __future__ import annotations

import multiprocessing
import time
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from torch import nn

from komugi.campaign import pinned
from komugi.campaign.boundary import (
    BoundaryHooks,
    BoundaryOutcome,
    Fingerprints,
    SelfPlayHealth,
    collect_swap_evidence,
    evaluate_swap_acks,
    served_sha256,
)
from komugi.selfplay import inference
from komugi.selfplay.asyncloop import (
    LoadedState,
    PublishCell,
    SwapAck,
    SwapSpec,
    append_swap_ack,
)
from komugi.selfplay.inference import AsyncEvaluator, InferenceConfig
from komugi.telemetry.records import EMA, SELF_PLAY, TRAIN, NetFingerprint


def _healthy() -> SelfPlayHealth:
    return SelfPlayHealth(fatal=None, finished=False)


def _no_sleep(_: float) -> None:
    raise AssertionError("collect_swap_evidence must not sleep here")


def _ack(
    shard: int,
    publish: int,
    *,
    applied_at: float,
    ok: bool = True,
    sha256: str | None = "sha",
    error: str | None = None,
    data_ptr_stable: bool = True,
    path: str = "ckpt",
) -> SwapAck:
    """Build one :class:`SwapAck`, forcing the failure-only fields per the contract."""
    return SwapAck(
        shard=shard,
        publish=publish,
        path=path,
        ema_step=publish if ok else None,
        sha256=sha256 if ok else None,
        param_count=7 if ok else None,
        data_ptr_stable=data_ptr_stable,
        ok=ok,
        error=None if ok else (error or "refused"),
        applied_at=applied_at,
        pid=4242,
    )


def test_swap_stalled_is_a_declared_unmutable_tripwire() -> None:
    """It is unmutable for HASH_GATE's reason: a served net that stops advancing
    has no false-alarm mode."""
    assert pinned.SWAP_STALLED in pinned.UNMUTABLE
    assert pinned.SWAP_STALLED in pinned.TRIPWIRES


def test_every_shard_acking_the_publish_passes(tmp_path: Path) -> None:
    ack_dir = tmp_path / "acks"
    append_swap_ack(ack_dir, _ack(0, 1, sha256="good", applied_at=1000.2))
    append_swap_ack(ack_dir, _ack(1, 1, sha256="good", applied_at=1000.3))

    evidence = collect_swap_evidence(
        ack_dir,
        iteration=5,
        publish=1,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="good",
        shards=2,
        bound_s=10.0,
        health=_healthy,
        clock=lambda: 1000.4,
        sleep=_no_sleep,
    )
    outcome = BoundaryOutcome()
    evaluate_swap_acks(evidence, outcome, {})

    assert outcome.tripwire is None
    assert outcome.extras["swap_publish"] == 1.0
    assert outcome.extras["swap_ack_lag_s"] == pytest.approx(0.3, abs=1e-9)


def test_a_missing_ack_past_the_bound_fires_swap_stalled(tmp_path: Path) -> None:
    ack_dir = tmp_path / "acks"

    evidence = collect_swap_evidence(
        ack_dir,
        iteration=5,
        publish=1,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="",
        shards=1,
        bound_s=5.0,
        health=_healthy,
        clock=lambda: 1005.0,
        sleep=_no_sleep,
    )
    outcome = BoundaryOutcome()
    evaluate_swap_acks(evidence, outcome, {})

    assert outcome.tripwire == pinned.SWAP_STALLED
    assert "dead hot-swap loader thread" in outcome.detail


def test_a_missing_ack_inside_the_bound_is_waited_for(tmp_path: Path) -> None:
    ack_dir = tmp_path / "acks"
    clock_values = iter([1000.0, 1000.1, 1000.2, 1000.3])
    sleep_calls = {"n": 0}

    def sleep(_: float) -> None:
        sleep_calls["n"] += 1
        if sleep_calls["n"] == 3:
            append_swap_ack(ack_dir, _ack(0, 1, sha256="good", applied_at=1000.25))

    evidence = collect_swap_evidence(
        ack_dir,
        iteration=1,
        publish=1,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="good",
        shards=1,
        bound_s=10.0,
        health=_healthy,
        clock=lambda: next(clock_values),
        sleep=sleep,
        poll_s=0.01,
    )

    assert sleep_calls["n"] == 3
    outcome = BoundaryOutcome()
    evaluate_swap_acks(evidence, outcome, {})
    assert outcome.tripwire is None


def test_a_refused_publish_fires_at_once_without_waiting(tmp_path: Path) -> None:
    ack_dir = tmp_path / "acks"
    append_swap_ack(
        ack_dir, _ack(0, 1, ok=False, error="load failed: boom", applied_at=1000.1)
    )

    evidence = collect_swap_evidence(
        ack_dir,
        iteration=1,
        publish=1,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="",
        shards=1,
        bound_s=120.0,
        health=_healthy,
        clock=lambda: 1000.2,
        sleep=_no_sleep,
    )
    outcome = BoundaryOutcome()
    evaluate_swap_acks(evidence, outcome, {})

    assert outcome.tripwire == pinned.SWAP_STALLED
    assert "refused" in outcome.detail
    assert "load failed: boom" in outcome.detail


def test_a_refused_apply_followed_by_a_restart_ack_passes(tmp_path: Path) -> None:
    ack_dir = tmp_path / "acks"
    append_swap_ack(
        ack_dir,
        _ack(0, 1, ok=False, error="apply refused", data_ptr_stable=False, applied_at=1000.1),
    )
    append_swap_ack(ack_dir, _ack(0, 1, ok=True, sha256="good", applied_at=1000.5))

    evidence = collect_swap_evidence(
        ack_dir,
        iteration=1,
        publish=1,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="good",
        shards=1,
        bound_s=120.0,
        health=_healthy,
        clock=lambda: 1000.6,
        sleep=_no_sleep,
    )
    outcome = BoundaryOutcome()
    evaluate_swap_acks(evidence, outcome, {})

    assert outcome.tripwire is None


def test_an_ack_with_the_wrong_digest_fires_cross_role(tmp_path: Path) -> None:
    ack_dir = tmp_path / "acks"
    append_swap_ack(ack_dir, _ack(0, 1, ok=True, sha256="wrong", applied_at=1000.1))

    evidence = collect_swap_evidence(
        ack_dir,
        iteration=1,
        publish=1,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="good",
        shards=1,
        bound_s=120.0,
        health=_healthy,
        clock=lambda: 1000.2,
        sleep=_no_sleep,
    )
    outcome = BoundaryOutcome()
    evaluate_swap_acks(evidence, outcome, {})

    assert outcome.tripwire == pinned.CROSS_ROLE
    assert "wrong" in outcome.detail and "good" in outcome.detail


def test_a_stalled_shard_is_diagnosed_swap_stalled_not_cross_role(tmp_path: Path) -> None:
    ack_dir = tmp_path / "acks"
    # shard 0 only ever acked the *previous* publish, with the old digest.
    append_swap_ack(ack_dir, _ack(0, 1, ok=True, sha256="old", applied_at=990.0))
    # shard 1 acked the current publish correctly.
    append_swap_ack(ack_dir, _ack(1, 2, ok=True, sha256="good", applied_at=1000.1))

    evidence = collect_swap_evidence(
        ack_dir,
        iteration=1,
        publish=2,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="good",
        shards=2,
        bound_s=5.0,
        health=_healthy,
        clock=lambda: 1005.0,
        sleep=_no_sleep,
    )
    outcome = BoundaryOutcome()
    evaluate_swap_acks(evidence, outcome, {})

    assert outcome.tripwire == pinned.SWAP_STALLED


def test_an_ack_for_an_unknown_newer_publish_is_cross_role(tmp_path: Path) -> None:
    ack_dir = tmp_path / "acks"
    append_swap_ack(ack_dir, _ack(0, 2, ok=True, sha256="good", applied_at=1000.1))

    evidence = collect_swap_evidence(
        ack_dir,
        iteration=1,
        publish=1,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="good",
        shards=1,
        bound_s=120.0,
        health=_healthy,
        clock=lambda: 1000.2,
        sleep=_no_sleep,
    )
    outcome = BoundaryOutcome()
    evaluate_swap_acks(evidence, outcome, {})

    assert outcome.tripwire == pinned.CROSS_ROLE
    assert "never made" in outcome.detail


def test_acks_older_than_the_publish_are_ignored(tmp_path: Path) -> None:
    """U4c (review R6): relevance is publish count only. An ack planted for
    publish count p-1 must not satisfy publish p, however recent its
    ``applied_at`` is."""
    ack_dir = tmp_path / "acks"
    append_swap_ack(ack_dir, _ack(0, 1, ok=True, sha256="good", applied_at=1000.1))

    evidence = collect_swap_evidence(
        ack_dir,
        iteration=1,
        publish=2,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="good",
        shards=1,
        bound_s=1.0,
        health=_healthy,
        clock=lambda: 1001.0,
        sleep=_no_sleep,
    )
    outcome = BoundaryOutcome()
    evaluate_swap_acks(evidence, outcome, {})

    # The ack for publish 1 (p-1) must not count as settling publish 2.
    assert outcome.tripwire == pinned.SWAP_STALLED


def test_an_ack_stamped_before_the_publish_by_a_stepped_clock_still_counts(
    tmp_path: Path,
) -> None:
    """U4c (review R6): relevance drops the ``applied_at >= published_at - 1.0``
    check entirely. An ok ack for the current publish still counts even when
    its wall-clock stamp is far *before* ``published_at`` -- exactly what a
    backward NTP step produces on a perfectly healthy fleet."""
    ack_dir = tmp_path / "acks"
    append_swap_ack(ack_dir, _ack(0, 1, sha256="good", applied_at=970.0))

    evidence = collect_swap_evidence(
        ack_dir,
        iteration=1,
        publish=1,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="good",
        shards=1,
        bound_s=10.0,
        health=_healthy,
        clock=lambda: 1000.1,
        sleep=_no_sleep,
    )
    outcome = BoundaryOutcome()
    evaluate_swap_acks(evidence, outcome, {})

    assert outcome.tripwire is None
    assert outcome.extras["swap_publish"] == 1.0


def test_the_stall_bound_uses_the_monotonic_clock_when_given(tmp_path: Path) -> None:
    """U4c (review R6): when `published_mono` is given, the stall bound is
    measured against `mono_clock`, never the wall clock."""
    ack_dir = tmp_path / "acks"

    # The wall clock has stepped forward by 1000s (an NTP jump that would blow
    # straight through a 5s bound if it governed the test), but the real
    # elapsed (monotonic) time is still inside the bound -- so the gate keeps
    # waiting, and settles normally once the ack arrives.
    sleep_calls = {"n": 0}

    def sleep_and_ack(_: float) -> None:
        sleep_calls["n"] += 1
        if sleep_calls["n"] == 1:
            append_swap_ack(ack_dir, _ack(0, 1, sha256="good", applied_at=1000.2))

    waited = collect_swap_evidence(
        ack_dir,
        iteration=1,
        publish=1,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="good",
        shards=1,
        bound_s=5.0,
        health=_healthy,
        clock=lambda: 1000.0 + 1000.0,
        published_mono=2000.0,
        mono_clock=lambda: 2000.1,
        sleep=sleep_and_ack,
        poll_s=0.01,
    )
    assert sleep_calls["n"] == 1
    assert waited.collected_at == pytest.approx(1000.1, abs=1e-9)
    outcome = BoundaryOutcome()
    evaluate_swap_acks(waited, outcome, {})
    assert outcome.tripwire is None

    # The monotonic clock itself has now advanced past the bound: the gate
    # fires at once, with no ack and no waiting -- even though `clock`, if it
    # were consulted, would say the bound has barely begun.
    stalled = collect_swap_evidence(
        ack_dir / "other",
        iteration=1,
        publish=1,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="",
        shards=1,
        bound_s=5.0,
        health=_healthy,
        clock=lambda: 1000.01,
        published_mono=2000.0,
        mono_clock=lambda: 2005.1,
        sleep=_no_sleep,
    )
    outcome2 = BoundaryOutcome()
    evaluate_swap_acks(stalled, outcome2, {})
    assert outcome2.tripwire == pinned.SWAP_STALLED


def test_nothing_published_skips_the_gate(tmp_path: Path) -> None:
    ack_dir = tmp_path / "acks"

    evidence = collect_swap_evidence(
        ack_dir,
        iteration=0,
        publish=0,
        path="",
        published_at=1000.0,
        expected_sha256="",
        shards=2,
        bound_s=1.0,
        health=_healthy,
        clock=lambda: 1000.0,
        sleep=_no_sleep,
    )
    outcome = BoundaryOutcome()
    evaluate_swap_acks(evidence, outcome, {})

    assert outcome.tripwire is None
    assert "nothing published" in outcome.verdicts[-1].reason


def test_a_fatal_or_finished_fleet_skips_without_waiting(tmp_path: Path) -> None:
    ack_dir = tmp_path / "acks"

    fatal_evidence = collect_swap_evidence(
        ack_dir,
        iteration=1,
        publish=1,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="",
        shards=1,
        bound_s=120.0,
        health=lambda: SelfPlayHealth(fatal="boom", finished=False),
        clock=lambda: 1000.1,
        sleep=_no_sleep,
    )
    fatal_outcome = BoundaryOutcome()
    evaluate_swap_acks(fatal_evidence, fatal_outcome, {})
    assert fatal_outcome.tripwire is None
    assert fatal_outcome.extras["swap_gate_skipped"] == 1.0

    finished_evidence = collect_swap_evidence(
        ack_dir,
        iteration=1,
        publish=1,
        path="ckpt",
        published_at=1000.0,
        expected_sha256="",
        shards=1,
        bound_s=120.0,
        health=lambda: SelfPlayHealth(fatal=None, finished=True),
        clock=lambda: 1000.1,
        sleep=_no_sleep,
    )
    finished_outcome = BoundaryOutcome()
    evaluate_swap_acks(finished_evidence, finished_outcome, {})
    assert finished_outcome.tripwire is None
    assert finished_outcome.extras["swap_gate_skipped"] == 1.0


# --------------------------------------------------------------------------- #
# A real, dead loader thread (decision 2's failure, in-process)
# --------------------------------------------------------------------------- #


class _TinyNet(nn.Module):
    """The smallest net with both a parameter and a BatchNorm buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 2, 1)
        self.bn = nn.BatchNorm2d(2)
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y: torch.Tensor = self.bn(self.conv(x))
        return y


def _wait_until(predicate: Callable[[], bool], timeout_s: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.002)
    return predicate()


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_dead_hot_swap_loader_thread_trips_swap_stalled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _TinyNet()
    config = InferenceConfig(
        in_planes=2, num_actions=4, max_batch=4, batch_timeout_ms=0.0, request_timeout_s=30.0
    )
    evaluator = AsyncEvaluator(model, config)
    cell = PublishCell(multiprocessing.get_context("spawn"))
    ack_dir = tmp_path / "swap_acks"

    def loader(path: str, in_planes: int) -> LoadedState:
        return LoadedState(step=1, path=path, state=model.state_dict())

    spec = SwapSpec(cell=cell, shard_index=0, ack_dir=str(ack_dir), poll_s=0.01, loader=loader)
    hot_swap = inference._HotSwap(evaluator, model, spec, config)

    def _raise(*args: object, **kwargs: object) -> None:
        raise RuntimeError("canonical_digest exploded")

    monkeypatch.setattr(inference, "canonical_digest", _raise)
    try:
        published_at = time.time()
        cell.publish("ckpt-whatever")
        assert _wait_until(lambda: not hot_swap._thread.is_alive())

        evidence = collect_swap_evidence(
            ack_dir,
            iteration=1,
            publish=1,
            path="ckpt-whatever",
            published_at=published_at,
            expected_sha256="",
            shards=1,
            bound_s=0.5,
            health=_healthy,
        )
        outcome = BoundaryOutcome()
        evaluate_swap_acks(evidence, outcome, {})

        assert outcome.tripwire == pinned.SWAP_STALLED
    finally:
        hot_swap.close()


# --------------------------------------------------------------------------- #
# served_sha256 and BoundaryHooks -- the other two U4a names
# --------------------------------------------------------------------------- #


def test_served_sha256_reads_the_self_play_role() -> None:
    fingerprints = Fingerprints(
        records=(
            NetFingerprint(iteration=3, role=TRAIN, sha256="1" * 64, param_count=1),
            NetFingerprint(iteration=3, role=EMA, sha256="e" * 64, param_count=1),
            NetFingerprint(iteration=3, role=SELF_PLAY, sha256="5" * 64, param_count=1),
        ),
        extras={},
        bn_sha256="b" * 64,
        bn_lo=0.0,
    )
    assert served_sha256(fingerprints) == "5" * 64


def test_served_sha256_is_empty_with_no_self_play_record() -> None:
    fingerprints = Fingerprints(
        records=(NetFingerprint(iteration=0, role=TRAIN, sha256="1" * 64, param_count=1),),
        extras={},
        bn_sha256="b" * 64,
        bn_lo=0.0,
    )
    assert served_sha256(fingerprints) == ""


def test_boundary_hooks_defaults_to_no_hooks() -> None:
    hooks = BoundaryHooks()
    assert hooks.swap_gate is None
    assert hooks.gauntlet_threads is None


def test_boundary_hooks_validates_gauntlet_threads() -> None:
    with pytest.raises(ValueError, match="gauntlet_threads"):
        BoundaryHooks(gauntlet_threads=0)
    BoundaryHooks(gauntlet_threads=1)
