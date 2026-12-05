"""Resume across a trainer crash, on ``bucket_rig.FakeSupervisor`` (KOM-1240 U5d).

Four scenarios, each a crash the bucket loop can actually hit and the
resume that must follow it:

* a crash *inside training* (bucket already ``CLOSED``) must not replay
  self-play on restart;
* a crash *inside the boundary*, after the EMA reconciled but before the
  campaign record landed, must hit the same ``UNFINISHED_BOUNDARY`` refusal
  and documented rollback ``test_unfinished_boundary.py`` already pins for
  the sync loop -- ``run_bucket_campaign``'s prologue reuses
  ``_refuse_unfinished_boundary`` unchanged (contract section 6.1 step 1);
* a crash *while self-play is still working on an open bucket* must let the
  restart regenerate that bucket's rows (discarding the stale partial ones:
  ``FakeSupervisor.start()`` calls the real ``reset_open_buckets``) under
  the *same* seed and book, with no game_id surviving from the discarded
  attempt;
* the same restart must rewrite every gate it is still allowed to
  (``write_open_specs``' ``start``/``start + 1``) and leave a gate that is
  already ``CLOSED`` untouched, even though ``grant_bucket`` was the
  function that wrote it in the first place.

Every crash here is a *controlled* one: either ``training_iteration`` itself
raises (installed below, never ``bucket_rig.install_fast_trainer``'s own
stand-in, which never raises), or ``FakeSupervisor.fatal_when`` reports a
reason once the fleet reaches a planted state -- never a wall-clock race.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Final

import bucket_rig
import campaign_rig
import pytest
import torch

from komugi.campaign import bucket_loop
from komugi.campaign.boundary import CAMPAIGN_MARKER
from komugi.campaign.loop import checkpoint_dir, ema_dir
from komugi.campaign.pause import (
    CRASH_CLASS,
    CRASH_TRIPWIRE,
    PAUSE_NAME,
    CampaignPaused,
    ack_path,
    read_pause,
    write_json_durably,
)
from komugi.campaign.pinned import UNFINISHED_BOUNDARY
from komugi.selfplay.asyncloop import (
    bucket_shard_root,
    is_closed,
    read_bucket_spec,
    write_bucket_spec,
)
from komugi.selfplay.records import SCHEMA
from komugi.train.checkpoint import save_checkpoint
from komugi.train.shards import ShardReader

FINITE_HISTORY: Final[tuple[dict[str, float], ...]] = (
    {"total": 1.0},
    {"total": 0.9},
)

_GAIN: Final[float] = 1.25
_SHIFT: Final[float] = 0.01
"""How the stand-in below moves every parameter; see ``bucket_rig``'s own
docstring for why a multiply-then-shift rather than either alone."""


@pytest.fixture
def fake_supervisor(monkeypatch: pytest.MonkeyPatch) -> type[bucket_rig.FakeSupervisor]:
    """Swap in the fake supervisor, with a fresh registry."""
    monkeypatch.setattr(bucket_rig.FakeSupervisor, "instances", [])
    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", bucket_rig.FakeSupervisor)
    return bucket_rig.FakeSupervisor


def _run(
    root: Path,
    label: str,
    *,
    iterations: int,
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

    return campaign_rig.walled(call, 600.0, label)


def _install_crash_once_trainer(
    monkeypatch: pytest.MonkeyPatch,
    loop_module: Any,
    *,
    history: tuple[dict[str, float], ...],
    crash_at: int,
) -> None:
    """Train normally everywhere except bucket `crash_at`, raised exactly once.

    A retry of `crash_at` (the resumed run) trains normally: the crash is a
    one-shot event, named by `crashed`, not a permanently poisoned iteration.
    """
    crashed: set[int] = set()

    def train(net: Any, source: Any, step: Any, **kwargs: Any) -> list[dict[str, float]]:
        iteration = int(kwargs["iteration"])
        if iteration == crash_at and iteration not in crashed:
            crashed.add(iteration)
            raise RuntimeError(f"planted crash at bucket {iteration}")
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.mul_(_GAIN).add_(_SHIFT)
        save_checkpoint(
            kwargs["checkpoint_dir"],
            int(kwargs["global_step_base"]) + int(kwargs["steps"]),
            dict(net.state_dict()),
            step.optimizer.state_dict(),
            {"iteration": iteration, "role": "train"},
        )
        return [dict(entry) for entry in history]

    monkeypatch.setattr(loop_module, "training_iteration", train)


def _game_ids(root: Path, b: int) -> list[int]:
    """Every ``game_id`` recorded anywhere in bucket `b`'s shards."""
    ids: list[int] = []
    shard_root = bucket_shard_root(root, b)
    for directory in sorted(p for p in shard_root.glob("worker_*") if p.is_dir()):
        reader = ShardReader(directory, schema=SCHEMA)
        for row in reader:
            ids.append(int(row["game_id"]))
    return ids


def test_a_closed_bucket_is_trained_after_a_resume_without_being_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    _install_crash_once_trainer(monkeypatch, bucket_loop, history=FINITE_HISTORY, crash_at=1)

    crashed_run = _run(root, "crash", iterations=2)
    assert isinstance(crashed_run.error, RuntimeError), crashed_run
    assert "bucket 1" in str(crashed_run.error)

    pause = read_pause(root)
    assert pause is not None, "no PAUSED marker was written after the training crash"
    assert pause.pause_class == CRASH_CLASS
    assert pause.tripwire == CRASH_TRIPWIRE
    assert pause.paused_at_iteration == 1

    assert is_closed(root, 1), "bucket 1's self-play must have already closed before training crashed"
    before = campaign_rig.stamp_tree(root / "iter_1")
    assert before, "iter_1 has no files to compare: self-play never ran before the crash"

    write_json_durably(ack_path(root), {"acked_iteration": 1, "tripwire": CRASH_TRIPWIRE})

    results = _run(root, "resume", iterations=2).unwrap()
    assert [r.iteration for r in results] == [1], results

    after = campaign_rig.stamp_tree(root / "iter_1")
    assert after == before, (
        "iter_1's files changed across the resume: bucket 1 was replayed "
        "although it had already closed before the crash"
    )
    campaign_loop = campaign_rig.campaign_loop()
    assert campaign_loop.boundary_committed(root, 1), "the resumed retrain never committed its boundary"


def test_a_boundary_crash_before_enforce_resumes_after_the_documented_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    bucket_rig.install_fast_trainer(monkeypatch, bucket_loop, history=FINITE_HISTORY)

    campaign_loop = campaign_rig.campaign_loop()
    real_write_record = campaign_loop.write_record
    crashed = {"done": False}

    def crashing_write_record(path: Any, record: Any) -> Any:
        if (
            not crashed["done"]
            and record.iteration == 1
            and record.extras.get(CAMPAIGN_MARKER) == 1.0
        ):
            crashed["done"] = True
            raise RuntimeError("planted boundary write failure")
        return real_write_record(path, record)

    monkeypatch.setattr(campaign_loop, "write_record", crashing_write_record)

    crashed_run = _run(root, "boundary-crash", iterations=2)
    assert isinstance(crashed_run.error, RuntimeError), crashed_run
    assert "planted boundary write failure" in str(crashed_run.error)

    pause = read_pause(root)
    assert pause is not None
    assert pause.pause_class == CRASH_CLASS
    assert pause.tripwire == CRASH_TRIPWIRE
    assert "close_iteration:" in pause.detail
    assert pause.paused_at_iteration == 1

    write_json_durably(ack_path(root), {"acked_iteration": 1, "tripwire": CRASH_TRIPWIRE})
    before_rollback = campaign_rig.stamp_tree(root / "iter_1")

    # The ACK clears the crash pause; the very next thing the prologue does
    # is the same `_refuse_unfinished_boundary` sync pins, because iteration
    # 1 published a trainer checkpoint (and, since the crash landed after
    # `reconcile_ema`, an EMA sibling) with no campaign record for it.
    refused_run = _run(root, "unfinished", iterations=2)
    assert isinstance(refused_run.error, CampaignPaused), refused_run
    refused_pause = read_pause(root)
    assert refused_pause is not None and refused_pause.tripwire == UNFINISHED_BOUNDARY, refused_pause
    assert campaign_rig.stamp_tree(root / "iter_1") == before_rollback, (
        "the refused relaunch wrote to the root before raising"
    )

    # EXACTLY the documented rollback, with the abandoned attempt's step.
    abandoned_step = 2 * campaign_rig.STEPS_PER_ITERATION
    (root / PAUSE_NAME).unlink()
    for stale in checkpoint_dir(root).glob(f"checkpoint-{abandoned_step:09d}-*.pt"):
        stale.unlink()
    for stale in ema_dir(root).glob(f"checkpoint-{abandoned_step:09d}-*.pt"):
        stale.unlink()

    results = _run(root, "rollback-resume", iterations=2).unwrap()
    assert [r.iteration for r in results] == [1], results

    (supervisor,) = [s for s in fake_supervisor.instances if s.config.first_bucket == 1]
    assert supervisor.config.first_bucket == 1

    assert campaign_rig.stamp_tree(root / "iter_1") == before_rollback, (
        "bucket 1 was regenerated across the rollback resume, although it "
        "had already closed before the boundary crashed"
    )
    assert campaign_loop.boundary_committed(root, 0)
    assert campaign_loop.boundary_committed(root, 1), "the series is not complete after the rollback resume"


def test_an_open_bucket_is_regenerated_with_the_same_seeds_and_no_duplicate_game_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    bucket_rig.install_fast_trainer(monkeypatch, bucket_loop, history=FINITE_HISTORY)

    def _fatal_once_bucket_zero_closes(sup: bucket_rig.FakeSupervisor) -> str | None:
        """Fire fatal only after bucket 0 closes.

        A fresh root grants bucket 1's gate alongside bucket 0's own, so
        bucket 1's held-partial rows are already on disk by the very first
        poll -- the one that also closes bucket 0. Firing fatal there (rather
        than leaving ``_running`` true until something else trips it) is the
        earliest point at which "bucket 1 is open, and the fleet is now
        down" is true; two iterations is enough here precisely because
        nothing else needs to close first.
        """
        return "planted: self-play crashed" if sup.closed else None

    monkeypatch.setattr(
        bucket_loop,
        "SelfPlaySupervisor",
        functools.partial(
            bucket_rig.FakeSupervisor,
            hold_partial=frozenset({1}),
            fatal_when=_fatal_once_bucket_zero_closes,
        ),
    )

    crashed_run = _run(root, "crash", iterations=2)
    assert isinstance(crashed_run.error, CampaignPaused), crashed_run
    pause = read_pause(root)
    assert pause is not None
    assert pause.pause_class == CRASH_CLASS
    assert pause.tripwire == CRASH_TRIPWIRE
    assert pause.detail.startswith("selfplay:"), pause.detail
    assert not is_closed(root, 1)

    spec_before = read_bucket_spec(root, 1)
    assert spec_before is not None
    ids_before = _game_ids(root, 1)
    assert ids_before, "bucket 1's held-partial rows were never written"

    write_json_durably(ack_path(root), {"acked_iteration": pause.paused_at_iteration, "tripwire": CRASH_TRIPWIRE})

    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", bucket_rig.FakeSupervisor)
    results = _run(root, "resume", iterations=2).unwrap()
    assert [r.iteration for r in results] == [1], results

    spec_after = read_bucket_spec(root, 1)
    assert spec_after == spec_before, (
        "the regenerated bucket does not carry the same seed and book as "
        "the discarded attempt"
    )
    assert is_closed(root, 1)
    ids_after = _game_ids(root, 1)
    assert len(ids_after) == len(set(ids_after)), (
        f"duplicate game_id in the regenerated bucket 1: {ids_after}"
    )
    ids_bucket0 = _game_ids(root, 0)
    assert len(ids_after) == len(ids_bucket0), (
        "the regenerated bucket holds a different row count than a bucket "
        "that was never interrupted"
    )


def test_resume_rewrites_open_gates_and_keeps_closed_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_supervisor: type[bucket_rig.FakeSupervisor]
) -> None:
    root = tmp_path / "root"
    bucket_rig.install_fast_trainer(monkeypatch, bucket_loop, history=FINITE_HISTORY)

    written: list[int] = []

    def recording_write_spec(root_: Any, spec: Any) -> Any:
        written.append(spec.bucket)
        return write_bucket_spec(root_, spec)

    monkeypatch.setattr(bucket_loop, "write_bucket_spec", recording_write_spec)

    def _fatal_once_bucket_two_closes(sup: bucket_rig.FakeSupervisor) -> str | None:
        """Fire fatal only once bucket 2 has closed too.

        ``poll()`` is a no-op once ``_running`` goes false (contract: a
        fleet that is down never advances again), so firing fatal the
        instant bucket 0 closes would freeze bucket 2's gate at "granted but
        never discovered" -- open, not closed, and this test's whole point
        is a gate that genuinely *is* closed by the time of the crash.
        Since KOM-1245, bucket 2's gate is granted early -- right after
        boundary 0's ``build_next_book``, before boundary 0 even closes --
        so bucket 2 gets discovered and closed by the very first poll
        inside boundary 0's own swap-gate check, well before boundary 0's
        record is written. The fatal this fires therefore now lands as a
        *deferred* pause offered at iteration 0 (self-play seen fatal right
        after ``_close_iteration`` returns), never as a ``SelfPlayFailed``
        raised from ``await_closed(1, ...)`` the way it did before KOM-1245
        moved the grant earlier. Waiting for ``2 in sup.closed`` still costs
        nothing extra.
        """
        return "planted: self-play crashed" if 2 in sup.closed else None

    monkeypatch.setattr(
        bucket_loop,
        "SelfPlaySupervisor",
        functools.partial(
            bucket_rig.FakeSupervisor,
            hold_partial=frozenset({1}),
            fatal_when=_fatal_once_bucket_two_closes,
        ),
    )

    crashed_run = _run(root, "crash", iterations=3)
    assert isinstance(crashed_run.error, CampaignPaused), crashed_run
    pause = read_pause(root)
    assert pause is not None
    assert pause.pause_class == CRASH_CLASS
    assert pause.tripwire == CRASH_TRIPWIRE
    assert pause.detail.startswith("selfplay:"), pause.detail
    assert 0 in written and 1 in written and 2 in written, written
    assert not is_closed(root, 1), "the gate-keeping test needs bucket 1 still open at the crash"
    assert is_closed(root, 2), "the gate-keeping test needs bucket 2 already closed at the crash"

    before_1 = campaign_rig.stamp_tree(root / "iter_1")
    before_2 = campaign_rig.stamp_tree(root / "iter_2")

    write_json_durably(ack_path(root), {"acked_iteration": pause.paused_at_iteration, "tripwire": CRASH_TRIPWIRE})

    written.clear()
    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", bucket_rig.FakeSupervisor)
    _run(root, "resume", iterations=3).unwrap()

    assert 1 in written, (
        f"resume did not rewrite bucket 1's (still open) gate: {written}"
    )
    assert 2 not in written, (
        f"resume rewrote bucket 2's gate although it was already closed: {written}"
    )

    assert campaign_rig.stamp_tree(root / "iter_2") == before_2, (
        "a closed bucket's files changed across the resume"
    )
    assert campaign_rig.stamp_tree(root / "iter_1") != before_1, (
        "bucket 1's gate was never rewritten, although it stayed open across the crash"
    )
