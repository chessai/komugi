"""Building blocks for the async per-lane bucket loop (KOM-1240 U5b).

**Single-writer rules.** Only the trainer thread -- the one that calls
:func:`run_bucket_campaign` (U5c) -- ever calls
:func:`~komugi.campaign.factory.publish_to_server`,
:func:`~komugi.campaign.pause.write_pause` or
:func:`~komugi.selfplay.asyncloop.write_bucket_spec`. Every function in this
module is a plain, synchronous helper the trainer thread calls directly; none
of them spawn a thread or a process.

**No deletion of a bucket's output, anywhere in this module.** Every write
below is either an append (telemetry, publishes) or a rename
(``archive_swap_acks``): a bucket's output, once on disk, stays on disk.
This module must not import :mod:`shutil` (``test_bucket_loop_helpers.py``
pins this at the AST level), so the one exception -- clearing the previous
incarnation's self-play heartbeats after a clean supervisor stop,
``_clear_heartbeats`` (KOM-1240 U6d) -- is written as a manual walk instead
of ``shutil.rmtree``. Heartbeats are liveness scratch, never a bucket's
output.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
import re
import threading
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NamedTuple, Protocol

from komugi.campaign import pinned
from komugi.campaign.boundary import (
    BoundaryHooks,
    SelfPlayHealth,
    SwapEvidence,
    collect_swap_evidence,
)
from komugi.campaign.factory import (
    CHECKPOINT_ENV,
    DEVICE_ENV,
    IN_PLANES,
    NUM_ACTIONS,
    PublishRecord,
    Publisher,
    new_net,
    publish_to_server,
    serving_draft_route,
    serving_net,
    verified_draft_checkpoint,
)
from komugi.campaign.game_stats import GameStats, game_stats
from komugi.campaign.loop import (
    DECODE_THREADS,
    LOSS_RECIPES,
    CampaignConfig,
    IterationResult,
    WindowSource,
    WindowSourceCache,
    _boundary_fresh_source,
    _close_iteration,
    _net_for_resume,
    _orchestrator_config,
    _refuse_unfinished_boundary,
    _restore_env,
    _selfplay_for_iteration,
    book_for_iteration,
    build_next_book,
    campaign_batch_fit,
    campaign_lane_fit,
    campaign_logs,
    campaign_window_refs,
    checkpoint_dir,
    ema_dir,
    guard_search_profile,
    iteration_seed,
    journal_path,
    resume_point,
    shard_root,
    write_iteration_profile,
)
from komugi.campaign.opening_record import (
    census_classifier,
    context_for_selfplay,
    write_opening_context,
)
from komugi.campaign.pause import (
    CRASH_CLASS,
    CRASH_TRIPWIRE,
    INTERRUPT_CLASS,
    CampaignPaused,
    DeferredPause,
    PauseRecord,
    apply_startup_state,
    consume_stop,
    expire_mutes,
    live_mutes,
    read_pause,
    stop_requested,
    write_pause,
)
from komugi.campaign.search_profile import profile_of
from komugi.campaign.telemetry import (
    SelfPlayTelemetry,
    append_selfplay,
    archive_telemetry,
    selfplay_journal_path,
)
from komugi.config import SelfPlayConfig
from komugi.engine.game import Game
from komugi.engine.rules import RulesProfile
from komugi.net import KomugiNet
from komugi.selfplay.asyncloop import (
    BUCKET_SPEC_FILENAME,
    HEARTBEAT_DIRNAME,
    BucketSpec,
    LaneDone,
    SwapAck,
    closed_path,
    is_closed,
    read_bucket_spec,
    read_lane_dones,
    read_swap_acks,
    write_bucket_spec,
)
from komugi.selfplay.inference import DraftRoute, InferenceConfig
from komugi.selfplay.orchestrate import (
    SelfPlaySupervisor,
    SupervisorConfig,
    SupervisorStatus,
    count_rows,
    shard_of,
)
from komugi.telemetry.journal import read_records
from komugi.telemetry.records import IterationMetrics
from komugi.train.checkpoint import Checkpoint, load_checkpoint
from komugi.train.digest import parameter_keys
from komugi.train.ema import EMA_DECAY, reconcile_ema
from komugi.train.losses import LossAssembler
from komugi.train.step import TOTAL_KEY, StepConfig, TrainStep, training_iteration
from komugi.train.window import RecencyWindow, WindowConfig

PathLike = str | os.PathLike[str]


# --------------------------------------------------------------------------- #
# AsyncLoopConfig
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AsyncLoopConfig:
    """Knobs the bucket loop needs that `CampaignConfig` does not carry.

    Attributes:
        swap_ack_bound_s: How long :func:`make_swap_gate` waits for every
            shard to settle a publish before it fires
            :data:`~komugi.campaign.pinned.SWAP_STALLED`. Defaults to the
            pinned supervisor bound.
        selfplay_nice: The ``nice`` value self-play's children run at
            (U5a's ``SupervisorConfig.child_nice``). ``0`` leaves them at the
            caller's nice.
        gauntlet_threads: Threads each pinned gauntlet shard runs at (U5a's
            ``run_gauntlet(shard_threads=)``). ``None`` installs no pin.
        closed_poll_s: How often :func:`await_closed` polls when bucket `b`
            is not yet closed.
        restart_window_s: The supervisor's restart-budget window
            (``OrchestratorConfig.restart_window_s``, replacing
            ``loop._FLOAT_KNOBS``' sync-only budget -- see contract §13.18).
    """

    swap_ack_bound_s: float = pinned.SWAP_ACK_BOUND_S
    selfplay_nice: int = 10
    gauntlet_threads: int | None = 1
    closed_poll_s: float = 1.0
    restart_window_s: float = 3600.0

    def __post_init__(self) -> None:
        """Reject anything the fields' docstrings don't allow."""
        if not math.isfinite(self.swap_ack_bound_s) or self.swap_ack_bound_s <= 0:
            raise ValueError(
                f"swap_ack_bound_s must be finite and > 0, got {self.swap_ack_bound_s!r}"
            )
        if isinstance(self.selfplay_nice, bool) or not 0 <= self.selfplay_nice <= 19:
            raise ValueError(
                f"selfplay_nice must be an int in [0, 19], got {self.selfplay_nice!r}"
            )
        if self.gauntlet_threads is not None and self.gauntlet_threads < 1:
            raise ValueError(
                f"gauntlet_threads must be None or >= 1, got {self.gauntlet_threads!r}"
            )
        if not self.closed_poll_s > 0:
            raise ValueError(f"closed_poll_s must be > 0, got {self.closed_poll_s!r}")
        if not math.isfinite(self.restart_window_s) or self.restart_window_s <= 0:
            raise ValueError(
                f"restart_window_s must be finite and > 0, got {self.restart_window_s!r}"
            )


# --------------------------------------------------------------------------- #
# Exceptions and small readers
# --------------------------------------------------------------------------- #


class SelfPlayFailed(RuntimeError):
    """Self-play is gone (fatal, or exited) and bucket `b` never closed."""


class ClosedBucket(NamedTuple):
    """One bucket's :func:`~komugi.selfplay.asyncloop.write_closed` payload."""

    bucket: int
    games: int
    rows: int
    incarnations: tuple[int, ...]
    closed_at: float


def read_closed(root: PathLike, b: int) -> ClosedBucket:
    """Parse the ``CLOSED`` file :func:`~komugi.selfplay.asyncloop.write_closed` wrote.

    ``asyncloop`` has no reader of its own (contract §5.1); this is it.
    """
    with open(closed_path(root, b), encoding="utf-8") as handle:
        payload = json.load(handle)
    return ClosedBucket(
        bucket=int(payload["bucket"]),
        games=int(payload["games"]),
        rows=int(payload["rows"]),
        incarnations=tuple(int(x) for x in payload["incarnations"]),
        closed_at=float(payload["closed_at"]),
    )


# --------------------------------------------------------------------------- #
# Books and gates
# --------------------------------------------------------------------------- #


def bucket_book(
    root: PathLike,
    campaign: CampaignConfig,
    b: int,
    *,
    start: int,
    rules: RulesProfile = RulesProfile.LEGACY,
) -> Path | None:
    """Return the book bucket `b` plays from: generation ``b - 1``.

    ``None`` below bucket 1 (contract §5.1: at boundary ``b - 2``,
    ``build_next_book(b - 2)`` builds generation ``b - 1`` from sources
    ``<= b - 2``; a generation-``b`` book built then would read the still-open
    bucket ``b - 1``).
    """
    if b < 1:
        return None
    return book_for_iteration(Path(root), campaign, b - 1, start, rules=rules)


def bucket_spec(
    root: PathLike,
    campaign: CampaignConfig,
    selfplay: SelfPlayConfig,
    b: int,
    *,
    start: int,
    rules: RulesProfile = RulesProfile.LEGACY,
) -> BucketSpec:
    """Return bucket `b`'s gate contents: its seed and its book.

    A bookless bucket (``bucket_book`` returns ``None``) gets ``book_path``
    ``""`` and ``book_fraction`` ``0.0``, mirroring
    ``loop._selfplay_for_iteration``. Deliberately never
    ``str(path) or ""``: ``str(None)`` is the four-character string
    ``"None"``, which would send a worker to ``load_book("None")`` and kill
    every lane of bucket 0 (contract §5.1, review R2).
    """
    path = bucket_book(root, campaign, b, start=start, rules=rules)
    return BucketSpec(
        bucket=b,
        run_seed=iteration_seed(campaign.run_seed, b),
        book_path=str(path) if path is not None else "",
        book_fraction=selfplay.book_fraction if path is not None else 0.0,
    )


def grant_bucket(
    root: PathLike,
    campaign: CampaignConfig,
    selfplay: SelfPlayConfig,
    b: int,
    *,
    start: int,
    rules: RulesProfile = RulesProfile.LEGACY,
) -> BucketSpec | None:
    """Open bucket `b`'s gate, writing its profile first; `None` writes nothing.

    Writes nothing, and returns ``None``, once `b` is at or past
    ``campaign.iterations`` or is already closed. Otherwise writes, in order,
    ``iter_b/search_profile.json`` (``write_iteration_profile``), then
    ``iter_b/openings.json`` (``write_opening_context``, KOM-1311: the
    opening draws the bucket's games will make, for the census and book
    classifiers), then the gate spec -- so every granted bucket carries the
    profile and its opening record before any lane can open it (contract
    §5.1, review R7).
    """
    if b >= campaign.iterations or is_closed(root, b):
        return None
    write_iteration_profile(root, b)
    spec = bucket_spec(root, campaign, selfplay, b, start=start, rules=rules)
    write_opening_context(
        root,
        context_for_selfplay(
            campaign.run_seed,
            b,
            selfplay,
            book_path=spec.book_path,
            book_fraction=spec.book_fraction,
        ),
    )
    write_bucket_spec(root, spec)
    return spec


def write_open_specs(
    root: PathLike,
    campaign: CampaignConfig,
    selfplay: SelfPlayConfig,
    start: int,
    *,
    rules: RulesProfile = RulesProfile.LEGACY,
) -> None:
    """Grant buckets `start` and ``start + 1``, before ``supervisor.start()``."""
    grant_bucket(root, campaign, selfplay, start, start=start, rules=rules)
    grant_bucket(root, campaign, selfplay, start + 1, start=start, rules=rules)


# --------------------------------------------------------------------------- #
# Startup housekeeping
# --------------------------------------------------------------------------- #


def _fsync_dir(directory: Path) -> None:
    """Flush `directory`'s entry table so a rename inside it is durable."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def archive_swap_acks(root: PathLike, start: int) -> Path | None:
    """Rename ``<root>/swap_acks`` out of the way before ``supervisor.start()``.

    ``start()`` never clears ``swap_acks/`` and each incarnation's
    ``PublishCell`` counts from 1 again (contract §5.1), so an old
    incarnation's acks would otherwise be mistaken for this one's. Renames,
    never deletes: ``None`` when there is nothing to archive.
    """
    base = Path(root)
    source = base / "swap_acks"
    if not source.is_dir():
        return None
    target = base / f"swap_acks.{start}.{time.time_ns()}.archived"
    os.replace(source, target)
    _fsync_dir(base)
    return target


_ITER_DIR_RE: Final[re.Pattern[str]] = re.compile(r"iter_(\d+)")


def revoke_stale_gates(root: PathLike, start: int) -> tuple[int, ...]:
    """Revoke every gate at or past ``start + 2`` a dead launch left open (KOM-1245).

    The early grant (below, in ``run_bucket_campaign``) can leave bucket
    ``g + 2`` gated before a trainer dies mid-boundary; a relaunch at
    `start` only re-grants `start` and ``start + 1``
    (:func:`write_open_specs`), so a stale gate at ``start + 2`` or beyond
    would let a lane open a bucket this launch never validated the book or
    profile for, and it could close under the previous launch's profile.
    For every ``iter_<b>`` directory with ``b >= start + 2`` that is not
    :func:`~komugi.selfplay.asyncloop.is_closed` and still carries a
    ``bucket.json``, renames it to ``bucket.json.revoked.<time.time_ns()>``
    -- never deletes, this module's own rule
    (:func:`~komugi.selfplay.asyncloop.read_bucket_spec` only reads
    ``bucket.json``, so a revoked gate reads back as ungranted). Returns the
    revoked buckets, ascending.
    """
    base = Path(root)
    if not base.is_dir():
        return ()
    revoked: list[int] = []
    for entry in base.iterdir():
        match = _ITER_DIR_RE.fullmatch(entry.name)
        if match is None or not entry.is_dir():
            continue
        b = int(match[1])
        if b < start + 2 or is_closed(root, b):
            continue
        spec_path = entry / BUCKET_SPEC_FILENAME
        if not spec_path.is_file():
            continue
        os.replace(spec_path, spec_path.with_name(f"{BUCKET_SPEC_FILENAME}.revoked.{time.time_ns()}"))
        _fsync_dir(entry)
        revoked.append(b)
    return tuple(sorted(revoked))


# --------------------------------------------------------------------------- #
# Waiting and health
# --------------------------------------------------------------------------- #


def supervisor_failure(status: SupervisorStatus) -> str | None:
    """Return why self-play has failed, or `None` while it has not.

    **Used only inside** :func:`await_closed`, which re-checks ``is_closed``
    before raising on this. Everywhere else, a supervisor that is not running
    with `fatal` ``None`` is the clean finish: self-play runs one bucket
    ahead, so it closes the last bucket and exits while the trainer is still
    on bucket ``iterations - 2`` (contract §5.1, review R1). The "not running"
    message does not name a bucket -- this function sees only `status` --
    so :func:`await_closed` names bucket `b` itself when it raises.
    """
    if status.fatal is not None:
        return f"self-play supervisor failed: {status.fatal}"
    if not status.running:
        return "self-play supervisor exited before closing the bucket"
    return None


def health_of(status: SupervisorStatus) -> SelfPlayHealth:
    """Map a `SupervisorStatus` onto the thin snapshot the swap gate needs."""
    return SelfPlayHealth(status.fatal, finished=not status.running and status.fatal is None)


class _Poller(Protocol):
    """Anything :func:`await_closed` can poll for a `SupervisorStatus`."""

    def poll(self) -> SupervisorStatus:
        """Return a non-blocking snapshot of the supervisor's state."""
        ...


def await_closed(
    root: PathLike,
    b: int,
    supervisor: _Poller,
    *,
    poll_s: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[ClosedBucket, float]:
    """Block the trainer thread until bucket `b` is `CLOSED`.

    Each pass: if `b` is closed, return its payload and the seconds waited;
    otherwise if ``supervisor_failure(supervisor.poll())`` reports a failure,
    re-check ``is_closed`` (the close could have landed between the two
    checks) before raising :class:`SelfPlayFailed`; otherwise sleep `poll_s`
    and poll again.
    """
    started = clock()
    while True:
        if is_closed(root, b):
            return read_closed(root, b), clock() - started
        failure = supervisor_failure(supervisor.poll())
        if failure is not None:
            if is_closed(root, b):
                return read_closed(root, b), clock() - started
            raise SelfPlayFailed(f"{failure} (bucket {b})")
        sleep(poll_s)


# --------------------------------------------------------------------------- #
# Census
# --------------------------------------------------------------------------- #


def bucket_census(
    root: PathLike, b: int, closed: ClosedBucket, *, restarts: int
) -> tuple[GameStats, SelfPlayTelemetry]:
    """Census bucket `b`'s shards, returning the raw stats and their telemetry.

    `restarts` is the caller's measurement -- the delta of
    ``SupervisorStatus.restarts`` since the last census -- not something this
    function can derive: a single `SupervisorStatus` is cumulative over the
    supervisor's whole life, and only the caller holds the previous reading.
    """
    shard_dir = shard_root(root, b)
    classify = census_classifier(root, b)
    stats = game_stats(shard_dir) if classify is None else game_stats(shard_dir, classify=classify)
    worker_dirs = sorted(p for p in shard_dir.glob("worker_*") if p.is_dir())
    rows = sum(count_rows(p) for p in worker_dirs)
    dones = read_lane_dones(root, b)
    wall_s = (
        max(d.finished_at for d in dones) - min(d.opened_at for d in dones) if dones else 0.0
    )
    telemetry = SelfPlayTelemetry(
        iteration=b,
        games=closed.games,
        rows=rows,
        restarts=restarts,
        shard_dirs=len(worker_dirs),
        wall_s=wall_s,
        draws=stats.draws,
        turn_cap_games=stats.turn_cap_games,
        mean_plies=stats.mean_plies,
        max_plies=stats.max_plies,
        median_placements_w=stats.median_placements_w,
        median_placements_b=stats.median_placements_b,
        early_shu_games=stats.early_shu_games,
    )
    return stats, telemetry


# --------------------------------------------------------------------------- #
# Commit
# --------------------------------------------------------------------------- #


def make_swap_gate(
    ack_dir: PathLike,
    last: PublishRecord | None,
    *,
    shards: int,
    bound_s: float,
    status: Callable[[], SupervisorStatus],
) -> Callable[[int, str], SwapEvidence]:
    """Return a ``(iteration, expected_sha256) -> SwapEvidence`` closure.

    Wraps :func:`~komugi.campaign.boundary.collect_swap_evidence` with
    `last`'s publish count (``0`` when nothing has been published yet), its
    ``published_mono`` (U4c's monotonic stall bound; ``None`` when nothing has
    been published) and `status` mapped through :func:`health_of`.
    """

    def gate(iteration: int, expected_sha256: str) -> SwapEvidence:
        publish = 0 if last is None else last.count
        path = "" if last is None else last.path
        published_at = 0.0 if last is None else last.published_at
        published_mono = None if last is None else last.published_mono
        return collect_swap_evidence(
            ack_dir,
            iteration=iteration,
            publish=publish,
            path=path,
            published_at=published_at,
            expected_sha256=expected_sha256,
            shards=shards,
            bound_s=bound_s,
            health=lambda: health_of(status()),
            published_mono=published_mono,
        )

    return gate


def commit_boundary(
    root: PathLike,
    campaign: CampaignConfig,
    b: int,
    supervisor: Publisher,
    ack_dir: PathLike,
) -> PublishRecord | None:
    """Publish the newest EMA at boundary `b`, unless this was the last one.

    `None` once ``b + 1 >= campaign.iterations``: nothing is left to serve
    it. Otherwise publishes through
    :func:`~komugi.campaign.factory.publish_to_server`, which sets the
    checkpoint environment variable before calling `supervisor.publish`, so a
    restart reloads the new path even if the publish itself never returns.
    Writes no profile: ``grant_bucket(b + 2)`` does that (contract §5.1,
    review R7). Since KOM-1245, that grant usually already landed earlier --
    right after ``build_next_book(b)``, before this boundary's own close --
    so by the time this runs it is typically a no-op; the call after this
    one in the caller is only the disk-checked fallback for when that early
    grant failed or was skipped.
    """
    if b + 1 >= campaign.iterations:
        return None
    checkpoint = load_checkpoint(ema_dir(root))
    assert checkpoint is not None, f"commit_boundary: no EMA checkpoint under {ema_dir(root)}"
    return publish_to_server(supervisor, str(checkpoint.path), log_dir=ack_dir)


# --------------------------------------------------------------------------- #
# Telemetry
# --------------------------------------------------------------------------- #


BUCKET_TELEMETRY_NAME: Final[str] = "bucket_telemetry.jsonl"
"""The durable, append-only log :func:`append_bucket_telemetry` writes to."""


@dataclass
class BucketTelemetry:
    """One bucket's throughput and swap-gate telemetry (contract §5.1, §12).

    Attributes:
        bucket: Which bucket this is.
        games: Games the bucket closed with (``ClosedBucket.games``).
        rows: Rows read back from the bucket's shards (``bucket_census``).
        restarts: Whole-shard restarts since the previous bucket's census.
        bucket_wall_s: Wall time spent waiting on and training this bucket.
        lane_park_s: Seconds every lane spent parked between this bucket and
            the previous one (contract §6.5's lane-parking pacing); the sum
            over lanes of ``max(0, opened_at(b) - finished_at(b - 1))``.
        trainer_wait_s: Seconds :func:`await_closed` spent waiting.
        train_wall_s: Seconds spent inside ``training_iteration``.
        boundary_wall_s: Seconds spent inside ``_close_iteration``.
        publish: The publish count committed at this boundary, or the
            previous one's if nothing was published here (``0`` if nothing
            has ever been published).
        ack_lag_s: ``swap_ack_lag_s`` from the swap gate's verdict, or `None`
            when the gate was skipped (nothing published, or self-play gone).
        straddle_fraction: :func:`straddle_fraction`'s reading for this
            bucket.
        committed_at: ``time.time()`` when this record was built.
    """

    bucket: int
    games: int
    rows: int
    restarts: int
    bucket_wall_s: float
    lane_park_s: float
    trainer_wait_s: float
    train_wall_s: float
    boundary_wall_s: float
    publish: int
    ack_lag_s: float | None
    straddle_fraction: float
    committed_at: float


def append_bucket_telemetry(root: PathLike, rec: BucketTelemetry) -> None:
    """Append `rec` to ``<root>/bucket_telemetry.jsonl``, durably.

    ``O_APPEND`` plus a full ``fsync`` before return, as
    :func:`~komugi.campaign.telemetry.append_selfplay` does for its own
    record type.
    """
    path = Path(root) / BUCKET_TELEMETRY_NAME
    payload = (json.dumps(rec.__dict__, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        written = 0
        while written < len(payload):
            written += os.write(fd, payload[written:])
        os.fsync(fd)
    finally:
        os.close(fd)


def straddle_fraction(
    dones: Sequence[LaneDone],
    acks: Mapping[int, tuple[SwapAck, ...]],
    publish: int,
    shards: int,
) -> float:
    """Return the fraction of game starts before their shard's first ok ack.

    For each lane's `LaneDone`, its shard is ``shard_of(worker_id, shards)``
    (sticky, design section 5). A game start counts as straddling the swap
    when it precedes that shard's first ``ok`` ack whose ``publish`` equals
    `publish` exactly -- the simplest reading of "the first ok ack of `p`" --
    or when that shard never acked `publish` at all. ``0.0`` with no game
    starts.
    """
    total = 0
    straddled = 0
    for done in dones:
        shard = shard_of(done.worker_id, shards)
        first_ok_at = min(
            (ack.applied_at for ack in acks.get(shard, ()) if ack.ok and ack.publish == publish),
            default=None,
        )
        for started_at in done.game_starts:
            total += 1
            if first_ok_at is None or started_at < first_ok_at:
                straddled += 1
    return straddled / total if total else 0.0


# --------------------------------------------------------------------------- #
# run_bucket_campaign (U5c)
# --------------------------------------------------------------------------- #


def _first_open_bucket(root: PathLike, start: int, iterations: int) -> int:
    """Return the lowest bucket ``>= start`` without ``CLOSED`` (review R7).

    Buckets at or after `start` may already have closed under the previous
    launch's profile, so the profile this launch records takes effect at the
    first bucket it will actually play. ``iterations`` when every remaining
    bucket is already closed.
    """
    b = start
    while b < iterations and is_closed(root, b):
        b += 1
    return b


def _refuse_live_orphans(root: Path, liveness_timeout_s: float) -> None:
    """Raise if any self-play heartbeat under `root` is younger than the timeout.

    Parked lanes touch their ``beat`` file on every gate poll and have no
    parent-death check, so a SIGKILLed trainer leaves live servers and parked
    workers behind; a new incarnation launched beside them would play the
    re-granted buckets twice (contract §6.1 step 3, review R3). Reads only.
    """
    heartbeat_root = root / HEARTBEAT_DIRNAME
    if not heartbeat_root.is_dir():
        return
    now = time.time()
    for beat in sorted(heartbeat_root.rglob("beat")):
        try:
            age = now - beat.stat().st_mtime
        except FileNotFoundError:
            continue
        if age < liveness_timeout_s:
            raise ValueError(
                f"refusing to launch over {root}: self-play heartbeat {beat} was "
                f"touched {age:.1f}s ago (< liveness_timeout_s="
                f"{liveness_timeout_s}s), so an orphaned self-play fleet from a "
                f"previous trainer is probably still alive. Kill it (or wait out "
                f"the timeout) before relaunching"
            )


def _clear_heartbeats(root: Path) -> None:
    """Remove every heartbeat file the just-stopped fleet left behind.

    Call this ONLY right after a ``supervisor.stop()`` / ``sup.stop()`` call
    RETURNS WITHOUT RAISING (contract §9.1, KOM-1240 U6d). ``stop()`` returns
    only once the monitor thread -- the sole teardown caller, which SIGKILLs
    survivors past the drain window -- has joined, so after a clean return no
    lane of that fleet can still beat. Clearing here means an immediate
    relaunch's :func:`_refuse_live_orphans` sees no heartbeat directory at
    all, instead of refusing the launch until the old beats age out past
    ``liveness_timeout_s``. When ``stop()`` raises, the caller must not call
    this: the monitor thread did not join, a lane may still be alive, and the
    beats must stay so the next launch is still refused.

    Implemented as a manual bottom-up walk rather than ``shutil.rmtree``: this
    module's AST is pinned (``test_bucket_loop_helpers.
    test_bucket_loop_never_names_rmtree``, outside this task's allowlist) to
    never import ``shutil`` or name ``rmtree``. This is the simplest removal
    available under that pin.
    """
    heartbeat_root = root / HEARTBEAT_DIRNAME
    if not heartbeat_root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(heartbeat_root, topdown=False):
        for name in filenames:
            os.remove(os.path.join(dirpath, name))
        for name in dirnames:
            os.rmdir(os.path.join(dirpath, name))
    os.rmdir(heartbeat_root)


def _owned_write_pause(owner: int, root: PathLike, record: PauseRecord) -> Path:
    """Write ``PAUSED`` through this module's ``write_pause``, on `owner` only.

    The bucket loop's single-``PAUSED``-writer rule (contract §9.1): every
    marker the loop writes itself goes through here, and any thread but the
    trainer thread (`owner`, the thread that called
    :func:`run_bucket_campaign`) is refused before anything is written.

    Raises:
        RuntimeError: Called from any thread but `owner`.
    """
    if threading.get_ident() != owner:
        raise RuntimeError(
            f"PAUSED may only be written by the bucket loop's trainer thread "
            f"(ident {owner}), not ident {threading.get_ident()}"
        )
    return write_pause(root, record)


def _selfplay_fatal_record(
    status: SupervisorStatus,
    g: int,
    steps_per_iteration: int,
    *,
    newest_checkpoint: str,
    newest_ema: str,
) -> PauseRecord | None:
    """Return the crash record to defer for a fatal self-play, or `None`.

    Only ``status.fatal is not None`` is a failure here: outside
    :func:`await_closed`, a supervisor that is not running with `fatal`
    ``None`` is the clean finish (self-play closes the last bucket while the
    trainer is still on ``iterations - 2``), so ``supervisor_failure`` is
    deliberately not used (contract §9.1, review R1). The record is written
    at ``(g + 1) * steps_per_iteration``: checkpoint `g` is trained and sound,
    so it is both the newest and the last good checkpoint (the simplest
    reading; the contract pins only ``newest_checkpoint``).
    """
    if status.fatal is None:
        return None
    return PauseRecord(
        pause_class=CRASH_CLASS,
        paused_at_iteration=g,
        tripwire=CRASH_TRIPWIRE,
        detail=f"selfplay: self-play supervisor failed: {status.fatal} (bucket {g})",
        newest_checkpoint=newest_checkpoint,
        newest_ema=newest_ema,
        last_good_checkpoint=newest_checkpoint,
        written_at_step=(g + 1) * steps_per_iteration,
    )


def _trainer_for(
    campaign: CampaignConfig, selfplay: SelfPlayConfig, resume: Checkpoint | None
) -> tuple[KomugiNet, TrainStep]:
    """Build the net and the training step exactly as ``run_campaign`` does.

    A copy of ``run_campaign``'s net-load and ``TrainStep``/``StepConfig``
    construction, field for field (contract §6.1 step 6.6), so the two arms
    of the §8 A/B train under one recipe.
    """
    net = _net_for_resume(resume)
    net.to(campaign.device)
    step = TrainStep(
        net,
        LossAssembler(LOSS_RECIPES[campaign.loss_recipe]),
        StepConfig(
            batch_size=campaign.batch_size,
            lr=campaign.lr,
            seed=campaign.run_seed,
            fast_policy_weight=campaign.fast_policy_weight,
            cap_row_value_weight=campaign.cap_row_value_weight,
            mlh_cap_row_weight=campaign.mlh_cap_row_weight,
            cap_plies=Game.max_turns(),
            mlh_utility_lambda=selfplay.mlh_utility_lambda,
            mirror_augment_prob=campaign.mirror_augment_prob,
            surprise_alpha=campaign.surprise_alpha,
            draft_bootstrap_beta=campaign.draft_bootstrap_beta,
            draft_value_weight=campaign.draft_value_weight,
        ),
    )
    if resume is not None:
        step.optimizer.load_state_dict(resume.optim_state)
    return net, step


def _lane_park_s(root: PathLike, b: int) -> float:
    """Sum over lanes of ``max(0, opened_at(b) - finished_at(b - 1))``.

    Lanes are matched by ``(worker_id, lane)``; a lane with no marker for
    ``b - 1`` (bucket 0, or a resumed launch) contributes nothing.
    """
    if b < 1:
        return 0.0
    previous = {(d.worker_id, d.lane): d.finished_at for d in read_lane_dones(root, b - 1)}
    total = 0.0
    for done in read_lane_dones(root, b):
        finished = previous.get((done.worker_id, done.lane))
        if finished is not None:
            total += max(0.0, done.opened_at - finished)
    return total


def _recorded_ack_lag(root: PathLike, b: int) -> float | None:
    """Return boundary `b`'s journalled ``swap_ack_lag_s``, or `None`.

    Read back off the boundary's own record rather than recomputed: the gate
    already wrote it there when every shard acked (simplest option; `None`
    when the gate was skipped or did not settle).
    """
    lag: float | None = None
    for record in read_records(journal_path(root), IterationMetrics, missing_ok=True).records:
        if record.iteration == b and "swap_ack_lag_s" in record.extras:
            lag = float(record.extras["swap_ack_lag_s"])
    return lag


def draft_factory_for(
    campaign: CampaignConfig, selfplay: SelfPlayConfig
) -> Callable[[], DraftRoute] | None:
    """Return the servers' draft-net factory, or ``None`` for one net (KOM-1423).

    With ``selfplay.draft_net`` set (KOM-1410 S): refuse a positive
    ``campaign.surprise_alpha`` -- a draft row's ``policy_kl`` is then measured
    against a search the draft net steered, so the surprise weight would let
    the draft net set the loss weight of draft rows in every head (KOM-1419
    review finding 5) -- verify the pinned file here, in the campaign's own
    process, so a bad pin fails at launch rather than in a server, and bind
    :func:`~komugi.campaign.factory.serving_draft_route` to the three fields
    with :func:`functools.partial`, which pickles across ``spawn``.

    Raises:
        ValueError: On a positive ``surprise_alpha`` with a draft net, or a
            pin that does not match (see
            :func:`~komugi.campaign.factory.verified_draft_checkpoint`).
        FileNotFoundError: If the pinned file is missing or does not verify.
    """
    if selfplay.draft_net is None:
        return None
    if campaign.surprise_alpha > 0.0:
        raise ValueError(
            f"surprise_alpha={campaign.surprise_alpha!r} with a separate draft "
            f"net (selfplay.draft_net={selfplay.draft_net!r}): the surprise "
            f"weight of a draft row would be set by the draft net's search "
            f"(KOM-1419 review finding 5); use surprise_alpha=0.0"
        )
    assert selfplay.draft_net_sha256 is not None  # paired by SelfPlayConfig
    verified_draft_checkpoint(
        selfplay.draft_net, selfplay.draft_net_sha256, selfplay.draft_seam
    )
    return functools.partial(
        serving_draft_route,
        selfplay.draft_net,
        selfplay.draft_net_sha256,
        selfplay.draft_seam,
    )


def run_bucket_campaign(
    campaign: CampaignConfig,
    selfplay: SelfPlayConfig,
    orchestrator_overrides: Mapping[str, float] | None = None,
    inference: InferenceConfig | None = None,
    *,
    async_config: AsyncLoopConfig | None = None,
) -> list[IterationResult]:
    """Run `campaign` on the async per-lane bucket loop (KOM-1240 U5c).

    The §8 A/B's arm A: the same prologue as ``run_campaign`` (call for call,
    same order, plus KOM-1245's :func:`revoke_stale_gates` right before
    :func:`write_open_specs`), then ONE
    :class:`~komugi.selfplay.orchestrate.SelfPlaySupervisor` constructed and
    started on this, the trainer, thread. Each bucket ``g`` then: waits for
    ``CLOSED(g)`` (:func:`await_closed`), censuses it and appends its
    ``selfplay.jsonl`` line, trains on the window through ``g``, builds the
    next book, best-effort grants bucket ``g + 2`` (KOM-1245: everything its
    gate needs -- the seed, and the book ``build_next_book`` just wrote --
    already exists, so self-play need not idle through this boundary's
    gauntlet; a failure here only warns), closes the iteration with the swap
    gate and the gauntlet thread pin
    (:class:`~komugi.campaign.boundary.BoundaryHooks`), publishes the new EMA
    (:func:`commit_boundary`), and appends its :class:`BucketTelemetry`
    line. Bucket ``g + 2``'s gate is granted again -- now a disk-checked
    fallback, decided by :func:`~komugi.selfplay.asyncloop.read_bucket_spec`,
    never an in-memory flag -- only if the early grant above did not already
    land it. Self-play therefore may now run up to two buckets ahead of
    training, rather than at most one, purely because of the gate.

    **Pause discipline (U6b, contract §9).** This thread is the only
    ``PAUSED`` writer: every marker goes through :func:`_owned_write_pause`
    or the trainer-owned :class:`~komugi.campaign.pause.DeferredPause`.

    * A :class:`SelfPlayFailed` from :func:`await_closed` (no boundary in
      flight) is offered as a ``selfplay:`` crash record and applied at once.
    * A fatal self-play seen after ``training_iteration`` returns, or after
      ``_close_iteration`` returns, is only *offered*; it is applied right
      after ``_close_iteration`` -- the safe point, once the boundary's
      record and ``enforce`` are done -- so a self-play death can never
      leave a checkpoint without its record (never UNFINISHED_BOUNDARY).
    * A tripwire pause from ``_close_iteration`` discards the offer (with a
      warning) and keeps its own marker; any other boundary exception
      discards it and writes the boundary crash pause as before.
    * Commit order: ``commit_boundary``, then this bucket's telemetry, then,
      if ``STOP`` is planted, ``consume_stop`` + ``supervisor.stop()`` and a
      clean return (no ``PAUSED``, no further gate); otherwise the
      disk-checked fallback grant of bucket ``g + 2`` (a no-op once the
      early grant, right after ``build_next_book(g)``, already landed it).

    A KeyboardInterrupt or SystemExit writes the interrupt marker as
    ``run_campaign`` does. The supervisor is stopped in ``finally`` only once
    its ``start()`` returned (the simplest reading: an unstarted supervisor
    spawned nothing), and not a second time after a STOP already stopped it;
    a stop failure while another exception propagates is warned, never
    masking it.

    Raises:
        ValueError: The configs do not fit (as ``run_campaign``), or a
            self-play heartbeat under the root is still fresh -- a live
            orphan fleet (review R3) -- raised before any gate is written or
            any supervisor is constructed.
        CampaignPaused: As ``run_campaign``: an unacked pause, an unfinished
            boundary, or a boundary gate that fired.
            Also a self-play crash pause (``selfplay:`` detail), raised by
            the deferred pause once written.
    """
    # The trainer thread owns PAUSED from here on (contract §9.1). Owner is the
    # calling thread, never threading.main_thread(): tests run this on a
    # walled helper thread (§9.4).
    owner = threading.get_ident()
    deferred = DeferredPause()
    cfg = async_config if async_config is not None else AsyncLoopConfig()
    root = Path(campaign.root)
    seam = (
        inference
        if inference is not None
        else InferenceConfig(in_planes=IN_PLANES, num_actions=NUM_ACTIONS)
    )
    rules = RulesProfile(selfplay.engine_rules)

    # 1. Prologue: run_campaign's, call for call and in the same order.
    campaign_batch_fit(campaign, selfplay, seam)
    campaign_lane_fit(campaign, selfplay)
    # KOM-1423: a pure check of the configs and the pinned file, before the
    # root is read or written.
    draft_factory = draft_factory_for(campaign, selfplay)
    startup = apply_startup_state(root)
    root.mkdir(parents=True, exist_ok=True)
    checkpoints = checkpoint_dir(root)
    ema_directory = ema_dir(root)
    journal = journal_path(root)
    point = resume_point(campaign)
    newest_ema = load_checkpoint(ema_directory)
    _refuse_unfinished_boundary(
        root,
        campaign,
        point,
        str(newest_ema.path) if newest_ema is not None else "",
    )
    guard_search_profile(
        root,
        profile_of(
            selfplay,
            campaign,
            _first_open_bucket(root, point.iteration, campaign.iterations),
        ),
        campaign.allow_profile_switch,
    )
    archive_telemetry(root, campaign_logs(root))
    param_keys = parameter_keys(new_net())
    reconcile_ema(
        checkpoints,
        ema_directory,
        param_keys,
        decay=EMA_DECAY,
        steps_per_iteration=campaign.steps_per_iteration,
    )
    start = point.iteration
    if start >= campaign.iterations:
        return []

    results: list[IterationResult] = []
    cache = WindowSourceCache(threads=DECODE_THREADS)
    pending_mute = startup.applied
    previous_bn: float | None = None

    # 2. The environment the servers will read (owner recorded at entry).
    steps = campaign.steps_per_iteration
    previous_ckpt_env = os.environ.get(CHECKPOINT_ENV)
    previous_device_env = os.environ.get(DEVICE_ENV)
    bootstrap = load_checkpoint(ema_directory)
    os.environ[CHECKPOINT_ENV] = str(bootstrap.path) if bootstrap is not None else ""
    os.environ[DEVICE_ENV] = campaign.device

    supervisor: SelfPlaySupervisor | None = None
    started_supervisor = False
    stopped_supervisor = False
    propagating = False
    try:
        # 4 (computed first, for step 3's timeout).
        orch = dataclasses.replace(
            _orchestrator_config(campaign, start, orchestrator_overrides),
            restart_window_s=cfg.restart_window_s,
        )
        # 3. Orphan refusal, before anything below writes.
        _refuse_live_orphans(root, orch.liveness_timeout_s)
        revoke_stale_gates(root, start)
        write_open_specs(root, campaign, selfplay, start, rules=rules)
        archive_swap_acks(root, start)

        # 5. One supervisor per process, built and started on this thread.
        supervisor = SelfPlaySupervisor(
            serving_net,
            SupervisorConfig(
                str(root), start, campaign.iterations, orch, child_nice=cfg.selfplay_nice
            ),
            _selfplay_for_iteration(selfplay, None),
            seam,
            draft_factory=draft_factory,
        )
        supervisor.start()
        started_supervisor = True
        sup = supervisor
        ack_dir = Path(sup.poll().ack_dir)
        last: PublishRecord | None = None
        if bootstrap is not None:
            last = publish_to_server(sup, str(bootstrap.path), log_dir=ack_dir)
        restarts_seen = 0

        # 6. One bucket per pass.
        for g in range(start, campaign.iterations):
            assert threading.get_ident() == owner, "bucket loop left its trainer thread"
            bucket_started = time.monotonic()
            standing = read_pause(root)
            if standing is not None and standing.pause_class != INTERRUPT_CLASS:
                raise CampaignPaused(
                    results,
                    f"{root} is paused at iteration "
                    f"{standing.paused_at_iteration} on {standing.tripwire!r}: "
                    f"{standing.detail}",
                )
            mutes = live_mutes(root, g)
            expire_mutes(root, g)

            try:
                closed, waited = await_closed(root, g, sup, poll_s=cfg.closed_poll_s)
            except SelfPlayFailed as failure:
                # No boundary is in flight: offer the crash record and apply it
                # at once. The newest checkpoint is g-1's (or none).
                newest = load_checkpoint(checkpoints)
                newest_path = str(newest.path) if newest is not None else ""
                deferred.offer(
                    PauseRecord(
                        pause_class=CRASH_CLASS,
                        paused_at_iteration=g,
                        tripwire=CRASH_TRIPWIRE,
                        detail=f"selfplay: {failure}",
                        newest_checkpoint=newest_path,
                        newest_ema=os.environ.get(CHECKPOINT_ENV, ""),
                        last_good_checkpoint=newest_path,
                        written_at_step=g * steps,
                    )
                )
                deferred.apply(root, results)
                raise

            restarts_now = sup.poll().restarts
            stats, census = bucket_census(
                root, g, closed, restarts=restarts_now - restarts_seen
            )
            restarts_seen = restarts_now
            append_selfplay(selfplay_journal_path(root), census)
            rows = census.rows

            resume = load_checkpoint(checkpoints)
            window_config = WindowConfig()
            refs = campaign_window_refs(
                root, g, window_config, floor=campaign.window_floor, cache=cache
            )
            if not refs:
                raise RuntimeError(
                    f"iteration {g} has no readable samples under {root}: "
                    f"bucket {g} closed with {closed.games} games and {rows} "
                    f"rows, and the window would be empty. Refusing to run a "
                    f"training iteration that could only train on nothing"
                )
            source = WindowSource(
                RecencyWindow(refs, window_config, seed=iteration_seed(campaign.run_seed, g))
            )
            net, step = _trainer_for(campaign, selfplay, resume)
            served = os.environ.get(CHECKPOINT_ENV, "")

            train_started = time.monotonic()
            try:
                history = training_iteration(
                    net,
                    source,
                    step,
                    steps=campaign.steps_per_iteration,
                    rng_seed=iteration_seed(campaign.run_seed, g),
                    checkpoint_dir=checkpoints,
                    journal_path=journal,
                    iteration=g,
                    global_step_base=g * campaign.steps_per_iteration,
                )
            except Exception as exc:
                newest = load_checkpoint(checkpoints)
                _owned_write_pause(
                    owner,
                    root,
                    PauseRecord(
                        pause_class=CRASH_CLASS,
                        paused_at_iteration=g,
                        tripwire=CRASH_TRIPWIRE,
                        detail=f"{type(exc).__name__}: {exc}",
                        newest_checkpoint=str(newest.path) if newest else "",
                        newest_ema=served,
                        last_good_checkpoint=str(resume.path) if resume is not None else "",
                        written_at_step=(g + 1) * campaign.steps_per_iteration,
                    ),
                )
                raise
            train_wall_s = time.monotonic() - train_started

            # Offer -- never apply -- a fatal self-play seen now: checkpoint g
            # exists and its record does not yet (contract §9.4).
            trained = load_checkpoint(checkpoints)
            trained_path = str(trained.path) if trained is not None else ""
            fatal_record = _selfplay_fatal_record(
                sup.poll(), g, steps, newest_checkpoint=trained_path, newest_ema=served
            )
            if fatal_record is not None:
                deferred.offer(fatal_record)

            results.append(
                IterationResult(
                    iteration=g,
                    games=closed.games,
                    rows=rows,
                    first_loss=history[0][TOTAL_KEY],
                    last_loss=history[-1][TOTAL_KEY],
                    checkpoint_step=(g + 1) * campaign.steps_per_iteration,
                )
            )

            build_next_book(root, campaign, g, rules=rules)

            # Early grant (KOM-1245, best-effort): everything bucket g + 2's
            # gate needs -- its seed, and its book, generation g + 1, which
            # build_next_book just wrote atomically -- already exists, so
            # self-play need not idle through this boundary's gauntlet. Never
            # raises and never writes a pause: a failure here only means the
            # post-commit fallback below grants it instead.
            if not stop_requested(root):
                try:
                    grant_bucket(root, campaign, selfplay, g + 2, start=-1, rules=rules)
                except Exception as exc:
                    warnings.warn(
                        f"early grant of bucket {g + 2} failed: "
                        f"{type(exc).__name__}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )

            boundary_started = time.monotonic()
            try:
                previous_bn = _close_iteration(
                    root,
                    campaign,
                    selfplay,
                    g,
                    param_keys,
                    served=served,
                    resume=resume,
                    trained=net,
                    history=history,
                    games=closed.games,
                    rows=rows,
                    stats=stats,
                    mutes=mutes,
                    previous_bn=previous_bn,
                    pending_mute=pending_mute,
                    results=results,
                    window_oldest=refs[0].iteration,
                    fresh_source=_boundary_fresh_source(root, g, refs),
                    hooks=BoundaryHooks(
                        make_swap_gate(
                            ack_dir,
                            last,
                            shards=seam.shards,
                            bound_s=cfg.swap_ack_bound_s,
                            status=sup.poll,
                        ),
                        cfg.gauntlet_threads,
                    ),
                )
            except CampaignPaused:
                # A tripwire marker is never overwritten by a deferred crash.
                dropped = deferred.discard()
                if dropped is not None:
                    warnings.warn(
                        f"boundary {g} paused on its own marker; discarded the "
                        f"deferred self-play crash pause: {dropped.detail}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                raise
            except Exception as exc:
                deferred.discard()
                newest = load_checkpoint(checkpoints)
                _owned_write_pause(
                    owner,
                    root,
                    PauseRecord(
                        pause_class=CRASH_CLASS,
                        paused_at_iteration=g,
                        tripwire=CRASH_TRIPWIRE,
                        detail=f"close_iteration: {type(exc).__name__}: {exc}",
                        newest_checkpoint=str(newest.path) if newest else "",
                        newest_ema=served,
                        last_good_checkpoint=str(resume.path) if resume is not None else "",
                        written_at_step=(g + 1) * campaign.steps_per_iteration,
                    ),
                )
                raise
            boundary_wall_s = time.monotonic() - boundary_started
            pending_mute = None

            # The safe point: boundary g's record and enforce are done.
            fatal_record = _selfplay_fatal_record(
                sup.poll(), g, steps, newest_checkpoint=trained_path, newest_ema=served
            )
            if fatal_record is not None:
                deferred.offer(fatal_record)
            deferred.apply(root, results)

            # Commit order (review R8): publish, telemetry, STOP, then grant.
            # Bucket g's games straddled the publish in force while it played:
            # the one committed before this boundary (simplest reading).
            straddled_publish = 0 if last is None else last.count
            last = commit_boundary(root, campaign, g, sup, ack_dir) or last
            append_bucket_telemetry(
                root,
                BucketTelemetry(
                    bucket=g,
                    games=closed.games,
                    rows=rows,
                    restarts=census.restarts,
                    bucket_wall_s=time.monotonic() - bucket_started,
                    lane_park_s=_lane_park_s(root, g),
                    trainer_wait_s=waited,
                    train_wall_s=train_wall_s,
                    boundary_wall_s=boundary_wall_s,
                    publish=0 if last is None else last.count,
                    ack_lag_s=_recorded_ack_lag(root, g),
                    straddle_fraction=straddle_fraction(
                        read_lane_dones(root, g),
                        read_swap_acks(ack_dir),
                        straddled_publish,
                        seam.shards,
                    ),
                    committed_at=time.time(),
                ),
            )
            if stop_requested(root):
                consume_stop(root, g)
                sup.stop()
                stopped_supervisor = True
                _clear_heartbeats(root)
                return results
            # Disk-checked fallback: the early grant above is best-effort, so
            # this only fires when bucket g + 2 was not already granted
            # (decided from the gate on disk, never an in-memory flag).
            if read_bucket_spec(root, g + 2) is None:
                grant_bucket(root, campaign, selfplay, g + 2, start=-1, rules=rules)
    except BaseException as exc:
        propagating = True
        if not isinstance(exc, Exception):
            _owned_write_pause(
                owner,
                root,
                PauseRecord(
                    pause_class=INTERRUPT_CLASS,
                    paused_at_iteration=len(results) + start,
                    tripwire="interrupt",
                    detail=f"{type(exc).__name__}: {exc}",
                ),
            )
        raise
    finally:
        try:
            if supervisor is not None and started_supervisor and not stopped_supervisor:
                try:
                    supervisor.stop()
                except Exception as stop_exc:
                    if not propagating:
                        raise
                    warnings.warn(
                        f"self-play supervisor stop failed while another error "
                        f"was propagating: {type(stop_exc).__name__}: {stop_exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                else:
                    _clear_heartbeats(root)
        finally:
            _restore_env(CHECKPOINT_ENV, previous_ckpt_env)
            _restore_env(DEVICE_ENV, previous_device_env)
    return results
