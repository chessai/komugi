"""Real-process end-to-end ``run_bucket_campaign`` (KOM-1240 U5e, test-only).

Everything below ``run_bucket_campaign`` is production code, run for real:
one real :class:`~komugi.selfplay.orchestrate.SelfPlaySupervisor`, real
spawned ``komugi-worker-*``/``komugi-server-*`` child processes, the real
engine and the real tiny net (``campaign_rig.small_net_env``). Nothing here
monkeypatches ``bucket_loop`` or swaps in ``bucket_rig.FakeSupervisor`` --
that is U5c's and U5d's job; this suite is the real-process arm of the §8 A/B.

One module-scoped run backs every test (the pattern is
``campaign_rig.shared_campaign``, restated here because a *second* run would
pay the real-process cost again for no new claim): a three-bucket campaign
inside a watcher thread that samples the nice value of every live
``komugi-*`` child and of the trainer thread itself, so that the per-test
assertions below are all reads of one shared, already-finished run.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import pytest

import campaign_rig
from komugi.campaign import bucket_loop
from komugi.campaign.factory import new_net, read_publish_log
from komugi.campaign.loop import journal_path
from komugi.campaign.pause import read_pause
from komugi.selfplay.asyncloop import bucket_shard_root, is_closed, read_swap_acks
from komugi.selfplay.records import SCHEMA
from komugi.telemetry.journal import read_records
from komugi.telemetry.records import IterationMetrics, NetFingerprint
from komugi.train.checkpoint import load_checkpoint_file
from komugi.train.digest import canonical_digest, parameter_keys
from komugi.train.shards import ShardReader

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="nice values are read from /proc on Linux only"
)

ITERATIONS: Final[int] = 4
"""Four buckets. KOM-1245's early grant opens bucket 2 right after boundary
0's build_next_book, before boundary 0 even closes; with only three buckets
that lets the small fleet close buckets 0-2 and exit before publish 1
(boundary 0's own commit) ever gets acked, so publish 1 would get no acks.
Four keeps bucket 3 ungranted until boundary 1, which is the smallest count
that still reaches a second publish (boundary 1) while leaving boundary 3
(the tail, review R4) with nothing of its own left to commit."""

QUOTA: Final[int] = campaign_rig.WORKERS * campaign_rig.GAMES_PER_WORKER
"""Games a bucket closes with: ``games_in_flight`` defaults to 1, so this is
exactly ``workers * games_per_worker`` -- one lane per worker."""

WALL_S: Final[float] = 1200.0
"""Generous: three buckets of the real engine on the tiny CPU net, real
process spawn/teardown included. Well inside the unit's own 1500s gate."""

SAMPLE_INTERVAL_S: Final[float] = 0.1
"""How often the watcher thread samples nice values while the campaign runs."""


# --------------------------------------------------------------------------- #
# nice-value sampling (the children's, via /proc; the trainer thread's,
# directly -- it is a thread of this very process, so its native id is enough)
# --------------------------------------------------------------------------- #


def _task_nice_values(pid: int) -> list[int]:
    """Nice value of every thread (task) of process `pid`.

    ``/proc/<pid>/task/<tid>/stat`` field 19 is nice; field 2 (comm) is
    parenthesised and may itself contain spaces/parens, so split on the LAST
    ``)`` rather than on whitespace from the start (the same reading
    ``test_supervisor_nice.py`` uses, restated here: that module sits under a
    different rootdir-inserted directory, so importing it would make this
    suite's importability depend on pytest having collected that one first).
    """
    values: list[int] = []
    task_dir = Path(f"/proc/{pid}/task")
    try:
        tid_dirs = list(task_dir.iterdir())
    except (FileNotFoundError, ProcessLookupError):
        return values
    for tid_dir in tid_dirs:
        try:
            text = (tid_dir / "stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        fields_from_state = text.rsplit(")", 1)[1].split()
        values.append(int(fields_from_state[19 - 3]))
    return values


def _komugi_children() -> list[Any]:
    """Every live ``komugi-worker-*``/``komugi-server-*`` child process."""
    return [
        proc
        for proc in multiprocessing.active_children()
        if proc.name.startswith("komugi-worker-") or proc.name.startswith("komugi-server-")
    ]


@dataclass
class _NiceSamples:
    """Every nice value the watcher thread ever read, for children and for
    the trainer thread."""

    child: list[int] = field(default_factory=list)
    trainer: list[int] = field(default_factory=list)


def _watch_nice(
    stop: threading.Event, trainer_tid_box: dict[str, int], samples: _NiceSamples
) -> None:
    """Sample every live child's nice and the trainer thread's own, until `stop`."""
    while not stop.is_set():
        tid = trainer_tid_box.get("tid")
        if tid is not None:
            try:
                samples.trainer.append(os.getpriority(os.PRIO_PROCESS, tid))
            except ProcessLookupError:
                pass
        for proc in _komugi_children():
            if proc.pid is None:
                continue
            samples.child.extend(_task_nice_values(proc.pid))
        stop.wait(SAMPLE_INTERVAL_S)


# --------------------------------------------------------------------------- #
# the one shared real-process run
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class E2ERun:
    """What the shared three-bucket real-process run produced."""

    root: Path
    results: list[Any]
    param_keys: tuple[str, ...]
    samples: _NiceSamples
    caller_nice: int
    leftover: tuple[str, ...]
    sentinels: tuple[Path, ...]


def _plant_sentinels(root: Path) -> tuple[Path, ...]:
    """Create ``iter_0..ITERATIONS-1`` with a ``SENTINEL`` file, before launch."""
    sentinels = []
    for b in range(ITERATIONS):
        directory = root / f"iter_{b}"
        directory.mkdir(parents=True)
        sentinel = directory / "SENTINEL"
        sentinel.write_text("keep")
        sentinels.append(sentinel)
    return tuple(sentinels)


def _build_run(tmp_path_factory: pytest.TempPathFactory) -> E2ERun:
    root = tmp_path_factory.mktemp("bucket-campaign-e2e") / "root"
    root.mkdir()
    sentinels = _plant_sentinels(root)

    trainer_tid_box: dict[str, int] = {}
    samples = _NiceSamples()
    stop = threading.Event()
    caller_nice = os.getpriority(os.PRIO_PROCESS, 0)
    watcher = threading.Thread(
        target=_watch_nice, args=(stop, trainer_tid_box, samples), daemon=True
    )
    watcher.start()

    def call() -> tuple[list[Any], tuple[str, ...]]:
        trainer_tid_box["tid"] = threading.get_native_id()
        with campaign_rig.small_net_env():
            results = bucket_loop.run_bucket_campaign(
                campaign_rig.campaign_config(root, ITERATIONS),
                campaign_rig.tiny_selfplay_config(),
                orchestrator_overrides=campaign_rig.orchestrator_overrides(),
                inference=campaign_rig.inference_config(),
                async_config=bucket_loop.AsyncLoopConfig(closed_poll_s=0.05),
            )
            # Computed inside the same env scope ``run_bucket_campaign`` used,
            # so ``new_net()`` builds the same shape its own ``param_keys`` did
            # (NET_ENV is restored the moment this ``with`` block exits).
            keys = parameter_keys(new_net())
        return results, keys

    try:
        walled = campaign_rig.walled(call, WALL_S, "bucket-campaign-e2e")
    finally:
        stop.set()
        watcher.join(5.0)

    leftover = tuple(f"{p.name} (pid {p.pid})" for p in _komugi_children())

    if walled.error is not None:
        raise AssertionError(
            f"run_bucket_campaign raised {type(walled.error).__name__}: {walled.error}"
        ) from walled.error
    assert walled.results is not None, "run_bucket_campaign returned None"
    results, param_keys = walled.results

    return E2ERun(
        root=root,
        results=list(results),
        param_keys=param_keys,
        samples=samples,
        caller_nice=caller_nice,
        leftover=leftover,
        sentinels=sentinels,
    )


_RUN: dict[str, E2ERun | BaseException] = {}
"""Memo for :func:`e2e_run` (the pattern is ``campaign_rig._SHARED``): a dict
rather than a module global that starts ``None``, so "not built yet" and
"built, and it failed" are different states. Failure is cached too -- a real
three-bucket run is the most expensive thing in this module by a wide margin,
and five tests must not each pay to re-discover the same failure."""


@pytest.fixture(scope="module")
def e2e_run(tmp_path_factory: pytest.TempPathFactory) -> E2ERun:
    cached = _RUN.get("run")
    if cached is None:
        try:
            cached = _build_run(tmp_path_factory)
        except BaseException as exc:  # noqa: BLE001 -- reported, not swallowed
            cached = exc
        _RUN["run"] = cached
    if isinstance(cached, BaseException):
        raise cached
    return cached


@pytest.fixture(scope="module", autouse=True)
def _kill_leftover_children() -> Any:
    """Safety net: a failed assertion must not leak a child into another module."""
    yield
    campaign_rig.kill_stragglers()


# --------------------------------------------------------------------------- #
# reading the run back
# --------------------------------------------------------------------------- #


def _game_ids_in_bucket(root: Path, bucket: int) -> list[int]:
    """Every ``game_id`` written under bucket `bucket`'s shards, across lanes."""
    ids: list[int] = []
    shards_root = bucket_shard_root(root, bucket)
    if not shards_root.is_dir():
        return ids
    for leaf in sorted(shards_root.iterdir()):
        if not leaf.is_dir():
            continue
        reader = ShardReader(leaf, schema=SCHEMA)
        for row in reader:
            ids.append(int(row["game_id"].item()))
    return ids


def _digest_of_checkpoint(path: str, param_keys: tuple[str, ...]) -> str:
    checkpoint = load_checkpoint_file(Path(path))
    assert checkpoint is not None, f"no checkpoint readable at {path}"
    return canonical_digest(checkpoint.model_state, param_keys).sha256


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #


def test_three_buckets_ran_with_no_pause_and_no_leftover_process(e2e_run: E2ERun) -> None:
    assert [r.iteration for r in e2e_run.results] == list(range(ITERATIONS))
    assert read_pause(e2e_run.root) is None, "a real run that finished should not be paused"
    assert e2e_run.leftover == (), (
        f"leftover komugi-* child process(es) after supervisor.stop(): {e2e_run.leftover}"
    )


def test_the_fingerprint_series_is_complete_and_every_shard_acked_each_ema(
    e2e_run: E2ERun,
) -> None:
    root = e2e_run.root
    journal = journal_path(root)

    fingerprints = read_records(journal, NetFingerprint).records
    roles = {g: {f.role for f in fingerprints if f.iteration == g} for g in range(ITERATIONS)}
    # Bucket 0 played a fresh net (no EMA served yet), so it has no
    # self_play fingerprint; every later bucket has all three roles.
    assert roles[0] == {"train", "ema"}, roles
    assert roles[1] == {"train", "ema", "self_play"}, roles
    assert roles[2] == {"train", "ema", "self_play"}, roles
    assert roles[3] == {"train", "ema", "self_play"}, roles

    ack_dir = root / "swap_acks"
    publishes = read_publish_log(ack_dir)
    # Boundaries 0, 1 and 2 each commit an EMA; boundary 3 is the tail
    # (``b + 1 >= campaign.iterations``) and has nothing left to serve it.
    assert [p.count for p in publishes] == [1, 2, 3], publishes

    acks = read_swap_acks(ack_dir)
    shards = sorted(acks)
    assert shards, "no shard ever acked anything"

    digest_0 = _digest_of_checkpoint(publishes[0].path, e2e_run.param_keys)
    for shard in shards:
        matches = [a for a in acks[shard] if a.publish == 1 and a.ok]
        assert matches, f"shard {shard} never ok-acked publish 1: {acks[shard]}"
        assert all(a.sha256 == digest_0 for a in matches), (shard, matches, digest_0)

    boundary_tail = next(
        r
        for r in read_records(journal, IterationMetrics).records
        if r.iteration == ITERATIONS - 1
    )
    if boundary_tail.extras.get("swap_gate_skipped") == 1.0:
        # Review R4: bucket 2's gate was granted right after boundary 0's
        # build_next_book (KOM-1245), so self-play may run ahead of training
        # and finish the whole campaign -- tearing the servers down -- before
        # publish 2 ever settles. That is this unit's documented
        # alternative, not a failure.
        return
    digest_1 = _digest_of_checkpoint(publishes[1].path, e2e_run.param_keys)
    for shard in shards:
        matches = [a for a in acks[shard] if a.publish == 2 and a.ok]
        assert matches, f"shard {shard} never ok-acked publish 2: {acks[shard]}"
        assert all(a.sha256 == digest_1 for a in matches), (shard, matches, digest_1)


def test_each_bucket_holds_its_quota_with_unique_game_ids(e2e_run: E2ERun) -> None:
    for g in range(ITERATIONS):
        closed = bucket_loop.read_closed(e2e_run.root, g)
        assert closed.games == QUOTA, (g, closed)
        ids = _game_ids_in_bucket(e2e_run.root, g)
        assert ids, f"bucket {g} has no rows"
        distinct = set(ids)
        # Every row in a game shares that game's ``game_id`` (it is a
        # per-game tag, not a per-row one), so the claim is on the SET of
        # ids: exactly one per game, and QUOTA games were played.
        assert len(distinct) == QUOTA, f"bucket {g} played {len(distinct)} distinct game(s), want {QUOTA}: {distinct}"


def test_selfplay_children_ran_at_nice_10_and_the_trainer_did_not(e2e_run: E2ERun) -> None:
    samples = e2e_run.samples
    assert samples.child, "no komugi-* child nice value was ever sampled"
    want = max(e2e_run.caller_nice, 10)  # children get max(caller, 10) (orchestrate.py)
    assert all(n == want for n in samples.child), (samples.child, want)
    assert samples.trainer, "the trainer thread's nice was never sampled"
    assert all(n == e2e_run.caller_nice for n in samples.trainer), (
        samples.trainer,
        e2e_run.caller_nice,
    )


def test_no_iteration_directory_was_removed(e2e_run: E2ERun) -> None:
    for g in range(ITERATIONS):
        assert is_closed(e2e_run.root, g), f"bucket {g} never closed"
    for sentinel in e2e_run.sentinels:
        assert sentinel.read_text() == "keep", f"{sentinel} was removed or rewritten"
    for b in range(ITERATIONS):
        assert (e2e_run.root / f"iter_{b}").is_dir()
