"""Real-process kill-and-restart for ``run_bucket_campaign`` (KOM-1240 U5f,
contract section 8A).

A real 3-bucket campaign (U5e's setup: ``campaign_rig.small_net_env()``,
``campaign_config``, ``tiny_selfplay_config``, ``orchestrator_overrides`` and
``inference_config``, workers=2, games_per_worker=1), with a watcher thread
that ``SIGKILL``s a live ``komugi-worker-`` child the moment bucket 1 starts
writing a shard. The claim is narrow and literal, per the contract: the
supervisor counts the kill as a restart in ``selfplay.jsonl``, and every
bucket still ends up with exactly its quota of games, each under a unique
``game_id`` -- the restarted incarnation replays only the game that was lost,
under a fresh ``game_id``, never colliding with (or duplicating) anything a
surviving lane already wrote.

Where the contract leaves a detail open:

* "once ``iter_1`` holds a shard" is read as: the first instant
  ``bucket_shard_root(root, 1)`` exists and contains at least one leaf
  directory (``ShardWriter`` creates its leaf directory before any game is
  played -- see ``komugi.train.shards.ShardWriter.__init__`` -- so this fires
  well before bucket 1's one game finishes).
* "a ``komugi-worker-`` child" is read as: whichever one
  ``multiprocessing.active_children()`` reports first; the contract does not
  pin which of the two workers, and either one dying mid-run is the same
  claim.
* A row is only appended to a shard after ``finalize_rows`` runs at the end of
  a finished game (``komugi.selfplay.worker.Lane.play_game``), so a kill mid
  game leaves zero rows on disk for the lost attempt -- the per-bucket game
  count this test asserts is exact, not just unique.
"""

from __future__ import annotations

import multiprocessing
import threading
import time
from pathlib import Path
from typing import Any, Final

import campaign_rig as rig
import pytest

from komugi.campaign import bucket_loop
from komugi.campaign import telemetry as campaign_telemetry
from komugi.selfplay.asyncloop import bucket_shard_root
from komugi.selfplay.records import SCHEMA
from komugi.train.shards import ShardReader

ITERATIONS: Final[int] = 3
"""The smallest run that has a bucket *after* the one the worker is killed in
(0: unaffected baseline, 1: the kill, 2: proves the run carries on)."""

CAMPAIGN_WALL_S: Final[float] = 900.0
"""Generous: real search on the tiny net, but only three one-game buckets."""

WATCH_WALL_S: Final[float] = 300.0
"""How long the watcher waits for bucket 1 to start writing before giving up."""

WATCH_POLL_S: Final[float] = 0.01
"""Tight: the window between a leaf directory appearing and its one game
finishing is the whole target, and games_per_worker=1 makes it short."""


def _find_worker_child() -> Any:
    """Return a live ``komugi-worker-`` child (``multiprocessing.active_children()``),
    or ``None``. Restated from ``supervisor_rig.find_child`` rather than
    imported: that module lives under a different rootdir-inserted test
    directory (see ``campaign_rig``'s own module docstring for the same rule).
    """
    for proc in multiprocessing.active_children():
        if proc.name.startswith("komugi-worker-"):
            return proc
    return None


def _bucket_holds_a_shard(root: Path, bucket: int) -> bool:
    """Whether any leaf directory exists under bucket `bucket`'s shard root."""
    shards_root = bucket_shard_root(root, bucket)
    return shards_root.is_dir() and any(shards_root.iterdir())


def _game_ids_in_bucket(root: Path, bucket: int) -> list[int]:
    """Every ``game_id`` written under bucket `bucket`'s shards, across every
    leaf (including a possibly-empty leaf left behind by a killed incarnation).
    """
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


def test_a_killed_worker_restarts_and_every_bucket_stays_unique(tmp_path: Path) -> None:
    root = tmp_path / "root"
    kill_state: dict[str, Any] = {"killed": False}

    def watch() -> None:
        # There is an inherent TOCTOU gap between `_find_worker_child`
        # confirming a child is alive and `victim.kill()` landing: under load,
        # a one-game-per-worker tiny-net lane can finish and exit naturally in
        # that gap, turning the signal into a no-op (``send_signal`` re-polls
        # and skips dead processes). Only declare victory once the exit code
        # proves the signal actually struck a live process (negative on
        # POSIX); otherwise keep watching for another live child.
        deadline = time.monotonic() + WATCH_WALL_S
        while time.monotonic() < deadline:
            if _bucket_holds_a_shard(root, 1):
                victim = _find_worker_child()
                if victim is not None:
                    victim.kill()
                    victim.join(5.0)
                    if victim.exitcode is not None and victim.exitcode < 0:
                        kill_state["killed"] = True
                        kill_state["name"] = victim.name
                        return
            time.sleep(WATCH_POLL_S)

    watcher = threading.Thread(target=watch, name="bucket-kill-watcher", daemon=True)
    watcher.start()

    def call() -> object:
        with rig.small_net_env():
            return bucket_loop.run_bucket_campaign(
                rig.campaign_config(root, ITERATIONS),
                rig.tiny_selfplay_config(),
                orchestrator_overrides=rig.orchestrator_overrides(),
                inference=rig.inference_config(),
                async_config=bucket_loop.AsyncLoopConfig(closed_poll_s=0.05),
            )

    run = rig.walled(call, CAMPAIGN_WALL_S, "kill-e2e")
    watcher.join(10.0)
    results = run.unwrap()

    assert kill_state["killed"], (
        f"the watcher never found a live komugi-worker- child once iter_1 "
        f"held a shard, within {WATCH_WALL_S}s; the run finished with "
        f"{len(results)} result(s)"
    )

    read = campaign_telemetry.read_selfplay(
        campaign_telemetry.selfplay_journal_path(root), missing_ok=True
    )
    assert read.ok, f"selfplay.jsonl holds {read.skipped} undecodable line(s)"
    total_restarts = sum(record.restarts for record in read.records)
    assert total_restarts >= 1, (
        f"killed {kill_state.get('name')!r} but selfplay.jsonl reports 0 "
        f"restarts across {len(read.records)} record(s)"
    )

    quota = rig.WORKERS * rig.GAMES_PER_WORKER
    for bucket in range(ITERATIONS):
        ids = _game_ids_in_bucket(root, bucket)
        distinct = set(ids)
        assert len(distinct) == quota, (
            f"bucket {bucket} wrote {len(distinct)} distinct game(s) across "
            f"{len(ids)} row(s), want exactly {quota}"
        )
