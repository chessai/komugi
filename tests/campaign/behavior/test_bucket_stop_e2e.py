"""Real-process STOP and self-play death inside a boundary (KOM-1240 U6c,
contract section 10; test-only -- no src file is touched here).

Both tests run a real ``run_bucket_campaign`` (U5e's setup:
``campaign_rig.small_net_env()``, ``campaign_config``, ``tiny_selfplay_config``,
``orchestrator_overrides`` and ``inference_config``, workers=2,
games_per_worker=1): real spawned ``komugi-worker-*``/``komugi-server-*``
child processes, the real engine, the real tiny net. Nothing here
monkeypatches ``bucket_rig.FakeSupervisor`` -- U6b's suite
(``test_bucket_pause.py``) already pins this discipline against the fake;
this file is the real-process half of the same two acceptance tests.

Where the contract leaves a detail open:

* **Which boundary dies.** Both tests act at bucket 0 -- the first and
  simplest boundary a 3-bucket run has, and the smallest number of buckets
  that still leaves a bucket open after the first (bucket 1, granted by
  ``write_open_specs`` before ``supervisor.start()``) for the resume to
  continue into.
* **Which worker dies, and when.** Read as in
  ``test_bucket_kill_e2e.py``: whichever live ``komugi-worker-`` child
  ``multiprocessing.active_children()`` reports first, confirmed actually
  struck by a negative POSIX exitcode (the same kill-then-confirm loop,
  restated here rather than imported -- test modules import shared rigs, never
  each other).
* **"The restart is not refused as UNFINISHED_BOUNDARY."** Verified the same
  way U6b's own named acceptance test verifies it against the fake: attempt a
  restart with no ACK first (still a crash pause, never
  ``UNFINISHED_BOUNDARY``), then ACK and resume to completion.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Any, Final

import campaign_rig
import pytest

from komugi.campaign import bucket_loop
from komugi.campaign.loop import boundary_committed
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
from komugi.selfplay import orchestrate
from komugi.selfplay.asyncloop import bucket_shard_root
from komugi.selfplay.records import SCHEMA
from komugi.train.shards import ShardReader

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="process and /dev/shm checks are Linux-specific"
)

ITERATIONS: Final[int] = 3
"""The smallest run with a bucket (1) still open after boundary 0 commits,
for both the STOP and the resume to land on."""

QUOTA: Final[int] = campaign_rig.WORKERS * campaign_rig.GAMES_PER_WORKER
"""Games a bucket closes with -- one lane per worker (``games_in_flight``
defaults to 1), as in ``test_bucket_campaign_e2e.py``."""

S: Final[int] = campaign_rig.STEPS_PER_ITERATION

RUN_WALL_S: Final[float] = 900.0
"""Generous per real-process launch: real search on the tiny CPU net, one to
three one- or two-game buckets. Well inside the unit's own 1500s gate even
summed across every launch this file makes."""

CHILD_WAIT_S: Final[float] = 60.0
"""How long to wait for every ``komugi-*`` child to vanish after a STOP or a
restart-budget-exhausted kill, per contract section 10's own wording."""

CHILD_POLL_S: Final[float] = 0.1

WORKER_FIND_WAIT_S: Final[float] = 60.0
"""How long to wait for a live ``komugi-worker-`` child to appear and stay
alive long enough to be killed."""

SHM_DIR: Final[Path] = Path("/dev/shm")


# --------------------------------------------------------------------------- #
# processes and /dev/shm
# --------------------------------------------------------------------------- #


def _komugi_children() -> list[Any]:
    """Every live ``komugi-worker-*``/``komugi-server-*`` child process."""
    return [
        proc
        for proc in multiprocessing.active_children()
        if proc.name.startswith("komugi-worker-") or proc.name.startswith("komugi-server-")
    ]


def _wait_for_no_children(wall_s: float) -> list[str]:
    """Poll until no ``komugi-*`` child remains, or return the leftover names."""
    deadline = time.monotonic() + wall_s
    leftover = _komugi_children()
    while leftover and time.monotonic() < deadline:
        time.sleep(CHILD_POLL_S)
        leftover = _komugi_children()
    return [f"{p.name} (pid {p.pid})" for p in leftover]


def _kill_a_worker() -> str:
    """SIGKILL a live ``komugi-worker-`` child; return its name.

    There is an inherent TOCTOU gap between finding a live child and the
    signal landing: a one-game-per-worker lane can finish and exit naturally
    in that gap, turning the kill into a no-op. Only declare victory once the
    exit code proves the signal struck a live process (negative, on POSIX);
    otherwise keep looking for another live child (the same discipline
    ``test_bucket_kill_e2e.py`` uses, restated rather than imported: test
    modules share rigs, not each other).
    """
    deadline = time.monotonic() + WORKER_FIND_WAIT_S
    while time.monotonic() < deadline:
        victim = None
        for proc in multiprocessing.active_children():
            if proc.name.startswith("komugi-worker-"):
                victim = proc
                break
        if victim is not None:
            victim.kill()
            victim.join(10.0)
            if victim.exitcode is not None and victim.exitcode < 0:
                return str(victim.name)
        time.sleep(0.05)
    raise AssertionError(
        "no live komugi-worker- child was ever found and actually killed "
        "while bucket 0's boundary was running"
    )


def _shm_snapshot() -> set[str]:
    try:
        return set(os.listdir(SHM_DIR))
    except (FileNotFoundError, PermissionError):
        return set()


def _shm_survivors(before: set[str]) -> set[str]:
    """New ``/dev/shm`` segments from THIS process tree's runs, still present.

    Restated from ``tests/selfplay/behavior/orchestrate_rig.py``'s
    ``new_shm_survivors`` (a different rootdir-inserted directory, so not
    imported): filtered to this process's ``orchestrate.shm_scope()`` so a
    concurrent run elsewhere on the machine is invisible to the check, and
    re-checked twice with a grace so only a PERSISTENT new segment -- the
    actual leak signature -- fails the test.
    """
    scope = orchestrate.shm_scope()
    survivors = {name for name in _shm_snapshot() - before if name.startswith(scope)}
    for _ in range(2):
        if not survivors:
            break
        time.sleep(1.0)
        survivors &= _shm_snapshot()
    return survivors


# --------------------------------------------------------------------------- #
# heartbeat, STOP and ACK fixtures
# --------------------------------------------------------------------------- #


def _plant_stop(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    stop_path(root).write_text("", encoding="utf-8")


def _ack(root: Path, iteration: int, tripwire: str) -> None:
    write_json_durably(ack_path(root), {"acked_iteration": iteration, "tripwire": tripwire})


# --------------------------------------------------------------------------- #
# reading a run back off disk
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
        for row in ShardReader(leaf, schema=SCHEMA):
            ids.append(int(row["game_id"].item()))
    return ids


# --------------------------------------------------------------------------- #
# the campaign call
# --------------------------------------------------------------------------- #


def _run_campaign(
    root: Path, wall_s: float, label: str, *, overrides: dict[str, Any] | None = None
) -> campaign_rig.WalledRun:
    orchestrator_overrides = campaign_rig.orchestrator_overrides(**(overrides or {}))

    def call() -> object:
        with campaign_rig.small_net_env():
            return bucket_loop.run_bucket_campaign(
                campaign_rig.campaign_config(root, ITERATIONS),
                campaign_rig.tiny_selfplay_config(),
                orchestrator_overrides=orchestrator_overrides,
                inference=campaign_rig.inference_config(),
                async_config=bucket_loop.AsyncLoopConfig(closed_poll_s=0.05),
            )

    return campaign_rig.walled(call, wall_s, label)


def _patched(module: Any, name: str) -> Any:
    """Return `module`'s current binding of `name` (possibly already monkeypatched).

    ``bucket_loop`` imports ``build_next_book`` for patching but does not
    re-export it, so mypy refuses plain attribute access (the same helper
    ``test_bucket_pause.py`` uses for the same reason).
    """
    return getattr(module, name)


@pytest.fixture(autouse=True)
def _kill_leftover_children() -> Any:
    """Safety net: a failed assertion must not leak a child into another module."""
    yield
    campaign_rig.kill_stragglers()


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #


def test_stop_mid_run_exits_both_roles_and_resume_replays_no_row(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _plant_stop(root)

    before_shm = _shm_snapshot()
    results1 = _run_campaign(root, RUN_WALL_S, "stop").unwrap()

    assert [r.iteration for r in results1] == [0], results1
    assert read_pause(root) is None, "a STOP must leave no PAUSED"
    assert not stop_path(root).exists(), "STOP was not consumed"
    assert (root / "STOP.0.consumed").is_file()
    assert boundary_committed(root, 0)

    leftover = _wait_for_no_children(CHILD_WAIT_S)
    assert leftover == [], f"leftover komugi-* child process(es) after a STOP: {leftover}"

    survivors = _shm_survivors(before_shm)
    assert survivors == set(), f"leaked /dev/shm segment(s) after a STOP: {sorted(survivors)}"

    committed_before = campaign_rig.stamp_tree(root / "iter_0")
    assert committed_before, "bucket 0's directory has no files to compare across the resume"

    results2 = _run_campaign(root, RUN_WALL_S, "resume").unwrap()

    assert [r.iteration for r in results2] == [1, 2], results2
    assert read_pause(root) is None

    assert campaign_rig.stamp_tree(root / "iter_0") == committed_before, (
        "bucket 0's committed files changed across the STOP and the resume"
    )

    for b in range(ITERATIONS):
        ids = _game_ids_in_bucket(root, b)
        assert ids, f"bucket {b} has no rows"
        # Every row in a game shares that game's game_id (a per-game tag, not
        # a per-row one -- as in test_bucket_campaign_e2e.py), so the claim
        # is on the SET of ids: exactly QUOTA distinct games.
        distinct = set(ids)
        assert len(distinct) == QUOTA, (
            f"bucket {b} played {len(distinct)} distinct game(s), want {QUOTA}: {distinct}"
        )


def test_a_real_selfplay_death_inside_the_boundary_pauses_after_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    real_build_next_book = _patched(bucket_loop, "build_next_book")
    killed: dict[str, Any] = {}

    def build_then_kill(root_: Any, campaign: Any, g: int, **kwargs: Any) -> Any:
        """Kill self-play from inside ``build_next_book(0)``: after bucket 0's
        training, before its boundary's ``_close_iteration`` runs."""
        out = real_build_next_book(root_, campaign, g, **kwargs)
        if g == 0:
            killed["name"] = _kill_a_worker()
            killed["leftover"] = _wait_for_no_children(CHILD_WAIT_S)
        return out

    monkeypatch.setattr(bucket_loop, "build_next_book", build_then_kill)

    run = _run_campaign(root, RUN_WALL_S, "death-in-boundary", overrides={"max_shard_restarts": 0})
    assert isinstance(run.error, CampaignPaused), run
    assert killed, "the build_next_book wrapper for bucket 0 never ran"
    assert killed["leftover"] == [], (
        f"self-play fleet did not fully tear down after the kill "
        f"(max_shard_restarts=0 forbids a restart): {killed['leftover']}"
    )

    pause = read_pause(root)
    assert pause is not None
    assert pause.pause_class == CRASH_CLASS
    assert pause.tripwire == CRASH_TRIPWIRE
    assert pause.tripwire != UNFINISHED_BOUNDARY
    assert pause.detail.startswith("selfplay:"), pause.detail
    assert pause.paused_at_iteration == 0
    assert pause.written_at_step == S
    assert boundary_committed(root, 0), "the crash pause landed before boundary 0's record"

    monkeypatch.setattr(bucket_loop, "build_next_book", real_build_next_book)

    # Restart without an ACK first: the standing crash pause, never
    # UNFINISHED_BOUNDARY (the same claim U6b's fake-supervisor acceptance
    # test makes against the fake).
    refused = _run_campaign(root, RUN_WALL_S, "no-ack")
    assert isinstance(refused.error, CampaignPaused), refused
    again = read_pause(root)
    assert again is not None
    assert again.tripwire == CRASH_TRIPWIRE
    assert again.tripwire != UNFINISHED_BOUNDARY
    assert UNFINISHED_BOUNDARY not in str(refused.error)

    _ack(root, 0, CRASH_TRIPWIRE)
    resumed = _run_campaign(root, RUN_WALL_S, "acked").unwrap()

    assert [r.iteration for r in resumed] == [1, 2], resumed
    assert read_pause(root) is None
