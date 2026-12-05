"""Process-level test for the per-lane bucket loop (KOM-1240 U1, contract §2.4).

A single spawned ``worker_main`` call, wired exactly the way U2's ``_launch``
will wire it (:func:`komugi.selfplay.orchestrate._launch`, the
``games_in_flight > 1`` branch): two real ``SharedMemory`` segments, a real
spawned ``serve_shard`` behind them, and ``bucket_plan``/``stop`` in place of
a positional ``run_seed``. Everything in ``test_bucket_lane_unit.py`` proves
the bucket loop's *logic* in one process with a stub client; this module
proves the *interface* -- that a process boundary, a real doorbell segment
and a real (toy) net do not change any of it.

``StopFlag`` (not a bare ``Event``) is the stop channel here on purpose: it
is the one U2 will actually pass (contract §2.1), and it is picklable across
the spawn boundary the way a plain ``threading.Event`` is not.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any

import pytest

import worker_rig as rig

from komugi.selfplay.asyncloop import (
    BucketPlan,
    BucketSpec,
    bucket_shard_root,
    read_lane_dones,
    write_bucket_spec,
)
from komugi.selfplay.inference import SlotHandle, create_slots, serve_shard
from komugi.selfplay.orchestrate import StopFlag, lane_game_budget
from komugi.selfplay.records import SCHEMA
from komugi.selfplay.worker import LaneSpec, lane_slot_id, worker_main
from komugi.train.shards import ShardReader

_WORKER_ID = 0
_GAMES_IN_FLIGHT = 2
_GAMES_PER_WORKER = 3
"""Odd over 2 lanes on purpose, same reason ``test_interleaved.py`` picks it:
a lane that can only split an even budget fails here rather than in
production. ``lane_game_budget`` gives lane 0 two games, lane 1 one."""

_GATE_POLL_S = 0.2
_PARK_WALL_S = 60.0
_STOP_WALL_S = 30.0
"""The contract's own bound: "exits 0 within 30 s" of the stop signal."""


@contextlib.contextmanager
def _segment(config: Any) -> Iterator[str]:
    """Create one slot segment as the orchestrator does, and unlink it after.

    Copied from ``test_worker_main_process.py``'s own helper rather than
    imported: it is a small, test-local contextmanager and that module is not
    on this ticket's allowlist.
    """
    created = create_slots(config)
    name = str(created.shm.name)
    created.close()
    try:
        yield name
    finally:
        try:
            leftover = SharedMemory(name=name)
        except FileNotFoundError:
            return
        leftover.close()
        leftover.unlink()


def _wait_for(predicate: Any, wall_s: float, message: str) -> None:
    """Poll `predicate` every :data:`rig.POLL_S` until true or `wall_s` elapses."""
    deadline = time.monotonic() + wall_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(rig.POLL_S)
    pytest.fail(message)


def _leaf_rows(directory: Path) -> list[dict[str, Any]]:
    """Every schema-validated row under one lane-bucket shard directory."""
    reader = ShardReader(directory, schema=SCHEMA)
    assert not reader.skipped, (
        f"{directory} has unreadable shards: "
        f"{[(s.path.name, s.reason) for s in reader.skipped]}"
    )
    rows = list(reader)
    for row in rows:
        SCHEMA.validate(row)
    return rows


def test_one_process_plays_three_buckets_and_stops_cleanly(tmp_path: Path) -> None:
    """One spawned worker plays g, g+1, g+2, then parks on g+3 and stops at 0.

    Setup mirrors the contract's §2.4 behaviour spec: a real ``serve_shard``
    behind a module-level stub factory, one spawned ``worker_main`` at
    ``games_in_flight=2``/``games_per_worker=3``, with ``bucket.json`` for g
    and g+1 written up front and g+2 written only after the worker parks
    (proving the gate, not just that the files happened to exist already).
    """
    config = rig.inference_config(request_timeout_s=60.0)
    selfplay_config = rig.tiny_selfplay_config(games_in_flight=_GAMES_IN_FLIGHT)
    root = tmp_path / "root"
    heartbeat_root = tmp_path / "hb"
    g = 0

    write_bucket_spec(
        str(root), BucketSpec(bucket=g, run_seed=9001, book_path="", book_fraction=0.0)
    )
    write_bucket_spec(
        str(root),
        BucketSpec(bucket=g + 1, run_seed=9002, book_path="", book_fraction=0.0),
    )
    # end_bucket is one past g+2 on purpose: once g+2 closes the worker must
    # be found parked at g+3's gate, which is never written, so the only way
    # out is the stop signal below.
    plan = BucketPlan(
        root=str(root),
        start_bucket=g,
        end_bucket=g + 4,
        heartbeat_root=str(heartbeat_root),
        gate_poll_s=_GATE_POLL_S,
    )

    with contextlib.ExitStack() as stack:
        shm0 = stack.enter_context(_segment(config))
        shm1 = stack.enter_context(_segment(config))
        handles = [
            SlotHandle(
                shm_name=shm0,
                worker_id=lane_slot_id(_WORKER_ID, _GAMES_IN_FLIGHT, 0),
            ),
            SlotHandle(
                shm_name=shm1,
                worker_id=lane_slot_id(_WORKER_ID, _GAMES_IN_FLIGHT, 1),
            ),
        ]
        stop_event = rig.CTX.Event()
        server = rig.spawn(
            serve_shard,
            rig.tiny_factory,
            config,
            handles,
            stop_event,
            name="shard-server",
        )
        stop = StopFlag(rig.CTX)
        extra_lanes = (
            LaneSpec(
                lane=1,
                slot_id=lane_slot_id(_WORKER_ID, _GAMES_IN_FLIGHT, 1),
                shm_name=shm1,
                shard_dir=str(tmp_path / "placeholder" / "worker_0_l1"),
                games=lane_game_budget(_GAMES_PER_WORKER, _GAMES_IN_FLIGHT, 1),
            ),
        )
        worker = rig.CTX.Process(
            target=worker_main,
            args=(
                _WORKER_ID,
                0,
                999999,  # run_seed: unused in bucket mode (contract §2.1)
                lane_game_budget(_GAMES_PER_WORKER, _GAMES_IN_FLIGHT, 0),
                str(tmp_path / "placeholder" / "worker_0"),
                shm0,
                selfplay_config,
                config,
                extra_lanes,
            ),
            kwargs={"bucket_plan": plan, "stop": stop},
            name="bucket-worker",
        )
        worker.start()
        try:
            _wait_for(
                lambda: bool(read_lane_dones(str(root), g + 1))
                and len(read_lane_dones(str(root), g + 1)) == _GAMES_IN_FLIGHT,
                _PARK_WALL_S,
                "bucket g+1 never closed (both lanes done)",
            )
            write_bucket_spec(
                str(root),
                BucketSpec(bucket=g + 2, run_seed=9003, book_path="", book_fraction=0.0),
            )
            _wait_for(
                lambda: bool(read_lane_dones(str(root), g + 2))
                and len(read_lane_dones(str(root), g + 2)) == _GAMES_IN_FLIGHT,
                _PARK_WALL_S,
                "bucket g+2 never closed (both lanes done)",
            )
            # The worker is now parked at g+3's gate, which nobody ever
            # writes. Only the stop signal can get it out.
            stop.set()
            worker_failures = rig.join_all([worker], _STOP_WALL_S)
        finally:
            stop_event.set()
            server_failures = rig.join_all([server], rig.JOIN_GRACE_S * 3)

    assert not worker_failures, (
        f"the worker was still alive at the {_STOP_WALL_S}s stop wall: "
        f"{worker_failures}"
    )
    assert worker.exitcode == 0, (
        f"worker_main exited {worker.exitcode} after a clean stop; a lane "
        f"parked at a gate that never opened must exit 0, not time out or crash"
    )
    assert not server_failures, f"server: {server_failures}"
    assert server.exitcode in (0, None), f"server exited {server.exitcode}"

    leaves = ("worker_0", "worker_0_l1")
    pids: set[int] = set()
    for b in (g, g + 1, g + 2):
        dones = read_lane_dones(str(root), b)
        assert len(dones) == _GAMES_IN_FLIGHT, (
            f"bucket {b} has {len(dones)} done marker(s), want {_GAMES_IN_FLIGHT} "
            f"(one per lane)"
        )
        pids.update(d.pid for d in dones)
        bucket_game_ids: set[int] = set()
        for leaf in leaves:
            directory = bucket_shard_root(str(root), b) / leaf
            rows = _leaf_rows(directory)
            assert rows, f"{directory} wrote no rows"
            bucket_game_ids.update(int(row["game_id"]) for row in rows)
        # 2 lanes x their own games (2 + 1 = 3) is the bucket's whole budget;
        # the ids must stay unique across BOTH lanes, not just within one.
        assert len(bucket_game_ids) == _GAMES_PER_WORKER, (
            f"bucket {b} produced {len(bucket_game_ids)} distinct game_id(s), "
            f"want {_GAMES_PER_WORKER}: a lane replayed another lane's (or "
            f"another bucket's) games"
        )

    assert pids == {worker.pid}, (
        f"done markers across g, g+1, g+2 carry pids {sorted(pids)}; want "
        f"exactly one -- the same spawned worker process played all three "
        f"buckets without a respawn"
    )
