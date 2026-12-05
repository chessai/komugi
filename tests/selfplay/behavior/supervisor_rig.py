"""Shared rig for the KOM-1240 U2b ``SelfPlaySupervisor`` behaviour suite.

Everything here is a module-level stand-in for a real worker/server
(design D2/F18: a spawned ``target`` is pickled by qualified name, so a
closure or a lambda cannot cross the process boundary). The supervisor itself
is real production code (``komugi.selfplay.orchestrate.SelfPlaySupervisor``);
only ``worker_main`` and ``serve_shard`` are stubbed, the same way
``test_multi_shard.py`` stubs them for its own process-level tests.

``bucket_stub_worker_main`` implements the U1a protocol a real bucket lane
follows (heartbeat, wait for the gate, write `games` rows through
``ShardWriter``, write the done marker, honour `stop`) without touching a
model or a search: it writes schema-shaped ZERO rows, tagged with
``game_id(worker_id, incarnation, game_index)`` on each one, which is all the
supervisor-level tests need to tell rows apart. It supports exactly ONE lane
per worker (``games_in_flight=1``) -- the lane-threading machinery itself is
U1's job and is already pinned by ``test_bucket_lane_unit.py`` and
``test_bucket_worker_process.py``; U2b's tests are about the supervisor, so
every test in this suite uses a single lane per worker.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from pathlib import Path
from typing import Any, Final

import torch

from komugi.engine.action_encoding import ACTION_SIZE
from komugi.engine.observation import observation_size
from komugi.selfplay.asyncloop import (
    BucketPlan,
    LaneDone,
    bucket_shard_root,
    lane_done_path,
    lane_heartbeat_file,
    read_bucket_spec,
    touch_heartbeat,
    write_lane_done,
)
from komugi.selfplay.records import SCHEMA
from komugi.selfplay.worker import game_id
from komugi.train.shards import ShardWriter

IN_PLANES, BOARD_H, BOARD_W = observation_size()
NUM_ACTIONS: Final[int] = ACTION_SIZE

ROW_DELAY_ENV: Final[str] = "KOMUGI_TEST_SUPERVISOR_ROW_DELAY_S"
"""Per-row delay override (seconds), read once per worker process.

Gives a test a wider "mid-bucket" window to SIGKILL into, or to snapshot a
bucket's partial shard bytes before it finishes, without slowing down every
other test in this suite. Unset means :data:`_DEFAULT_ROW_DELAY_S`.
"""

_DEFAULT_ROW_DELAY_S: Final[float] = 0.03

SLOW_WORKER_ENV: Final[str] = "KOMUGI_TEST_SUPERVISOR_SLOW_WORKER"
"""Worker id (as a string) that plays its rows much more slowly than its
siblings, or unset for none.

Deterministically keeps one worker "mid-bucket" while a sibling finishes --
leaving which worker finishes first to OS scheduling jitter (both at the same
per-row delay) is not reliable enough for a SIGKILL test to target the right
one.
"""

_SLOW_ROW_DELAY_S: Final[float] = 0.3

FREEZE_WORKER_ENV: Final[str] = "KOMUGI_TEST_SUPERVISOR_FREEZE_WORKER"
"""Worker id (as a string) that should freeze mid-bucket, or unset for none.

Read once per bucket's first row by :func:`bucket_stub_worker_main`. Children
inherit the parent's environment at spawn, so a test sets this before calling
``SelfPlaySupervisor.start()`` and every incarnation's worker reads the same
value.
"""

SERVER_RECORD_DIR_ENV: Final[str] = "KOMUGI_TEST_SUPERVISOR_SERVER_RECORD_DIR"
"""Directory :func:`recording_stub_server` writes one JSON file per process into."""


def stub_factory() -> Any:
    """Module-level model factory stand-in -- the stub server never calls it."""
    raise AssertionError(
        "recording_stub_server never calls model_factory; something routed a "
        "real serve_shard into this suite"
    )


def tiny_selfplay_fields(workers: int = 1, **overrides: Any) -> dict[str, Any]:
    """``SelfPlayConfig`` field dict at this suite's tiny, CPU-cheap budgets."""
    fields: dict[str, Any] = {
        "workers": workers,
        "process_batch_size": 1,
        "gumbel_m_full": 2,
        "gumbel_n_full": 2,
        "gumbel_m_fast": 2,
        "gumbel_n_fast": 2,
        "prob_fast": 0.5,
        "draw_score": 0.2,
    }
    fields.update(overrides)
    return fields


def tiny_inference_fields(**overrides: Any) -> dict[str, Any]:
    """``InferenceConfig`` field dict at the engine's real shapes."""
    fields: dict[str, Any] = {
        "in_planes": IN_PLANES,
        "num_actions": NUM_ACTIONS,
    }
    fields.update(overrides)
    return fields


def blank_row() -> dict[str, torch.Tensor]:
    """Return a schema-shaped sample of zeros (the pattern test_worker_unit.py
    calls ``_blank_sample``): the content of every field is irrelevant to this
    suite except ``game_id``, which every caller overwrites.
    """
    return {
        field.name: torch.zeros(field.shape, dtype=field.torch_dtype)
        for field in SCHEMA.fields
    }


def _wait_for_gate(
    plan: BucketPlan, bucket: int, stop: Any, heartbeat: Path
) -> bool:
    """Park at bucket `bucket`'s gate, touching `heartbeat`, until it opens or
    `stop` fires. Returns whether the gate opened (``False`` means stopped
    while parked, and the caller must not open the bucket).
    """
    while True:
        if read_bucket_spec(plan.root, bucket) is not None:
            return True
        if stop.is_set():
            return False
        touch_heartbeat(heartbeat)
        time.sleep(plan.gate_poll_s)


def bucket_stub_worker_main(
    worker_id: int,
    incarnation: int,
    run_seed: int,
    games: int,
    shard_dir: str,
    shm_name: str,
    selfplay_config: Any,
    inference: Any,
    extra_lanes: tuple[Any, ...] = (),
    *,
    bucket_plan: BucketPlan | None = None,
    stop: Any = None,
) -> None:
    """``worker_main``'s signature, bucket-mode only, one lane, no model.

    Each bucket in ``[bucket_plan.start_bucket, bucket_plan.end_bucket)``:
    skip it if this worker's lane already has a done marker (a restarted
    incarnation replaying past an already-finished lane, KOM-1240 U1 contract
    §2.1); otherwise park at the gate, then write `games` rows (one per
    ``ShardWriter.append``+``flush``, so each is immediately sealed and
    durable for the "old shard bytes" resume test to snapshot) tagged with
    ``game_id(worker_id, incarnation, game_index)``, touching the heartbeat
    after every row, then write the done marker.

    If :data:`FREEZE_WORKER_ENV` names this worker, it freezes after its
    first row of whichever bucket it is in: no more heartbeats, no more
    progress, and `stop` is never checked again -- a deliberate simulation of
    a wedge that only SIGKILL (inside ``_teardown``) can end, for the
    "a lane that stops beating mid-bucket" test.
    """
    del run_seed, shm_name, selfplay_config, inference
    if bucket_plan is None or stop is None:
        raise ValueError(
            "bucket_stub_worker_main requires bucket_plan and stop together"
        )
    if extra_lanes:
        raise ValueError(
            "bucket_stub_worker_main supports only games_in_flight=1"
        )
    lane = 0
    leaf = Path(shard_dir).name
    heartbeat = lane_heartbeat_file(bucket_plan.heartbeat_root, worker_id, lane)
    touch_heartbeat(heartbeat)
    freeze_worker = os.environ.get(FREEZE_WORKER_ENV)
    row_delay_s = float(os.environ.get(ROW_DELAY_ENV, str(_DEFAULT_ROW_DELAY_S)))
    if os.environ.get(SLOW_WORKER_ENV) == str(worker_id):
        row_delay_s = _SLOW_ROW_DELAY_S

    b = bucket_plan.start_bucket
    while b < bucket_plan.end_bucket:
        if lane_done_path(bucket_plan.root, b, worker_id, lane).exists():
            b += 1
            continue
        if not _wait_for_gate(bucket_plan, b, stop, heartbeat):
            return
        opened_at = time.time()
        writer = ShardWriter(str(bucket_shard_root(bucket_plan.root, b) / leaf), SCHEMA)
        starts: list[float] = []
        stopped = False
        try:
            for idx in range(games):
                if stop.is_set():
                    stopped = True
                    break
                starts.append(time.time())
                row = blank_row()
                row["game_id"] = torch.tensor(
                    game_id(worker_id, incarnation, idx), dtype=torch.int64
                )
                writer.append(row)
                writer.flush()
                touch_heartbeat(heartbeat)
                time.sleep(row_delay_s)
                if idx == 0 and freeze_worker == str(worker_id):
                    while True:
                        time.sleep(0.1)
        finally:
            writer.close()
        if stopped:
            return
        write_lane_done(
            bucket_plan.root,
            LaneDone(
                bucket=b,
                worker_id=worker_id,
                lane=lane,
                incarnation=incarnation,
                games=games,
                rows=games,
                pid=os.getpid(),
                opened_at=opened_at,
                finished_at=time.time(),
                game_starts=tuple(starts),
            ),
        )
        b += 1


def always_failing_worker_main(
    worker_id: int,
    incarnation: int,
    run_seed: int,
    games: int,
    shard_dir: str,
    shm_name: str,
    selfplay_config: Any,
    inference: Any,
    extra_lanes: tuple[Any, ...] = (),
    *,
    bucket_plan: BucketPlan | None = None,
    stop: Any = None,
) -> None:
    """A worker that touches its heartbeat once, then exits nonzero.

    For the restart-budget-exhaustion test: the server stays healthy
    (``recording_stub_server``), but every incarnation's worker fails
    immediately, forcing a restart every time until the budget runs out.
    """
    del run_seed, games, shm_name, selfplay_config, inference, extra_lanes
    if bucket_plan is None or stop is None:
        raise ValueError("always_failing_worker_main requires bucket_plan and stop")
    touch_heartbeat(lane_heartbeat_file(bucket_plan.heartbeat_root, worker_id, 0))
    raise RuntimeError(
        f"always_failing_worker_main: simulated failure for worker {worker_id} "
        f"incarnation {incarnation} (KOM-1240 U2b restart-budget test)"
    )


def recording_stub_server(
    model_factory: Any, inference: Any, handles: Any, stop_event: Any, *, swap: Any = None
) -> None:
    """``serve_shard``'s signature; records its slots and `swap` kwarg, then parks.

    If :data:`SERVER_RECORD_DIR_ENV` is set, writes
    ``<dir>/<process name>.json`` with the slot ids this shard was handed and,
    when `swap` is given, the cell's `count` and the shard index at the moment
    this process started -- exactly what the publish-survives-a-restart test
    needs to prove the SAME cell reached the restarted server.
    """
    del model_factory, inference
    directory = os.environ.get(SERVER_RECORD_DIR_ENV)
    if directory:
        name = multiprocessing.current_process().name
        payload: dict[str, Any] = {
            "handles": [handle.worker_id for handle in handles],
            "swap_cell_count": swap.cell.count if swap is not None else None,
            "swap_shard_index": swap.shard_index if swap is not None else None,
        }
        with open(os.path.join(directory, f"{name}.json"), "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
    while not stop_event.is_set():
        time.sleep(0.02)


def find_child(name_prefix: str) -> Any:
    """Return the live child process (``multiprocessing.active_children()``)
    whose name starts with `name_prefix`, or ``None``.
    """
    for proc in multiprocessing.active_children():
        if proc.name.startswith(name_prefix):
            return proc
    return None


def wait_until(predicate: Any, timeout_s: float, interval_s: float = 0.05) -> bool:
    """Poll `predicate` (a zero-arg callable) until it is true or `timeout_s`
    elapses. Returns whether it became true.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())
