"""N inference server shards: sticky assignment, shared drain, the stop flag.

KOM-1233 U3 (design ``docs/design/kom1233-inference-throughput.md`` section 5).
Everything here spawns real processes -- the property under test is process
supervision, not arithmetic, which is why it lives beside
``test_failures_are_loud`` and ``test_shm_run_scope`` rather than in the unit
suite.

Three things are checked that a single-shard run could never exercise:

* **sticky assignment** -- ``shard_of`` partitions the workers, and both of a
  worker's lanes always land on the same shard's server
  (``test_each_shard_server_gets_its_own_sticky_slots``);
* **the shared drain deadline** -- ``_teardown`` joins every shard server
  against ONE ``drain_timeout_s``, not one timeout per server
  (``test_drain_deadline_is_shared_across_shard_servers``);
* **the lock-free stop flag** -- a process SIGKILLed while holding what used
  to be the shared ``mp.Event``'s internal lock cannot wedge shutdown any
  more, because :class:`~komugi.selfplay.orchestrate.StopFlag` has no lock to
  hold (``test_a_killed_lock_holder_cannot_wedge_shutdown``, design review M5).

The fourth test, ``test_two_shards_write_the_rows_one_shard_writes``, is the
only one that plays real games; it is ``sandbox_unsafe`` because the maestro
gate sandbox has no CUDA and single-threaded BLAS, and two workers x two games
x two lanes of real search is slow enough there to risk the gate's own wall.
"""

from __future__ import annotations

import importlib
import json
import multiprocessing
import os
import re
import time
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import pytest
import torch

import orchestrate_rig as rig

sp = pytest.importorskip("komugi.selfplay")

if not hasattr(sp, "run_selfplay"):
    pytest.skip(
        "komugi.selfplay exports no run_selfplay yet (KOM-023)",
        allow_module_level=True,
    )

_orchestrate: ModuleType = importlib.import_module("komugi.selfplay.orchestrate")
"""The implementation module: this suite patches its process targets and
calls its private ``_launch``/``_teardown`` directly, for exactly the same
reason ``test_failures_are_loud`` patches ``serve_shard``/``worker_main`` --
``_launch`` reads both out of these globals at spawn time.
"""

if not hasattr(_orchestrate, "shard_of"):
    pytest.skip(
        "komugi.selfplay.orchestrate exports no shard_of yet (KOM-1233 U3)",
        allow_module_level=True,
    )

_RECORD_DIR_ENV: Final[str] = "KOMUGI_TEST_SHARD_RECORD_DIR"
"""Where :func:`recording_server_main` writes which slots it was handed.

A file per shard rather than a pipe or a queue: the test process reads these
back only after every child has exited, so there is no synchronisation to get
wrong, and a spawned server inherits the path through the environment exactly
like :data:`orchestrate_rig.COUNTER_ENV` does.
"""


# ---------------------------------------------------------------------------
# process targets -- module-level, because ``spawn`` pickles a process target
# by qualified name (the same rule the model factory obeys).
# ---------------------------------------------------------------------------


def recording_server_main(
    model_factory: Any, inference: Any, handles: Any, stop_event: Any
) -> None:
    """Record the slot ids this shard was handed, then wait to be stopped.

    ``serve_shard``'s signature. The slot ids -- not the model, not a real
    forward -- are the whole point of ``test_each_shard_server_gets_its_own_sticky_slots``,
    so this is the smallest stand-in that proves which worker-lanes a given
    shard's server actually received.
    """
    del model_factory, inference
    directory = os.environ[_RECORD_DIR_ENV]
    name = multiprocessing.current_process().name
    with open(
        os.path.join(directory, f"{name}.json"), "w", encoding="ascii"
    ) as handle:
        json.dump([client.worker_id for client in handles], handle)
    stop_event.wait()


def noop_worker_main(
    worker_id: Any,
    incarnation: Any,
    run_seed: Any,
    games: Any,
    shard_dir: Any,
    shm_name: Any,
    selfplay_config: Any,
    inference: Any,
    extra_lanes: Any = (),
) -> None:
    """``worker_main``'s signature; exits 0 immediately, playing nothing.

    The sticky-assignment test is about which shard a worker's slot reaches,
    never about a game -- a worker that exits instantly is the cheapest way
    to let ``run_selfplay``'s monitor loop reach "every worker exited 0"
    without paying for a real search.
    """
    del (
        worker_id,
        incarnation,
        run_seed,
        games,
        shard_dir,
        shm_name,
        selfplay_config,
        inference,
        extra_lanes,
    )


def ignoring_server_main(
    model_factory: Any, inference: Any, handles: Any, stop_event: Any
) -> None:
    """A shard server that never looks at `stop_event`, ever.

    The drain-deadline test's three stand-ins for "a server that is slow (or
    stuck) finishing its last forward": each one can only be reaped by
    SIGKILL, which is exactly what makes the SHARED deadline observable --
    three independent per-server timeouts would each burn the full wait.
    """
    del model_factory, inference, handles, stop_event
    while True:
        time.sleep(0.05)


def polling_server_main(
    model_factory: Any, inference: Any, handles: Any, stop_event: Any
) -> None:
    """A shard server that polls `stop_event.is_set()` and exits once it fires.

    Unlike :func:`ignoring_server_main`, this one DOES answer the stop signal
    -- the killed-lock-holder test is about whether the signal can still be
    *sent and observed* once a bystander process has been SIGKILLed holding
    whatever lock ``stop_event`` used to have, not about whether a wedged
    server can be killed (that is the drain test's job).
    """
    del model_factory, inference, handles
    while not stop_event.is_set():
        time.sleep(0.01)


def blocked_worker_main(
    worker_id: Any,
    incarnation: Any,
    run_seed: Any,
    games: Any,
    shard_dir: Any,
    shm_name: Any,
    selfplay_config: Any,
    inference: Any,
    extra_lanes: Any = (),
) -> None:
    """A worker that starts and then blocks forever, for ``_teardown`` to kill.

    Local copy of ``test_failures_are_loud``'s stub of the same name: these two
    process-level tests both need a worker that never exits on its own so that
    ``_teardown``'s unconditional SIGKILL-and-join is what ends it, and a
    spawned child re-imports THIS module, whose top-level guards cannot skip.
    """
    del (
        worker_id,
        incarnation,
        run_seed,
        games,
        shard_dir,
        shm_name,
        selfplay_config,
        inference,
        extra_lanes,
    )
    while True:
        time.sleep(0.05)


def _lock_holder_main(stop_event: Any, ready_path: str) -> None:
    """Acquire `stop_event`'s internal lock if it has one, then never let go.

    Reproduces the KOM-1233 design review M5 demonstration against a SHARED
    ``mp.Event``: its ``is_set()``/``set()`` take the condition's lock, so a
    process SIGKILLed while holding it wedges every reader and the
    orchestrator's own ``set()`` forever -- a POSIX semaphore a dead process
    can never release. Against :class:`~komugi.selfplay.orchestrate.StopFlag`
    there is no ``_cond`` to find, so this acquires nothing and the write
    below still happens -- which is the point: there is nothing left to hold.
    """
    cond = getattr(stop_event, "_cond", None)
    if cond is not None:
        cond.acquire()
    Path(ready_path).write_text("ready", encoding="ascii")
    while True:
        time.sleep(0.05)


# ---------------------------------------------------------------------------
# sticky assignment
# ---------------------------------------------------------------------------

_SHARD_NAME_RE: Final[re.Pattern[str]] = re.compile(r"komugi-server-(\d+)-r0")


@pytest.mark.parametrize("shards", [1, 2, 4])
def test_each_shard_server_gets_its_own_sticky_slots(
    shards: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every slot is scanned by exactly one shard, and a worker's lanes agree.

    Six workers, two lanes each -- enough for shards=4 to split them unevenly
    (2/2/1/1) without needing KOM-1233's 28-worker production scale. Each
    shard's recorded slot set must be disjoint from every other's, their union
    must be every slot, and the shard a slot landed on must be exactly
    ``shard_of(slot // lanes, shards)``.
    """
    workers, lanes = 6, 2
    record_dir = tmp_path / "records"
    record_dir.mkdir()
    root = tmp_path / "shards"
    monkeypatch.setenv(_RECORD_DIR_ENV, str(record_dir))
    monkeypatch.setattr(_orchestrate, "serve_shard", recording_server_main)
    monkeypatch.setattr(_orchestrate, "worker_main", noop_worker_main)

    summary = rig.walled_run_selfplay(
        rig.tiny_factory,
        rig.orchestrator_config(
            root, run_seed=20261233, workers=workers, games_per_worker=1
        ),
        rig.tiny_selfplay_config(workers=workers, games_in_flight=lanes),
        rig.inference_config(max_batch=1, shards=shards),
        wall_s=rig.LOUD_WALL_S,
        label=f"sticky-slots-{shards}",
    ).unwrap()
    rig.kill_stragglers()

    assert summary.restarts == 0, f"restarts={summary.restarts}, want a clean run"

    expected_names = {f"komugi-server-{k}-r0" for k in range(shards)}
    recorded = {
        path.stem: json.loads(path.read_text(encoding="ascii"))
        for path in sorted(record_dir.glob("*.json"))
    }
    assert set(recorded) == expected_names, (
        f"expected servers {sorted(expected_names)}, the run started "
        f"{sorted(recorded)}"
    )

    all_slots = sorted(slot for slots in recorded.values() for slot in slots)
    assert all_slots == list(range(workers * lanes)), (
        f"the shards' recorded slots are not a partition of every slot: "
        f"{all_slots}"
    )

    for name, slots in recorded.items():
        match = _SHARD_NAME_RE.fullmatch(name)
        assert match is not None, f"unexpected server name {name!r}"
        shard_index = int(match.group(1))
        workers_seen = {slot // lanes for slot in slots}
        expected_workers = {
            worker_id
            for worker_id in range(workers)
            if _orchestrate.shard_of(worker_id, shards) == shard_index
        }
        assert workers_seen == expected_workers, (
            f"shard {shard_index} received worker(s) {sorted(workers_seen)}, "
            f"want {sorted(expected_workers)} (shard_of(worker_id, {shards}))"
        )
        for worker_id in workers_seen:
            lane_slots = {worker_id * lanes + lane for lane in range(lanes)}
            assert lane_slots <= set(slots), (
                f"worker {worker_id}'s lanes split across shards: wanted "
                f"{sorted(lane_slots)} together on shard {shard_index}, shard "
                f"{shard_index} has {sorted(slots)}"
            )


# ---------------------------------------------------------------------------
# the shared drain deadline
# ---------------------------------------------------------------------------


def test_drain_deadline_is_shared_across_shard_servers(tmp_path: Path) -> None:
    """``_teardown`` joins every shard against ONE deadline, not one each.

    Three servers that never answer the stop signal and a two-second
    ``drain_timeout_s``: a correct implementation spends at most ~2s joining
    them (plus the SIGKILL-and-join that follows, which is near-instant
    against processes doing nothing but sleeping), well under 4s. A
    per-server timeout would spend at least 6s on the joins alone.
    """
    root = tmp_path / "shards"
    root.mkdir()
    config = _orchestrate.OrchestratorConfig(
        run_seed=1,
        workers=3,
        games_per_worker=1,
        shard_root=str(root),
        drain_timeout_s=2.0,
    )
    selfplay_cfg = rig.tiny_selfplay_config(workers=3)
    inference_cfg = rig.inference_config(max_batch=1, shards=3)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_orchestrate, "serve_shard", ignoring_server_main)
        patch.setattr(_orchestrate, "worker_main", blocked_worker_main)
        incarnation = _orchestrate._launch(
            rig.tiny_factory,
            0,
            config,
            selfplay_cfg,
            inference_cfg,
            _orchestrate.mint_run_token(),
        )

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            started = time.monotonic()
            _orchestrate._teardown(incarnation, config, drain=True)
            elapsed = time.monotonic() - started
    finally:
        rig.kill_stragglers()

    assert elapsed < 4.0, (
        f"drain + kill took {elapsed:.1f}s against a shared 2.0s deadline and "
        f"three servers that never exit on their own -- a per-server timeout "
        f"would take at least 6.0s on the joins alone"
    )
    assert any("did not exit" in str(warning.message) for warning in caught), (
        "no warning named the shard server(s) that survived the drain deadline"
    )
    assert not any(process.is_alive() for process in incarnation.children), (
        "_teardown returned with a child still alive"
    )


# ---------------------------------------------------------------------------
# the lock-free stop flag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shards", [1, 2])
def test_a_killed_lock_holder_cannot_wedge_shutdown(
    shards: int, tmp_path: Path
) -> None:
    """A SIGKILLed bystander cannot wedge shutdown: there is no lock left.

    Red on the pre-U3 base at shards=1: there, ``incarnation.stop_event`` is a
    shared ``mp.Event``, and a process SIGKILLed while holding its internal
    condition's lock wedges every reader's ``is_set()`` AND the
    orchestrator's own ``set()`` forever (design review M5's demonstration).
    This reproduces that exact shape -- a dedicated process grabs the lock if
    one exists, then is SIGKILLed holding it -- and requires
    ``_teardown(drain=True)`` to still return, inside a bounded wall, with
    every shard server exiting 0 because it genuinely saw the stop signal
    rather than being SIGKILLed itself.
    """
    root = tmp_path / "shards"
    root.mkdir()
    ready_path = tmp_path / "ready"
    config = _orchestrate.OrchestratorConfig(
        run_seed=1,
        workers=shards,
        games_per_worker=1,
        shard_root=str(root),
        drain_timeout_s=5.0,
    )
    selfplay_cfg = rig.tiny_selfplay_config(workers=shards)
    inference_cfg = rig.inference_config(max_batch=1, shards=shards)

    def body() -> list[int | None]:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_orchestrate, "serve_shard", polling_server_main)
            patch.setattr(_orchestrate, "worker_main", blocked_worker_main)
            incarnation = _orchestrate._launch(
                rig.tiny_factory,
                0,
                config,
                selfplay_cfg,
                inference_cfg,
                _orchestrate.mint_run_token(),
            )
        ctx = multiprocessing.get_context("spawn")
        holder = ctx.Process(
            target=_lock_holder_main,
            args=(incarnation.stop_event, str(ready_path)),
            name="lock-holder",
        )
        holder.start()
        try:
            deadline = time.monotonic() + 10.0
            while not ready_path.exists():
                assert (
                    time.monotonic() < deadline
                ), "the lock-holder process never signalled ready"
                time.sleep(0.02)
            holder.kill()
            holder.join(10.0)
            _orchestrate._teardown(incarnation, config, drain=True)
        finally:
            rig.kill_stragglers()
        return [server.exitcode for server in incarnation.servers]

    outcome = rig.walled(body, 60.0, label=f"killed-lock-holder-shards-{shards}")
    exitcodes = outcome.unwrap()
    assert exitcodes == [0] * shards, (
        f"shard server(s) exited {exitcodes}, want every one to exit 0: a "
        f"server that genuinely saw the stop signal exits cleanly rather than "
        f"being SIGKILLed"
    )


# ---------------------------------------------------------------------------
# row identity across shard counts (sandbox_unsafe: real games, slow in the
# gate sandbox's single-threaded BLAS)
# ---------------------------------------------------------------------------


def _rows_by_game_id(summary: Any) -> dict[int, list[dict[str, torch.Tensor]]]:
    """``game_id -> rows in ply order``, merged over every lane of a run."""
    merged: dict[int, list[dict[str, torch.Tensor]]] = {}
    for directory in rig.summary_dirs(summary):
        for row in rig.read_rows(directory):
            game = rig.as_int(row, "game_id")
            merged.setdefault(game, []).append(row)
    for rows in merged.values():
        rows.sort(key=lambda row: rig.as_int(row, "ply"))
    return merged


@pytest.mark.sandbox_unsafe
def test_two_shards_write_the_rows_one_shard_writes(tmp_path: Path) -> None:
    """``TinyNet``: sharding changes nothing about what a row says.

    :class:`orchestrate_rig.TinyNet` is elementwise and reduces only within a
    row, so a row's bytes cannot depend on its co-riders, its batch position,
    or which shard's CPU-eager process computed it -- the one claim this
    suite can make on the CPU it runs on (design section 7: the CPU EAGER
    path is not bitwise-stable across composition for a real convolutional
    net, but it is for an elementwise one). shards=1 and shards=2 must
    therefore write byte-identical rows for the same (run_seed, workers,
    games_per_worker, games_in_flight).
    """
    workers, games_per_worker, lanes = 2, 2, 2
    run_seed = 1233020

    def _run(shards: int, label: str) -> dict[int, list[dict[str, torch.Tensor]]]:
        root = tmp_path / label / "shards"
        summary = rig.walled_run_selfplay(
            rig.tiny_factory,
            rig.orchestrator_config(
                root,
                run_seed=run_seed,
                workers=workers,
                games_per_worker=games_per_worker,
            ),
            rig.tiny_selfplay_config(workers=workers, games_in_flight=lanes),
            rig.inference_config(max_batch=workers * lanes, shards=shards),
            wall_s=rig.E2E_WALL_S,
            label=label,
        ).unwrap()
        assert summary.restarts == 0, f"{label}: restarts={summary.restarts}"
        rows = _rows_by_game_id(summary)
        rig.kill_stragglers()
        return rows

    one = _run(1, "two-shards-s1")
    two = _run(2, "two-shards-s2")

    assert set(one) == set(two), (
        f"shards=1 wrote game_id(s) {sorted(one)}, shards=2 wrote "
        f"{sorted(two)}: sharding must not change which games were played"
    )
    for game, rows_one in one.items():
        rows_two = two[game]
        assert len(rows_one) == len(rows_two), (
            f"game {game}: shards=1 wrote {len(rows_one)} rows, shards=2 "
            f"wrote {len(rows_two)}"
        )
        for row_one, row_two in zip(rows_one, rows_two):
            for name in sp.SCHEMA.names:
                assert torch.equal(row_one[name], row_two[name]), (
                    f"game {game}: field {name!r} differs between shards=1 "
                    f"and shards=2"
                )
