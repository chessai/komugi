"""Unit tests for the per-lane bucket loop (KOM-1240 U1, contract §2.4).

Everything here runs in one process, through :func:`worker_main`'s
``bucket_plan``/``stop`` path (and occasionally its helpers directly), with a
real, shortened engine and a deterministic stub evaluator -- the same recipe
``test_worker_unit.py`` uses for its one-real-game tests. Nothing here spawns
a process; the process-level claim (a *spawned* worker crossing three
buckets under a real ``serve_shard``) belongs to
``test_bucket_worker_process.py``.

Two details the contract leaves open, resolved the simplest way:

- ``_lane_client`` is monkeypatched to return the stub evaluator *itself* as
  the lane's "client" (with a no-op ``close()``), rather than wrapping a real
  :class:`~komugi.selfplay.inference.InProcessEvaluator` around a torch
  module -- nothing below exercises ``max_wave > 1`` or a real forward, so a
  module and a device would only add setup cost.
- A :class:`~komugi.selfplay.asyncloop.StopSignal` test double is either a
  bare ``threading.Event`` (it already satisfies the Protocol: ``is_set()``)
  for the "never"/"eventually, from another thread" cases, or
  ``_StopAfterCalls`` for the one case that needs a *deterministic* mid-game
  stop rather than a timing race.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.config import SelfPlayConfig
from komugi.engine.game import Game
from komugi.selfplay import worker as worker_module
from komugi.selfplay.asyncloop import (
    BucketPlan,
    BucketSpec,
    LaneDone,
    bucket_shard_root,
    lane_heartbeat_file,
    read_lane_dones,
    write_bucket_spec,
    write_lane_done,
)
from komugi.selfplay.inference import InferenceConfig, NetEval
from komugi.selfplay.records import SCHEMA, num_actions
from komugi.selfplay.worker import (
    LaneSpec,
    SelfPlayWorker,
    WorkerConfig,
    lane_game_index_base,
    worker_main,
)
from komugi.train.shards import ShardReader, ShardWriter

_SHORT_GAME_PLIES: Final[int] = 6
"""Turn cap for the in-test engine subclass -- a whole game in a few plies.

Mirrors ``test_worker_unit.py``'s ``_ShortGame``: the worker has no ply cap
of its own (design D6/F15), so the test shortens the engine instead.
"""


class _ShortGame(Game):
    """The real engine, adjudicating a draw after :data:`_SHORT_GAME_PLIES`."""

    @staticmethod
    def max_turns() -> int:
        """Return the shortened turn cap."""
        return _SHORT_GAME_PLIES


class _StubEvaluator:
    """A deterministic :class:`~komugi.selfplay.inference.BatchEvaluator`.

    Uniform policy logits and a fixed win/draw/loss vector, exactly
    ``test_worker_unit.py``'s stub -- deterministic to the bit, which is what
    the sync-vs-bucket replay test needs. ``close()`` is a no-op so this can
    stand in directly for the client :func:`worker_module._lane_client`
    would otherwise build.
    """

    def __init__(
        self,
        actions: int,
        wdl: tuple[float, float, float] = (0.4, 0.2, 0.4),
        logit: float = 0.0,
    ) -> None:
        self.actions = actions
        self.wdl = wdl
        self.logit = logit
        self.calls = 0

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        """Return one evaluation per row of `obs`."""
        rows = int(obs.shape[0])
        self.calls += 1
        return NetEval(
            policy_logits=np.full((rows, self.actions), self.logit, dtype=np.float32),
            wdl=np.tile(np.asarray(self.wdl, dtype=np.float32), (rows, 1)),
            moves_left=np.zeros(rows, dtype=np.float32),
        )

    def close(self) -> None:
        """Nothing is attached; nothing to detach."""


class _FakeBook:
    """A book whose only property under test is its length.

    ``1``, not ``0``: :func:`~komugi.selfplay.book.select_book_entry` refuses
    an empty book outright (an empty book is not the same claim as "no
    book"), even though every test using this stub books at
    ``book_fraction=0.0`` and so never actually draws an entry.
    """

    def __len__(self) -> int:
        """Return 1 -- never indexed into, since every caller books at 0.0."""
        return 1


class _StopAfterCalls:
    """A :class:`~StopSignal` that fires on its ``n``-th call, deterministically.

    Used for the one test that needs a stop to land *mid-game* rather than
    racing a timer against the search: the first ``calls_before_stop`` calls
    return ``False`` (so at least one ply is searched and played), and every
    call after that returns ``True``.
    """

    def __init__(self, calls_before_stop: int) -> None:
        self._remaining = calls_before_stop

    def is_set(self) -> bool:
        """Return whether stop has "fired" yet, counting down to it."""
        if self._remaining <= 0:
            return True
        self._remaining -= 1
        return False


def _selfplay_config(games_in_flight: int = 1) -> SelfPlayConfig:
    """A two-simulation config: the loop's structure without its cost."""
    return SelfPlayConfig(
        workers=1,
        process_batch_size=1,
        gumbel_m_full=2,
        gumbel_n_full=2,
        gumbel_m_fast=2,
        gumbel_n_fast=2,
        prob_fast=0.0,
        draw_score=0.2,
        games_in_flight=games_in_flight,
    )


def _inference_config() -> InferenceConfig:
    """A seam config at ``max_wave=1`` -- no wave evaluator is built."""
    return InferenceConfig(
        in_planes=Game.observation_size()[0],
        num_actions=num_actions(),
        max_batch=8,
        max_wave=1,
    )


def _patch_lane_client(monkeypatch: pytest.MonkeyPatch) -> dict[int, _StubEvaluator]:
    """Make every lane's ``_lane_client`` call return its own stub evaluator.

    Returns the dict the stubs land in, keyed by lane, so a test can inspect
    a particular lane's ``calls`` after the run.
    """
    made: dict[int, _StubEvaluator] = {}

    def fake_lane_client(
        spec: LaneSpec, selfplay: SelfPlayConfig, inference: InferenceConfig
    ) -> _StubEvaluator:
        stub = _StubEvaluator(num_actions())
        made[spec.lane] = stub
        return stub

    monkeypatch.setattr(worker_module, "_lane_client", fake_lane_client)
    return made


def _placeholder_shard_dir(tmp_path: Path, leaf: str) -> str:
    """Return a path whose ``.name`` is `leaf` -- never read from, never written to.

    ``worker_main``'s ``shard_dir`` argument is only ever used, in bucket
    mode, to name the leaf directory each bucket's own shard root gets
    (contract §2.1's ``leaf = Path(spec.shard_dir).name``); the path itself
    need not exist.
    """
    return str(tmp_path / "placeholder" / leaf)


def _read_rows(directory: Path) -> list[dict[str, torch.Tensor]]:
    """Return every row `directory` holds, via a fresh :class:`ShardReader`."""
    reader = ShardReader(directory, schema=SCHEMA)
    assert reader.skipped == ()
    return list(reader)


# --------------------------------------------------------------------------
# 1. One lane, two buckets, one call
# --------------------------------------------------------------------------


def test_one_lane_plays_bucket_g_then_g_plus_1_in_one_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single ``worker_main`` call plays bucket g, then g+1, no respawn."""
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    _patch_lane_client(monkeypatch)
    root = tmp_path / "root"
    g = 5
    write_bucket_spec(
        str(root), BucketSpec(bucket=g, run_seed=1, book_path="", book_fraction=0.0)
    )
    write_bucket_spec(
        str(root),
        BucketSpec(bucket=g + 1, run_seed=2, book_path="", book_fraction=0.0),
    )
    plan = BucketPlan(
        root=str(root),
        start_bucket=g,
        end_bucket=g + 2,
        heartbeat_root=str(tmp_path / "hb"),
        gate_poll_s=0.02,
    )
    stop = threading.Event()
    worker_main(
        0,
        3,
        999,
        2,
        _placeholder_shard_dir(tmp_path, "worker_0"),
        "shm-0",
        _selfplay_config(),
        _inference_config(),
        (),
        bucket_plan=plan,
        stop=stop,
    )
    for b in (g, g + 1):
        shard_dir = bucket_shard_root(str(root), b) / "worker_0"
        assert shard_dir.is_dir()
        assert len(_read_rows(shard_dir)) > 0, f"bucket {b} wrote no rows"
    dones = [read_lane_dones(str(root), b)[0] for b in (g, g + 1)]
    assert {d.pid for d in dones} == {os.getpid()}
    assert all(d.incarnation == 3 for d in dones)
    assert all(d.worker_id == 0 and d.lane == 0 for d in dones)


# --------------------------------------------------------------------------
# 2. Bucket rows equal a sync run of the same seed
# --------------------------------------------------------------------------


def test_bucket_rows_equal_a_sync_worker_run_for_the_same_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One bucket's rows equal plain :meth:`SelfPlayWorker.run`'s, seed for seed.

    ``worker_main``'s own positional ``run_seed`` (123456 below) is
    deliberately NOT the bucket's seed: contract §2.1 says it is unused in
    bucket mode, and this is the test that would fail if that stopped being
    true.
    """
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    bucket_run_seed = 2026
    monkeypatch.setattr(
        worker_module,
        "_lane_client",
        lambda spec, selfplay, inference: _StubEvaluator(num_actions()),
    )
    root = tmp_path / "root"
    g = 0
    write_bucket_spec(
        str(root),
        BucketSpec(
            bucket=g, run_seed=bucket_run_seed, book_path="", book_fraction=0.0
        ),
    )
    plan = BucketPlan(
        root=str(root),
        start_bucket=g,
        end_bucket=g + 1,
        heartbeat_root=str(tmp_path / "hb"),
        gate_poll_s=0.02,
    )
    stop = threading.Event()
    worker_main(
        0,
        0,
        123456,
        3,
        _placeholder_shard_dir(tmp_path, "worker_0"),
        "shm-0",
        _selfplay_config(),
        _inference_config(),
        (),
        bucket_plan=plan,
        stop=stop,
    )
    bucket_rows = _read_rows(bucket_shard_root(str(root), g) / "worker_0")

    sync_dir = tmp_path / "sync"
    writer = ShardWriter(sync_dir, SCHEMA)
    SelfPlayWorker(
        _StubEvaluator(num_actions()),
        _selfplay_config(),
        WorkerConfig(
            worker_id=0,
            incarnation=0,
            run_seed=bucket_run_seed,
            games=3,
            shard_dir=str(sync_dir),
        ),
        writer,
    ).run()
    writer.close()
    sync_rows = _read_rows(sync_dir)

    assert len(bucket_rows) == len(sync_rows) > 0
    for bucket_row, sync_row in zip(bucket_rows, sync_rows):
        for name in SCHEMA.names:
            assert torch.equal(bucket_row[name], sync_row[name]), name
    # 3 games, each contributing several rows that all share their own
    # game's id -- unique *per game*, not per row.
    game_ids = {int(row["game_id"]) for row in bucket_rows}
    assert len(game_ids) == 3


# --------------------------------------------------------------------------
# 3. Each bucket loads its own book once
# --------------------------------------------------------------------------


def test_each_bucket_loads_its_own_book_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``load_book`` is called once per booked bucket, never for a bookless one."""
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    _patch_lane_client(monkeypatch)
    calls: list[str] = []

    def fake_load_book(path: str) -> _FakeBook:
        calls.append(path)
        return _FakeBook()

    monkeypatch.setattr(worker_module, "load_book", fake_load_book)
    root = tmp_path / "root"
    g = 0
    write_bucket_spec(
        str(root),
        BucketSpec(bucket=g, run_seed=1, book_path="book_g.json", book_fraction=0.0),
    )
    write_bucket_spec(
        str(root),
        BucketSpec(
            bucket=g + 1, run_seed=2, book_path="book_g1.json", book_fraction=0.0
        ),
    )
    write_bucket_spec(
        str(root),
        BucketSpec(bucket=g + 2, run_seed=3, book_path="", book_fraction=0.0),
    )
    plan = BucketPlan(
        root=str(root),
        start_bucket=g,
        end_bucket=g + 3,
        heartbeat_root=str(tmp_path / "hb"),
        gate_poll_s=0.02,
    )
    stop = threading.Event()
    worker_main(
        0,
        0,
        999,
        1,
        _placeholder_shard_dir(tmp_path, "worker_0"),
        "shm-0",
        _selfplay_config(),
        _inference_config(),
        (),
        bucket_plan=plan,
        stop=stop,
    )
    assert calls == ["book_g.json", "book_g1.json"]


# --------------------------------------------------------------------------
# 4. The gate holds the lane until the spec exists
# --------------------------------------------------------------------------


def test_the_gate_holds_the_lane_until_the_spec_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No shard appears while parked; the heartbeat still advances; then it opens."""
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    _patch_lane_client(monkeypatch)
    root = tmp_path / "root"
    g = 0
    heartbeat_root = tmp_path / "hb"
    plan = BucketPlan(
        root=str(root),
        start_bucket=g,
        end_bucket=g + 1,
        heartbeat_root=str(heartbeat_root),
        gate_poll_s=0.02,
    )
    stop = threading.Event()
    thread = threading.Thread(
        target=worker_main,
        args=(
            0,
            0,
            999,
            1,
            _placeholder_shard_dir(tmp_path, "worker_0"),
            "shm-0",
            _selfplay_config(),
            _inference_config(),
            (),
        ),
        kwargs={"bucket_plan": plan, "stop": stop},
    )
    thread.start()
    try:
        heartbeat = lane_heartbeat_file(str(heartbeat_root), 0, 0)
        deadline = time.time() + 5.0
        while not heartbeat.is_file() and time.time() < deadline:
            time.sleep(0.01)
        assert heartbeat.is_file(), "the lane never touched its heartbeat"
        first_mtime = heartbeat.stat().st_mtime_ns

        # Five polls' worth of parked time: no gate, no shard, no row.
        time.sleep(plan.gate_poll_s * 5)
        assert not bucket_shard_root(str(root), g).exists()
        second_mtime = heartbeat.stat().st_mtime_ns
        assert second_mtime > first_mtime, (
            "the heartbeat did not advance while the lane was parked at the gate"
        )

        write_bucket_spec(
            str(root),
            BucketSpec(bucket=g, run_seed=1, book_path="", book_fraction=0.0),
        )
        thread.join(timeout=5.0)
        assert not thread.is_alive(), "the lane never proceeded once the gate opened"
    finally:
        stop.set()
        thread.join(timeout=5.0)
    shard_dir = bucket_shard_root(str(root), g) / "worker_0"
    assert shard_dir.is_dir()
    assert len(_read_rows(shard_dir)) > 0


# --------------------------------------------------------------------------
# 5. Stop while parked returns cleanly without opening
# --------------------------------------------------------------------------


def test_stop_while_parked_returns_cleanly_without_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop fired while waiting at the gate opens nothing."""
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    _patch_lane_client(monkeypatch)
    root = tmp_path / "root"
    g = 0
    plan = BucketPlan(
        root=str(root),
        start_bucket=g,
        end_bucket=g + 1,
        heartbeat_root=str(tmp_path / "hb"),
        gate_poll_s=0.02,
    )
    stop = threading.Event()
    thread = threading.Thread(
        target=worker_main,
        args=(
            0,
            0,
            999,
            1,
            _placeholder_shard_dir(tmp_path, "worker_0"),
            "shm-0",
            _selfplay_config(),
            _inference_config(),
            (),
        ),
        kwargs={"bucket_plan": plan, "stop": stop},
    )
    thread.start()
    time.sleep(plan.gate_poll_s * 3)
    stop.set()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert not bucket_shard_root(str(root), g).exists()
    assert read_lane_dones(str(root), g) == ()


# --------------------------------------------------------------------------
# 6. Stop mid-game writes no row and no done marker
# --------------------------------------------------------------------------


def test_stop_mid_game_writes_no_row_and_no_done_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop that fires between plies drops the game in progress entirely."""
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    _patch_lane_client(monkeypatch)
    root = tmp_path / "root"
    g = 0
    write_bucket_spec(
        str(root), BucketSpec(bucket=g, run_seed=1, book_path="", book_fraction=0.0)
    )
    plan = BucketPlan(
        root=str(root),
        start_bucket=g,
        end_bucket=g + 1,
        heartbeat_root=str(tmp_path / "hb"),
        gate_poll_s=0.02,
    )
    # One ply is allowed to play, then the next check fires -- a genuine
    # mid-game stop rather than one that happens to land before move 0.
    stop = _StopAfterCalls(calls_before_stop=1)
    worker_main(
        0,
        0,
        999,
        1,
        _placeholder_shard_dir(tmp_path, "worker_0"),
        "shm-0",
        _selfplay_config(),
        _inference_config(),
        (),
        bucket_plan=plan,
        stop=stop,
    )
    shard_dir = bucket_shard_root(str(root), g) / "worker_0"
    assert shard_dir.is_dir()
    assert _read_rows(shard_dir) == []
    assert read_lane_dones(str(root), g) == ()


# --------------------------------------------------------------------------
# 7. A lane skips buckets it already finished
# --------------------------------------------------------------------------


def test_a_lane_skips_buckets_it_already_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pre-existing done marker for g is never replayed, and g+1 still opens.

    No ``bucket.json`` is ever written for g -- if the lane tried to open it
    anyway, this test would hang rather than silently pass.
    """
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    _patch_lane_client(monkeypatch)
    root = tmp_path / "root"
    g = 0
    write_lane_done(
        str(root),
        LaneDone(
            bucket=g,
            worker_id=0,
            lane=0,
            incarnation=1,
            games=1,
            rows=4,
            pid=424242,
            opened_at=1.0,
            finished_at=2.0,
            game_starts=(1.0,),
        ),
    )
    write_bucket_spec(
        str(root),
        BucketSpec(bucket=g + 1, run_seed=7, book_path="", book_fraction=0.0),
    )
    plan = BucketPlan(
        root=str(root),
        start_bucket=g,
        end_bucket=g + 2,
        heartbeat_root=str(tmp_path / "hb"),
        gate_poll_s=0.02,
    )
    stop = threading.Event()
    worker_main(
        0,
        9,
        999,
        1,
        _placeholder_shard_dir(tmp_path, "worker_0"),
        "shm-0",
        _selfplay_config(),
        _inference_config(),
        (),
        bucket_plan=plan,
        stop=stop,
    )
    assert not bucket_shard_root(str(root), g).exists(), "bucket g was reopened"
    old = read_lane_dones(str(root), g)[0]
    assert (old.incarnation, old.pid) == (1, 424242), "the old marker was overwritten"
    new = read_lane_dones(str(root), g + 1)[0]
    assert new.incarnation == 9


# --------------------------------------------------------------------------
# 8. No barrier between lanes
# --------------------------------------------------------------------------


def test_no_barrier_between_lanes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lane 1 closes bucket g and opens g+1 while lane 0 is still blocked in g."""
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    _patch_lane_client(monkeypatch)
    root = tmp_path / "root"
    g = 0
    write_bucket_spec(
        str(root), BucketSpec(bucket=g, run_seed=1, book_path="", book_fraction=0.0)
    )
    write_bucket_spec(
        str(root),
        BucketSpec(bucket=g + 1, run_seed=2, book_path="", book_fraction=0.0),
    )
    plan = BucketPlan(
        root=str(root),
        start_bucket=g,
        end_bucket=g + 2,
        heartbeat_root=str(tmp_path / "hb"),
        gate_poll_s=0.02,
    )
    stop = threading.Event()
    block_lane0 = threading.Event()
    real_play_bucket = worker_module._play_bucket
    # Lane 0 is the single-game-in-flight slot: `lane_game_index_base` is
    # only used for games_in_flight > 1 lanes (see `_run_bucket_lanes`), and
    # with two lanes here both get a non-zero, lane-specific base -- which is
    # exactly the tag this closure keys the block on, with no need to
    # inspect `writer.directory` or thread identity.
    lane0_base = lane_game_index_base(0, 1)

    def patched_play_bucket(
        worker: SelfPlayWorker,
        writer: ShardWriter,
        games: int,
        index_base: int,
        heartbeat: Path,
    ) -> tuple[int, int, tuple[float, ...]]:
        if index_base == lane0_base:
            block_lane0.wait(timeout=10.0)
        return real_play_bucket(worker, writer, games, index_base, heartbeat)

    monkeypatch.setattr(worker_module, "_play_bucket", patched_play_bucket)

    extra_lanes = (
        LaneSpec(
            lane=1,
            slot_id=1,
            shm_name="shm-1",
            shard_dir=_placeholder_shard_dir(tmp_path, "worker_0_l1"),
            games=1,
        ),
    )
    thread = threading.Thread(
        target=worker_main,
        args=(
            0,
            0,
            999,
            1,
            _placeholder_shard_dir(tmp_path, "worker_0"),
            "shm-0",
            _selfplay_config(games_in_flight=2),
            _inference_config(),
            extra_lanes,
        ),
        kwargs={"bucket_plan": plan, "stop": stop},
    )
    thread.start()
    try:
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if any(d.lane == 1 for d in read_lane_dones(str(root), g)):
                break
            time.sleep(0.02)
        else:
            pytest.fail("lane 1 never closed bucket g while lane 0 was blocked")
        lanes_done_g = {d.lane for d in read_lane_dones(str(root), g)}
        assert lanes_done_g == {1}, "lane 0 must still be blocked in bucket g"
    finally:
        block_lane0.set()
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    final_lanes_done_g = {d.lane for d in read_lane_dones(str(root), g)}
    assert final_lanes_done_g == {0, 1}


# --------------------------------------------------------------------------
# 9. A zero-game lane still marks each bucket done
# --------------------------------------------------------------------------


def test_zero_game_lane_still_marks_each_bucket_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A zero-game budget still produces a done marker, or the bucket never closes."""
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    _patch_lane_client(monkeypatch)
    root = tmp_path / "root"
    g = 0
    write_bucket_spec(
        str(root), BucketSpec(bucket=g, run_seed=1, book_path="", book_fraction=0.0)
    )
    write_bucket_spec(
        str(root),
        BucketSpec(bucket=g + 1, run_seed=2, book_path="", book_fraction=0.0),
    )
    plan = BucketPlan(
        root=str(root),
        start_bucket=g,
        end_bucket=g + 2,
        heartbeat_root=str(tmp_path / "hb"),
        gate_poll_s=0.02,
    )
    stop = threading.Event()
    worker_main(
        0,
        0,
        999,
        0,
        _placeholder_shard_dir(tmp_path, "worker_0"),
        "shm-0",
        _selfplay_config(),
        _inference_config(),
        (),
        bucket_plan=plan,
        stop=stop,
    )
    for b in (g, g + 1):
        dones = read_lane_dones(str(root), b)
        assert len(dones) == 1
        assert (dones[0].games, dones[0].rows) == (0, 0)
        assert dones[0].game_starts == ()


# --------------------------------------------------------------------------
# 10. The end bucket returns cleanly
# --------------------------------------------------------------------------


def test_end_bucket_returns_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``end_bucket`` is exclusive: the loop stops and never polls past it."""
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    _patch_lane_client(monkeypatch)
    root = tmp_path / "root"
    g = 0
    write_bucket_spec(
        str(root), BucketSpec(bucket=g, run_seed=1, book_path="", book_fraction=0.0)
    )
    plan = BucketPlan(
        root=str(root),
        start_bucket=g,
        end_bucket=g + 1,
        heartbeat_root=str(tmp_path / "hb"),
        gate_poll_s=0.02,
    )
    stop = threading.Event()
    worker_main(
        0,
        0,
        999,
        1,
        _placeholder_shard_dir(tmp_path, "worker_0"),
        "shm-0",
        _selfplay_config(),
        _inference_config(),
        (),
        bucket_plan=plan,
        stop=stop,
    )
    assert read_lane_dones(str(root), g)[0].games == 1
    assert not bucket_shard_root(str(root), g + 1).exists()


# --------------------------------------------------------------------------
# 11. bucket_plan/stop must be given together
# --------------------------------------------------------------------------


def test_bucket_plan_without_stop_is_refused(tmp_path: Path) -> None:
    """Exactly one of `bucket_plan`/`stop` given is always a ``ValueError``."""
    for give_plan_only in (True, False):
        plan = (
            BucketPlan(
                root=str(tmp_path),
                start_bucket=0,
                end_bucket=1,
                heartbeat_root=str(tmp_path / "hb"),
            )
            if give_plan_only
            else None
        )
        stop = None if give_plan_only else threading.Event()
        with pytest.raises(ValueError, match="bucket_plan and stop"):
            worker_main(
                0,
                0,
                999,
                1,
                _placeholder_shard_dir(tmp_path, "worker_0"),
                "shm-0",
                _selfplay_config(),
                _inference_config(),
                (),
                bucket_plan=plan,
                stop=stop,
            )


# --------------------------------------------------------------------------
# 12. One process plays three buckets and stops cleanly
# --------------------------------------------------------------------------


def test_three_buckets_in_one_thread_call_then_stops_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three buckets, one call, one pid, unique ids, then a clean stop.

    In-thread variant of this claim; the spawned-process variant with the
    canonical name lives in ``test_bucket_worker_process.py``.
    """
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    _patch_lane_client(monkeypatch)
    root = tmp_path / "root"
    g = 10
    for b in (g, g + 1, g + 2):
        write_bucket_spec(
            str(root),
            BucketSpec(bucket=b, run_seed=100 + b, book_path="", book_fraction=0.0),
        )
    plan = BucketPlan(
        root=str(root),
        start_bucket=g,
        end_bucket=g + 3,
        heartbeat_root=str(tmp_path / "hb"),
        gate_poll_s=0.02,
    )
    stop = threading.Event()
    thread = threading.Thread(
        target=worker_main,
        args=(
            0,
            0,
            999,
            2,
            _placeholder_shard_dir(tmp_path, "worker_0"),
            "shm-0",
            _selfplay_config(),
            _inference_config(),
            (),
        ),
        kwargs={"bucket_plan": plan, "stop": stop},
    )
    thread.start()
    deadline = time.time() + 60.0  # generous: CI runners and loaded hosts are slow; the test passes in ~0.3 s alone
    while time.time() < deadline and not read_lane_dones(str(root), g + 2):
        time.sleep(0.02)
    assert read_lane_dones(str(root), g + 2), "the third bucket never closed"
    # end_bucket is already exhausted, so this stop only proves the process
    # exits cleanly rather than polling for a bucket g+3 that was never
    # written -- the spawned version of exactly this claim is
    # `test_bucket_worker_process.py`.
    stop.set()
    thread.join(timeout=60.0)
    assert not thread.is_alive()

    pids = {read_lane_dones(str(root), b)[0].pid for b in (g, g + 1, g + 2)}
    assert pids == {os.getpid()}
    incarnations = {read_lane_dones(str(root), b)[0].incarnation for b in (g, g + 1, g + 2)}
    assert incarnations == {0}
    for b in (g, g + 1, g + 2):
        rows = _read_rows(bucket_shard_root(str(root), b) / "worker_0")
        # 2 games per bucket, each contributing several rows that share
        # their own game's id -- unique per game within the bucket.
        game_ids = {int(row["game_id"]) for row in rows}
        assert len(game_ids) == 2
