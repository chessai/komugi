"""The async loop's interface module, unit-scale (KOM-1240 U1a).

Every file format here is read by a different unit than the one that writes
it (contract §5), so the round trips below are the whole agreement: U1 writes
lane markers and heartbeats, U2 reads them and writes CLOSED, U3 writes swap
acks that U4 reads, and :class:`~komugi.selfplay.asyncloop.PublishCell` is
written by the supervisor and read by every server shard in another process.
"""

from __future__ import annotations

import ast
import json
import multiprocessing
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from komugi.selfplay import asyncloop
from komugi.selfplay.asyncloop import (
    BucketPlan,
    BucketSpec,
    LaneDone,
    PublishCell,
    StopSignal,
    SwapAck,
    SwapSpec,
    append_swap_ack,
    bucket_complete,
    bucket_dir,
    bucket_shard_root,
    closed_path,
    is_closed,
    lane_done_path,
    lane_heartbeat_file,
    read_bucket_spec,
    read_lane_dones,
    read_swap_acks,
    reset_open_buckets,
    swap_ack_path,
    touch_heartbeat,
    write_bucket_spec,
    write_closed,
    write_lane_done,
)


def _done(bucket: int, worker_id: int, lane: int, *, games: int = 3, rows: int = 90,
          incarnation: int = 0) -> LaneDone:
    return LaneDone(
        bucket=bucket,
        worker_id=worker_id,
        lane=lane,
        incarnation=incarnation,
        games=games,
        rows=rows,
        pid=os.getpid(),
        opened_at=100.0,
        finished_at=200.5,
        game_starts=tuple(100.0 + 10.0 * i for i in range(games)),
    )


def _ack(shard: int, publish: int, *, ok: bool = True) -> SwapAck:
    return SwapAck(
        shard=shard,
        publish=publish,
        path=f"/ckpt/ema_{publish}.pt",
        ema_step=300 * publish if ok else None,
        sha256="ab" * 32 if ok else None,
        param_count=12345 if ok else None,
        data_ptr_stable=ok,
        ok=ok,
        error=None if ok else "shape mismatch",
        applied_at=1234.5,
        pid=os.getpid(),
    )


# --------------------------------------------------------------------------- #
# Imports and layout
# --------------------------------------------------------------------------- #


def test_asyncloop_imports_no_campaign_or_selfplay_sibling() -> None:
    """The module imports only stdlib, numpy and torch -- nothing from komugi.

    ``worker``, ``orchestrate`` and ``inference`` all import this module, and
    ``komugi.campaign`` imports ``orchestrate``: any komugi import here is a
    cycle waiting to happen (contract §0).
    """
    source = Path(asyncloop.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import at line {node.lineno}"
            assert node.module is not None
            modules.append(node.module)
    assert modules, "the ast walk found no imports at all"
    allowed = set(sys.stdlib_module_names) | {"numpy", "torch", "__future__"}
    for name in modules:
        top = name.split(".")[0]
        assert not name.startswith("komugi"), f"asyncloop imports {name}"
        assert top in allowed, f"asyncloop imports non-stdlib {name}"


def test_bucket_shard_root_matches_campaign_shard_root(tmp_path: Path) -> None:
    from komugi.campaign.loop import iteration_root, shard_root

    for b in (0, 7, 1936):
        assert bucket_shard_root(tmp_path, b) == shard_root(tmp_path, b)
        assert bucket_dir(tmp_path, b) == iteration_root(tmp_path, b)
        assert bucket_shard_root(str(tmp_path), b) == shard_root(str(tmp_path), b)


def test_layout_paths(tmp_path: Path) -> None:
    assert lane_done_path(tmp_path, 4, 2, 1) == tmp_path / "iter_4" / "lanes" / "worker_2_l1.json"
    assert closed_path(tmp_path, 4) == tmp_path / "iter_4" / "CLOSED"
    assert swap_ack_path(tmp_path, 3) == tmp_path / "shard_3.jsonl"
    hb = lane_heartbeat_file(tmp_path / "hb", 5, 0)
    assert hb == tmp_path / "hb" / "worker_5" / "lane_0" / "beat"


# --------------------------------------------------------------------------- #
# Round trips
# --------------------------------------------------------------------------- #


def test_bucket_spec_round_trip(tmp_path: Path) -> None:
    assert read_bucket_spec(tmp_path, 3) is None
    spec = BucketSpec(bucket=3, run_seed=987654321, book_path="/books/b.json", book_fraction=0.25)
    path = write_bucket_spec(tmp_path, spec)
    assert path == tmp_path / "iter_3" / "bucket.json"
    assert read_bucket_spec(tmp_path, 3) == spec
    assert read_bucket_spec(tmp_path, 4) is None


def test_bucket_spec_names_its_bucket(tmp_path: Path) -> None:
    write_bucket_spec(tmp_path, BucketSpec(3, 1, "", 0.0))
    (tmp_path / "iter_5").mkdir()
    os.replace(tmp_path / "iter_3" / "bucket.json", tmp_path / "iter_5" / "bucket.json")
    with pytest.raises(ValueError, match="bucket 3"):
        read_bucket_spec(tmp_path, 5)


def test_bucket_spec_validation() -> None:
    with pytest.raises(ValueError):
        BucketSpec(bucket=-1, run_seed=0, book_path="", book_fraction=0.0)
    with pytest.raises(ValueError):
        BucketSpec(bucket=0, run_seed=0, book_path="", book_fraction=1.5)


def test_lane_done_round_trip(tmp_path: Path) -> None:
    assert read_lane_dones(tmp_path, 0) == ()
    a = _done(0, 1, 0)
    b = _done(0, 0, 1, games=0, rows=0)
    c = _done(0, 0, 0, incarnation=2)
    for done in (a, b, c):
        write_lane_done(tmp_path, done)
    got = read_lane_dones(tmp_path, 0)
    assert got == (c, b, a)
    assert got[1].game_starts == ()
    assert isinstance(got[0].game_starts, tuple)


def test_lane_done_rewrite_replaces(tmp_path: Path) -> None:
    write_lane_done(tmp_path, _done(1, 0, 0, incarnation=0))
    write_lane_done(tmp_path, _done(1, 0, 0, incarnation=1, games=5))
    (only,) = read_lane_dones(tmp_path, 1)
    assert only.incarnation == 1
    assert only.games == 5


def test_swap_ack_round_trip(tmp_path: Path) -> None:
    ack_dir = tmp_path / "swap_acks"
    assert read_swap_acks(ack_dir) == {}
    acks0 = [_ack(0, 1), _ack(0, 2, ok=False), _ack(0, 3)]
    acks1 = [_ack(1, 3)]
    for ack in acks0 + acks1:
        append_swap_ack(ack_dir, ack)
    assert read_swap_acks(ack_dir) == {0: tuple(acks0), 1: tuple(acks1)}


def test_swap_ack_torn_tail_is_skipped(tmp_path: Path) -> None:
    append_swap_ack(tmp_path, _ack(2, 1))
    with open(swap_ack_path(tmp_path, 2), "a", encoding="utf-8") as handle:
        handle.write('{"shard": 2, "publ')
    assert read_swap_acks(tmp_path) == {2: (_ack(2, 1),)}


def test_atomic_writes_leave_no_tmp(tmp_path: Path) -> None:
    write_bucket_spec(tmp_path, BucketSpec(0, 11, "", 0.0))
    write_bucket_spec(tmp_path, BucketSpec(0, 12, "", 0.0))
    for k in range(2):
        write_lane_done(tmp_path, _done(0, k, 0))
        write_lane_done(tmp_path, _done(0, k, 0, incarnation=1))
    write_closed(tmp_path, 0, workers=2, lanes=1)
    append_swap_ack(tmp_path / "swap_acks", _ack(0, 1))
    names = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    assert names == [
        "iter_0",
        "iter_0/CLOSED",
        "iter_0/bucket.json",
        "iter_0/lanes",
        "iter_0/lanes/worker_0_l0.json",
        "iter_0/lanes/worker_1_l0.json",
        "swap_acks",
        "swap_acks/shard_0.jsonl",
    ]
    assert read_bucket_spec(tmp_path, 0) == BucketSpec(0, 12, "", 0.0)


def test_atomic_write_failure_leaves_no_tmp(tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(src: Any, dst: Any) -> None:
        raise OSError("disk gone")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk gone"):
        write_bucket_spec(tmp_path, BucketSpec(0, 1, "", 0.0))
    assert list((tmp_path / "iter_0").iterdir()) == []


# --------------------------------------------------------------------------- #
# Completion and CLOSED
# --------------------------------------------------------------------------- #


def test_bucket_complete_needs_every_worker_lane(tmp_path: Path) -> None:
    workers, lanes = 2, 2
    assert not bucket_complete(tmp_path, 0, workers, lanes)
    write_lane_done(tmp_path, _done(0, 0, 0))
    write_lane_done(tmp_path, _done(0, 0, 1))
    write_lane_done(tmp_path, _done(0, 1, 0))
    assert not bucket_complete(tmp_path, 0, workers, lanes)
    # A marker for the missing lane in ANOTHER bucket does not count.
    write_lane_done(tmp_path, _done(1, 1, 1))
    assert not bucket_complete(tmp_path, 0, workers, lanes)
    with pytest.raises(ValueError, match="not complete"):
        write_closed(tmp_path, 0, workers, lanes)
    assert not is_closed(tmp_path, 0)
    # A zero-game lane still finishes with a marker, and it counts.
    write_lane_done(tmp_path, _done(0, 1, 1, games=0, rows=0))
    assert bucket_complete(tmp_path, 0, workers, lanes)
    assert not bucket_complete(tmp_path, 0, workers + 1, lanes)
    assert not bucket_complete(tmp_path, 0, workers, lanes + 1)


def test_write_closed_content_and_idempotent(tmp_path: Path) -> None:
    write_lane_done(tmp_path, _done(2, 0, 0, games=3, rows=90, incarnation=1))
    write_lane_done(tmp_path, _done(2, 1, 0, games=0, rows=0, incarnation=0))
    path = write_closed(tmp_path, 2, workers=2, lanes=1)
    assert is_closed(tmp_path, 2)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload) == {"bucket", "games", "rows", "incarnations", "closed_at"}
    assert payload["bucket"] == 2
    assert payload["games"] == 3
    assert payload["rows"] == 90
    assert payload["incarnations"] == [0, 1]
    before = path.read_bytes()
    stat = path.stat()
    assert write_closed(tmp_path, 2, workers=2, lanes=1) == path
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == stat.st_mtime_ns


def _snapshot(directory: Path) -> dict[str, tuple[bytes | None, int]]:
    snap: dict[str, tuple[bytes | None, int]] = {}
    for p in [directory, *directory.rglob("*")]:
        content = p.read_bytes() if p.is_file() else None
        snap[str(p.relative_to(directory))] = (content, p.stat().st_mtime_ns)
    return snap


def _populate(root: Path, b: int) -> None:
    write_bucket_spec(root, BucketSpec(b, 100 + b, "", 0.0))
    (bucket_dir(root, b) / "search_profile.json").write_text('{"p": 1}\n', encoding="utf-8")
    shard = bucket_shard_root(root, b) / "worker_0_r0"
    shard.mkdir(parents=True)
    (shard / "part-0.npz").write_bytes(b"rows" * 10)
    write_lane_done(root, _done(b, 0, 0))


def test_reset_open_buckets_keeps_closed_and_gate_files(tmp_path: Path) -> None:
    for b in (1, 2, 3, 4):
        _populate(tmp_path, b)
    write_closed(tmp_path, 2, workers=1, lanes=1)
    (tmp_path / "selfplay_heartbeat").mkdir()  # not an iter_ dir: ignored
    closed_before = _snapshot(bucket_dir(tmp_path, 2))
    below_before = _snapshot(bucket_dir(tmp_path, 1))

    assert reset_open_buckets(tmp_path, first_bucket=2) == (3, 4)

    assert _snapshot(bucket_dir(tmp_path, 2)) == closed_before
    assert _snapshot(bucket_dir(tmp_path, 1)) == below_before
    for b in (3, 4):
        directory = bucket_dir(tmp_path, b)
        assert sorted(p.name for p in directory.iterdir()) == ["bucket.json", "search_profile.json"]
        assert read_bucket_spec(tmp_path, b) == BucketSpec(b, 100 + b, "", 0.0)
        assert (directory / "search_profile.json").read_text(encoding="utf-8") == '{"p": 1}\n'
        assert read_lane_dones(tmp_path, b) == ()
    assert (tmp_path / "selfplay_heartbeat").is_dir()
    # Idempotent: nothing left to remove, the same open buckets are reported.
    assert reset_open_buckets(tmp_path, first_bucket=2) == (3, 4)
    assert reset_open_buckets(tmp_path / "missing", first_bucket=0) == ()


# --------------------------------------------------------------------------- #
# Heartbeats, stop, plans, specs
# --------------------------------------------------------------------------- #


def test_touch_heartbeat_creates_and_advances(tmp_path: Path) -> None:
    hb = lane_heartbeat_file(tmp_path / "selfplay_heartbeat" / "i0", 1, 2)
    touch_heartbeat(hb)
    assert hb.is_file()
    os.utime(hb, (1000.0, 1000.0))
    touch_heartbeat(hb)
    assert hb.stat().st_mtime > 1000.0


def test_stop_flag_satisfies_stop_signal() -> None:
    from komugi.selfplay.orchestrate import StopFlag

    flag = StopFlag(multiprocessing.get_context("spawn"))
    assert isinstance(flag, StopSignal)
    assert isinstance(threading.Event(), StopSignal)
    assert not isinstance(object(), StopSignal)

    def poll(signal: StopSignal) -> bool:
        return signal.is_set()

    assert not poll(flag)
    flag.set()
    assert poll(flag)


def test_bucket_plan_validation() -> None:
    plan = BucketPlan(root="/r", start_bucket=0, end_bucket=1, heartbeat_root="/h")
    assert plan.gate_poll_s == 1.0
    for start, end, poll in ((-1, 1, 1.0), (2, 2, 1.0), (3, 2, 1.0), (0, 1, 0.0)):
        with pytest.raises(ValueError):
            BucketPlan("/r", start, end, "/h", poll)


def test_swap_spec_validation(tmp_path: Path) -> None:
    cell = PublishCell(multiprocessing.get_context("spawn"), capacity=64)
    spec = SwapSpec(cell=cell, shard_index=0, ack_dir=str(tmp_path))
    assert spec.poll_s == 0.25
    assert spec.loader is None
    with pytest.raises(ValueError):
        SwapSpec(cell=cell, shard_index=-1, ack_dir=str(tmp_path))
    with pytest.raises(ValueError):
        SwapSpec(cell=cell, shard_index=0, ack_dir=str(tmp_path), poll_s=0.0)


# --------------------------------------------------------------------------- #
# PublishCell
# --------------------------------------------------------------------------- #


def test_publish_cell_single_process() -> None:
    cell = PublishCell(multiprocessing.get_context("spawn"), capacity=16)
    assert cell.read() == (0, "")
    assert cell.count == 0
    assert cell.publish("/a/long/path") == 1
    assert cell.publish("/b") == 2
    assert cell.read() == (2, "/b")
    assert cell.count == 2
    assert cell.publish("x" * 15) == 3
    with pytest.raises(ValueError, match="at most 15"):
        cell.publish("x" * 16)
    with pytest.raises(ValueError):
        cell.publish("a\0b")
    assert cell.read() == (3, "x" * 15)


def _payload(count: int) -> str:
    """A path whose length and body both encode `count` (tears change either)."""
    char = chr(ord("a") + count % 26)
    return f"{count}:{char * (count % 300)}:{count}"


_READS = 10_000


def _publish_cell_reader(cell: PublishCell, out: Any) -> None:
    """Spawned: take `_READS` reads, check each, report (errors, distinct counts)."""
    errors: list[str] = []
    last = 0
    distinct: set[int] = set()
    for _ in range(_READS):
        count, path = cell.read()
        if count < last:
            errors.append(f"count went back {last} -> {count}")
        last = count
        distinct.add(count)
        if count == 0:
            if path != "":
                errors.append(f"count 0 with path {path!r}")
        elif path != _payload(count):
            errors.append(f"count {count} read torn path {path[:40]!r}... len {len(path)}")
        if len(errors) > 5:
            break
    out.put((errors, len(distinct)))


def test_publish_cell_never_tears_across_processes() -> None:
    ctx = multiprocessing.get_context("spawn")
    cell = PublishCell(ctx, capacity=512)
    out = ctx.Queue()
    reader = ctx.Process(target=_publish_cell_reader, args=(cell, out), daemon=True)
    reader.start()
    try:
        n = 0
        while reader.is_alive() and out.empty():
            n += 1
            assert cell.publish(_payload(n)) == n
        errors, distinct = out.get(timeout=120)
    finally:
        reader.join(timeout=60)
        if reader.is_alive():
            reader.kill()
    assert errors == []
    assert reader.exitcode == 0
    # The reads really overlapped the publishes.
    assert distinct > 10, f"only {distinct} distinct counts seen"
    assert cell.read() == (n, _payload(n))
