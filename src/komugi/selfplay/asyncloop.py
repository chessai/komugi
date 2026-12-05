"""The asynchronous loop's shared interfaces (KOM-1240 U1a).

Every file format, path and cross-process channel the per-lane bucket loop
(U1 worker, U2 supervisor, U3 hot swap, U4/U5 trainer side) agree on lives
here, so that none of them has to import another:

- ``iter_<b>/bucket.json`` -- the :class:`BucketSpec` gate. A lane may not
  start bucket ``b`` until this file exists; it carries the bucket's seed and
  book, which the trainer owns (contract §6 #2).
- ``iter_<b>/lanes/worker_<k>_l<l>.json`` -- one :class:`LaneDone` marker per
  lane that finished bucket ``b``.
- ``iter_<b>/CLOSED`` -- written once by the supervisor when every lane's
  marker is present (:func:`write_closed`).
- ``<heartbeat_root>/worker_<k>/lane_<l>/beat`` -- per-lane liveness.
- :class:`PublishCell` -- the trainer-to-server "newest checkpoint" channel.
- ``swap_acks/shard_<s>.jsonl`` -- the servers' durable :class:`SwapAck` log.

Imports are deliberately stdlib-only (torch for typing alone): this module is
imported by ``worker``, ``orchestrate`` and ``inference``, and
``komugi.campaign`` imports ``orchestrate``, so anything heavier would make a
cycle (contract §0). The layout constants mirror ``book.py``'s
``_ITERATION_DIR``/``_SHARDS_DIRNAME`` and ``loop.py``'s ``_ITERATION_DIR``/
``SHARDS_DIRNAME``; ``test_bucket_shard_root_matches_campaign_shard_root`` pins
the equality.

Atomic writes are ``tmp`` (a dot-file next to the target, named with the pid),
``fsync``, ``os.replace``, then an ``fsync`` of the directory.
"""

from __future__ import annotations

import ctypes
import dataclasses
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from multiprocessing.context import BaseContext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple, Protocol, runtime_checkable

if TYPE_CHECKING:
    import torch

ITER_DIR: Final[str] = "iter_{bucket}"
SHARDS_DIRNAME: Final[str] = "shards"
BUCKET_SPEC_FILENAME: Final[str] = "bucket.json"
LANES_DIRNAME: Final[str] = "lanes"
CLOSED_FILENAME: Final[str] = "CLOSED"
SWAP_ACKS_DIRNAME: Final[str] = "swap_acks"
HEARTBEAT_DIRNAME: Final[str] = "selfplay_heartbeat"

SEARCH_PROFILE_FILENAME: Final[str] = "search_profile.json"
"""The trainer's per-iteration profile (loop.py); :func:`reset_open_buckets` keeps it."""

_ITER_DIR_RE: Final[re.Pattern[str]] = re.compile(r"iter_(\d+)")
_LANE_DONE_RE: Final[re.Pattern[str]] = re.compile(r"worker_(\d+)_l(\d+)\.json")
_SWAP_ACK_RE: Final[re.Pattern[str]] = re.compile(r"shard_(\d+)\.jsonl")

PathLike = str | os.PathLike[str]


# --------------------------------------------------------------------------- #
# Atomic writes
# --------------------------------------------------------------------------- #


def _fsync_dir(directory: Path) -> None:
    """Flush `directory`'s entry table so a rename inside it is durable."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Write `data` to `path` atomically: tmp, fsync, rename, directory fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_dir(path.parent)
    return path


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write `payload` as sorted-key JSON to `path` atomically."""
    text = json.dumps(dict(payload), sort_keys=True, indent=2) + "\n"
    return _atomic_write_bytes(path, text.encode("utf-8"))


def _read_json(path: Path) -> dict[str, Any]:
    """Read one JSON object from `path`."""
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object, got {type(payload).__name__}")
    return payload


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #


def bucket_dir(root: PathLike, b: int) -> Path:
    """Return ``<root>/iter_<b>``, the directory of bucket `b`."""
    return Path(root) / ITER_DIR.format(bucket=b)


def bucket_shard_root(root: PathLike, b: int) -> Path:
    """Return ``<root>/iter_<b>/shards`` -- equal to ``loop.shard_root(root, b)``."""
    return bucket_dir(root, b) / SHARDS_DIRNAME


# --------------------------------------------------------------------------- #
# The gate: bucket.json
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class BucketSpec:
    """What a lane needs to play bucket `bucket`: its seed and its book.

    ``book_path`` is passed straight to ``replace(selfplay, book_path=...)``
    (an empty string is whatever the self-play config means by "no book").
    """

    bucket: int
    run_seed: int
    book_path: str
    book_fraction: float

    def __post_init__(self) -> None:
        """Reject a negative bucket or a book fraction outside ``[0, 1]``."""
        if self.bucket < 0:
            raise ValueError(f"bucket must be >= 0, got {self.bucket}")
        if not 0.0 <= self.book_fraction <= 1.0:
            raise ValueError(f"book_fraction must be in [0, 1], got {self.book_fraction}")


def _bucket_spec_path(root: PathLike, b: int) -> Path:
    return bucket_dir(root, b) / BUCKET_SPEC_FILENAME


def write_bucket_spec(root: PathLike, spec: BucketSpec) -> Path:
    """Write ``iter_<b>/bucket.json`` atomically. THIS FILE IS THE GATE.

    Atomic so a lane polling for the gate never reads a half-written spec.
    """
    return _atomic_write_json(_bucket_spec_path(root, spec.bucket), dataclasses.asdict(spec))


def read_bucket_spec(root: PathLike, b: int) -> BucketSpec | None:
    """Return bucket `b`'s spec, or ``None`` while the gate is still shut."""
    path = _bucket_spec_path(root, b)
    try:
        payload = _read_json(path)
    except FileNotFoundError:
        return None
    spec = BucketSpec(
        bucket=int(payload["bucket"]),
        run_seed=int(payload["run_seed"]),
        book_path=str(payload["book_path"]),
        book_fraction=float(payload["book_fraction"]),
    )
    if spec.bucket != b:
        raise ValueError(f"{path}: names bucket {spec.bucket}, expected {b}")
    return spec


# --------------------------------------------------------------------------- #
# Lane-done markers
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LaneDone:
    """One lane's record of having finished one bucket.

    ``opened_at``/``finished_at``/``game_starts`` are ``time.time()`` wall
    clock seconds (telemetry for U5; nothing gates on them).
    """

    bucket: int
    worker_id: int
    lane: int
    incarnation: int
    games: int
    rows: int
    pid: int
    opened_at: float
    finished_at: float
    game_starts: tuple[float, ...]


def lane_done_path(root: PathLike, b: int, worker_id: int, lane: int) -> Path:
    """Return ``iter_<b>/lanes/worker_<k>_l<l>.json`` (no incarnation in the name)."""
    return bucket_dir(root, b) / LANES_DIRNAME / f"worker_{worker_id}_l{lane}.json"


def write_lane_done(root: PathLike, done: LaneDone) -> Path:
    """Write `done`'s marker atomically (a rewrite by a later incarnation replaces it)."""
    payload = dataclasses.asdict(done)
    payload["game_starts"] = list(done.game_starts)
    return _atomic_write_json(lane_done_path(root, done.bucket, done.worker_id, done.lane), payload)


def _lane_done_from_json(payload: Mapping[str, Any]) -> LaneDone:
    return LaneDone(
        bucket=int(payload["bucket"]),
        worker_id=int(payload["worker_id"]),
        lane=int(payload["lane"]),
        incarnation=int(payload["incarnation"]),
        games=int(payload["games"]),
        rows=int(payload["rows"]),
        pid=int(payload["pid"]),
        opened_at=float(payload["opened_at"]),
        finished_at=float(payload["finished_at"]),
        game_starts=tuple(float(t) for t in payload["game_starts"]),
    )


def read_lane_dones(root: PathLike, b: int) -> tuple[LaneDone, ...]:
    """Return bucket `b`'s markers, sorted by ``(worker_id, lane)``.

    Only files named ``worker_<k>_l<l>.json`` are read (tmp files are dot-files
    and never match). A marker whose content disagrees with its name or bucket
    raises ``ValueError``.
    """
    directory = bucket_dir(root, b) / LANES_DIRNAME
    if not directory.is_dir():
        return ()
    found: list[LaneDone] = []
    for path in directory.iterdir():
        match = _LANE_DONE_RE.fullmatch(path.name)
        if match is None:
            continue
        done = _lane_done_from_json(_read_json(path))
        if (done.bucket, done.worker_id, done.lane) != (b, int(match[1]), int(match[2])):
            raise ValueError(
                f"{path}: content names bucket {done.bucket} worker {done.worker_id} "
                f"lane {done.lane}"
            )
        found.append(done)
    return tuple(sorted(found, key=lambda d: (d.worker_id, d.lane)))


# --------------------------------------------------------------------------- #
# CLOSED
# --------------------------------------------------------------------------- #


def closed_path(root: PathLike, b: int) -> Path:
    """Return ``iter_<b>/CLOSED``."""
    return bucket_dir(root, b) / CLOSED_FILENAME


def is_closed(root: PathLike, b: int) -> bool:
    """Return whether bucket `b` has been closed."""
    return closed_path(root, b).is_file()


def bucket_complete(root: PathLike, b: int, workers: int, lanes: int) -> bool:
    """Return whether every lane ``0..lanes-1`` of every worker ``0..workers-1``
    has a marker for bucket `b`. A zero-game lane's marker counts like any other.
    """
    if workers < 1 or lanes < 1:
        raise ValueError(f"workers and lanes must be >= 1, got {workers}, {lanes}")
    have = {(d.worker_id, d.lane) for d in read_lane_dones(root, b)}
    return all((k, lane) in have for k in range(workers) for lane in range(lanes))


def write_closed(root: PathLike, b: int, workers: int, lanes: int) -> Path:
    """Close bucket `b` atomically; idempotent (an existing CLOSED is left untouched).

    Content: ``{bucket, games, rows, incarnations, closed_at}``, where
    ``incarnations`` is the sorted distinct incarnations of the markers.
    The contract leaves an incomplete bucket open; the simplest safe choice
    is to refuse it: ``ValueError`` unless :func:`bucket_complete`.
    """
    path = closed_path(root, b)
    if path.is_file():
        return path
    if not bucket_complete(root, b, workers, lanes):
        raise ValueError(f"bucket {b} is not complete ({workers} workers x {lanes} lanes)")
    dones = [d for d in read_lane_dones(root, b) if d.worker_id < workers and d.lane < lanes]
    payload = {
        "bucket": b,
        "games": sum(d.games for d in dones),
        "rows": sum(d.rows for d in dones),
        "incarnations": sorted({d.incarnation for d in dones}),
        "closed_at": time.time(),
    }
    return _atomic_write_json(path, payload)


def reset_open_buckets(root: PathLike, first_bucket: int) -> tuple[int, ...]:
    """Discard the partial output of every open bucket ``b >= first_bucket``.

    For each ``iter_<b>`` without CLOSED: rmtree its ``shards/`` and ``lanes/``,
    keeping ``bucket.json`` and ``search_profile.json`` (and anything else).
    Closed buckets are not touched at all. Returns the open buckets visited,
    ascending.
    """
    base = Path(root)
    if not base.is_dir():
        return ()
    reset: list[int] = []
    for entry in base.iterdir():
        match = _ITER_DIR_RE.fullmatch(entry.name)
        if match is None or not entry.is_dir():
            continue
        b = int(match[1])
        if b < first_bucket or is_closed(root, b):
            continue
        for name in (SHARDS_DIRNAME, LANES_DIRNAME):
            if (entry / name).exists():
                shutil.rmtree(entry / name)
        reset.append(b)
    return tuple(sorted(reset))


# --------------------------------------------------------------------------- #
# Heartbeats and stop
# --------------------------------------------------------------------------- #


def lane_heartbeat_file(heartbeat_root: PathLike, worker_id: int, lane: int) -> Path:
    """Return ``<heartbeat_root>/worker_<k>/lane_<l>/beat``."""
    return Path(heartbeat_root) / f"worker_{worker_id}" / f"lane_{lane}" / "beat"


def touch_heartbeat(path: PathLike) -> None:
    """Create `path` (and its parents) or bump its mtime to now."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.touch(exist_ok=True)
    os.utime(target)


@runtime_checkable
class StopSignal(Protocol):
    """Anything a lane can poll for "stop now" (``orchestrate.StopFlag``, an Event)."""

    def is_set(self) -> bool:
        """Return whether stop has been requested."""
        ...


@dataclass(frozen=True)
class BucketPlan:
    """The buckets ``[start_bucket, end_bucket)`` a worker's lanes play under `root`."""

    root: str
    start_bucket: int
    end_bucket: int
    heartbeat_root: str
    gate_poll_s: float = 1.0

    def __post_init__(self) -> None:
        """Require ``0 <= start_bucket < end_bucket`` and ``gate_poll_s > 0``."""
        if not 0 <= self.start_bucket < self.end_bucket:
            raise ValueError(
                f"need 0 <= start_bucket < end_bucket, got {self.start_bucket}, {self.end_bucket}"
            )
        if not self.gate_poll_s > 0:
            raise ValueError(f"gate_poll_s must be > 0, got {self.gate_poll_s}")


# --------------------------------------------------------------------------- #
# PublishCell
# --------------------------------------------------------------------------- #


class PublishCell:
    """A single-writer seqlock naming the newest published checkpoint.

    ``seq`` is a lock-free ``RawValue(c_uint64)``; ``publish`` makes it odd,
    writes the NUL-terminated UTF-8 path into a ``RawArray(c_char)``, then makes
    it even again, so ``count == seq // 2``. A reader retries until it sees the
    same even ``seq`` before and after copying the path. Like ``StopFlag``, there
    is no lock for a SIGKILLed reader to hold; x86-64's store/store and load/load
    ordering is what makes the plain loads safe.

    Exactly one process (the supervisor) may call :meth:`publish`. A writer that
    died mid-publish would leave ``seq`` odd forever; that writer is the parent
    of every reader, so the readers die with it -- the simplest choice is to
    spin and not to time out. Pass the cell to children as a ``Process``
    argument (shared ctypes only pickle while spawning).
    """

    __slots__ = ("_seq", "_buf", "_capacity")

    def __init__(self, ctx: BaseContext, capacity: int = 4096) -> None:
        """Allocate the cell from `ctx`; paths up to ``capacity - 1`` bytes fit."""
        if capacity < 2:
            raise ValueError(f"capacity must be >= 2, got {capacity}")
        self._capacity = capacity
        self._seq = ctx.RawValue(ctypes.c_uint64, 0)
        self._buf = ctx.RawArray(ctypes.c_char, capacity)

    def publish(self, path: str) -> int:
        """Publish `path`; return the new count.

        Raises:
            ValueError: if `path`'s UTF-8 encoding does not fit (or contains NUL).
        """
        data = path.encode("utf-8")
        if b"\0" in data:
            raise ValueError("path must not contain NUL")
        if len(data) >= self._capacity:
            raise ValueError(
                f"path is {len(data)} bytes; this cell holds at most {self._capacity - 1}"
            )
        seq = self._seq.value
        self._seq.value = seq + 1
        ctypes.memmove(self._buf, data + b"\0", len(data) + 1)
        self._seq.value = seq + 2
        return (seq + 2) // 2

    def read(self) -> tuple[int, str]:
        """Return ``(count, path)`` of the newest publish, ``(0, "")`` if none."""
        while True:
            before = self._seq.value
            if before & 1:
                time.sleep(0)
                continue
            if before == 0:
                return 0, ""
            raw = bytes(self._buf.value)
            if self._seq.value == before:
                return before // 2, raw.decode("utf-8")
            time.sleep(0)

    @property
    def count(self) -> int:
        """Return the number of completed publishes."""
        return self._seq.value // 2


# --------------------------------------------------------------------------- #
# Hot swap: spec and acks
# --------------------------------------------------------------------------- #


class LoadedState(NamedTuple):
    """A checkpoint loaded for a swap: its EMA step, its path and its fp32 state."""

    step: int
    path: str
    state: Mapping[str, torch.Tensor]


@dataclass(frozen=True)
class SwapSpec:
    """What ``serve_shard(..., swap=...)`` needs to hot-swap weights.

    ``loader`` is ``(path, in_planes) -> LoadedState``; ``None`` means U3's
    default loader. It must be a module-level function to survive spawn.
    """

    cell: PublishCell
    shard_index: int
    ack_dir: str
    poll_s: float = 0.25
    loader: Callable[[str, int], LoadedState] | None = None

    def __post_init__(self) -> None:
        """Require ``shard_index >= 0`` and ``poll_s > 0``."""
        if self.shard_index < 0:
            raise ValueError(f"shard_index must be >= 0, got {self.shard_index}")
        if not self.poll_s > 0:
            raise ValueError(f"poll_s must be > 0, got {self.poll_s}")


@dataclass(frozen=True)
class SwapAck:
    """One server shard's record of one swap attempt.

    ``publish`` is the cell count the attempt was for. On a failure that
    happened before loading finished, ``ema_step``/``sha256``/``param_count``
    are ``None`` (the contract leaves them open; ``None`` is the simplest
    honest value) and ``error`` says why. ``applied_at`` is ``time.time()``.
    """

    shard: int
    publish: int
    path: str
    ema_step: int | None
    sha256: str | None
    param_count: int | None
    data_ptr_stable: bool
    ok: bool
    error: str | None
    applied_at: float
    pid: int


def swap_ack_path(ack_dir: PathLike, shard: int) -> Path:
    """Return ``<ack_dir>/shard_<s>.jsonl``."""
    return Path(ack_dir) / f"shard_{shard}.jsonl"


def append_swap_ack(ack_dir: PathLike, ack: SwapAck) -> Path:
    """Append `ack` as one JSON line to its shard's log: append, flush, fsync."""
    path = swap_ack_path(ack_dir, ack.shard)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dataclasses.asdict(ack), sort_keys=True) + "\n"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
    return path


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _swap_ack_from_json(payload: Mapping[str, Any]) -> SwapAck:
    return SwapAck(
        shard=int(payload["shard"]),
        publish=int(payload["publish"]),
        path=str(payload["path"]),
        ema_step=_optional_int(payload["ema_step"]),
        sha256=None if payload["sha256"] is None else str(payload["sha256"]),
        param_count=_optional_int(payload["param_count"]),
        data_ptr_stable=bool(payload["data_ptr_stable"]),
        ok=bool(payload["ok"]),
        error=None if payload["error"] is None else str(payload["error"]),
        applied_at=float(payload["applied_at"]),
        pid=int(payload["pid"]),
    )


def read_swap_acks(ack_dir: PathLike) -> dict[int, tuple[SwapAck, ...]]:
    """Return every shard's acks in append order, keyed by shard index.

    A final line without its newline is a write torn by a crash and is
    skipped; any other unparsable line raises. A missing directory is ``{}``.
    """
    directory = Path(ack_dir)
    if not directory.is_dir():
        return {}
    result: dict[int, tuple[SwapAck, ...]] = {}
    for path in sorted(directory.iterdir()):
        match = _SWAP_ACK_RE.fullmatch(path.name)
        if match is None:
            continue
        shard = int(match[1])
        text = path.read_text(encoding="utf-8")
        lines = text.split("\n")
        complete = lines[:-1]  # the last element is "" or a torn tail
        acks = tuple(_swap_ack_from_json(json.loads(line)) for line in complete if line)
        for ack in acks:
            if ack.shard != shard:
                raise ValueError(f"{path}: holds an ack for shard {ack.shard}")
        result[shard] = acks
    return result
