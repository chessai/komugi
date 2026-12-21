"""KOM-1422/1426: the rig's join_all/collect survive a pipe smaller than one message.

Once this user's open pipes exceed fs.pipe-user-pages-soft the kernel makes
every new pipe 8 KiB, and a worker whose ~22 KB answer does not fit cannot
exit until the answer is read. rig.queue() shrinks a queue's pipe to one page
(shrinking is always allowed), and every answer here is sized from the pipe
it is read back to be, so these tests reproduce that on any box and any page
size.
"""

from __future__ import annotations

import fcntl
import os
import signal
import sys
import termios
import threading
import time
from typing import Any

import inference_rig as rig

# The spawned child imports this module (and torch, through the rig) before it
# runs: well inside a minute on a warm box, and a mutant that stops draining
# still fails in about a minute rather than at rig.SPAWN_WALL_S.
_WALL_S = 60.0


def _put_answers(results: Any, sizes: list[int]) -> None:
    """Child: put one bytes answer per size, then exit."""
    for index, size in enumerate(sizes):
        results.put(bytes([index]) * size)


def _put_then_sleep(results: Any, size: int) -> None:
    """Child: put one answer, then sleep until killed."""
    results.put(b"y" * size)
    time.sleep(600)


def _answer_bytes(results: Any) -> int:
    """An answer four times the queue's pipe, plus change."""
    return 4 * rig.pipe_bytes(results) + 1000


def _readable(fd: int) -> int:
    return int.from_bytes(fcntl.ioctl(fd, termios.FIONREAD, b"\0\0\0\0"), sys.byteorder)


def test_rig_queue_is_one_page() -> None:
    """rig.queue() shrinks its pipe to one page, the smallest the kernel allows."""
    assert rig.pipe_bytes(rig.queue()) == os.sysconf("SC_PAGE_SIZE")


def test_an_answer_larger_than_the_pipe_does_not_keep_its_sender_alive() -> None:
    """join_all drains the results queue while it waits, so the child exits and nothing is killed."""
    results = rig.queue()
    size = _answer_bytes(results)
    child = rig.spawn(_put_answers, results, [size], name="big-answer")
    started = time.monotonic()
    failures = rig.join_all([child], _WALL_S, results=[results])
    assert failures == []
    assert child.exitcode == 0
    assert time.monotonic() - started < _WALL_S
    assert rig.collect(results, 1, 1.0) == [bytes([0]) * size]


def test_collect_returns_the_drained_answers_first_and_in_order() -> None:
    """Held answers come back in put order, split across collect calls, then the queue is read again."""
    results = rig.queue()
    size = _answer_bytes(results)
    child = rig.spawn(_put_answers, results, [size, 10, size], name="three-answers")
    assert rig.join_all([child], _WALL_S, results=[results]) == []
    assert rig.collect(results, 2, 1.0) == [bytes([0]) * size, bytes([1]) * 10]
    assert rig.collect(results, 1, 1.0) == [bytes([2]) * size]
    results.put(b"later")
    assert rig.collect(results, 1, 5.0) == [b"later"]


def test_held_answers_are_per_queue_and_collect_tops_up_from_the_queue() -> None:
    """KOM-1422 review finding 4: each results queue keeps its own held answers, every one is drained, and a
    collect that needs more than is held reads the queue for the rest."""
    first, second = rig.queue(), rig.queue()
    size = _answer_bytes(first)
    a = rig.spawn(_put_answers, first, [size], name="first")
    b = rig.spawn(_put_answers, second, [size, 10], name="second")
    assert rig.join_all([a, b], _WALL_S, results=[first, second]) == []
    second.put(b"later")
    assert rig.collect(second, 3, 5.0) == [bytes([0]) * size, bytes([1]) * 10, b"later"]
    assert rig.collect(first, 1, 1.0) == [bytes([0]) * size]


def test_a_sender_killed_mid_write_does_not_hang_join_all_or_collect() -> None:
    """KOM-1422 review finding 1: after a sender is SIGKILLed mid-write, join_all and collect return inside their
    walls instead of blocking forever on the partial message, and the kill is reported."""
    results = rig.queue()
    child = rig.spawn(_put_then_sleep, results, _answer_bytes(results), name="dies-mid-write")
    deadline = time.monotonic() + _WALL_S
    while _readable(results._reader.fileno()) == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.2)  # the feeder is now blocked on the full one-page pipe
    assert _readable(results._reader.fileno()) > 0
    assert child.pid is not None
    os.kill(child.pid, signal.SIGKILL)
    child.join(rig.JOIN_GRACE_S)
    box: dict[str, Any] = {}

    def run() -> None:
        box["failures"] = rig.join_all([child], 5.0, results=[results])
        box["collected"] = rig.collect(results, 1, 1.0)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(_WALL_S)
    assert not thread.is_alive(), "join_all/collect blocked in recv_bytes on the partial message"
    assert box["collected"] == []
    assert any("exited -9" in failure for failure in box["failures"]), box["failures"]
