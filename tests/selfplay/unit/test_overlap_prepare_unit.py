"""Unit tests for KOM-1239 U2 (C4'): overlap N+1's prepare with N's forward.

``docs/reviews/kom1239-u2-contract.md`` is the specification. The ordering
under test -- launch N, (maybe) stage N+1, (maybe) result N, (maybe) launch
N+1 -- only ever differs by *when* the in-flight collect loop exits: with the
row ceiling reached while N is still unready (the C4' branch, prepare-then-
launch) or with N already answerable (today's path, unchanged). A handle
whose readiness the test flips by hand (:class:`_EventHandle`, copied in
spirit from ``test_pipelined_unit.py``'s ``_MockHandle``) makes both
orderings deterministic: the server thread blocks exactly where the test
wants it to, and every assertion below is a consequence of program order
rather than of a sleep winning a race.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from multiprocessing import synchronize
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import numpy.typing as npt

from komugi.selfplay import inference
from komugi.selfplay.inference import (
    BatchEvaluator,
    ForwardHandle,
    ForwardLauncher,
    InferenceConfig,
    NetEval,
    Slots,
)

IN_PLANES = 4
NUM_ACTIONS = 81


def _config(max_batch: int) -> InferenceConfig:
    """A config with no idle window, so collects close the instant they can."""
    return InferenceConfig(
        in_planes=IN_PLANES,
        num_actions=NUM_ACTIONS,
        max_batch=max_batch,
        batch_timeout_ms=0.0,
    )


def _worker_request(
    worker_id: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """A request that names its owner: every cell holds ``worker_id + 1``."""
    obs = np.full((IN_PLANES, 9, 9), float(worker_id + 1), dtype=np.float32)
    return obs, np.ones(NUM_ACTIONS, dtype=np.bool_)


def _batch_ids(obs: npt.NDArray[np.float32]) -> list[int]:
    """Recover the worker ids of a stacked batch built by :func:`_worker_request`."""
    return [int(round(float(row.reshape(-1)[0]))) - 1 for row in obs]


def _pack(
    slots: Slots, request: tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]
) -> None:
    """Write the payload and *not* the doorbell -- half a submit, on purpose."""
    inference.pack_request(slots, request[0], request[1])


def _ring(
    slots: Slots,
    request: tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]] | None = None,
) -> int:
    """Do what :meth:`SlotClient.submit` does up to the doorbell; return the ticket."""
    if request is not None:
        _pack(slots, request)
    ticket = int(slots.request_seq[0]) + 1
    slots.request_seq[0] = ticket
    return ticket


def _wait_until(predicate: Callable[[], bool], timeout_s: float = 20.0) -> bool:
    """Poll `predicate` until it holds or the wall expires."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.001)
    return predicate()


@contextlib.contextmanager
def _slot_map(
    config: InferenceConfig, worker_ids: Sequence[int]
) -> Iterator[dict[int, Slots]]:
    """Create one real segment per worker; close and unlink them afterwards."""
    slots_map: dict[int, Slots] = {}
    segments: list[SharedMemory] = []
    try:
        for worker_id in worker_ids:
            created = inference.create_slots(config)
            segments.append(created.shm)
            slots_map[worker_id] = created
        yield slots_map
    finally:
        for entry in slots_map.values():
            entry.close()
        for segment in segments:
            segment.unlink()


class _EventHandle:
    """A :class:`ForwardHandle` whose readiness the test flips explicitly.

    :meth:`result` logs a ``("result", index)`` event the instant it
    unblocks, which is what lets the tests below read N's publish and N+1's
    launch off one shared timeline instead of guessing at thread scheduling.
    """

    def __init__(
        self, launcher: _EventLauncher, index: int, evaluation: NetEval, ready: bool
    ) -> None:
        self._launcher = launcher
        self._index = index
        self._evaluation = evaluation
        self._ready = threading.Event()
        if ready:
            self._ready.set()

    def complete(self) -> None:
        """The forward has finished. Called from the test, never the server."""
        self._ready.set()

    def query(self) -> bool:
        return self._ready.is_set()

    def result(self) -> NetEval:
        if not self._ready.wait(timeout=30.0):
            raise AssertionError("blocked on a handle the test never completed")
        self._launcher.log.append(("result", self._index))
        return self._evaluation


class _EventLauncher:
    """A :class:`ForwardLauncher` that also offers ``staging`` (``_StagesBatches``).

    Logging ``staging`` as a ``("stage", index)`` event is what makes the
    prepare step observable: :func:`inference._gather_for` calls it -- under
    ``isinstance(launcher, _StagesBatches)`` -- exactly once per admitted
    batch, in phase A's gather and in C4's prepare branch alike, immediately
    before the matching ``launch``. The two share one index
    (``len(self.handles)`` at the time of the call). ``staging`` always
    returns ``None``, which keeps :func:`inference._gather`'s fresh
    allocation, exactly as every launcher but the graphs path does today.

    ``on_stage`` is a test-settable hook fired from inside ``staging`` -- the
    one point from which a test can reach in and flip ``stop_event`` *during*
    a prepare, which is what the stop-mid-prepare test needs.

    ``violations`` records, rather than raises, a failure of "the previous
    batch's workers are all answered before the next launch": an assertion
    inside a background thread would otherwise die silently, leaving a test
    to hang instead of fail.

    ``complete_after``, when set, schedules a :class:`threading.Timer` that
    completes each new handle after that many seconds, instead of leaving it
    to the test to call :meth:`_EventHandle.complete` by hand -- what a
    continuous-resubmission stress test needs, since nothing in it can reach
    in and complete handles one at a time the way the ordering tests above
    do. ``None`` (the default) schedules nothing, so every test above is
    unaffected.
    """

    def __init__(self, evaluator: BatchEvaluator, slots_map: dict[int, Slots]) -> None:
        self._evaluator = evaluator
        self._slots_map = slots_map
        self.on_stage: Callable[[], None] = lambda: None
        self.log: list[tuple[str, int]] = []
        self.handles: list[_EventHandle] = []
        self.batches: list[list[int]] = []
        self.violations: list[str] = []
        self.auto_complete = False
        self.complete_after: float | None = None

    def staging(self, rows: int) -> npt.NDArray[np.float32] | None:
        self.log.append(("stage", len(self.handles)))
        self.on_stage()
        return None

    def launch(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> ForwardHandle:
        if self.batches:
            for worker_id in self.batches[-1]:
                slots = self._slots_map[worker_id]
                if int(slots.response_seq[0]) != int(slots.request_seq[0]):
                    self.violations.append(
                        f"worker {worker_id} from the previous batch was not "
                        f"yet answered when batch {len(self.handles)} launched"
                    )
        index = len(self.handles)
        self.log.append(("launch", index))
        handle = _EventHandle(
            self, index, self._evaluator.evaluate(obs, legal), self.auto_complete
        )
        self.handles.append(handle)
        self.batches.append(_batch_ids(obs))
        if self.complete_after is not None:
            threading.Timer(self.complete_after, handle.complete).start()
        return handle

    def release_all(self) -> None:
        """Unblock everything, so a test that failed mid-flight still tears down."""
        self.auto_complete = True
        for handle in self.handles:
            handle.complete()


class _TagEvaluator:
    """A tiny :class:`BatchEvaluator`: no network, just an echo through ``moves_left``.

    These tests are about *which batch a worker lands in and when*, never
    about a numeric answer, so there is nothing a real net would add -- every
    row gets a finite, valid ``(policy, wdl)`` pair and its own identifying
    tag.
    """

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        rows = obs.shape[0]
        tags = np.asarray([float(row.reshape(-1)[0]) for row in obs], dtype=np.float32)
        wdl = np.zeros((rows, 3), dtype=np.float32)
        wdl[:, 0] = 1.0
        return NetEval(
            policy_logits=np.zeros((rows, legal.shape[1]), dtype=np.float32),
            wdl=wdl,
            moves_left=tags,
        )


@contextlib.contextmanager
def _serving(
    slots_map: dict[int, Slots],
    launcher: ForwardLauncher,
    config: InferenceConfig,
    release: Callable[[], None] = lambda: None,
) -> Iterator[synchronize.Event]:
    """Run :func:`serve_pipelined` in a thread; yield its stop event.

    Any exception the server thread raises is captured and re-raised here, so
    a broken invariant -- including one of :class:`_EventLauncher`'s own
    checks -- fails the test instead of dying silently in a background thread.
    """
    stop = multiprocessing.Event()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            inference.serve_pipelined(slots_map, launcher, config, stop)
        except BaseException as error:  # noqa: BLE001 -- re-raised below
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        yield stop
    finally:
        stop.set()
        release()
        thread.join(30.0)
    assert not thread.is_alive(), "serve_pipelined never returned after stop_event"
    if errors:
        raise errors[0]


def test_n_plus_1_is_gathered_before_n_is_synced_when_the_ceiling_fills_mid_forward() -> None:
    """C4': the row ceiling filling mid-forward prepares N+1 before N is synced.

    ``max_batch=1`` makes the ceiling 1 row regardless of lane count, so once
    a second AND a third worker ring while N (worker 0) is still unready --
    more than the ceiling is pending -- the in-flight collect exits on rows,
    not on readiness. The log must then read launch N, stage N+1, result N,
    launch N+1: N+1's gather runs in the window that would otherwise be
    GPU-idle, strictly before N's own sync.
    """
    config = _config(max_batch=1)
    worker_ids = (0, 1, 2)
    with _slot_map(config, worker_ids) as slots_map:
        launcher = _EventLauncher(_TagEvaluator(), slots_map)
        with _serving(slots_map, launcher, config, launcher.release_all):
            ticket0 = _ring(slots_map[0], _worker_request(0))
            assert _wait_until(lambda: len(launcher.handles) == 1)
            assert launcher.batches == [[0]]

            ticket1 = _ring(slots_map[1], _worker_request(1))
            ticket2 = _ring(slots_map[2], _worker_request(2))
            assert _wait_until(lambda: ("stage", 1) in launcher.log)
            assert ("result", 0) not in launcher.log, (
                "N+1 was gathered only after N was synced -- no overlap happened"
            )

            launcher.handles[0].complete()
            assert _wait_until(lambda: len(launcher.log) >= 5)
            assert launcher.log[1:5] == [
                ("launch", 0),
                ("stage", 1),
                ("result", 0),
                ("launch", 1),
            ], launcher.log
            assert int(slots_map[0].response_seq[0]) == ticket0
            assert launcher.batches[1] == [1]

            # Worker 2 is answered too -- by N+1's own successor, whatever the
            # exact admission timing put it in -- never dropped.
            launcher.handles[1].complete()
            assert _wait_until(lambda: int(slots_map[1].response_seq[0]) == ticket1)
            assert _wait_until(lambda: len(launcher.handles) == 3)
            launcher.handles[2].complete()
            assert _wait_until(lambda: int(slots_map[2].response_seq[0]) == ticket2)
    assert launcher.violations == []


def test_a_ready_handle_keeps_todays_order() -> None:
    """Without C4': a handle that becomes ready before the ceiling fills publishes first.

    Same two workers, a roomy ceiling (2, from ``max_batch=4`` over 2 lanes)
    that the one extra pending ticket never reaches. N's readiness, not the
    row count, is what ends the in-flight collect here, so the branch in
    ``serve_pipelined`` that prepares early is never taken: the log must read
    launch N, result N, stage N+1, launch N+1 -- the pipeline's ordinary
    steady state.
    """
    config = _config(max_batch=4)
    with _slot_map(config, (0, 1)) as slots_map:
        launcher = _EventLauncher(_TagEvaluator(), slots_map)
        with _serving(slots_map, launcher, config, launcher.release_all):
            ticket0 = _ring(slots_map[0], _worker_request(0))
            assert _wait_until(lambda: len(launcher.handles) == 1)

            ticket1 = _ring(slots_map[1], _worker_request(1))
            time.sleep(0.05)  # pending, but 1 row never reaches the 2-row ceiling
            assert launcher.batches == [[0]], "N+1 launched before N was ready"

            launcher.handles[0].complete()
            assert _wait_until(lambda: len(launcher.log) >= 5)
            assert launcher.log[1:5] == [
                ("launch", 0),
                ("result", 0),
                ("stage", 1),
                ("launch", 1),
            ], launcher.log
            assert int(slots_map[0].response_seq[0]) == ticket0

            launcher.handles[1].complete()
            assert _wait_until(lambda: int(slots_map[1].response_seq[0]) == ticket1)
    assert launcher.violations == []


def test_a_prepared_cohort_is_never_readmitted_and_every_request_is_answered_once() -> None:
    """A chain of two consecutive mid-forward preparations, nothing served twice.

    Three single-row workers, a 1-row ceiling (``max_batch=1``): ringing the
    next worker while the current handle is still unready forces the C4'
    branch every time, chaining batch 0 -> 1 -> 2. Each batch is a singleton,
    strictly sequential and never overlapping -- which is what "every request
    answered exactly once" reduces to when no batch ever holds more than one
    worker.
    """
    config = _config(max_batch=1)
    worker_ids = (0, 1, 2)
    requests = {worker_id: _worker_request(worker_id) for worker_id in worker_ids}
    with _slot_map(config, worker_ids) as slots_map:
        launcher = _EventLauncher(_TagEvaluator(), slots_map)
        with _serving(slots_map, launcher, config, launcher.release_all):
            tickets = {0: _ring(slots_map[0], requests[0])}
            assert _wait_until(lambda: len(launcher.handles) == 1)

            tickets[1] = _ring(slots_map[1], requests[1])
            assert _wait_until(lambda: ("stage", 1) in launcher.log)
            launcher.handles[0].complete()  # publishes 0, launches 1
            assert _wait_until(lambda: len(launcher.handles) == 2)

            tickets[2] = _ring(slots_map[2], requests[2])
            assert _wait_until(lambda: ("stage", 2) in launcher.log)
            launcher.handles[1].complete()  # publishes 1, launches 2
            assert _wait_until(lambda: len(launcher.handles) == 3)

            launcher.handles[2].complete()
            assert _wait_until(
                lambda: all(
                    int(slots_map[w].response_seq[0]) == tickets[w]
                    for w in worker_ids
                )
            )

        assert launcher.batches == [[0], [1], [2]]
        served = [worker_id for batch in launcher.batches for worker_id in batch]
        assert sorted(served) == [0, 1, 2]
        assert len(served) == len(set(served)), "a request was served twice"
    assert launcher.violations == []


def test_stop_during_prepare_answers_both_cohorts() -> None:
    """``stop_event`` set mid-prepare still answers N and the just-launched N+1.

    The contract forbids a stop check between the prepare's admit and N+1's
    launch, so a stop that lands there changes nothing about this iteration:
    N is published, N+1 is launched, and only THEN does the loop's own
    ``while not stop_event.is_set()`` see the flag and exit to the drain,
    which (I4) still owns exactly two cohorts -- here, none left in
    ``pending`` and one in flight (N+1), covered by the drain's window (a).
    """
    config = _config(max_batch=1)
    with _slot_map(config, (0, 1)) as slots_map:
        launcher = _EventLauncher(_TagEvaluator(), slots_map)
        with _serving(slots_map, launcher, config, launcher.release_all) as stop:
            ticket0 = _ring(slots_map[0], _worker_request(0))
            assert _wait_until(lambda: len(launcher.handles) == 1)

            launcher.on_stage = stop.set
            launcher.auto_complete = True  # N+1's handle is ready the instant it exists
            ticket1 = _ring(slots_map[1], _worker_request(1))
            assert _wait_until(lambda: ("stage", 1) in launcher.log)
            assert stop.is_set()
            # N must not have been published yet -- the prepare ran, but
            # nothing between the admit and the launch ever checked stop_event.
            assert int(slots_map[0].response_seq[0]) == 0

            launcher.handles[0].complete()
            assert _wait_until(lambda: int(slots_map[1].response_seq[0]) == ticket1)

        assert int(slots_map[0].response_seq[0]) == ticket0
        assert int(slots_map[1].response_seq[0]) == ticket1
        assert launcher.batches == [[0], [1]]
    assert launcher.violations == []


def test_a_ring_after_prepare_waits_for_a_later_batch() -> None:
    """A worker that rings during N's blocked ``result()`` joins a later batch, not N+1.

    No scan runs between the prepare's admit and N+1's launch (the contract's
    rule 3), so a worker that rings in that exact window -- here, while the
    server is blocked inside N's ``result()``, which the prepare always
    precedes -- is invisible to N+1. It must not be dropped either: the very
    next scan (the top of the loop, now excluding N+1) picks it up.

    The exact ``batches`` list is pinned, not just worker 2's eventual home
    (finding F2 of ``docs/reviews/kom1239-u2-premerge-review.md``): a stray
    scan between the prepare's admit and N+1's launch would re-admit worker
    1 on the SAME ticket it was just prepared with -- ``batches`` would read
    ``[[0], [1], [1], [2]]`` -- and the old assertions (``batches[1] == [1]``,
    worker 2's home index) are both still true of that broken log, so they
    never caught it.
    """
    config = _config(max_batch=1)
    with _slot_map(config, (0, 1, 2)) as slots_map:
        launcher = _EventLauncher(_TagEvaluator(), slots_map)
        with _serving(slots_map, launcher, config, launcher.release_all):
            ticket0 = _ring(slots_map[0], _worker_request(0))
            assert _wait_until(lambda: len(launcher.handles) == 1)

            ticket1 = _ring(slots_map[1], _worker_request(1))
            assert _wait_until(lambda: ("stage", 1) in launcher.log)
            # The server is now blocked inside N's result(): worker 2 rings
            # into exactly that window, after N+1 was already admitted.
            ticket2 = _ring(slots_map[2], _worker_request(2))
            launcher.auto_complete = True  # let the rest of the chain run free
            launcher.handles[0].complete()

            assert _wait_until(lambda: int(slots_map[2].response_seq[0]) == ticket2)

        assert launcher.batches[1] == [1], "worker 2 was pulled into N+1"
        home = launcher.batches.index([2])
        assert home > 1, "worker 2 was not deferred to a later batch"
        assert launcher.batches == [[0], [1], [2]], (
            "a (worker, ticket) pair was launched twice -- a scan ran between "
            "the prepare's admit and N+1's launch"
        )
        assert int(slots_map[0].response_seq[0]) == ticket0
        assert int(slots_map[1].response_seq[0]) == ticket1
    assert launcher.violations == []


def test_always_ready_handles_never_prepare_early() -> None:
    """On an always-ready handle (the CPU path), C4' is never taken.

    :class:`inference._ReadyHandle` is always ready in production; here the
    mock's handles are created ready from the start, so ``handle.query()`` is
    always true. That alone is not enough to exercise the guard this test
    protects (``if not handle.query() and pending:``, inference.py:3998): if
    ``pending`` is always empty whenever the in-flight check runs -- as it was
    in a worker-at-a-time ring/wait pattern -- a version of the guard that
    drops the ``not handle.query()`` half entirely (``if pending:``) is never
    actually put to the test, because its extra condition is never false
    while the dropped one is true (finding F1 of
    ``docs/reviews/kom1239-u2-premerge-review.md``).

    ``max_batch=1`` makes the ceiling 1 row regardless of lane count, and
    each round's four workers ring before the dropped condition is even
    checked: ``pending`` therefore holds several already-collected tickets
    at every one of that round's four admissions, while the handle in
    flight each time is ready the instant it is created. That is exactly
    the state the mutant needs to differ from the real guard in: it would
    take the C4' branch -- stage the next batch, *then* publish (``result``)
    the one still in flight -- on every one of these checks, instead of
    publishing first and gathering the next batch only afterwards. The whole
    log is checked, not just one admission, so a single round already drives
    the check three times (batches 1, 2 and 3 off batch 0's pending
    leftovers); two more rounds repeat it under fresh state. Each round uses
    its own four workers, never reused -- the shared ``_EventLauncher``'s
    ``violations`` check reads a worker's *current* ``request_seq``, so
    re-ringing the same worker between rounds (a legitimate resubmission,
    see test 7) would make that check misfire here for a reason that has
    nothing to do with this finding. No ``("stage", k)`` for ``k >= 1`` may
    ever precede its own ``("result", k - 1)``.
    """
    config = _config(max_batch=1)
    rounds = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11))
    worker_ids = tuple(worker_id for round_ids in rounds for worker_id in round_ids)
    requests = {worker_id: _worker_request(worker_id) for worker_id in worker_ids}

    def _ring_round(round_ids: tuple[int, ...]) -> dict[int, int]:
        return {
            worker_id: _ring(slots_map[worker_id], requests[worker_id])
            for worker_id in round_ids
        }

    def _all_answered(tickets: dict[int, int]) -> Callable[[], bool]:
        return lambda: all(
            int(slots_map[worker_id].response_seq[0]) == ticket
            for worker_id, ticket in tickets.items()
        )

    with _slot_map(config, worker_ids) as slots_map:
        launcher = _EventLauncher(_TagEvaluator(), slots_map)
        launcher.auto_complete = True

        # Round 0: every doorbell of the first round rings before the server
        # thread exists, so the very first scan collects all four at once,
        # deterministically (no race to win) -- the ceiling admits one, and
        # the other three are what makes `pending` non-empty at every one of
        # the next three in-flight checks.
        tickets = _ring_round(rounds[0])
        with _serving(slots_map, launcher, config, launcher.release_all):
            assert _wait_until(_all_answered(tickets))

            for round_ids in rounds[1:]:
                # Let the loop drain to its idle sleep before the next
                # round's four (fresh) doorbells ring together, so they are
                # seen as one burst rather than admitted one at a time as
                # they trickle in -- the same reason test 2 anchors on a
                # sleep.
                time.sleep(0.02)
                tickets = _ring_round(round_ids)
                assert _wait_until(_all_answered(tickets))

    stage_at = {
        index: pos for pos, (kind, index) in enumerate(launcher.log) if kind == "stage"
    }
    result_at = {
        index: pos for pos, (kind, index) in enumerate(launcher.log) if kind == "result"
    }
    assert len(stage_at) == 12, "expected one batch per worker per round"
    for index in stage_at:
        if index == 0:
            continue
        assert index - 1 in result_at, f"batch {index} staged with no result for {index - 1}"
        assert result_at[index - 1] < stage_at[index], (
            f"stage {index} at {stage_at[index]} precedes result {index - 1} at "
            f"{result_at[index - 1]}: an always-ready handle prepared early"
        )
    assert launcher.violations == []


def _tagged_request(
    worker_id: int, ticket: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """A request tagged with BOTH halves a resubmitting worker needs tracked.

    Plane 0 stays worker_id + 1, exactly :func:`_worker_request`'s own
    convention -- the shared :func:`_batch_ids` (and therefore
    :class:`_EventLauncher`'s own "previous batch answered" check) reads that
    plane and nothing else. Plane 1 carries the ticket, which is what lets
    :class:`_PairTaggingEvaluator` tell two of the same worker's trips apart;
    a worker-only tag could not catch a resubmitted worker being handed a
    stale answer, because its own worker id would still look right.
    """
    obs, legal = _worker_request(worker_id)
    obs[1] = float(ticket)
    return obs, legal


class _PairTaggingEvaluator:
    """Answers every row with its own ``(worker, ticket)``, and remembers who asked.

    Ported from the review's ad-hoc stress harness
    (``docs/reviews/kom1239-u2-review-stress-i1.py``), as a
    :class:`~komugi.selfplay.inference.BatchEvaluator` rather than a bare
    launcher: :attr:`batches` is appended in the exact same call
    :class:`_EventLauncher`'s own (worker-only) ``batches`` list is, so the
    two stay index-aligned, and a test can check for a duplicated
    ``(worker, ticket)`` pair here without needing the ticket to also survive
    the shared ``_batch_ids`` decode.
    """

    def __init__(self) -> None:
        self.batches: list[list[tuple[int, int]]] = []

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        pairs = [
            (int(round(float(row[0, 0, 0]))) - 1, int(round(float(row[1, 0, 0]))))
            for row in obs
        ]
        self.batches.append(pairs)
        rows = obs.shape[0]
        tags = np.asarray(
            [float(worker_id * 1_000_000 + ticket) for worker_id, ticket in pairs],
            dtype=np.float32,
        )
        wdl = np.zeros((rows, 3), dtype=np.float32)
        wdl[:, 0] = 1.0
        return NetEval(
            policy_logits=np.zeros((rows, legal.shape[1]), dtype=np.float32),
            wdl=wdl,
            moves_left=tags,
        )


def test_resubmitting_workers_never_get_a_double_or_foreign_answer() -> None:
    """A continuous-resubmission stress of I1 (finding F3): never twice, never another's.

    Four workers, 50 round trips each (200 total), each resubmitting the
    instant its own answer lands -- the shape of the review's ad-hoc stress
    harness, ported here as a bounded unit test. ``max_batch=2`` makes the
    ceiling 2 rows across the 4 clients (``max_wave=1``), and
    ``complete_after`` schedules every handle's readiness on a short
    :class:`threading.Timer` rather than immediately, so a later batch's
    collect regularly finds the in-flight handle still unready and the C4'
    branch (inference.py:3998) actually fires -- not just once, but reliably
    over 200 requests.

    The three things that would let a resubmitting worker be wronged, each
    with its own assertion below:

    * a prepared ``(worker, ticket)`` admitted a second time (the C4' branch
      re-admitting what phase A already has in flight, or `_admit` being
      asked again before its ids are deleted from ``pending`` -- the same
      two mutants F2's test targets, here under sustained resubmission rather
      than one hand-placed window);
    * an answer for the wrong ticket (only reachable if the above happens,
      since each ``(worker, ticket)`` pair is tagged with its own value and
      :class:`_PairTaggingEvaluator` never reuses one);
    * a trip that never gets answered at all (a wedge).

    ``launcher.violations`` is not asserted here: that check reads a
    worker's *current* ``request_seq``, and a worker here resubmits the
    instant it is answered, so it would misfire for a reason that has
    nothing to do with this finding (see test
    ``test_always_ready_handles_never_prepare_early``, which hits the same
    thing and uses fresh workers per round instead).
    """
    trips = 50
    worker_ids = (0, 1, 2, 3)
    config = _config(max_batch=2)
    with _slot_map(config, worker_ids) as slots_map:
        evaluator = _PairTaggingEvaluator()
        launcher = _EventLauncher(evaluator, slots_map)
        launcher.complete_after = 0.001

        answered_counts = {worker_id: 0 for worker_id in worker_ids}
        wrong: list[str] = []
        lock = threading.Lock()

        def worker(worker_id: int) -> None:
            slots = slots_map[worker_id]
            for _trip in range(trips):
                ticket = int(slots.request_seq[0]) + 1
                obs, legal = _tagged_request(worker_id, ticket)
                inference.pack_request(slots, obs, legal)
                slots.request_seq[0] = ticket
                deadline = time.monotonic() + 20.0
                while int(slots.response_seq[0]) != ticket:
                    if time.monotonic() > deadline:
                        with lock:
                            wrong.append(f"worker {worker_id} ticket {ticket} wedged")
                        return
                    time.sleep(0.0005)
                got = float(inference.read_response(slots).moves_left)
                want = float(worker_id * 1_000_000 + ticket)
                with lock:
                    answered_counts[worker_id] += 1
                    if got != want:
                        wrong.append(
                            f"worker {worker_id} ticket {ticket} got {got!r}, want {want!r}"
                        )

        with _serving(slots_map, launcher, config, launcher.release_all):
            threads = [
                threading.Thread(target=worker, args=(worker_id,))
                for worker_id in worker_ids
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(55.0)
            assert not any(thread.is_alive() for thread in threads), (
                "a worker thread never finished its 50 trips"
            )

    assert wrong == [], wrong[:5]
    assert answered_counts == {worker_id: trips for worker_id in worker_ids}, (
        answered_counts
    )

    seen: set[tuple[int, int]] = set()
    duplicates: list[tuple[int, int]] = []
    for batch in evaluator.batches:
        for pair in batch:
            if pair in seen:
                duplicates.append(pair)
            seen.add(pair)
    assert duplicates == [], f"a (worker, ticket) pair was launched twice: {duplicates[:5]}"

    pos = {event: index for index, event in enumerate(launcher.log)}
    c4_fires = sum(
        1
        for k in range(1, len(evaluator.batches))
        if ("result", k - 1) in pos and pos[("stage", k)] < pos[("result", k - 1)]
    )
    assert c4_fires >= 10, f"C4' fired only {c4_fires} times over {trips * len(worker_ids)} trips"
