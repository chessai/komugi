"""Unit tests for KOM-1242: admission by discovery order, not by raw ticket.

:func:`~komugi.selfplay.inference._fairness_order` sorts pending tickets by
``request_seq``, which is only a least-served-first order when every lane's
counter started from the same baseline -- true in :func:`serve_once`'s sync
loop, false under the async bucket loop, where one segment lives for an
entire incarnation and lanes' lifetime ticket counts diverge by thousands
across buckets. :func:`~komugi.selfplay.inference._admit`'s new ``by_age``
parameter walks ``pending`` in insertion (discovery) order instead, which is
comparable across lanes regardless of their lifetime ticket values. These
tests pin that fix: a high-ticket-but-newly-discovered-by-the-server lane is
served promptly under ``by_age=True``, admission order is unaffected by an
arbitrary per-lane ticket offset, and ``serve_once`` (which never passes
``by_age``) keeps today's ticket-ordered behaviour.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import threading
from collections.abc import Iterator, Mapping, Sequence
from multiprocessing import synchronize
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import numpy.typing as npt
import pytest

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


def _config(
    max_batch: int = 4, batch_timeout_ms: float = 0.0, max_wave: int = 1
) -> InferenceConfig:
    """A config shaped for these tests; the window defaults to "do not wait"."""
    return InferenceConfig(
        in_planes=IN_PLANES,
        num_actions=NUM_ACTIONS,
        max_batch=max_batch,
        batch_timeout_ms=batch_timeout_ms,
        max_wave=max_wave,
    )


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


def _wave_request(
    worker_id: int, rows: int, round_index: int = 0
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """An ``R``-row request whose every row *names itself* (KOM-040 b2)."""
    tags = [float(worker_id * 100 + round_index * 10 + row) for row in range(rows)]
    obs = np.stack(
        [np.full((IN_PLANES, 9, 9), tag, dtype=np.float32) for tag in tags]
    )
    legal = np.zeros((rows, NUM_ACTIONS), dtype=np.bool_)
    legal[:, :2] = True
    return obs, legal


def _wave_tags(
    request: tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]],
) -> list[float]:
    """The tags :func:`_wave_request` wrote, in submission order."""
    return _row_tags(request[0])


def _row_tags(obs: npt.NDArray[np.float32]) -> list[float]:
    """Recover the per-row tags of a stacked batch of :func:`_wave_request` rows."""
    return [float(row.reshape(-1)[0]) for row in obs]


def _ring(
    slots: Slots,
    request: tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]] | None = None,
) -> int:
    """Do what :meth:`SlotClient.submit` does up to the doorbell; return the ticket."""
    if request is not None:
        inference.pack_request(slots, request[0], request[1])
    ticket = int(slots.request_seq[0]) + 1
    slots.request_seq[0] = ticket
    return ticket


def _ring_wave(
    slots: Slots, request: tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]
) -> int:
    """:func:`_ring` for a whole wave: ``R`` rows, then ONE doorbell."""
    inference.pack_wave_request(slots, request[0], request[1])
    return _ring(slots)


class _MockHandle:
    """A :class:`ForwardHandle` whose readiness the test flips explicitly."""

    def __init__(self, evaluation: NetEval, ready: bool = False) -> None:
        self._evaluation = evaluation
        self._ready = threading.Event()
        if ready:
            self._ready.set()

    def complete(self) -> None:
        self._ready.set()

    def query(self) -> bool:
        return self._ready.is_set()

    def result(self) -> NetEval:
        if not self._ready.wait(timeout=30.0):
            raise AssertionError("blocked on a handle the test never completed")
        return self._evaluation


def _batch_ids(obs: npt.NDArray[np.float32]) -> list[int]:
    """Recover the worker ids of a stacked batch built by a single-row request."""
    return [int(round(float(row.reshape(-1)[0]))) - 1 for row in obs]


class _MockLauncher:
    """A :class:`ForwardLauncher` handing out manually-completed handles."""

    def __init__(self, evaluator: BatchEvaluator) -> None:
        self._evaluator = evaluator
        self.handles: list[_MockHandle] = []
        self.batches: list[list[int]] = []
        self.tags: list[list[float]] = []
        self.auto_complete = False

    def launch(
        self,
        obs: npt.NDArray[np.float32],
        legal: npt.NDArray[np.bool_],
    ) -> ForwardHandle:
        handle = _MockHandle(self._evaluator.evaluate(obs, legal), self.auto_complete)
        self.batches.append(_batch_ids(obs))
        self.tags.append(_row_tags(obs))
        self.handles.append(handle)
        return handle

    def release_all(self) -> None:
        """Unblock everything, so a test that failed mid-flight still tears down."""
        self.auto_complete = True
        for handle in self.handles:
            handle.complete()


class _TagEchoEvaluator:
    """A :class:`BatchEvaluator` that answers each row with its own tag."""

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        tags = np.asarray(_row_tags(obs), dtype=np.float32)
        return NetEval(
            policy_logits=np.asarray(
                np.repeat(tags[:, None], legal.shape[1], axis=1), dtype=np.float32
            ),
            wdl=np.asarray(np.repeat(tags[:, None], 3, axis=1), dtype=np.float32),
            moves_left=tags.copy(),
        )


# --------------------------------------------------------------------------
# KOM-1242: async bucket-loop starvation of a high-ticket, newly-discovered
# lane under serve_pipelined's by_age=True admission.
# --------------------------------------------------------------------------


class _ChurningLauncher(_MockLauncher):
    """A :class:`_MockLauncher` that re-rings the previous batch's workers.

    Models the post-boundary herd deterministically, single-threaded: inside
    ``launch`` -- the one place a test controls what happens between batches
    N-1 and N -- every worker from the PREVIOUS launch, except slot 7, packs
    a fresh wave and rings its doorbell. This is safe (never two tickets in
    flight for the same worker) only because :func:`inference.serve_pipelined`
    publishes batch N-1 before it launches batch N (its own docstring, "In
    flight"): by the time ``launch`` runs for N, every worker in N-1's batch
    has already had its ``response_seq`` written. Slot 7 is never re-rung, so
    its single pre-loaded wave (KOM-1242's 10,000-ahead ticket) is the only
    thing left to admit once every other lane has cycled through once.
    """

    def __init__(
        self,
        evaluator: BatchEvaluator,
        slots_map: Mapping[int, Slots],
        stop_event: synchronize.Event,
        max_launches: int,
        tag_to_worker: dict[float, int],
    ) -> None:
        super().__init__(evaluator)
        self.auto_complete = True
        self._slots_map = slots_map
        self._stop_event = stop_event
        self._max_launches = max_launches
        self._tag_to_worker = tag_to_worker
        self._previous_batch: list[int] = []
        self._round_indices: dict[int, int] = {worker_id: 1 for worker_id in slots_map}

    def ring(self, worker_id: int, round_index: int) -> None:
        """Ring a fresh wave for ``worker_id``, recording its tags' owner.

        ``_batch_ids`` (the base :class:`_MockLauncher`'s decoder) assumes a
        single-row request; wave tags need their own worker-id lookup, so
        every tag this harness ever writes is recorded here, both for the
        initial preload and for every re-ring :meth:`launch` does below.
        """
        request = _wave_request(worker_id, 4, round_index)
        for tag in _wave_tags(request):
            self._tag_to_worker[tag] = worker_id
        _ring_wave(self._slots_map[worker_id], request)

    def launch(
        self,
        obs: npt.NDArray[np.float32],
        legal: npt.NDArray[np.bool_],
    ) -> ForwardHandle:
        handle = super().launch(obs, legal)
        this_batch = sorted({self._tag_to_worker[tag] for tag in self.tags[-1]})
        for worker_id in self._previous_batch:
            if worker_id != 7:
                round_index = self._round_indices[worker_id]
                self.ring(worker_id, round_index)
                self._round_indices[worker_id] = round_index + 1
        self._previous_batch = this_batch
        if len(self.batches) >= self._max_launches:
            self._stop_event.set()
        return handle


def _run_fairness_harness() -> tuple[_ChurningLauncher, int | None]:
    """Run :func:`inference.serve_pipelined` to exhaustion against 8 slots.

    Slot 7 -- the HIGHEST slot id, so a worker-id-order admission would pass
    the by_age assertion by accident -- has its ``request_seq``/
    ``response_seq`` set 10,000 ahead of every other slot BEFORE it rings,
    modelling a lane whose segment has lived through many prior buckets
    (KOM-1242). All 8 slots ring one 4-row wave before the server starts;
    :class:`_ChurningLauncher` re-rings every other lane's slot the instant
    it is answered, so the server stays saturated exactly as a
    post-boundary herd does, with no threads and no polling: everything
    happens inline inside ``serve_pipelined``'s own call to ``launch``.

    Returns the launcher (so a caller can inspect ``batches``/``tags``) and
    the 1-based launch number in which slot 7's wave was first admitted, or
    ``None`` if it never was within 1,000 launches.
    """
    config = _config(max_batch=4, max_wave=4)
    worker_ids = tuple(range(8))
    offset_round = 1_000_000
    max_launches = 1_000

    with _slot_map(config, worker_ids) as slots_map:
        slots_map[7].request_seq[0] = 10_000
        slots_map[7].response_seq[0] = 10_000

        stop_event = multiprocessing.Event()
        tag_to_worker: dict[float, int] = {}
        launcher = _ChurningLauncher(
            _TagEchoEvaluator(), slots_map, stop_event, max_launches, tag_to_worker
        )

        for worker_id in worker_ids:
            round_index = offset_round if worker_id == 7 else 0
            launcher.ring(worker_id, round_index)

        inference.serve_pipelined(slots_map, launcher, config, stop_event)

    # Capped at `max_launches`: once `stop_event` is set, `serve_pipelined`'s
    # own shutdown drain (its docstring's "I4") flushes every slot still in
    # `pending` -- including slot 7 -- by design, however it got there. That
    # drain is not part of what either assertion is about; only the launches
    # the running server actually overlapped are.
    target_tag = float(7 * 100 + offset_round * 10)
    launch_number = next(
        (
            index + 1
            for index, tags in enumerate(launcher.tags[:max_launches])
            if target_tag in tags
        ),
        None,
    )
    return launcher, launch_number


def test_an_offset_ticket_is_served_within_the_queue_ahead_of_it() -> None:
    """A lane whose lifetime ticket is 10,000 ahead must not starve.

    Under ``by_age=True`` (the production default), the first scan discovers
    slots 0-7 in id order; at ``max_batch=4`` and ``max_wave=4`` exactly one
    4-row wave fits per forward, and :class:`_ChurningLauncher` re-rings every
    answered worker BEHIND slot 7 (it is never re-rung, and nothing can be
    inserted ahead of an existing ``pending`` entry -- see
    :func:`inference._admit`'s docstring). Slot 7 must therefore be admitted
    on EXACTLY the 8th launch: not earlier (7 older entries precede it) and
    not later (nothing can cut in front of it once discovered).
    """
    _, launch_number = _run_fairness_harness()
    assert launch_number == 8, (
        f"by_age=True must admit slot 7 on the 8th launch (8 discovery-order "
        f"entries, one admitted per forward); got {launch_number!r}"
    )


def test_the_harness_starves_the_offset_slot_under_ticket_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The harness genuinely saturates: ticket order starves slot 7 in it.

    Forces every :func:`inference._admit` call ``serve_pipelined`` makes to
    ``by_age=False`` (lowest ``_fairness_order`` ticket first), whatever it
    was actually passed. Slot 7's ticket (~10,000) never falls below the
    other lanes' -- each re-ring starts that lane's ticket near 1 and it
    climbs by roughly one per cycle, nowhere near 10,000 inside 1,000
    launches -- so slot 7 must appear in NONE of them. This is what makes
    ``test_an_offset_ticket_is_served_within_the_queue_ahead_of_it`` a real
    discriminator between the two admission orders, rather than a test that
    would pass regardless of which one ``serve_pipelined`` used.
    """
    real_admit = inference._admit

    def ticket_order_admit(
        slots_map: Mapping[int, Slots],
        pending: Mapping[int, int],
        ceiling_rows: int,
        config: InferenceConfig,
        *,
        by_age: bool = False,
    ) -> tuple[list[inference._Admission], list[int]]:
        return real_admit(slots_map, pending, ceiling_rows, config, by_age=False)

    monkeypatch.setattr(inference, "_admit", ticket_order_admit)

    _, launch_number = _run_fairness_harness()
    assert launch_number is None, (
        f"the harness must saturate the server under ticket order too, "
        f"starving slot 7 for all 1,000 launches; it was instead first "
        f"served on launch {launch_number!r}"
    )


def test_pipelined_admission_is_invariant_to_a_ticket_offset() -> None:
    """``by_age`` admission order never depends on ticket magnitude.

    Six slots with mixed wave widths (1-4 rows; ceiling 4 rows) are admitted
    through 40 simulated forwards, each one calling ``_admit(..., by_age=True)``
    and then deleting and re-inserting (at the end, with ``ticket + 1``) every
    admitted worker -- exactly :func:`serve_pipelined`'s own update to
    ``pending``. Run twice, identical except that every one of slot 3's
    tickets carries an extra +100,000: since ``by_age`` never reads ticket
    magnitude, the two admitted-worker-id sequences must be identical.
    """
    config = _config(max_batch=4, max_wave=4)
    ceiling_rows = 4
    widths = {0: 4, 1: 1, 2: 2, 3: 3, 4: 1, 5: 4}
    forwards = 40

    def simulate(offset_worker: int | None) -> list[list[int]]:
        with _slot_map(config, tuple(widths)) as slots_map:
            pending: dict[int, int] = {}
            for worker_id, width in widths.items():
                slots_map[worker_id].row_count[0] = width
                offset = 100_000 if worker_id == offset_worker else 0
                pending[worker_id] = 1 + offset

            sequences: list[list[int]] = []
            for _ in range(forwards):
                admitted, poisoned = inference._admit(
                    slots_map, pending, ceiling_rows, config, by_age=True
                )
                assert not poisoned
                sequences.append([admission.worker_id for admission in admitted])
                for admission in admitted:
                    del pending[admission.worker_id]
                for admission in admitted:
                    offset = 100_000 if admission.worker_id == offset_worker else 0
                    pending[admission.worker_id] = admission.ticket + 1 + offset
                    slots_map[admission.worker_id].row_count[0] = widths[
                        admission.worker_id
                    ]
            return sequences

    baseline = simulate(offset_worker=None)
    offset = simulate(offset_worker=3)
    assert baseline == offset, (
        "admission order under by_age=True changed when slot 3's tickets were "
        "offset by +100,000 -- by_age must never read ticket magnitude"
    )


def test_by_age_walks_pending_in_discovery_order_and_serve_once_keeps_ticket_order() -> (
    None
):
    """``by_age=True`` is discovery order; ``_admit`` without it stays today's.

    Tickets that DISAGREE with insertion order: slots are discovered (and so
    inserted into ``pending``) in the order 2, 0, 1, but carry tickets 9, 5, 7
    respectively. ``_admit(..., by_age=True)`` must walk the insertion order
    and admit [2, 0] (ticket 1 does not fit behind them, at a 2-row ceiling);
    plain ``_admit`` (the ``serve_once`` path, W4's pin) must still walk
    :func:`~komugi.selfplay.inference._fairness_order` -- lowest ticket first
    -- and admit [0, 1].
    """
    config = _config()
    ceiling_rows = 2
    with _slot_map(config, (2, 0, 1)) as slots_map:
        for worker_id in (0, 1, 2):
            slots_map[worker_id].row_count[0] = 1

        pending: dict[int, int] = {}
        pending[2] = 9
        pending[0] = 5
        pending[1] = 7

        by_age_admitted, by_age_poisoned = inference._admit(
            slots_map, pending, ceiling_rows, config, by_age=True
        )
        assert not by_age_poisoned
        assert [a.worker_id for a in by_age_admitted] == [2, 0]

        ticket_admitted, ticket_poisoned = inference._admit(
            slots_map, pending, ceiling_rows, config
        )
        assert not ticket_poisoned
        assert [a.worker_id for a in ticket_admitted] == [0, 1]
