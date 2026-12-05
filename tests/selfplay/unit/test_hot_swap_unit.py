"""Unit tests for KOM-1240 U3's serving-thread half: hot-swapping weights.

``docs/design/kom1240-unit-contracts.md`` §4 (U3) is the specification, and
this file covers only its serving-thread side: :func:`load_published_state`,
:class:`SwapRefused`, :meth:`AsyncEvaluator.apply_state` and its three
guards, and :func:`serve_pipelined`'s ``swap`` keyword with its exactly-two
call sites. U3b's ``_HotSwap`` (the loader thread, acks,
``ShardServer``/``serve_shard`` plumbing) is a separate unit and tested
elsewhere; the stub swap points here (:class:`_LoggingSwap`) satisfy
``_SwapPoint`` with nothing behind them, which is deliberate -- it is what
lets the loop's two call sites be pinned ahead of and independently from
whatever eventually staffs them.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import threading
import time
from collections.abc import Callable, Iterator
from multiprocessing import synchronize
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.engine.observation import PLANE_MAP_VERSION
from komugi.selfplay import inference
from komugi.selfplay.inference import (
    AsyncEvaluator,
    BatchEvaluator,
    ForwardHandle,
    InferenceConfig,
    NetEval,
    Slots,
    SwapRefused,
)
from komugi.train.checkpoint import (
    IN_PLANES_KEY,
    PLANE_MAP_VERSION_KEY,
    save_checkpoint,
)

IN_PLANES = 4
NUM_ACTIONS = 9


def _config(max_batch: int) -> InferenceConfig:
    """A config with no idle window, so collects close the instant they can."""
    return InferenceConfig(
        in_planes=IN_PLANES,
        num_actions=NUM_ACTIONS,
        max_batch=max_batch,
        batch_timeout_ms=0.0,
    )


def _tiny_bn_model() -> torch.nn.Module:
    """A CPU model with both a parameter and a BatchNorm buffer to swap."""
    return torch.nn.Sequential(
        torch.nn.Conv2d(IN_PLANES, 4, 3, padding=1),
        torch.nn.BatchNorm2d(4),
    )


def _data_ptrs(model: torch.nn.Module) -> dict[str, int]:
    """Every named parameter's and buffer's storage address, by name."""
    ptrs: dict[str, int] = {}
    for param_name, param in model.named_parameters():
        ptrs[param_name] = param.data_ptr()
    for buffer_name, buffer in model.named_buffers():
        ptrs[buffer_name] = buffer.data_ptr()
    return ptrs


# --------------------------------------------------------------------------- #
# apply_state and its three guards
# --------------------------------------------------------------------------- #


def test_apply_state_copies_in_place_and_keeps_every_data_ptr() -> None:
    """A full state dict from a second net lands byte-for-byte, same storage."""
    config = _config(max_batch=4)
    model = _tiny_bn_model()
    evaluator = AsyncEvaluator(model, config)
    before = _data_ptrs(model)

    donor_state = _tiny_bn_model().state_dict()
    evaluator.apply_state(donor_state)

    after = _data_ptrs(model)
    assert before == after
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, donor_state[name]), name


def test_apply_state_refuses_under_swap_module_params_flag() -> None:
    """``torch.__future__``'s swap-on-conversion flag refuses the swap outright."""
    config = _config(max_batch=4)
    model = _tiny_bn_model()
    evaluator = AsyncEvaluator(model, config)
    state = _tiny_bn_model().state_dict()

    original = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        with pytest.raises(SwapRefused):
            evaluator.apply_state(state)
    finally:
        torch.__future__.set_swap_module_params_on_conversion(original)
    assert torch.__future__.get_swap_module_params_on_conversion() == original


class _StubToken:
    def __init__(self, outstanding: bool) -> None:
        self.outstanding = outstanding


class _StubGraph:
    """Just enough of :class:`inference._GraphRunner` for the outstanding guard."""

    def __init__(self, outstanding: bool) -> None:
        self.token = _StubToken(outstanding)


def test_apply_state_refuses_with_an_outstanding_replay() -> None:
    """A graph whose last replay's answer is unread refuses the swap."""
    config = _config(max_batch=4)
    model = _tiny_bn_model()
    evaluator = AsyncEvaluator(model, config)
    evaluator._graph = _StubGraph(outstanding=True)  # type: ignore[assignment]
    state = _tiny_bn_model().state_dict()

    with pytest.raises(SwapRefused):
        evaluator.apply_state(state)


def test_a_rebinding_load_trips_the_data_ptr_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``load_state_dict`` that rebinds storage (``assign=True``) is caught after the fact."""
    config = _config(max_batch=4)
    model = _tiny_bn_model()
    evaluator = AsyncEvaluator(model, config)
    state = _tiny_bn_model().state_dict()

    original_load = torch.nn.Module.load_state_dict

    def _rebinding_load(
        self: torch.nn.Module,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ) -> object:
        return original_load(self, state_dict, strict=strict, assign=True)

    monkeypatch.setattr(torch.nn.Module, "load_state_dict", _rebinding_load)

    with pytest.raises(SwapRefused):
        evaluator.apply_state(state)


def test_load_published_state_round_trips_a_saved_checkpoint(
    tmp_path: Path,
) -> None:
    """Loads exactly what :func:`~komugi.train.checkpoint.save_checkpoint` wrote.

    ``meta`` stamps the plane keys directly rather than through
    :func:`~komugi.train.checkpoint.plane_meta`'s stem-shape inference,
    which has nothing to find on this module-shaped test model -- the point
    here is :func:`load_published_state`'s plumbing, not the stamp itself.
    """
    model = _tiny_bn_model()
    state = model.state_dict()
    meta = {IN_PLANES_KEY: IN_PLANES, PLANE_MAP_VERSION_KEY: PLANE_MAP_VERSION}
    path = save_checkpoint(tmp_path, 7, state, {}, meta)

    loaded = inference.load_published_state(str(path), IN_PLANES)

    assert loaded.step == 7
    assert loaded.path == str(path)
    for name, tensor in state.items():
        assert torch.equal(loaded.state[name], tensor), name


def test_load_published_state_refuses_a_plane_count_mismatch(
    tmp_path: Path,
) -> None:
    """A checkpoint stamped for a different plane count is refused, not loaded."""
    model = _tiny_bn_model()
    state = model.state_dict()
    meta = {IN_PLANES_KEY: IN_PLANES + 1, PLANE_MAP_VERSION_KEY: PLANE_MAP_VERSION}
    path = save_checkpoint(tmp_path, 1, state, {}, meta)

    with pytest.raises(ValueError):
        inference.load_published_state(str(path), IN_PLANES)


def test_load_published_state_refuses_a_missing_checkpoint(tmp_path: Path) -> None:
    """A directory with nothing loadable in it is a loud refusal, not a fresh net."""
    with pytest.raises(FileNotFoundError):
        inference.load_published_state(str(tmp_path), IN_PLANES)


# --------------------------------------------------------------------------- #
# serve_pipelined's two swap points
# --------------------------------------------------------------------------- #


def _worker_request(
    worker_id: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """A request that names its owner: every cell holds ``worker_id + 1``."""
    obs = np.full((IN_PLANES, 9, 9), float(worker_id + 1), dtype=np.float32)
    return obs, np.ones(NUM_ACTIONS, dtype=np.bool_)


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
    config: InferenceConfig, worker_ids: tuple[int, ...]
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
    """A :class:`ForwardHandle` whose readiness the test flips explicitly."""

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


class _TagEvaluator:
    """A tiny :class:`BatchEvaluator`: no network, just a finite valid answer."""

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        rows = obs.shape[0]
        wdl = np.zeros((rows, 3), dtype=np.float32)
        wdl[:, 0] = 1.0
        return NetEval(
            policy_logits=np.zeros((rows, legal.shape[1]), dtype=np.float32),
            wdl=wdl,
            moves_left=np.zeros(rows, dtype=np.float32),
        )


class _EventLauncher:
    """A :class:`ForwardLauncher` that logs ``stage``/``launch``/``result`` events.

    Ported in spirit from ``test_overlap_prepare_unit.py``'s
    ``_EventLauncher`` (:class:`_EventHandle` likewise), trimmed to what the
    swap-point tests need: the ordering of a ``swap`` event, which
    :class:`_LoggingSwap` appends to this same ``log``, against ``stage``,
    ``launch`` and ``result``.
    """

    def __init__(self, evaluator: BatchEvaluator) -> None:
        self._evaluator = evaluator
        self.log: list[tuple[str, int]] = []
        self.handles: list[_EventHandle] = []
        self.auto_complete = False

    def staging(self, rows: int) -> npt.NDArray[np.float32] | None:
        self.log.append(("stage", len(self.handles)))
        return None

    def launch(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> ForwardHandle:
        index = len(self.handles)
        self.log.append(("launch", index))
        handle = _EventHandle(
            self, index, self._evaluator.evaluate(obs, legal), self.auto_complete
        )
        self.handles.append(handle)
        return handle

    def release_all(self) -> None:
        """Unblock everything, so a test that failed mid-flight still tears down."""
        self.auto_complete = True
        for handle in self.handles:
            handle.complete()


class _LoggingSwap:
    """A stub ``_SwapPoint`` that records every ``apply_pending`` call.

    Nothing is staged behind it -- that is U3b's ``_HotSwap`` -- which is
    exactly the point: these tests pin *where* ``serve_pipelined`` calls
    ``apply_pending``, not what it does once called.
    """

    def __init__(self, log: list[tuple[str, int]]) -> None:
        self._log = log
        self.calls = 0

    def apply_pending(self) -> None:
        self.calls += 1
        self._log.append(("swap", self.calls))


@contextlib.contextmanager
def _serving(
    slots_map: dict[int, Slots],
    launcher: _EventLauncher,
    config: InferenceConfig,
    release: Callable[[], None] = lambda: None,
    swap: _LoggingSwap | None = None,
) -> Iterator[synchronize.Event]:
    """Run :func:`serve_pipelined` in a thread; yield its stop event."""
    stop = multiprocessing.Event()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            inference.serve_pipelined(slots_map, launcher, config, stop, swap=swap)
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


def _positions(log: list[tuple[str, int]], kind: str) -> dict[int, int]:
    """Map each event's `idx` to the `log` position of its `kind` event."""
    return {idx: pos for pos, (event_kind, idx) in enumerate(log) if event_kind == kind}


def test_swap_runs_only_after_publish_and_before_the_next_launch() -> None:
    """Drives both the C4' branch and the steady-state branch off one chain.

    Three single-row workers under ``max_batch=1`` (the style of
    ``test_overlap_prepare_unit.py``'s C4' tests): ringing workers 1 and 2
    while worker 0's handle is still unready forces the prepare-then-launch
    branch (serve_pipelined's second swap point, between ``_publish(0)`` and
    ``launch(1)``); worker 2 then rides into batch 2 through the ordinary
    idle-to-busy path (the first swap point, at the top of the loop). Every
    ``swap`` event in the log must fall strictly between some batch's
    ``result`` and the next batch's ``launch`` -- never between a ``launch``
    and its own ``result``.
    """
    config = _config(max_batch=1)
    worker_ids = (0, 1, 2)
    with _slot_map(config, worker_ids) as slots_map:
        launcher = _EventLauncher(_TagEvaluator())
        swap = _LoggingSwap(launcher.log)
        with _serving(slots_map, launcher, config, launcher.release_all, swap=swap):
            _ring(slots_map[0], _worker_request(0))
            assert _wait_until(lambda: len(launcher.handles) == 1)

            _ring(slots_map[1], _worker_request(1))
            _ring(slots_map[2], _worker_request(2))
            assert _wait_until(lambda: ("stage", 1) in launcher.log)

            launcher.handles[0].complete()
            assert _wait_until(lambda: len(launcher.handles) == 2)

            launcher.handles[1].complete()
            assert _wait_until(lambda: len(launcher.handles) == 3)

            launcher.handles[2].complete()
            assert _wait_until(
                lambda: all(int(slots_map[w].response_seq[0]) > 0 for w in worker_ids)
            )

    log = launcher.log
    launches = _positions(log, "launch")
    results = _positions(log, "result")
    swap_positions = [pos for pos, (kind, _idx) in enumerate(log) if kind == "swap"]
    assert swap_positions, "apply_pending was never called"

    for idx, launch_pos in launches.items():
        result_pos = results.get(idx)
        if result_pos is not None:
            assert not any(launch_pos < pos < result_pos for pos in swap_positions), (
                idx,
                log,
            )
        previous_result_pos = results.get(idx - 1) if idx > 0 else None
        if previous_result_pos is not None:
            assert any(
                previous_result_pos < pos < launch_pos for pos in swap_positions
            ), (idx, log)


def test_an_idle_server_applies_a_pending_swap() -> None:
    """With no doorbell ever rung, the idle loop still calls ``apply_pending``.

    Every idle pass re-enters the top of ``if handle is None:``
    (``serve_pipelined``'s first swap point), so a swap is applied promptly
    even on a shard nobody is submitting to -- the case the contract calls
    out by name: a lane parked at a bucket gate must not leave the serving
    net stale.
    """
    config = _config(max_batch=4)
    with _slot_map(config, (0,)) as slots_map:
        launcher = _EventLauncher(_TagEvaluator())
        swap = _LoggingSwap(launcher.log)
        with _serving(slots_map, launcher, config, launcher.release_all, swap=swap):
            assert _wait_until(lambda: swap.calls >= 1, timeout_s=5.0)
        assert launcher.handles == []


def test_swap_none_never_calls_apply_pending() -> None:
    """``swap=None`` is the byte-identical path: no calls, no behaviour change."""
    config = _config(max_batch=4)
    with _slot_map(config, (0,)) as slots_map:
        launcher = _EventLauncher(_TagEvaluator())
        with _serving(slots_map, launcher, config, launcher.release_all, swap=None):
            ticket0 = _ring(slots_map[0], _worker_request(0))
            launcher.auto_complete = True
            assert _wait_until(lambda: int(slots_map[0].response_seq[0]) == ticket0)
        assert ("swap", 1) not in launcher.log
