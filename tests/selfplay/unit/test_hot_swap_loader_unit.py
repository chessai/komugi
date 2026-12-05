"""Unit tests for KOM-1240 U3b: the hot-swap loader (``_HotSwap``).

``docs/design/kom1240-unit-contracts.md`` §4 (U3) is the specification; this
file covers its loader half on CPU: the loader thread polling the
:class:`~komugi.selfplay.asyncloop.PublishCell`, key/shape checks, the ack's
:func:`~komugi.train.digest.canonical_digest` over the fp32 *source* state,
newest-only staging, ok/failed acks, startup convergence, ``close()``, and
``ShardServer.serve(swap=...)`` driven in-process. The serving-thread half
(``apply_state``, the two swap points) is pinned in ``test_hot_swap_unit.py``.
"""

from __future__ import annotations

import multiprocessing
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import pytest
import torch
from torch import nn

from komugi.selfplay import inference
from komugi.selfplay.asyncloop import (
    LoadedState,
    PublishCell,
    SwapAck,
    SwapSpec,
    read_swap_acks,
)
from komugi.selfplay.inference import (
    AsyncEvaluator,
    InferenceConfig,
    InProcessEvaluator,
    NetEval,
    ShardServer,
    SlotClient,
    SlotHandle,
    SwapRefused,
)
from komugi.train.digest import canonical_digest, parameter_keys

IN_PLANES = 4
NUM_ACTIONS = 9
BOARD = 9
POLL_S = 0.01


class _Out(NamedTuple):
    policy_logits: torch.Tensor
    wdl_logits: torch.Tensor
    moves_left: torch.Tensor


class _SwapNet(nn.Module):
    """A tiny net with parameters *and* BatchNorm buffers, seeded per instance."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(IN_PLANES, 2, 1)
        self.bn = nn.BatchNorm2d(2)
        self.head = nn.Linear(2 * BOARD * BOARD, NUM_ACTIONS + 4)
        generator = torch.Generator().manual_seed(seed)
        running_mean, running_var = self.bn.running_mean, self.bn.running_var
        assert running_mean is not None and running_var is not None
        with torch.no_grad():
            for tensor in [*self.parameters(), running_mean]:
                tensor.copy_(torch.randn(tensor.shape, generator=generator) * 0.3)
            running_var.copy_(
                torch.rand(running_var.shape, generator=generator) + 0.5
            )
        self.eval()

    def forward(self, x: torch.Tensor) -> _Out:
        hidden = self.bn(self.conv(x)).flatten(1)
        y = self.head(hidden)
        return _Out(
            y[:, :NUM_ACTIONS], y[:, NUM_ACTIONS : NUM_ACTIONS + 3], y[:, -1]
        )


def _config() -> InferenceConfig:
    return InferenceConfig(
        in_planes=IN_PLANES,
        num_actions=NUM_ACTIONS,
        max_batch=4,
        batch_timeout_ms=0.0,
        request_timeout_s=30.0,
    )


class _DictLoader:
    """A ``(path, in_planes) -> LoadedState`` over in-memory states, logging calls."""

    def __init__(self, states: Mapping[str, Mapping[str, torch.Tensor]]) -> None:
        self._states = states
        self.calls: list[str] = []

    def __call__(self, path: str, in_planes: int) -> LoadedState:
        assert in_planes == IN_PLANES
        self.calls.append(path)
        if path not in self._states:
            raise FileNotFoundError(f"no checkpoint at {path!r}")
        return LoadedState(
            step=100 + len(self.calls), path=path, state=self._states[path]
        )


def _wait_until(predicate: Callable[[], bool], timeout_s: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.002)
    return predicate()


def _staged_is(hot_swap: inference._HotSwap, publish: int) -> Callable[[], bool]:
    return lambda: hot_swap.staged_publish == publish


def _acks(ack_dir: Path) -> tuple[SwapAck, ...]:
    return read_swap_acks(ack_dir).get(0, ())


def _cell() -> PublishCell:
    return PublishCell(multiprocessing.get_context("spawn"))


def _state_equal(model: nn.Module, state: Mapping[str, torch.Tensor]) -> bool:
    return all(
        torch.equal(tensor, state[name].to(tensor.dtype))
        for name, tensor in model.state_dict().items()
    )


class _Rig(NamedTuple):
    model: nn.Module
    evaluator: AsyncEvaluator
    hot_swap: inference._HotSwap
    cell: PublishCell
    loader: _DictLoader
    ack_dir: Path


def _rig(
    tmp_path: Path,
    states: Mapping[str, Mapping[str, torch.Tensor]],
    cell: PublishCell | None = None,
) -> _Rig:
    model = _SwapNet(0)
    config = _config()
    evaluator = AsyncEvaluator(model, config)
    cell = cell if cell is not None else _cell()
    loader = _DictLoader(states)
    ack_dir = tmp_path / "swap_acks"
    spec = SwapSpec(cell=cell, shard_index=0, ack_dir=str(ack_dir), poll_s=POLL_S, loader=loader)
    hot_swap = inference._HotSwap(evaluator, model, spec, config)
    return _Rig(model, evaluator, hot_swap, cell, loader, ack_dir)


# --------------------------------------------------------------------------- #
# the loader
# --------------------------------------------------------------------------- #


def test_loader_skips_to_the_newest_publish(tmp_path: Path) -> None:
    """Three publishes, none applied in between: one ok ack, for publish 3.

    Each publish is staged before the next lands, so this pins *replacement*
    of an unapplied staged state, not merely a loader too slow to see 1 and 2.
    """
    states = {f"ckpt{k}": _SwapNet(k).state_dict() for k in (1, 2, 3)}
    rig = _rig(tmp_path, states)
    try:
        for k in (1, 2, 3):
            rig.cell.publish(f"ckpt{k}")
            assert _wait_until(_staged_is(rig.hot_swap, k))
        rig.hot_swap.apply_pending()
        assert rig.hot_swap.staged_publish is None
        assert _wait_until(lambda: len(_acks(rig.ack_dir)) == 1)
    finally:
        rig.hot_swap.close()

    (ack,) = _acks(rig.ack_dir)
    assert ack.ok and ack.publish == 3 and ack.path == "ckpt3"
    assert ack.data_ptr_stable and ack.error is None and ack.shard == 0
    assert _state_equal(rig.model, states["ckpt3"])
    # The model never saw 1 or 2: apply_pending ran once, on the newest.
    rig.hot_swap.apply_pending()
    assert len(_acks(rig.ack_dir)) == 1


def test_three_publishes_before_startup_load_only_the_last(tmp_path: Path) -> None:
    """A loader that starts after three publishes reads the cell once, at 3."""
    states = {f"ckpt{k}": _SwapNet(k).state_dict() for k in (1, 2, 3)}
    cell = _cell()
    for k in (1, 2, 3):
        cell.publish(f"ckpt{k}")
    rig = _rig(tmp_path, states, cell=cell)
    try:
        assert _wait_until(lambda: rig.hot_swap.staged_publish == 3)
        rig.hot_swap.apply_pending()
    finally:
        rig.hot_swap.close()
    assert rig.loader.calls == ["ckpt3"]
    (ack,) = _acks(rig.ack_dir)
    assert ack.ok and ack.publish == 3


def test_a_bad_publish_is_refused_with_an_ack_and_serving_continues(
    tmp_path: Path,
) -> None:
    """Unloadable and misshapen publishes are acked ``ok=False``; serving goes on.

    Driven through ``ShardServer.serve(swap=...)`` in a thread: after both
    bad publishes the server still answers with the original weights, then
    a good publish lands and the answers follow it.
    """
    config = _config()
    good = _SwapNet(5)
    misshapen = _SwapNet(6).state_dict()
    misshapen["head.bias"] = torch.zeros(NUM_ACTIONS + 5)
    states = {"good": good.state_dict(), "misshapen": misshapen}
    loader = _DictLoader(states)
    cell = _cell()
    ack_dir = tmp_path / "swap_acks"
    spec = SwapSpec(cell=cell, shard_index=0, ack_dir=str(ack_dir), poll_s=POLL_S, loader=loader)

    obs, legal = _request(seed=3)
    original = _expected(_SwapNet(0), obs, legal)
    after = _expected(_SwapNet(5), obs, legal)

    created = inference.create_slots(config)
    shm_name = str(created.shm.name)
    stop = multiprocessing.get_context("spawn").Event()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            ShardServer(lambda: _SwapNet(0), config, [SlotHandle(shm_name, 0)]).serve(
                stop, swap=spec
            )
        except BaseException as error:  # noqa: BLE001 -- re-raised below
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    client = SlotClient(shm_name, 0, config)
    try:
        cell.publish("missing")
        assert _wait_until(lambda: len(_acks(ack_dir)) == 1)
        cell.publish("misshapen")
        assert _wait_until(lambda: len(_acks(ack_dir)) == 2)
        missing_ack, misshapen_ack = _acks(ack_dir)
        assert not missing_ack.ok and missing_ack.publish == 1
        assert missing_ack.error is not None and "load failed" in missing_ack.error
        assert missing_ack.sha256 is None
        assert not misshapen_ack.ok and misshapen_ack.publish == 2
        assert misshapen_ack.error is not None
        assert "shape mismatch" in misshapen_ack.error
        assert thread.is_alive() and not errors

        _assert_answer(client.submit(obs, legal), original)

        cell.publish("good")
        assert _wait_until(lambda: len(_acks(ack_dir)) == 3)
        good_ack = _acks(ack_dir)[2]
        assert good_ack.ok and good_ack.publish == 3
        _assert_answer(client.submit(obs, legal), after)
    finally:
        stop.set()
        thread.join(30.0)
        client.close()
        created.close()
        created.shm.unlink()
    assert not thread.is_alive()
    if errors:
        raise errors[0]
    # Each publish was tried exactly once: a refused one is not retried.
    assert loader.calls == ["missing", "misshapen", "good"]


def test_a_key_mismatch_is_refused_with_an_ack(tmp_path: Path) -> None:
    """A state missing a key never reaches the serving thread."""
    partial = dict(_SwapNet(1).state_dict())
    del partial["bn.running_mean"]
    rig = _rig(tmp_path, {"partial": partial})
    try:
        rig.cell.publish("partial")
        assert _wait_until(lambda: len(_acks(rig.ack_dir)) == 1)
        assert rig.hot_swap.staged_publish is None
    finally:
        rig.hot_swap.close()
    (ack,) = _acks(rig.ack_dir)
    assert not ack.ok and ack.error is not None and "key mismatch" in ack.error
    assert ack.ema_step is not None
    assert _state_equal(rig.model, _SwapNet(0).state_dict())


def test_ack_digest_is_canonical_digest_of_the_source_state(tmp_path: Path) -> None:
    """The ack hashes the published (fp64 here) source, not the served fp32 weights.

    A float64 source copies into the float32 model in place (``copy_``
    casts), so the served weights' digest differs by dtype alone -- which is
    exactly what tells the two digests apart.
    """
    source = {
        name: tensor.to(torch.float64) if tensor.is_floating_point() else tensor
        for name, tensor in _SwapNet(7).state_dict().items()
    }
    rig = _rig(tmp_path, {"ema": source})
    try:
        rig.cell.publish("ema")
        assert _wait_until(lambda: rig.hot_swap.staged_publish == 1)
        rig.hot_swap.apply_pending()
        assert _wait_until(lambda: len(_acks(rig.ack_dir)) == 1)
    finally:
        rig.hot_swap.close()

    (ack,) = _acks(rig.ack_dir)
    keys = parameter_keys(rig.model)
    expected = canonical_digest(source, keys)
    served = canonical_digest(rig.model.state_dict(), keys)
    assert ack.ok
    assert ack.sha256 == expected.sha256
    assert ack.param_count == expected.scalars
    assert ack.sha256 != served.sha256
    assert ack.ema_step == 101


def test_a_refused_apply_writes_a_failure_ack_and_reraises(tmp_path: Path) -> None:
    """``SwapRefused`` on the serving thread: synchronous ack, data_ptr_stable False."""
    rig = _rig(tmp_path, {"b": _SwapNet(1).state_dict()})
    try:
        rig.cell.publish("b")
        assert _wait_until(lambda: rig.hot_swap.staged_publish == 1)
        original = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            with pytest.raises(SwapRefused):
                rig.hot_swap.apply_pending()
        finally:
            torch.__future__.set_swap_module_params_on_conversion(original)
        # Written before the raise, not queued for the loader.
        (ack,) = _acks(rig.ack_dir)
    finally:
        rig.hot_swap.close()
    assert not ack.ok and not ack.data_ptr_stable and ack.publish == 1
    assert ack.sha256 is not None


def test_apply_pending_with_nothing_staged_is_a_noop(tmp_path: Path) -> None:
    """No publish: apply_pending changes nothing and writes nothing."""
    rig = _rig(tmp_path, {})
    try:
        rig.hot_swap.apply_pending()
    finally:
        rig.hot_swap.close()
    assert _acks(rig.ack_dir) == ()
    assert rig.loader.calls == []
    assert _state_equal(rig.model, _SwapNet(0).state_dict())


def test_close_stops_the_loader_thread(tmp_path: Path) -> None:
    """``close()`` joins the loader; later publishes are never loaded."""
    rig = _rig(tmp_path, {"b": _SwapNet(1).state_dict()})
    rig.hot_swap.close()
    assert not rig.hot_swap._thread.is_alive()
    rig.cell.publish("b")
    time.sleep(POLL_S * 10)
    assert rig.loader.calls == []


def test_a_cpu_model_never_pins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """pin_memory is CUDA-only: a CPU model's staged state is never pinned."""
    pinned: list[int] = []
    original = torch.Tensor.pin_memory

    def _record(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        pinned.append(1)
        return original(self)

    monkeypatch.setattr(torch.Tensor, "pin_memory", _record)
    rig = _rig(tmp_path, {"b": _SwapNet(1).state_dict()})
    try:
        rig.cell.publish("b")
        assert _wait_until(lambda: rig.hot_swap.staged_publish == 1)
    finally:
        rig.hot_swap.close()
    assert pinned == []


# --------------------------------------------------------------------------- #
# helpers for answers
# --------------------------------------------------------------------------- #


def _request(seed: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    rng = np.random.default_rng(seed)
    obs = rng.standard_normal((IN_PLANES, BOARD, BOARD)).astype(np.float32)
    return obs, np.ones(NUM_ACTIONS, dtype=np.bool_)


def _expected(
    model: nn.Module,
    obs: npt.NDArray[np.float32],
    legal: npt.NDArray[np.bool_],
) -> NetEval:
    return InProcessEvaluator(model, _config()).evaluate(obs[None], legal[None])


def _assert_answer(got: NetEval, expected: NetEval) -> None:
    for field in ("policy_logits", "wdl", "moves_left"):
        got_arr = np.asarray(getattr(got, field)).reshape(-1)
        expected_arr = np.asarray(getattr(expected, field)).reshape(-1)
        np.testing.assert_allclose(got_arr, expected_arr, rtol=1e-5, atol=1e-6)


@pytest.fixture(autouse=True)
def _no_leaked_loader_threads() -> Iterator[None]:
    """Every test closes its loader: no ``hot-swap-loader`` thread survives."""
    yield
    leaked = [t.name for t in threading.enumerate() if t.name.startswith("hot-swap-loader")]
    assert leaked == []
