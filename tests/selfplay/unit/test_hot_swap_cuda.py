"""CUDA tests for KOM-1240 U3: a hot swap under captured graphs and f16.

``docs/design/kom1240-unit-contracts.md`` §4.4. Gated by ``_GRAPH_GPU`` exactly
as ``test_forward_graph_unit.py`` gates its capture tests: the maestro gate
sandbox has no CUDA (ci/check.sh), so "0 skipped" for this file is an advisor
run on the GPU host. Every swap here goes through ``_HotSwap`` -- loader
thread, staging (pinned, since the model is on CUDA), ``apply_pending`` on the
serving thread -- so these pin the whole path, not just ``apply_state``.
"""

from __future__ import annotations

import multiprocessing
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.net import HeadsConfig, KomugiNet, NetConfig, TrunkConfig
from komugi.selfplay import inference
from komugi.selfplay.asyncloop import (
    LoadedState,
    PublishCell,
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
)

IN_PLANES = 4
NUM_ACTIONS = 81
BOARD = 9
MAX_BATCH = 4
SEED_A = 7
SEED_B = 8

#: A CUDA device that is not ROCm (as test_forward_graph_unit.py:62-64).
_GRAPH_GPU = torch.cuda.is_available() and torch.version.hip is None

pytestmark = pytest.mark.skipif(
    not _GRAPH_GPU, reason="needs a non-ROCm CUDA device (KOM-048 finding D1)"
)


def _net(seed: int) -> KomugiNet:
    """The SMALL one-block net of test_forward_graph_unit.py, seeded."""
    trunk = TrunkConfig(
        in_planes=IN_PLANES, channels=8, blocks=1, gpool_every=3, seed=seed
    )
    heads = HeadsConfig(
        channels=8, num_actions=NUM_ACTIONS, policy_planes=1, seed=seed
    )
    net = KomugiNet(NetConfig(trunk=trunk, heads=heads))
    with torch.no_grad():
        # Non-trivial BN statistics, so a swap that skipped buffers would show.
        generator = torch.Generator().manual_seed(seed + 1000)
        for name, buffer in net.named_buffers():
            if name.endswith("running_mean"):
                buffer.copy_(torch.randn(buffer.shape, generator=generator) * 0.1)
            elif name.endswith("running_var"):
                buffer.copy_(torch.rand(buffer.shape, generator=generator) + 0.5)
    net.eval()
    return net


def _source_state(seed: int) -> dict[str, torch.Tensor]:
    """B's fp32 state on the host -- what a published EMA checkpoint holds."""
    return {name: t.detach().clone() for name, t in _net(seed).state_dict().items()}


def _config(forward_graph: str, forward_dtype: str) -> InferenceConfig:
    return InferenceConfig(
        in_planes=IN_PLANES,
        num_actions=NUM_ACTIONS,
        max_batch=MAX_BATCH,
        batch_timeout_ms=1.0,
        request_timeout_s=60.0,
        forward_graph=forward_graph,
        forward_dtype=forward_dtype,
    )


def _batch(rows: int, seed: int = 48) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    rng = np.random.default_rng(seed)
    obs = (rng.standard_normal((rows, IN_PLANES, BOARD, BOARD)) + 4.0).astype(
        np.float32
    )
    return obs, np.ones((rows, NUM_ACTIONS), dtype=np.bool_)


def _wait_until(predicate: Callable[[], bool], timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.002)
    return predicate()


def _ptrs(model: torch.nn.Module) -> dict[str, int]:
    ptrs = {name: p.data_ptr() for name, p in model.named_parameters()}
    ptrs.update({name: b.data_ptr() for name, b in model.named_buffers()})
    return ptrs


def _loader_for(
    states: Mapping[str, Mapping[str, torch.Tensor]],
) -> Callable[[str, int], LoadedState]:
    def load(path: str, in_planes: int) -> LoadedState:
        return LoadedState(step=1, path=path, state=states[path])

    return load


def _swap_in(
    evaluator: AsyncEvaluator,
    model: torch.nn.Module,
    config: InferenceConfig,
    state: Mapping[str, torch.Tensor],
    ack_dir: str,
) -> None:
    """Publish `state`, let the loader stage it, apply it as the serving thread."""
    cell = PublishCell(multiprocessing.get_context("spawn"))
    spec = SwapSpec(
        cell=cell, shard_index=0, ack_dir=ack_dir, poll_s=0.005,
        loader=_loader_for({"b": state}),
    )
    hot_swap = inference._HotSwap(evaluator, model, spec, config)
    try:
        cell.publish("b")
        assert _wait_until(lambda: hot_swap.staged_publish == 1)
        hot_swap.apply_pending()
    finally:
        hot_swap.close()
    (ack,) = read_swap_acks(ack_dir)[0]
    assert ack.ok and ack.data_ptr_stable, ack.error


def _assert_same(got: NetEval, expected: NetEval) -> None:
    for field in ("policy_logits", "wdl", "moves_left"):
        assert np.array_equal(getattr(got, field), getattr(expected, field)), field


@pytest.mark.parametrize("dtype", ["f32", "f16"])
def test_post_swap_graph_forward_is_bitwise_a_fresh_evaluators(
    dtype: str, tmp_path: Path
) -> None:
    """Swapped-in B through a graph == a fresh graphed AsyncEvaluator(B), bitwise."""
    config = _config("on", dtype)
    obs, legal = _batch(MAX_BATCH)
    model = _net(SEED_A).cuda()
    evaluator = AsyncEvaluator(model, config)
    evaluator.evaluate(obs, legal)  # serve A at least once before the swap
    _swap_in(evaluator, model, config, _source_state(SEED_B), str(tmp_path))

    fresh = AsyncEvaluator(_net(SEED_B).cuda(), config)
    _assert_same(evaluator.evaluate(obs, legal), fresh.evaluate(obs, legal))


def test_post_swap_eager_autocast_forward_is_bitwise_a_fresh_evaluators(
    tmp_path: Path,
) -> None:
    """The eager ``f16_autocast`` variant: no graph, fp32 weights, same answer."""
    config = _config("off", "f16_autocast")
    obs, legal = _batch(MAX_BATCH)
    model = _net(SEED_A).cuda()
    evaluator = AsyncEvaluator(model, config)
    evaluator.evaluate(obs, legal)
    _swap_in(evaluator, model, config, _source_state(SEED_B), str(tmp_path))

    fresh = AsyncEvaluator(_net(SEED_B).cuda(), config)
    _assert_same(evaluator.evaluate(obs, legal), fresh.evaluate(obs, legal))


@pytest.mark.parametrize("dtype", ["f32", "f16"])
def test_every_param_and_buffer_data_ptr_is_unchanged_across_a_graph_swap(
    dtype: str, tmp_path: Path
) -> None:
    """Same storage everywhere; under f16, BatchNorm stays fp32 and equals B exactly."""
    config = _config("on", dtype)
    model = _net(SEED_A).cuda()
    evaluator = AsyncEvaluator(model, config)
    before = _ptrs(model)
    source = _source_state(SEED_B)
    _swap_in(evaluator, model, config, source, str(tmp_path))
    assert _ptrs(model) == before

    for module_name, module in model.named_modules():
        if not isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            continue
        for name, tensor in [*module.named_parameters(), *module.named_buffers()]:
            key = f"{module_name}.{name}"
            if tensor.is_floating_point():
                assert tensor.dtype == torch.float32, key
            assert torch.equal(tensor.cpu(), source[key]), key


def test_a_swap_mid_pipeline_never_mixes_weights(
    tmp_path: Path,
) -> None:
    """Several clients against a graphed server while B is published mid-stream.

    Every answer equals A's or B's answer for its own input, and every
    answer to a request submitted after the ok ack equals B's. The
    reference answers come from an eager evaluator, so "equals" is a
    tolerance of 1e-4 (graph vs eager kernels may differ in the last bits);
    a mixed-weight answer differs from both by orders of magnitude more.
    """
    config = _config("on", "f32")
    workers = MAX_BATCH
    obs, legal = _batch(workers, seed=5)
    ref_a = InProcessEvaluator(_net(SEED_A).cuda(), _config("off", "f32"))
    ref_b = InProcessEvaluator(_net(SEED_B).cuda(), _config("off", "f32"))
    expected_a = ref_a.evaluate(obs, legal)
    expected_b = ref_b.evaluate(obs, legal)

    cell = PublishCell(multiprocessing.get_context("spawn"))
    ack_dir = str(tmp_path)
    spec = SwapSpec(
        cell=cell, shard_index=0, ack_dir=ack_dir, poll_s=0.005,
        loader=_loader_for({"b": _source_state(SEED_B)}),
    )
    segments = [inference.create_slots(config) for _ in range(workers)]
    handles = [SlotHandle(str(seg.shm.name), w) for w, seg in enumerate(segments)]
    stop = multiprocessing.get_context("spawn").Event()
    server_errors: list[BaseException] = []

    def serve() -> None:
        try:
            ShardServer(lambda: _net(SEED_A).cuda(), config, handles).serve(
                stop, swap=spec
            )
        except BaseException as error:  # noqa: BLE001 -- re-raised below
            server_errors.append(error)

    answers: list[list[tuple[float, NetEval]]] = [[] for _ in range(workers)]
    client_errors: list[BaseException] = []
    done = threading.Event()

    def client_loop(worker: int) -> None:
        client = SlotClient(handles[worker].shm_name, worker, config)
        try:
            while not done.is_set():
                started = time.monotonic()
                answers[worker].append(
                    (started, client.submit(obs[worker], legal[worker]))
                )
        except BaseException as error:  # noqa: BLE001 -- re-raised below
            client_errors.append(error)
        finally:
            client.close()

    server = threading.Thread(target=serve, daemon=True)
    server.start()
    clients = [
        threading.Thread(target=client_loop, args=(w,), daemon=True)
        for w in range(workers)
    ]
    for thread in clients:
        thread.start()
    try:
        assert _wait_until(lambda: all(len(a) >= 20 for a in answers))
        cell.publish("b")
        assert _wait_until(lambda: len(read_swap_acks(ack_dir).get(0, ())) == 1)
        acked_at = time.monotonic()
        assert _wait_until(
            lambda: all(
                sum(1 for t, _ in a if t > acked_at) >= 20 for a in answers
            )
        )
    finally:
        done.set()
        for thread in clients:
            thread.join(30.0)
        stop.set()
        server.join(30.0)
        for seg in segments:
            seg.close()
            seg.shm.unlink()
    if server_errors:
        raise server_errors[0]
    if client_errors:
        raise client_errors[0]
    (ack,) = read_swap_acks(ack_dir)[0]
    assert ack.ok, ack.error

    def matches(got: NetEval, expected: NetEval, row: int) -> bool:
        return all(
            np.allclose(
                np.asarray(getattr(got, field)).reshape(-1),
                np.asarray(getattr(expected, field))[row].reshape(-1),
                rtol=1e-4,
                atol=1e-4,
            )
            for field in ("policy_logits", "wdl", "moves_left")
        )

    for worker in range(workers):
        for started, got in answers[worker]:
            is_a = matches(got, expected_a, worker)
            is_b = matches(got, expected_b, worker)
            assert is_a or is_b, (worker, started)
            if started > acked_at:
                assert is_b, (worker, started, acked_at)


@pytest.fixture(autouse=True)
def _no_leaked_loader_threads() -> Iterator[None]:
    yield
    leaked = [t.name for t in threading.enumerate() if t.name.startswith("hot-swap-loader")]
    assert leaked == []
