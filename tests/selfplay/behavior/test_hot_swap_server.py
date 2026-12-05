"""Behaviour tests for KOM-1240 U3b: a hot swap reaching a spawned shard server.

``docs/design/kom1240-unit-contracts.md`` §4.4: the real ``serve_shard`` runs
in a spawned process, exactly as U2's ``_launch`` will start it, with a
:class:`~komugi.selfplay.asyncloop.SwapSpec` keyword; the parent publishes
through the :class:`~komugi.selfplay.asyncloop.PublishCell` and reads acks
with :func:`~komugi.selfplay.asyncloop.read_swap_acks`, as U4 will. The model
factory and loader are module-level so they survive spawn; the factory reads
:data:`~komugi.campaign.factory.CHECKPOINT_ENV` as the production one does.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from multiprocessing import get_context, synchronize
from multiprocessing.process import BaseProcess
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import pytest
import torch
from torch import nn

from komugi.campaign.factory import CHECKPOINT_ENV
from komugi.engine.observation import PLANE_MAP_VERSION
from komugi.selfplay.asyncloop import (
    LoadedState,
    PublishCell,
    SwapAck,
    SwapSpec,
    read_swap_acks,
)
from komugi.selfplay.inference import (
    InferenceConfig,
    InProcessEvaluator,
    NetEval,
    SlotClient,
    SlotHandle,
    create_slots,
    load_published_state,
    serve_shard,
)
from komugi.train.checkpoint import (
    IN_PLANES_KEY,
    PLANE_MAP_VERSION_KEY,
    save_checkpoint,
)
from komugi.train.digest import canonical_digest, parameter_keys

IN_PLANES = 4
NUM_ACTIONS = 9
BOARD = 9
CTX = get_context("spawn")
WALL_S = 120.0
SHARD = 0


class _Out(NamedTuple):
    policy_logits: torch.Tensor
    wdl_logits: torch.Tensor
    moves_left: torch.Tensor


class SwapNet(nn.Module):
    """A tiny net with parameters and BatchNorm buffers, seeded per instance."""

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


def swap_factory() -> nn.Module:
    """Module-level model factory: the checkpoint ``CHECKPOINT_ENV`` names."""
    model = SwapNet(0)
    model.load_state_dict(
        load_published_state(os.environ[CHECKPOINT_ENV], IN_PLANES).state
    )
    model.eval()
    return model


def swap_loader(path: str, in_planes: int) -> LoadedState:
    """Module-level loader: the production default, named so spawn can find it."""
    return load_published_state(path, in_planes)


def _config() -> InferenceConfig:
    return InferenceConfig(
        in_planes=IN_PLANES,
        num_actions=NUM_ACTIONS,
        max_batch=4,
        batch_timeout_ms=1.0,
        request_timeout_s=60.0,
    )


def _save(directory: Path, step: int, model: nn.Module) -> Path:
    meta = {IN_PLANES_KEY: IN_PLANES, PLANE_MAP_VERSION_KEY: PLANE_MAP_VERSION}
    return save_checkpoint(directory, step, model.state_dict(), {}, meta)


def _request() -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    rng = np.random.default_rng(11)
    obs = rng.standard_normal((IN_PLANES, BOARD, BOARD)).astype(np.float32)
    return obs, np.ones(NUM_ACTIONS, dtype=np.bool_)


def _expected(
    model: nn.Module, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
) -> NetEval:
    return InProcessEvaluator(model, _config()).evaluate(obs[None], legal[None])


def _answer_equals(got: NetEval, expected: NetEval) -> bool:
    return all(
        np.array_equal(
            np.asarray(getattr(got, field)).reshape(-1),
            np.asarray(getattr(expected, field)).reshape(-1),
        )
        for field in ("policy_logits", "wdl", "moves_left")
    )


def _wait_until(predicate: Callable[[], bool], timeout_s: float = WALL_S) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _acks(ack_dir: Path) -> tuple[SwapAck, ...]:
    return read_swap_acks(ack_dir).get(SHARD, ())


def _spawn_server(
    shm_name: str, spec: SwapSpec
) -> tuple[BaseProcess, synchronize.Event]:
    stop = CTX.Event()
    proc = CTX.Process(
        target=serve_shard,
        args=(swap_factory, _config(), [SlotHandle(shm_name, SHARD)], stop),
        kwargs={"swap": spec},
        name="hot-swap-shard",
    )
    proc.start()
    return proc, stop


def _stop_server(proc: BaseProcess, stop: synchronize.Event) -> None:
    stop.set()
    proc.join(WALL_S)
    if proc.is_alive():
        proc.kill()
        proc.join(10.0)
        pytest.fail("shard server still alive at the wall after stop_event")
    assert proc.exitcode == 0, f"shard server exited {proc.exitcode}"


class _Fixture(NamedTuple):
    a: nn.Module
    b: nn.Module
    b_path: Path
    cell: PublishCell
    ack_dir: Path
    spec: SwapSpec
    shm_name: str


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Fixture]:
    a = SwapNet(1)
    b = SwapNet(2)
    a_path = _save(tmp_path / "a", 1, a)
    b_path = _save(tmp_path / "b", 2, b)
    monkeypatch.setenv(CHECKPOINT_ENV, str(a_path))
    cell = PublishCell(CTX)
    ack_dir = tmp_path / "swap_acks"
    spec = SwapSpec(
        cell=cell, shard_index=SHARD, ack_dir=str(ack_dir), poll_s=0.02, loader=swap_loader
    )
    created = create_slots(_config())
    shm_name = str(created.shm.name)
    created.close()
    try:
        yield _Fixture(a, b, b_path, cell, ack_dir, spec, shm_name)
    finally:
        # Attach-then-unlink, as test_worker_main_process.segment does: the
        # creator's views are untracked, so unlinking through them would
        # unregister a name the resource tracker never held.
        try:
            leftover = SharedMemory(name=shm_name)
        except FileNotFoundError:
            pass
        else:
            leftover.close()
            leftover.unlink()


def test_a_published_net_reaches_a_running_server(rig: _Fixture) -> None:
    """Serves A, then B after publish 1's ok ack, whose sha256 is B's digest."""
    obs, legal = _request()
    answer_a = _expected(rig.a, obs, legal)
    answer_b = _expected(rig.b, obs, legal)
    assert not _answer_equals(answer_a, answer_b)

    proc, stop = _spawn_server(rig.shm_name, rig.spec)
    client = SlotClient(rig.shm_name, SHARD, _config())
    try:
        assert _answer_equals(client.submit(obs, legal), answer_a)
        assert _acks(rig.ack_dir) == ()

        assert rig.cell.publish(str(rig.b_path)) == 1
        assert _wait_until(lambda: len(_acks(rig.ack_dir)) >= 1)
        (ack,) = _acks(rig.ack_dir)
        assert ack.ok, ack.error
        assert ack.publish == 1 and ack.ema_step == 2 and ack.shard == SHARD
        assert ack.data_ptr_stable and ack.pid == proc.pid
        assert ack.sha256 == canonical_digest(
            rig.b.state_dict(), parameter_keys(rig.b)
        ).sha256

        assert _answer_equals(client.submit(obs, legal), answer_b)
    finally:
        client.close()
        _stop_server(proc, stop)


def test_a_restarted_server_serves_the_last_publish(rig: _Fixture) -> None:
    """A new process, same cell (count 1), env still at A: serves B after its ack."""
    obs, legal = _request()
    answer_b = _expected(rig.b, obs, legal)

    first, first_stop = _spawn_server(rig.shm_name, rig.spec)
    try:
        rig.cell.publish(str(rig.b_path))
        assert _wait_until(lambda: len(_acks(rig.ack_dir)) >= 1)
    finally:
        _stop_server(first, first_stop)
    assert rig.cell.count == 1
    assert os.environ[CHECKPOINT_ENV] != str(rig.b_path)

    second, second_stop = _spawn_server(rig.shm_name, rig.spec)
    client = SlotClient(rig.shm_name, SHARD, _config())
    try:
        assert _wait_until(lambda: len(_acks(rig.ack_dir)) >= 2)
        startup = _acks(rig.ack_dir)[1]
        assert startup.ok, startup.error
        assert startup.publish == 1 and startup.pid == second.pid
        assert _answer_equals(client.submit(obs, legal), answer_b)
    finally:
        client.close()
        _stop_server(second, second_stop)
