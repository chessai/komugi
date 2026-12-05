"""Unit tests for the KOM-1239 U3 (C5 trim) decision-complete contract.

``docs/reviews/kom1239-u3-contract.md`` is the specification. Four
independent seams, each pinned directly rather than through a running
server, because none of them needs one:

* **the host finiteness check** --
  :func:`~komugi.selfplay.inference._refuse_nonfinite_wdl_host` is the numpy
  twin of :func:`~komugi.selfplay.inference._refuse_nonfinite_wdl`, and the
  two must never be allowed to disagree about the message they raise.
* **the reordered sync point** -- :class:`~komugi.selfplay.inference._CudaHandle`
  is built directly, on CPU tensors, so its ``result()``/``packed_result()``
  reordering (one D2H, then the host check, then the rest) is pinned without
  a GPU: the bytes it returns, and whether it consumed its token, are both
  observable without one.
* **the trimmed copy** -- :func:`~komugi.selfplay.inference._to_numpy`'s CPU
  contract (the ``.copy()`` stays load-bearing there) is pinned directly; the
  CUDA branch it also grew needs a real CUDA tensor to exercise honestly and
  is covered by the advisor's GPU identity run, not here.
* **the uncached device read** --
  :func:`~komugi.selfplay.inference._model_device` against a parameterless
  module and a module whose device changes between two calls.
* **the reused graphs-path events** -- a white-box :class:`AsyncEvaluator`
  on the CPU, with a stub ``_GraphRunner`` standing in for the one CUDA would
  build, proves the per-staging-slot event reuse without any device at all.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt
import pytest
import torch
from torch import nn

from komugi.selfplay import inference
from komugi.selfplay.inference import AsyncEvaluator, InferenceConfig

IN_PLANES = 4
NUM_ACTIONS = 8
BOARD = 9
MAX_BATCH = 4


def _batch(rows: int, seed: int = 1) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    rng = np.random.default_rng(seed)
    obs = rng.standard_normal((rows, IN_PLANES, BOARD, BOARD)).astype(np.float32)
    legal = np.ones((rows, NUM_ACTIONS), dtype=np.bool_)
    return obs, legal


# --------------------------------------------------------------------------
# 1. the host check raises the torch check's exact message
# --------------------------------------------------------------------------


_BAD_ROWS = [
    [float("nan"), 0.3, 0.2],
    [float("inf"), 0.0, 0.0],
    [-float("inf"), 1.0, 0.0],
]


def test_host_and_torch_nonfinite_refusals_raise_the_same_message() -> None:
    """Same ``forward_dtype``, same bad value, byte-equal message either way."""
    for forward_dtype in inference.FORWARD_DTYPES:
        for bad_row in _BAD_ROWS:
            wdl_np = np.array([bad_row, [0.2, 0.3, 0.5]], dtype=np.float32)
            wdl_torch = torch.from_numpy(wdl_np.copy())

            with pytest.raises(RuntimeError) as host_exc:
                inference._refuse_nonfinite_wdl_host(wdl_np, forward_dtype)
            with pytest.raises(RuntimeError) as torch_exc:
                inference._refuse_nonfinite_wdl(wdl_torch, forward_dtype)
            assert str(host_exc.value) == str(torch_exc.value)

        # A finite array passes both forms, in every forward_dtype.
        finite_np = np.array([[0.25, 0.5, 0.25], [1.0, 0.0, 0.0]], dtype=np.float32)
        inference._refuse_nonfinite_wdl_host(finite_np, forward_dtype)
        inference._refuse_nonfinite_wdl(torch.from_numpy(finite_np.copy()), forward_dtype)


# --------------------------------------------------------------------------
# 2. _CudaHandle: byte-identical results, refusal before consume
# --------------------------------------------------------------------------


class _StubEvent:
    """A :class:`~komugi.selfplay.inference._CudaEventLike` that is always ready."""

    def record(self) -> None:
        pass

    def query(self) -> bool:
        return True


def _build_handle(
    wdl_rows: list[list[float]],
    *,
    sparse: bool,
    token: inference._ReplayToken,
    forward_dtype: str = "f32",
) -> tuple[inference._CudaHandle, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = len(wdl_rows)
    policy = torch.arange(rows * NUM_ACTIONS, dtype=torch.float32).reshape(rows, NUM_ACTIONS)
    wdl = torch.tensor(wdl_rows, dtype=torch.float32)
    moves_left = torch.arange(rows, dtype=torch.float32) + 1.0
    staged = torch.zeros(rows, IN_PLANES, BOARD, BOARD)
    counts = np.full(rows, NUM_ACTIONS, dtype=np.int64) if sparse else None
    index = torch.zeros(rows, NUM_ACTIONS, dtype=torch.int64) if sparse else None
    handle = inference._CudaHandle(
        _StubEvent(), policy, wdl, moves_left, staged, counts, index, forward_dtype, token
    )
    return handle, policy, wdl, moves_left


_FINITE_WDL = [[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]]
_NAN_WDL = [[float("nan"), 0.3, 0.2], [0.1, 0.1, 0.8]]


@pytest.mark.parametrize("forward_dtype", inference.FORWARD_DTYPES)
def test_cuda_handle_results_are_byte_identical_and_refuse_before_consume(
    forward_dtype: str,
) -> None:
    """Dense ``result()`` and sparse ``packed_result()``, both directions.

    Parametrized over every :data:`~komugi.selfplay.inference.FORWARD_DTYPES`
    value, and each refusal's message is checked byte-for-byte against
    :func:`~komugi.selfplay.inference._nonfinite_wdl_message` (review F4) --
    a bare ``pytest.raises(RuntimeError)`` would not notice a wrong dtype
    label baked into the message.
    """
    # dense, finite: bytes match, the token is consumed.
    token = inference._ReplayToken()
    token.mark()
    handle, policy, wdl, moves_left = _build_handle(
        _FINITE_WDL, sparse=False, token=token, forward_dtype=forward_dtype
    )
    assert handle.query() is True
    got = handle.result()
    assert np.array_equal(got.policy_logits, policy.numpy())
    assert np.array_equal(got.wdl, wdl.numpy())
    assert np.array_equal(got.moves_left, moves_left.numpy())
    assert not token.outstanding

    # dense, non-finite: same RuntimeError, token NOT consumed.
    nan_token = inference._ReplayToken()
    nan_token.mark()
    nan_handle, _, _, _ = _build_handle(
        _NAN_WDL, sparse=False, token=nan_token, forward_dtype=forward_dtype
    )
    with pytest.raises(RuntimeError) as dense_exc:
        nan_handle.result()
    assert str(dense_exc.value) == inference._nonfinite_wdl_message(forward_dtype)
    assert nan_token.outstanding, "consume() must not run before a raised refusal"

    # sparse, finite: bytes match, the token is consumed.
    sparse_token = inference._ReplayToken()
    sparse_token.mark()
    sparse_handle, s_policy, s_wdl, s_moves_left = _build_handle(
        _FINITE_WDL, sparse=True, token=sparse_token, forward_dtype=forward_dtype
    )
    packed = sparse_handle.packed_result()
    assert np.array_equal(packed.values, s_policy.numpy())
    assert np.array_equal(packed.wdl, s_wdl.numpy())
    assert np.array_equal(packed.moves_left, s_moves_left.numpy())
    assert not sparse_token.outstanding

    # sparse, non-finite: same RuntimeError, token NOT consumed.
    sparse_nan_token = inference._ReplayToken()
    sparse_nan_token.mark()
    sparse_nan_handle, _, _, _ = _build_handle(
        _NAN_WDL, sparse=True, token=sparse_nan_token, forward_dtype=forward_dtype
    )
    with pytest.raises(RuntimeError) as sparse_exc:
        sparse_nan_handle.packed_result()
    assert str(sparse_exc.value) == inference._nonfinite_wdl_message(forward_dtype)
    assert sparse_nan_token.outstanding


# --------------------------------------------------------------------------
# 3. _to_numpy: the CPU contract (copy stays load-bearing there)
# --------------------------------------------------------------------------


def test_to_numpy_copies_cpu_tensors_but_returns_equal_bytes() -> None:
    """A CPU tensor's array does not alias it, but carries the same bytes.

    The CUDA branch -- ``.detach().cpu()`` on an actual CUDA tensor already
    allocates a fresh host tensor nothing else references, so the trailing
    ``.copy()`` is skipped -- is pinned without a GPU by
    :func:`test_to_numpy_skips_the_copy_for_a_cuda_source` below, through a
    duck-typed stand-in rather than a real CUDA tensor.
    """
    tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    array = inference._to_numpy(tensor)
    assert np.array_equal(array, tensor.numpy())
    assert not np.shares_memory(array, tensor.numpy())
    assert tensor.is_cuda is False


class _CudaTensorStandIn:
    """Duck-types just the three names :func:`_to_numpy` touches on a tensor.

    ``is_cuda = True`` so the function takes its CUDA branch; ``detach()``
    returns ``self`` and ``cpu()`` returns a fresh CPU tensor this stand-in
    keeps a reference to, exactly as ``.detach().cpu()`` on a real CUDA
    tensor does. ``_to_numpy`` never does an ``isinstance`` check on its
    argument -- it only calls these three names -- so this needs no
    monkeypatching of ``torch.Tensor`` itself, which would corrupt every
    other CPU tensor in the process. Passed to ``_to_numpy`` through
    :func:`typing.cast` because the function's declared parameter type is
    ``torch.Tensor``, which this object structurally satisfies but is not.
    """

    is_cuda = True

    def __init__(self, fresh: torch.Tensor) -> None:
        self._fresh = fresh

    def detach(self) -> "_CudaTensorStandIn":
        return self

    def cpu(self) -> torch.Tensor:
        return self._fresh


def test_to_numpy_skips_the_copy_for_a_cuda_source() -> None:
    """F3: a CUDA-resident source's array aliases ``.cpu()``'s own tensor."""
    fresh = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    stand_in = _CudaTensorStandIn(fresh)
    out = inference._to_numpy(cast(torch.Tensor, stand_in))
    assert np.shares_memory(out, fresh.numpy()), "the trailing .copy() was not skipped"
    assert np.array_equal(out, fresh.numpy())


# --------------------------------------------------------------------------
# 4. _model_device: read per call, nothing cached
# --------------------------------------------------------------------------


class _Parameterless(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_model_device_reads_parameters_each_call_and_handles_a_parameterless_model() -> None:
    """Parameterless -> cpu; a real parameter -> its device; a move is seen."""
    bare = _Parameterless()
    assert inference._model_device(bare) == torch.device("cpu")

    linear = nn.Linear(2, 2)
    assert inference._model_device(linear) == linear.weight.device

    linear.to("meta")
    assert inference._model_device(linear).type == "meta", (
        "a cached device would still report the pre-move answer"
    )


# --------------------------------------------------------------------------
# 5. the graphs path reuses one event per staging slot
# --------------------------------------------------------------------------


class _CountingEvent:
    """A :class:`~komugi.selfplay.inference._CudaEventLike` that counts records."""

    def __init__(self) -> None:
        self.records = 0

    def record(self) -> None:
        self.records += 1

    def query(self) -> bool:
        return True


class _StubGraphRunner:
    """Just the five names :meth:`AsyncEvaluator._launch_graphs` touches."""

    def __init__(self, max_batch: int) -> None:
        self.max_batch = max_batch
        self.token = inference._ReplayToken()

    def require_device(self, device: torch.device) -> None:
        pass

    def claim(self, rows: int) -> None:
        if rows > self.max_batch:
            raise ValueError("captured at a fixed shape")
        self.token.mark()

    def replay(self, staged: torch.Tensor, rows: int) -> None:
        pass

    def outputs(self, rows: int) -> inference._GraphOutputs:
        return inference._GraphOutputs(
            policy_logits=torch.zeros(rows, NUM_ACTIONS),
            wdl_logits=torch.zeros(rows, 3),
            moves_left=torch.zeros(rows),
        )


def _plain_cpu_staging() -> inference._StagingBuffers:
    """The pinned staging pair's shape, built from ordinary CPU tensors."""
    obs_shape = (MAX_BATCH, IN_PLANES, BOARD, BOARD)
    flat_width = MAX_BATCH * NUM_ACTIONS
    obs0 = torch.zeros(obs_shape, dtype=torch.float32)
    obs1 = torch.zeros(obs_shape, dtype=torch.float32)
    index0 = torch.zeros(flat_width, dtype=torch.int64)
    index1 = torch.zeros(flat_width, dtype=torch.int64)
    return inference._StagingBuffers(
        obs_pin=(obs0, obs1),
        obs_np=(obs0.numpy(), obs1.numpy()),
        index_pin=(index0, index1),
        index_np=(index0.numpy(), index1.numpy()),
    )


def test_graphs_path_reuses_one_event_per_staging_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four graphs launches, each read before the next: exactly 2 events.

    Launches 1 and 3 share slot 0's event, launches 2 and 4 share slot 1's --
    the staging slot index (``self._next`` at launch time) is what picks the
    event, not the launch count.
    """
    created: list[_CountingEvent] = []

    def _counting_new_event() -> _CountingEvent:
        event = _CountingEvent()
        created.append(event)
        return event

    config = InferenceConfig(
        in_planes=IN_PLANES,
        num_actions=NUM_ACTIONS,
        max_batch=MAX_BATCH,
        forward_graph="off",
    )
    # Built with forward_graph="off" so construction never touches CUDA or
    # captures anything; the stub runner below stands in for what "on" would
    # have built, exactly as the contract asks.
    evaluator = AsyncEvaluator(nn.Linear(IN_PLANES, IN_PLANES), config)

    monkeypatch.setattr(evaluator, "_graph", _StubGraphRunner(MAX_BATCH))
    monkeypatch.setattr(evaluator, "_staging_buffers", _plain_cpu_staging)
    monkeypatch.setattr(inference, "_model_device", lambda model: torch.device("cuda"))
    monkeypatch.setattr(inference, "_new_cuda_event", _counting_new_event)

    obs, legal = _batch(2)
    events: list[inference._CudaEventLike] = []
    for _ in range(4):
        handle = evaluator.launch(obs, legal)
        assert isinstance(handle, inference._CudaHandle)
        events.append(handle._event)
        handle.result()

    assert len(created) == 2, "exactly 2 events for 4 launches, reused by slot"
    assert events[0] is events[2], "launches 1 and 3 share slot 0's event"
    assert events[1] is events[3], "launches 2 and 4 share slot 1's event"
    assert events[0] is not events[1]
