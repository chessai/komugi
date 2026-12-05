"""Unit test for KOM-1239 U2 (C4') review finding F4.

The C4' prepare (``serve_pipelined``'s mid-forward overlap, see
``docs/reviews/kom1239-u2-contract.md``) stages N+1's observations through
:meth:`AsyncEvaluator.staging` while N's handle is still outstanding. That is
only safe because :meth:`AsyncEvaluator.staging` always hands back the pinned
staging slot the outstanding handle is NOT reading -- the invariant is
``self._next`` flipping inside :meth:`AsyncEvaluator._launch_graphs` the
instant a launch claims a slot, and :meth:`staging` reading that same
``self._next`` afterwards.

Nothing under ``tests/`` pinned this before (the review's F4): a future
refactor that flips ``_next`` lazily, or collapses the two slots to one,
would let a prepare overwrite the buffer N's own H2D might still be reading,
silently producing finite-but-wrong positions. This test is white-box and
CPU-only: it builds an :class:`AsyncEvaluator` through the ordinary
``forward_graph="off"`` path (so construction never touches CUDA), then
monkeypatches ``_graph`` to a minimal stub runner and ``_staging`` to a pair
of plain, unpinned CPU buffers shaped like :class:`inference._StagingBuffers`,
and monkeypatches the module's ``_model_device``/``_new_cuda_event`` seams
so the graphs branch of :meth:`AsyncEvaluator.launch` runs without a GPU --
the same alias-seam technique ``test_batch_trims_unit.py``'s ``_fake_runner``
and ``test_forward_graph_unit.py`` use for :class:`inference._GraphRunner`
itself.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.selfplay import inference
from komugi.selfplay.inference import AsyncEvaluator, InferenceConfig

IN_PLANES = 4
NUM_ACTIONS = 81
BOARD = 9
MAX_BATCH = 4


class _StubGraphRunner:
    """The handful of :class:`inference._GraphRunner` members C4' touches.

    No CUDA: :meth:`replay` and :meth:`outputs` never allocate device memory,
    and :attr:`token` is a real :class:`inference._ReplayToken` -- that class
    is deliberately pure Python (see its docstring) so a stub runner can use
    the genuine handshake instead of faking it.
    """

    def __init__(self, max_batch: int) -> None:
        self.max_batch = max_batch
        self._token = inference._ReplayToken()
        self.replayed_rows: list[int] = []

    @property
    def token(self) -> inference._ReplayToken:
        return self._token

    def require_device(self, device: torch.device) -> None:
        return None

    def claim(self, rows: int) -> None:
        self._token.mark()

    def replay(self, staged: torch.Tensor, rows: int) -> None:
        self.replayed_rows.append(rows)

    def outputs(self, rows: int) -> inference._GraphOutputs:
        return inference._GraphOutputs(
            policy_logits=torch.zeros((rows, NUM_ACTIONS), dtype=torch.float32),
            wdl_logits=torch.zeros((rows, 3), dtype=torch.float32),
            moves_left=torch.zeros((rows,), dtype=torch.float32),
        )


class _StubCudaEvent:
    """Satisfies :class:`inference._CudaEventLike` with no device work."""

    def record(self) -> None:
        return None

    def query(self) -> bool:
        return True


def _unpinned_staging_buffers(max_batch: int) -> inference._StagingBuffers:
    """A :class:`inference._StagingBuffers` pair of plain (unpinned) CPU memory.

    Built the same shape :func:`inference._allocate_staging_buffers` uses,
    minus ``pin_memory()`` -- which this sandbox has no CUDA context to run,
    and which the invariant under test has nothing to do with: the slot
    alternation is pure bookkeeping over ``self._next``, independent of
    whether the backing memory happens to be pinned.
    """
    obs_shape = (max_batch, IN_PLANES, BOARD, BOARD)
    flat_width = max_batch * NUM_ACTIONS
    obs_pin_0 = torch.zeros(obs_shape, dtype=torch.float32)
    obs_pin_1 = torch.zeros(obs_shape, dtype=torch.float32)
    index_pin_0 = torch.zeros(flat_width, dtype=torch.int64)
    index_pin_1 = torch.zeros(flat_width, dtype=torch.int64)
    return inference._StagingBuffers(
        obs_pin=(obs_pin_0, obs_pin_1),
        obs_np=(obs_pin_0.numpy(), obs_pin_1.numpy()),
        index_pin=(index_pin_0, index_pin_1),
        index_np=(index_pin_0.numpy(), index_pin_1.numpy()),
    )


def _request(rows: int, fill: float) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    obs = np.full((rows, IN_PLANES, BOARD, BOARD), fill, dtype=np.float32)
    legal = np.ones((rows, NUM_ACTIONS), dtype=np.bool_)
    return obs, legal


def test_staging_returns_the_slot_the_outstanding_handle_is_not_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``staging()`` after a launch never hands back that launch's own slot.

    Launch N through ``staging()`` then ``launch()`` -- the exact two-call
    sequence C4' makes while N's predecessor handle is still outstanding --
    then call ``staging()`` again for N+1 and check, by shared memory, that
    it is not the pair N's handle holds. The same check after a second
    launch additionally pins that two consecutive launches alternate slots
    (0, then 1), which is what keeps a three-cohort-deep prepare chain safe.

    Fails under the mutant that reads ``self._next ^ 1`` in ``staging()``
    instead of ``self._next``: the second ``staging()`` call would then hand
    back slot 0 -- the slot N's handle is still holding -- and the
    ``shares_memory`` assertion below would see ``True``.
    """
    config = InferenceConfig(
        in_planes=IN_PLANES, num_actions=NUM_ACTIONS, max_batch=MAX_BATCH
    )
    evaluator = AsyncEvaluator(torch.nn.Identity(), config)

    runner = _StubGraphRunner(MAX_BATCH)
    evaluator._graph = cast(inference._GraphRunner, runner)
    buffers = _unpinned_staging_buffers(MAX_BATCH)
    evaluator._staging = buffers
    monkeypatch.setattr(inference, "_model_device", lambda model: torch.device("cuda", 0))
    monkeypatch.setattr(inference, "_new_cuda_event", lambda: _StubCudaEvent())

    obs0, legal0 = _request(2, fill=1.0)
    view0 = evaluator.staging(2)
    assert view0 is not None
    np.copyto(view0, obs0)
    handle0 = cast(inference._CudaHandle, evaluator.launch(view0, legal0))
    assert handle0._staged.data_ptr() == buffers.obs_pin[0].data_ptr(), (
        "N's handle must hold slot 0 (self._next started at 0)"
    )

    obs1, legal1 = _request(2, fill=2.0)
    view1 = evaluator.staging(2)
    assert view1 is not None
    assert not np.shares_memory(view1, handle0._staged.numpy()), (
        "staging() for N+1 handed back the slot N's own handle is still reading"
    )

    # The token handshake (_ReplayToken) refuses a second launch before the
    # first is read -- exactly as serve_pipelined's own loop always reads N
    # (_publish) before launching N+1, prepare or no prepare. staging() for
    # N+1 happens BEFORE this, which is the ordering the assertion above
    # already exercised.
    handle0.result()
    np.copyto(view1, obs1)
    handle1 = cast(inference._CudaHandle, evaluator.launch(view1, legal1))
    assert handle1._staged.data_ptr() == buffers.obs_pin[1].data_ptr(), (
        "N+1's handle must hold slot 1 -- two consecutive launches must alternate"
    )
    assert not np.shares_memory(handle0._staged.numpy(), handle1._staged.numpy()), (
        "two consecutive launches landed in the same staging slot"
    )

    view2 = evaluator.staging(2)
    assert view2 is not None
    assert not np.shares_memory(view2, handle1._staged.numpy()), (
        "staging() for N+2 handed back the slot N+1's own handle is still reading"
    )
