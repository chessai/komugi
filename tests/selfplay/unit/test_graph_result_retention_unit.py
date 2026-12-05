"""Unit test for KOM-1239 U3 review finding F2: a retained result must not
alias a later replay's output.

``test_staging_buffers_never_serve_a_previous_batch`` and
``test_repeated_replays_of_one_batch_are_bitwise_identical``
(``test_forward_graph_unit.py``, CUDA pod only) both compare one batch X
against itself, so an implementation that aliased the captured graph's
static output buffers -- instead of copying them in
:func:`~komugi.selfplay.inference._to_numpy` -- would still pass either one:
the alias would simply hold X's bytes again at read time, because nothing
else was ever evaluated in between. This file pins the real claim: a caller
that reads and keeps X's result, then launches and reads a *different*
batch Y at the same captured width, must still see X's original bytes
afterwards, not Y's.

CUDA pod only, for the same reason ``test_forward_graph_unit.py`` splits
along that line: the gate has no GPU, and the development box's ROCm card
core-dumps capture. This file collects and is skipped everywhere but a
non-ROCm CUDA machine; the advisor runs it there.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.net import HeadsConfig, KomugiNet, NetConfig, TrunkConfig
from komugi.selfplay import inference
from komugi.selfplay.inference import AsyncEvaluator, InferenceConfig, NetEval, PackedPolicy

IN_PLANES = 4
NUM_ACTIONS = 81
BOARD = 9
MAX_BATCH = 12

#: A CUDA device that is not ROCm -- see test_forward_graph_unit.py's own
#: copy of this guard: ROCm's torch reports ``device.type == "cuda"``, so
#: ``is_available()`` alone would run the capture on the hardware KOM-048
#: finding D1 refuses.
_GRAPH_GPU = torch.cuda.is_available() and torch.version.hip is None

_SKIP_NO_GPU = pytest.mark.skipif(
    not _GRAPH_GPU, reason="needs a non-ROCm CUDA device (KOM-048 finding D1)"
)


def _tiny_net() -> KomugiNet:
    """A one-block, 81-action net -- the SMALL test config used next door."""
    trunk = TrunkConfig(in_planes=IN_PLANES, channels=8, blocks=1, gpool_every=3, seed=7)
    heads = HeadsConfig(channels=8, num_actions=NUM_ACTIONS, policy_planes=1, seed=7)
    net = KomugiNet(NetConfig(trunk=trunk, heads=heads))
    net.eval()
    return net


def _config(*, sparse_policy: bool = False) -> InferenceConfig:
    """An ``InferenceConfig`` shaped for the tiny net, graphs on."""
    return InferenceConfig(
        in_planes=IN_PLANES,
        num_actions=NUM_ACTIONS,
        max_batch=MAX_BATCH,
        forward_graph="on",
        sparse_policy=sparse_policy,
    )


def _batch(
    rows: int, seed: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """A deterministic batch, every row legal."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((rows, IN_PLANES, BOARD, BOARD)) + 4.0
    obs = raw.astype(np.float32)
    legal = np.ones((rows, NUM_ACTIONS), dtype=np.bool_)
    return obs, legal


@_SKIP_NO_GPU
def test_a_retained_graph_result_survives_the_next_replay() -> None:
    """F2: X's result, read and kept, must not later read as Y's.

    Both batches are evaluated at the captured width (``MAX_BATCH`` rows) so
    a static-buffer alias would show up as X's retained arrays turning into
    Y's the moment Y replays -- a width mismatch would make "differs from Y"
    trivially true regardless of whether the copy actually happened.
    """
    device = torch.device("cuda")
    x_obs, x_legal = _batch(MAX_BATCH, seed=1)
    y_obs, y_legal = _batch(MAX_BATCH, seed=2)

    dense = AsyncEvaluator(_tiny_net().to(device), _config())
    x_dense = dense.evaluate(x_obs, x_legal)
    dense_snapshot = {
        field: np.asarray(getattr(x_dense, field)).copy() for field in NetEval._fields
    }
    y_dense = dense.evaluate(y_obs, y_legal)
    for field in NetEval._fields:
        retained = np.asarray(getattr(x_dense, field))
        assert np.array_equal(retained, dense_snapshot[field]), (
            f"X's retained dense {field} changed after Y's replay: the "
            f"result aliased the static output buffer instead of copying it"
        )
        assert not np.array_equal(retained, np.asarray(getattr(y_dense, field))), (
            f"X's retained dense {field} now reads Y's bytes"
        )

    sparse = AsyncEvaluator(_tiny_net().to(device), _config(sparse_policy=True))
    x_handle = sparse.launch(x_obs, x_legal)
    assert isinstance(x_handle, inference._PacksPolicy)
    x_sparse = x_handle.packed_result()
    sparse_snapshot = {
        field: np.asarray(getattr(x_sparse, field)).copy() for field in PackedPolicy._fields
    }
    y_handle = sparse.launch(y_obs, y_legal)
    assert isinstance(y_handle, inference._PacksPolicy)
    y_sparse = y_handle.packed_result()
    for field in PackedPolicy._fields:
        retained = np.asarray(getattr(x_sparse, field))
        assert np.array_equal(retained, sparse_snapshot[field]), (
            f"X's retained sparse {field} changed after Y's replay: the "
            f"result aliased the static output buffer instead of copying it"
        )
        if field == "counts":
            # Both batches are all-legal at the same width, so their counts
            # are equal by construction -- this field cannot distinguish an
            # alias from a copy, unlike the three below.
            continue
        assert not np.array_equal(retained, np.asarray(getattr(y_sparse, field))), (
            f"X's retained sparse {field} now reads Y's bytes"
        )
