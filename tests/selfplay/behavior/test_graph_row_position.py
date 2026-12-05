"""KOM-1233 §7's row-identity claim, at the production (b10c128) shape.

Design review M3/M4 and §8.2: under ``forward_graph="on"``, f32, one captured
shape, a served row's bytes must not depend on its row position, its
co-riders or the batch fill. That claim is empirical and GPU-specific, so the
binding evidence is the advisor's own probe on real hardware
(``gungi-az-runs/scripts/kom1233_review_rowpos_probe.py``, §8.2 step 2-3) --
this in-repo test is the smaller leg that runs in CI on whatever CUDA box the
gate happens to have: the production net shape, through the production
transport (``sparse_policy=True``), compared bitwise against the row-0
batch-of-1 reference. It skips by the same rule
``test_forward_graph_unit.py``'s GPU suite does (``_GRAPH_GPU``, finding D1):
ROCm reports ``device.type == "cuda"`` too, so ``torch.version.hip`` is
checked as well as availability.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.campaign.factory import CONFIG as PRODUCTION_NET_CONFIG
from komugi.net import KomugiNet
from komugi.selfplay import inference
from komugi.selfplay.inference import AsyncEvaluator, InferenceConfig, PackedPolicy

MAX_BATCH = 56
_FILLS = (1, 28, 56)
_LEGAL_P = 0.02  # ~750 of 37,341 actions legal -- the profile's mixed-K range


def _packed(handle: inference.ForwardHandle) -> PackedPolicy:
    """``packed_result()``, through the optional protocol (mypy-friendly)."""
    assert isinstance(handle, inference._PacksPolicy)
    return handle.packed_result()

_GRAPH_GPU = torch.cuda.is_available() and torch.version.hip is None
_SKIP_NO_GPU = pytest.mark.skipif(
    not _GRAPH_GPU, reason="needs a non-ROCm CUDA device (KOM-048 finding D1)"
)


def _position(seed: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """One random-init position at the production shape, never K=0."""
    rng = np.random.default_rng(seed)
    in_planes = PRODUCTION_NET_CONFIG.trunk.in_planes
    num_actions = PRODUCTION_NET_CONFIG.heads.num_actions
    obs = rng.standard_normal((in_planes, 9, 9)).astype(np.float32)
    legal = rng.random(num_actions) < _LEGAL_P
    if not legal.any():
        legal[0] = True
    return obs, np.asarray(legal, dtype=np.bool_)


@_SKIP_NO_GPU
def test_a_rows_answer_does_not_depend_on_its_position_or_co_riders() -> None:
    """2 random-init positions x every row of a 56-row batch x 3 fills.

    Each placement's packed policy, wdl and moves_left (``packed_result()``,
    the production transport) must be bitwise equal to that same position
    evaluated alone, at row 0, in a batch of one. A mismatch means a
    position-dependent kernel on this GPU path -- the finding to report
    (design review M3's remediation), never a tolerance to relax.
    """
    device = torch.device("cuda")
    config = InferenceConfig(
        in_planes=PRODUCTION_NET_CONFIG.trunk.in_planes,
        num_actions=PRODUCTION_NET_CONFIG.heads.num_actions,
        max_batch=MAX_BATCH,
        sparse_policy=True,
        forward_graph="on",
    )
    net = KomugiNet(PRODUCTION_NET_CONFIG).to(device)
    net.eval()
    evaluator = AsyncEvaluator(net, config)

    for position_seed in (1, 2):
        obs_row, legal_row = _position(position_seed)
        reference = _packed(evaluator.launch(obs_row[None], legal_row[None]))
        want_k = int(reference.counts[0])

        for fill in _FILLS:
            for row_pos in range(fill):
                obs_batch = np.zeros((fill, *obs_row.shape), dtype=np.float32)
                legal_batch = np.ones(
                    (fill, legal_row.shape[0]), dtype=np.bool_
                )
                for r in range(fill):
                    if r == row_pos:
                        obs_batch[r] = obs_row
                        legal_batch[r] = legal_row
                    else:
                        co_obs, co_legal = _position(10_000 + fill * 100 + r)
                        obs_batch[r] = co_obs
                        legal_batch[r] = co_legal
                packed = _packed(evaluator.launch(obs_batch, legal_batch))

                assert int(packed.counts[row_pos]) == want_k, (
                    f"fill={fill} row_pos={row_pos}: K changed with position"
                )
                assert np.array_equal(
                    packed.values[row_pos, :want_k], reference.values[0, :want_k]
                ), f"fill={fill} row_pos={row_pos}: policy bytes changed"
                assert np.array_equal(
                    packed.wdl[row_pos], reference.wdl[0]
                ), f"fill={fill} row_pos={row_pos}: wdl bytes changed"
                assert np.array_equal(
                    packed.moves_left[row_pos], reference.moves_left[0]
                ), f"fill={fill} row_pos={row_pos}: moves_left bytes changed"
