"""KOM-1223 unit 0: the deterministic observation-hash stub evaluator.

A pure function of the observation BYTES (design doc section 3, addendum N6):
never of the repetition key alone, so it is blind to nothing an encoder change
could move. Seeded from ``sha256(obs_bytes)`` -- never Python's salted
``hash()`` -- so two processes agree on the same position.
"""

from __future__ import annotations

import hashlib

import numpy as np
import numpy.typing as npt

from komugi.engine.action_encoding import ACTION_SIZE
from komugi.selfplay.inference import NetEval


def obs_sha256(obs_bytes: bytes) -> str:
    """Return the hex sha256 digest of one leaf's observation bytes."""
    return hashlib.sha256(obs_bytes).hexdigest()


def _seed_from_obs(obs_bytes: bytes) -> int:
    """Return a 64-bit RNG seed derived from `obs_bytes`'s sha256 digest."""
    return int.from_bytes(hashlib.sha256(obs_bytes).digest()[:8], "little")


def _draw(obs_bytes: bytes, num_actions: int, *, with_wdl: bool):
    rng = np.random.default_rng(_seed_from_obs(obs_bytes))
    logits = rng.standard_normal(num_actions).astype(np.float32)
    value = float(rng.uniform(-1.0, 1.0))
    if not with_wdl:
        return logits, value
    wdl = rng.random(3).astype(np.float64)
    wdl = wdl / wdl.sum()
    return logits, value, wdl


class ObsHashEvaluator:
    """The single-position :data:`~komugi.search.state.Evaluator`/``WdlEvaluator``.

    Records every leaf's observation sha256 it was asked about, in call order,
    so the recorder can pin the per-leaf hash beside the search's own numbers.
    """

    def __init__(self, *, with_wdl: bool = False, num_actions: int = ACTION_SIZE) -> None:
        self._with_wdl = with_wdl
        self._num_actions = num_actions
        self.calls = 0
        self.leaf_obs_sha256: list[str] = []

    def __call__(self, state):
        assert not state.is_terminal(), "the evaluator was handed a terminal state"
        obs_bytes = state.observation().tobytes()
        self.leaf_obs_sha256.append(obs_sha256(obs_bytes))
        self.calls += 1
        return _draw(obs_bytes, self._num_actions, with_wdl=self._with_wdl)


class ObsHashBatchEvaluator:
    """The batched :class:`~komugi.selfplay.inference.BatchEvaluator` seam.

    Used by the loop golden, which runs the real
    :class:`~komugi.selfplay.worker.SelfPlayWorker` and therefore the real
    :func:`~komugi.selfplay.adapter.make_evaluator` batching seam, not the
    single-position callable above.
    """

    def __init__(self, *, num_actions: int = ACTION_SIZE) -> None:
        self._num_actions = num_actions
        self.calls = 0
        self.rows = 0
        self.leaf_obs_sha256: list[str] = []

    def evaluate(self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]) -> NetEval:
        n = obs.shape[0]
        self.calls += 1
        self.rows += n
        policy = np.zeros((n, self._num_actions), dtype=np.float32)
        wdl = np.zeros((n, 3), dtype=np.float32)
        mlh = np.zeros((n,), dtype=np.float32)
        for i in range(n):
            obs_bytes = obs[i].tobytes()
            self.leaf_obs_sha256.append(obs_sha256(obs_bytes))
            logits, _value, row_wdl = _draw(obs_bytes, self._num_actions, with_wdl=True)
            policy[i] = logits
            wdl[i] = row_wdl.astype(np.float32)
        return NetEval(policy, wdl, mlh)
