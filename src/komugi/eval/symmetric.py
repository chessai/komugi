"""Symmetric evaluation wrappers: a mirror view and a mirror average (KOM-1299).

Part of KOM-1292. Gungi has exactly one board symmetry, the left-right file
reflection (``Game.symmetries``), and KOM-1292 Phase 1a measured that the
network does NOT respect it: the same position and its engine mirror get
materially different evaluations -- a mirrored position is unfamiliar
territory. Phase 1a figures (KOM-1292 Findings): at checkpoint 3419 the raw
net's draft-position mirror top-1 agreement is 0.21 with median KL 2.6 nats,
and early-middlegame (ply < 80) value skill falls from 15% to 2% on the exact
mirror. The Phase 1b mirror-glasses match scored 0.965 for the normal view
from her own draft prefixes. These wrappers serve two uses:

1. :class:`MirrorView` -- the Phase 1b "mirror glasses" match: the same net
   plays itself with one side seeing every position mirrored, which measures
   in games what the asymmetry costs.
2. :class:`MirrorAverage` -- a test-time defence for a shipped bot until
   retraining closes the gap: evaluate ``p`` and ``mirror(p)`` and average,
   as AlphaGo Zero evaluated positions under its symmetries.

Both wrap the single network seam
:meth:`komugi.selfplay.inference.BatchEvaluator.evaluate`, so no search code
changes.

Exactness. The observation's file axis is its LAST axis and every plane is
either per-square or a constant broadcast, so ``obs[..., ::-1]`` is exactly the
observation of the mirrored position. Actions map through the cached
involution ``perm[a] = _mirror_action(a)``: lane ``a`` of the mirrored position
is lane ``perm[a]`` of the original, so ``legal[:, perm]`` is the mirrored
legal mask and ``logits[:, perm]`` maps a mirrored policy back. Nothing is
approximated; WDL and moves-left are invariant under the reflection.

Cost. :class:`MirrorView` costs nothing extra. :class:`MirrorAverage` doubles
the rows sent to the inner evaluator (one call of ``2N`` rows). In a rated
match wrap OUTSIDE any row-counting evaluator, so the extra rows are charged.

Scope: in-process evaluators only (arena, gauntlet, matches). The worker's
shared-memory :class:`~komugi.selfplay.inference.SlotClient` deliberately has
no ``evaluate`` and its wave path would bypass a wrapper silently, so every
wrapper refuses it with :class:`TypeError` (review S3).
"""

from __future__ import annotations

import functools
import math
from typing import Literal

import numpy as np
import numpy.typing as npt

from komugi.engine import action_encoding
from komugi.engine.game import _mirror_action
from komugi.selfplay.inference import BatchEvaluator, NetEval, SlotClient

__all__ = [
    "MirrorAverage",
    "MirrorView",
    "mirror_permutation",
    "symmetric_evaluator",
]

_LOG2: float = math.log(2.0)


@functools.cache
def mirror_permutation() -> npt.NDArray[np.intp]:
    """Return the cached, read-only action mirror ``perm[a] = _mirror_action(a)``.

    Covers the whole action space (``action_encoding.ACTION_SIZE``). The
    reflection is an involution, so ``perm[perm] == arange``. KOM-1293 builds
    the trainer's own copy in parallel; a later unit may deduplicate them.
    """
    perm = np.fromiter(
        (_mirror_action(a) for a in range(action_encoding.ACTION_SIZE)),
        dtype=np.intp,
        count=action_encoding.ACTION_SIZE,
    )
    perm.setflags(write=False)
    return perm


def _require_evaluator(inner: object) -> None:
    """Raise :class:`TypeError` unless ``inner`` is an in-process evaluator."""
    if isinstance(inner, SlotClient):
        raise TypeError(
            "symmetric wrappers refuse a SlotClient: it has no evaluate() and "
            "its wave path would bypass the wrapper silently (in-process "
            "evaluators only)"
        )
    if not callable(getattr(inner, "evaluate", None)):
        raise TypeError(
            f"inner must have a callable evaluate(obs, legal); got {type(inner).__name__}"
        )


def _mirror_obs(obs: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Return the file-reflected observation batch, C-contiguous."""
    return np.ascontiguousarray(obs[..., ::-1])


class MirrorView:
    """Evaluate every position as its mirror image (satisfies ``BatchEvaluator``).

    ``evaluate(obs, legal)`` makes ONE inner call on
    ``(obs[..., ::-1] contiguous, legal[:, perm])`` and returns
    ``NetEval(policy_logits[:, perm], wdl, moves_left)``: the inner net's
    opinion of the mirrored position, mapped back to this position's action
    ids. WDL and moves-left pass through unchanged.

    Raises:
        TypeError: ``inner`` has no callable ``evaluate`` or is a ``SlotClient``.
    """

    def __init__(self, inner: BatchEvaluator) -> None:
        _require_evaluator(inner)
        self._inner = inner
        self._perm = mirror_permutation()

    @property
    def inner(self) -> BatchEvaluator:
        """Return the wrapped evaluator."""
        return self._inner

    def evaluate(
        self,
        obs: npt.NDArray[np.float32],
        legal: npt.NDArray[np.bool_],
    ) -> NetEval:
        """Evaluate the mirrored batch once and map the policy back through ``perm``."""
        perm = self._perm
        out = self._inner.evaluate(
            _mirror_obs(obs), np.ascontiguousarray(legal[:, perm])
        )
        return NetEval(
            np.ascontiguousarray(out.policy_logits[:, perm]),
            out.wdl,
            out.moves_left,
        )


def _legal_log_softmax(
    logits: npt.NDArray[np.float64], legal: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float64]:
    """Return ``logits - logsumexp(logits[legal])`` per row, 0.0 on illegal lanes.

    Every legal lane is finite for finite inputs; the caller guarantees each
    row has at least one legal lane.
    """
    filled = np.where(legal, logits, 0.0)
    masked = np.where(legal, filled, -np.inf)
    peak = masked.max(axis=1, keepdims=True)
    lse = peak + np.log(np.exp(masked - peak).sum(axis=1, keepdims=True))
    return np.where(legal, filled - lse, 0.0)


class MirrorAverage:
    """Average the inner net over a position and its mirror (satisfies ``BatchEvaluator``).

    ``evaluate(obs, legal)`` with ``N`` rows makes ONE inner call on the
    ``2N``-row batch ``[obs; obs[..., ::-1]]`` with ``[legal; legal[:, perm]]``
    and returns, per row:

    * ``wdl`` -- the mean of the two WDL rows (still probabilities summing to 1);
    * ``moves_left`` -- the mean of the two;
    * ``policy_logits`` -- computed in float64, cast to float32. On legal lanes
      ``logaddexp(l1 - lse1, l2u - lse2) - log(2)``, where ``l1`` is the first
      half, ``l2u = l2[:, perm]`` the unmirrored second half and ``lse`` the
      log-sum-exp over that row's legal lanes: the log of the averaged legal
      softmaxes, but finite for any finite inputs (a naive log of float32
      softmaxes is ``-inf`` for a lane ~104 nats below the best, and decided
      positions open gaps well past 100 nats; the search rejects any
      non-finite logit before masking -- review M1). Illegal lanes carry a
      finite ``0.0`` (the sparse-transport convention, ``NetEval``).

    The result is mirror-invariant: ``p`` and ``mirror(p)`` get identical WDL
    and moves-left and perm-mapped policies.

    Raises:
        TypeError: ``inner`` has no callable ``evaluate`` or is a ``SlotClient``.
        ValueError: a row of ``legal`` has no legal action, or an inner policy
            logit on a lane legal in its row (first half: ``legal``; second
            half: ``legal[:, perm]``) is NaN or infinite ("non-finite").
            Illegal lanes are not checked.
    """

    def __init__(self, inner: BatchEvaluator) -> None:
        _require_evaluator(inner)
        self._inner = inner
        self._perm = mirror_permutation()

    @property
    def inner(self) -> BatchEvaluator:
        """Return the wrapped evaluator."""
        return self._inner

    def evaluate(
        self,
        obs: npt.NDArray[np.float32],
        legal: npt.NDArray[np.bool_],
    ) -> NetEval:
        """Evaluate ``[obs; mirror]`` in one inner call and average the halves."""
        legal = np.asarray(legal, dtype=np.bool_)
        empty = np.flatnonzero(~legal.any(axis=1))
        if empty.size:
            raise ValueError(
                f"MirrorAverage: rows {empty.tolist()} have no legal action"
            )
        perm = self._perm
        n = obs.shape[0]
        both_legal = np.concatenate([legal, legal[:, perm]], axis=0)
        out = self._inner.evaluate(
            np.concatenate([obs, _mirror_obs(obs)], axis=0),
            both_legal,
        )
        logits = np.asarray(out.policy_logits, dtype=np.float64)
        bad = both_legal & ~np.isfinite(logits)
        if bad.any():
            rows = np.flatnonzero(bad.any(axis=1))
            raise ValueError(
                f"MirrorAverage: non-finite inner policy logit on a legal lane "
                f"in inner rows {rows.tolist()}"
            )
        first = _legal_log_softmax(logits[:n], legal)
        second = _legal_log_softmax(logits[n:][:, perm], legal)
        policy = np.where(legal, np.logaddexp(first, second) - _LOG2, 0.0)

        wdl = np.asarray(out.wdl, dtype=np.float64)
        mlh = np.asarray(out.moves_left, dtype=np.float64)
        return NetEval(
            policy.astype(np.float32),
            ((wdl[:n] + wdl[n:]) / 2.0).astype(np.float32),
            ((mlh[:n] + mlh[n:]) / 2.0).astype(np.float32),
        )


def symmetric_evaluator(
    inner: BatchEvaluator, mode: Literal["off", "mirror", "average"]
) -> BatchEvaluator:
    """Return ``inner`` wrapped for ``mode``.

    ``"off"`` returns ``inner`` itself, ``"mirror"`` a :class:`MirrorView`,
    ``"average"`` a :class:`MirrorAverage`.

    Raises:
        TypeError: ``inner`` has no callable ``evaluate`` or is a ``SlotClient``
            (checked for every mode, ``"off"`` included).
        ValueError: an unknown ``mode``.
    """
    _require_evaluator(inner)
    if mode == "off":
        return inner
    if mode == "mirror":
        return MirrorView(inner)
    if mode == "average":
        return MirrorAverage(inner)
    raise ValueError(f"unknown symmetric mode {mode!r}")
