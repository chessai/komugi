"""Left-right mirror augmentation of training rows (KOM-1293, KOM-1292 Phase 2a).

WHY. The KOM-1292 Phase 1a probe scored the raw net on the exact file mirror of
real positions: it kept 2% of its early-middlegame value skill (15% on the
original position) and 38% of 52% at plies 80-159, flat across 1,700
iterations. The net has never seen a mirrored position. Gungi is exactly
left-right symmetric, so every training row is also a correct training row
when mirrored; this module is the pure machinery that mirrors one. The trainer
wiring is KOM-1294; nothing here has a caller yet.

THE EXACT-MIRROR ARGUMENT. A file reflection ``f -> 8 - f`` permutes squares
and nothing else (not tiers, piece types, colours or hands):

* every observation plane is either per-square or a constant broadcast
  (hands, draft flags, side to move, clocks, repetition, progress), so the
  mirrored observation is the original with its last (file) axis reversed.
  The observation is ABSOLUTE (no colour swap): a mirror never changes who is
  to move, so no plane is exchanged between colours;
* ``final_control`` is mover-relative top-of-tower ownership in the flat
  layout ``s = r * 9 + (8 - f)``; only files move, so it is permuted by
  :func:`square_mirror_perm` (ranks stay put);
* ``policy_target`` is a distribution over action ids and is permuted by
  :func:`action_mirror_perm`, which equals ``komugi.engine.game._mirror_action``
  on every id. The soft policy target is derived from ``policy_target``
  downstream, so it follows automatically;
* the WDL, MLH, short-term, draft-outcome and ``policy_kl`` targets are scalars
  of the position that a reflection does not change, so they pass through.

Note (KOM-1292 review N3): a mirrored row inherits the original's
``policy_kl``, so surprise weighting does NOT up-weight mirror-unfamiliar rows;
the mirror is as surprising to the weighting as the original was.

Imports are restricted to the stdlib, numpy, torch and ``komugi.engine``.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from typing import Final

import numpy as np
import numpy.typing as npt
import torch

from komugi.engine import action_encoding

_SQUARES: Final[int] = 81
"""Squares per action plane (a 9 x 9 board)."""

_ACTION_SIZE: Final[int] = action_encoding.ACTION_SIZE
_NUM_PLANES: Final[int] = _ACTION_SIZE // _SQUARES
"""461 plane-major action planes."""

_A1_PLANE: Final[int] = action_encoding.A1_START // _SQUARES
"""First block-A1 plane (81): planes below it are A0's ``from_sq``."""

_B_PLANE: Final[int] = action_encoding.B_START // _SQUARES
"""First block-B plane (405): planes from here on carry no square."""

MIRROR_AUGMENT_DOMAIN: Final[int] = 0x9292_0001
"""SeedSequence spawn-key domain of the mirror-flag stream.

Below ``2**32`` and distinct from every other domain in
``selfplay/records.py``, ``selfplay/seed_openings.py``, ``campaign/probe.py``
and ``campaign/gauntlet.py``."""


def _mirror_square_ids() -> npt.NDArray[np.int64]:
    """``s -> r * 9 + (8 - (s % 9))`` for the 81 flat squares, as a fresh array."""
    return np.arange(_SQUARES, dtype=np.int64).reshape(9, 9)[:, ::-1].reshape(_SQUARES)


@functools.lru_cache(maxsize=1)
def action_mirror_perm() -> npt.NDArray[np.int64]:
    """The (37341,) read-only action permutation of the file mirror.

    ``perm[a] == komugi.engine.game._mirror_action(a)`` for every action id.
    Built vectorised on the plane-major (461, 9, 9) layout: the file axis is
    flipped and the planes are remapped -- A0 plane ``p < 81`` is a ``from_sq``
    and becomes ``_mirror_sq(p)``; A1 plane ``81 <= p < 405`` is
    ``81 + from_sq * 4 + sel`` and becomes ``81 + _mirror_sq(from_sq) * 4 +
    sel``; the B/C planes (piece/bsel) are unchanged. The permutation is an
    involution, so gathering with it equals scattering with it. Cached: built
    once per process.
    """
    sq = _mirror_square_ids()
    planes = np.arange(_NUM_PLANES, dtype=np.int64)
    plane_map = planes.copy()
    plane_map[:_A1_PLANE] = sq[planes[:_A1_PLANE]]
    a1 = planes[_A1_PLANE:_B_PLANE] - _A1_PLANE
    plane_map[_A1_PLANE:_B_PLANE] = _A1_PLANE + sq[a1 // 4] * 4 + a1 % 4
    flipped = np.arange(_ACTION_SIZE, dtype=np.int64).reshape(_NUM_PLANES, 9, 9)[:, :, ::-1]
    perm = np.ascontiguousarray(flipped[plane_map].reshape(_ACTION_SIZE))
    perm.flags.writeable = False
    return perm


@functools.lru_cache(maxsize=1)
def square_mirror_perm() -> npt.NDArray[np.int64]:
    """The (81,) read-only square permutation of the file mirror.

    For the flat layout ``s = r * 9 + (8 - f)`` used by ``final_control`` and
    the observation planes: ``arange(81).reshape(9, 9)[:, ::-1].reshape(81)``.
    A flat ``[::-1]`` would be WRONG -- it flips the ranks too. Cached.
    """
    perm = np.ascontiguousarray(_mirror_square_ids())
    perm.flags.writeable = False
    return perm


@functools.lru_cache(maxsize=1)
def _action_perm_tensor() -> torch.Tensor:
    return torch.tensor(action_mirror_perm().copy(), dtype=torch.int64)


@functools.lru_cache(maxsize=1)
def _square_perm_tensor() -> torch.Tensor:
    return torch.tensor(square_mirror_perm().copy(), dtype=torch.int64)


def _check_rows(key: str, tensor: torch.Tensor, n: int) -> None:
    if tensor.dim() < 1 or tensor.shape[0] != n:
        raise ValueError(
            f"{key}: first dim must be N={n} (the length of flip), "
            f"got shape {tuple(tensor.shape)}"
        )


def _check_last(key: str, tensor: torch.Tensor, last: tuple[int, ...]) -> None:
    k = len(last)
    if tensor.dim() < k or tuple(tensor.shape[-k:]) != last:
        raise ValueError(
            f"{key}: last dim(s) must be {last}, got shape {tuple(tensor.shape)}"
        )


def mirror_rows(
    batch: Mapping[str, torch.Tensor], flip: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Mirror the rows of *batch* where *flip* is True; return a NEW dict.

    ``flip`` is a bool tensor of shape (N,). For each flagged row:

    * ``observation`` (N, C, 9, 9): last (file) axis reversed;
    * ``policy_target`` (N, 37341): ``pt[i] = pt[i][action_mirror_perm()]``;
    * ``final_control`` (N, 81), if present: ``fc[i] = fc[i][square_mirror_perm()]``;
    * ``action`` (N,), if present: ``perm[action]`` for ``0 <= action < 37341``,
      any other value unchanged.

    Unflagged rows are bitwise unchanged. Every other key is passed through as
    the SAME tensor object. Inputs are never modified in place (a tensor is
    cloned before it is written). When no row is flagged, the input tensors
    themselves (same objects) are returned in a new dict.

    ``observation`` and ``policy_target`` are required (KeyError if missing).
    ValueError (naming the key and its shape) when: ``flip`` is not a bool
    tensor of shape (N,); ``observation``'s last two dims are not (9, 9);
    ``policy_target``'s last dim is not 37341; ``final_control``'s last dim is
    not 81; the first dim of any of these four present keys is not N.
    """
    if not isinstance(flip, torch.Tensor) or flip.dtype != torch.bool or flip.dim() != 1:
        shape = tuple(flip.shape) if isinstance(flip, torch.Tensor) else None
        dtype = flip.dtype if isinstance(flip, torch.Tensor) else type(flip)
        raise ValueError(
            f"flip: must be a bool tensor of shape (N,), got shape {shape} dtype {dtype}"
        )
    n = int(flip.shape[0])
    for required in ("observation", "policy_target"):
        if required not in batch:
            raise KeyError(f"mirror_rows: batch has no {required!r} key")
    obs = batch["observation"]
    pt = batch["policy_target"]
    _check_last("observation", obs, (9, 9))
    _check_last("policy_target", pt, (_ACTION_SIZE,))
    fc = batch.get("final_control")
    if fc is not None:
        _check_last("final_control", fc, (_SQUARES,))
    for key in ("observation", "policy_target", "final_control", "action"):
        if key in batch:
            _check_rows(key, batch[key], n)

    out = dict(batch)
    if not bool(flip.any()):
        return out

    sel = flip.to(obs.device)
    new_obs = obs.clone()
    new_obs[sel] = obs[sel].flip(-1)
    out["observation"] = new_obs

    sel = flip.to(pt.device)
    new_pt = pt.clone()
    new_pt[sel] = pt[sel].index_select(-1, _action_perm_tensor().to(pt.device))
    out["policy_target"] = new_pt

    if fc is not None:
        sel = flip.to(fc.device)
        new_fc = fc.clone()
        new_fc[sel] = fc[sel].index_select(-1, _square_perm_tensor().to(fc.device))
        out["final_control"] = new_fc

    action = batch.get("action")
    if action is not None:
        sel = flip.to(action.device)
        picked = action[sel]
        in_range = (picked >= 0) & (picked < _ACTION_SIZE)
        perm_t = _action_perm_tensor().to(action.device)
        mapped = perm_t[picked.clamp(0, _ACTION_SIZE - 1).long()].to(action.dtype)
        new_action = action.clone()
        new_action[sel] = torch.where(in_range, mapped, picked)
        out["action"] = new_action
    return out


def mirror_rng(rng_seed: int) -> np.random.Generator:
    """The mirror-flag generator of *rng_seed*, in its own spawn-key domain.

    ``default_rng(SeedSequence(rng_seed, spawn_key=(MIRROR_AUGMENT_DOMAIN,)))``:
    disjoint from the plain ``SeedSequence(rng_seed)`` stream (the trainer's
    index stream) and from every other domain-keyed stream in the repo.
    """
    return np.random.default_rng(
        np.random.SeedSequence(rng_seed, spawn_key=(MIRROR_AUGMENT_DOMAIN,))
    )


def mirror_flags(
    rng: np.random.Generator, n: int, prob: float
) -> npt.NDArray[np.bool_]:
    """``rng.random(n) < prob``: which of *n* rows to mirror.

    Always draws exactly *n* uniforms (also at ``prob`` 0 or 1), so the stream
    position depends on *n* only. ValueError unless ``prob`` is finite with
    ``0 <= prob <= 1`` and ``n >= 0``.
    """
    if not math.isfinite(prob) or not 0.0 <= prob <= 1.0:
        raise ValueError(f"prob must be finite and in [0, 1], got {prob!r}")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n!r}")
    flags: npt.NDArray[np.bool_] = rng.random(n) < prob
    return flags
