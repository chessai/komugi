"""Random openings: a short random draft prefix before a self-play game (KOM-1295).

Why. Campaign 6's draft is near-deterministic for about twelve plies (1.0-1.3
effective choices per placement): both camps always sit on the file 9-4 wing
and the Marshal is always on 8-9 / 1-9, so an opponent who drafts differently
takes Komugi out of everything she has trained on. The diversity she already
has cannot leave that trunk: a KOM-014 book makes one tempered deviation from
her own lines, and Gumbel noise is drawn against a policy so peaked (raw
P = 1.0 on the Marshal square) that it changes nothing. KOM-1292 (Phase 2b)
therefore plays a few plies *before* the search starts.

Prior art (KOM-1292 items 4c, 9): KataGo samples the first r ~ Exponential
moves of a fraction of its games from the raw policy; Stockfish's gensfen
inserts uniformly random moves. This module offers both, as two prefix kinds:

* ``"uniform"`` -- each ply a uniformly random **placement that keeps
  drafting** (block B, ``[B_START, C_START)`` of the action encoding). A
  uniform prefix never finishes the draft (no block-C id is ever drawn) and
  never makes a board move; it stops early when block B is empty (the mover's
  last hand piece, which the engine only offers as 終) or the mover's draft is
  over.
* ``"policy"`` -- each ply sampled from the network's **raw** policy over the
  root legal set at a temperature, the way KataGo does. It may finish the draft
  (where the root mask allows), but it too stops as soon as the mover has no
  drafting rights: random openings never make board moves.

Both read the **root** legal mask (:meth:`GameState.legal_mask` on a state
built with ``is_root=True``, advanced with ``play(a, keep_root=True)``), so the
KOM-246 DRAFTMIN thresholds bind inside a prefix exactly as at a searched root.

Prefix plies are NOT training rows: the worker records rows only for plies it
searched, so a prefixed game's first row has ``ply == len(prefix)``, like a book
game. The draw is reproducible offline: :func:`recompute_random_opening`
yields the **plan** (kind, planned plies) for any game key. The plies actually
played can be fewer (block B empty, draft over, game terminal), so the actual
prefix length of a game on disk is its ``min(ply)``.

This unit is pure machinery; KOM-1296 wires it into the worker.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from komugi.engine.action_encoding import ACTION_SIZE, B_START, C_START
from komugi.selfplay.adapter import GameState
from komugi.selfplay.records import game_seed

RANDOM_OPENING_DOMAIN: Final[int] = 0x9292_0002
"""Spawn-key domain of the random-opening stream.

Below ``2**32`` and distinct from every other domain a game's streams use
(records.py's book/draft-threshold domains, seed_openings, the campaign probe
and gauntlet, and ``0x9292_0001`` / ``0x9292_0003`` reserved by KOM-1293 /
KOM-1297), so the stream is disjoint by composition from all of them.
"""

PolicyLogits = Callable[
    [npt.NDArray[np.float32], npt.NDArray[np.bool_]], npt.NDArray[np.floating]
]
"""``policy_logits(observation, legal_mask) -> (ACTION_SIZE,) logits``."""

_KINDS: Final[tuple[str, ...]] = ("uniform", "policy")


def random_opening_rng(
    run_seed: int, worker_id: int, incarnation: int, game_index: int
) -> np.random.Generator:
    """Return one game's random-opening stream.

    Composed exactly like :func:`komugi.selfplay.book.book_select_rng`:
    ``Generator(PCG64(SeedSequence(entropy=game_seed(...).entropy,
    spawn_key=(worker_id, incarnation, game_index, RANDOM_OPENING_DOMAIN))))``.
    The bit generator is named rather than taken from ``default_rng`` because
    the draw is recomputed offline and must not depend on numpy's default.
    """
    seeds = game_seed(run_seed, worker_id, incarnation, game_index)
    return np.random.Generator(
        np.random.PCG64(
            np.random.SeedSequence(
                entropy=seeds.entropy,
                spawn_key=(*seeds.spawn_key, RANDOM_OPENING_DOMAIN),
            )
        )
    )


@dataclass(frozen=True, slots=True)
class RandomOpening:
    """One game's random-opening plan: the prefix kind and its planned length.

    Raises:
        ValueError: unless ``kind`` is ``"uniform"`` or ``"policy"`` and
            ``plies`` is an int ``>= 1``.
    """

    kind: Literal["uniform", "policy"]
    plies: int

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}, got {self.kind!r}")
        if (
            isinstance(self.plies, bool)
            or not isinstance(self.plies, (int, np.integer))
            or self.plies < 1
        ):
            raise ValueError(f"plies must be an int >= 1, got {self.plies!r}")


def _check_range(name: str, value: float, lo: float, hi: float) -> None:
    """Raise ValueError unless `value` is finite and in ``[lo, hi]``."""
    if not (math.isfinite(value) and lo <= value <= hi):
        raise ValueError(f"{name} must be finite and in [{lo}, {hi}], got {value!r}")


def draw_random_opening(
    rng: np.random.Generator,
    *,
    prob: float,
    uniform_share: float,
    mean_plies: float,
    max_plies: int,
) -> RandomOpening | None:
    """Draw one game's random-opening plan from `rng`.

    Exact draw order (the offline recompute depends on it):

    1. ``u = rng.random()``; if ``u >= prob`` return None -- exactly one draw
       consumed;
    2. ``kind = "uniform" if rng.random() < uniform_share else "policy"``;
    3. ``plies = min(max_plies, max(1, int(round(rng.exponential(mean_plies)))))``.

    Raises:
        ValueError: unless ``0 <= prob <= 0.5``, ``0 <= uniform_share <= 1``,
            ``1 <= mean_plies <= 50`` and ``1 <= max_plies <= 60`` (all finite).
    """
    _check_range("prob", float(prob), 0.0, 0.5)
    _check_range("uniform_share", float(uniform_share), 0.0, 1.0)
    _check_range("mean_plies", float(mean_plies), 1.0, 50.0)
    _check_range("max_plies", float(max_plies), 1.0, 60.0)
    if int(max_plies) != max_plies:
        raise ValueError(f"max_plies must be an integer, got {max_plies!r}")
    u = rng.random()
    if u >= prob:
        return None
    kind: Literal["uniform", "policy"] = (
        "uniform" if rng.random() < uniform_share else "policy"
    )
    plies = min(int(max_plies), max(1, int(round(rng.exponential(mean_plies)))))
    return RandomOpening(kind=kind, plies=plies)


def recompute_random_opening(
    run_seed: int,
    worker_id: int,
    incarnation: int,
    game_index: int,
    *,
    prob: float,
    uniform_share: float,
    mean_plies: float,
    max_plies: int,
) -> RandomOpening | None:
    """Reproduce one game's plan out of process (for offline censuses).

    The same draw as :func:`draw_random_opening` on a fresh
    :func:`random_opening_rng`. It yields the PLAN; the plies actually played
    can be fewer (see the module docstring), so a game's realised prefix length
    is its ``min(ply)`` on disk.
    """
    return draw_random_opening(
        random_opening_rng(run_seed, worker_id, incarnation, game_index),
        prob=prob,
        uniform_share=uniform_share,
        mean_plies=mean_plies,
        max_plies=max_plies,
    )


def play_random_opening(
    state: GameState,
    plan: RandomOpening,
    rng: np.random.Generator,
    *,
    policy_logits: PolicyLogits | None,
    temperature: float,
) -> tuple[int, ...]:
    """Play at most ``plan.plies`` prefix moves onto `state`; return them.

    `state` is advanced in place with ``state.play(a, keep_root=True)``.
    Before each move the prefix stops if ``state.is_terminal()`` or
    ``not state.in_draft()`` (no board moves, ever). ``legal`` is the root
    ``state.legal_mask()``, so DRAFTMIN still binds.

    * uniform: candidates are the legal ids in block B ``[B_START, C_START)``;
      stop if there are none; ``a = cand[rng.integers(len(cand))]``.
    * policy: ``logits = policy_logits(state.observation(), legal)`` read as
      float64 of shape ``(ACTION_SIZE,)``; only the legal lanes are read;
      ``z = logits[legal_ids] / temperature``, softmax with max-subtraction,
      ``a = legal_ids[rng.choice(len(legal_ids), p=p)]``.

    Raises:
        ValueError: unless ``0 < temperature <= 10`` (finite); if
            ``plan.kind == "policy"`` and `policy_logits` is None; if `state`
            is not root-flagged (``state.is_root`` False would silently switch
            the root mask, and DRAFTMIN with it, off); if any legal lane of the
            logits is non-finite or their shape is wrong.
    """
    if not (math.isfinite(temperature) and 0.0 < temperature <= 10.0):
        raise ValueError(f"temperature must be in (0, 10], got {temperature!r}")
    if plan.kind == "policy" and policy_logits is None:
        raise ValueError("a policy prefix needs policy_logits")
    if not state.is_root:
        raise ValueError("play_random_opening needs a root GameState (is_root=True)")
    played: list[int] = []
    for _ in range(plan.plies):
        if state.is_terminal() or not state.in_draft():
            break
        legal = state.legal_mask()
        if plan.kind == "uniform":
            cand = np.flatnonzero(legal[B_START:C_START]) + B_START
            if cand.size == 0:
                break
            action = int(cand[rng.integers(len(cand))])
        else:
            assert policy_logits is not None
            legal_ids = np.flatnonzero(legal)
            if legal_ids.size == 0:
                break
            logits = np.asarray(
                policy_logits(state.observation(), legal), dtype=np.float64
            )
            if logits.shape != (ACTION_SIZE,):
                raise ValueError(
                    f"policy_logits must have shape ({ACTION_SIZE},), "
                    f"got {logits.shape}"
                )
            lanes = logits[legal_ids]
            if not np.isfinite(lanes).all():
                raise ValueError("policy_logits has a non-finite legal lane")
            z = lanes / temperature
            p = np.exp(z - z.max())
            p /= p.sum()
            action = int(legal_ids[rng.choice(len(legal_ids), p=p)])
        state.play(action, keep_root=True)
        played.append(action)
    return tuple(played)
