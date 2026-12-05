"""Early draft finishes: one seat plays a scripted 終 early (KOM-1322).

Why. An opponent can end its draft after a single placement (Marshal plus one
piece) and attack at once. Self-play never contains such a game -- DRAFTMIN withholds 終 at every
root until the mover has placed ``N >= 10`` pieces, and random openings place
block B only -- so the net ranks the early finish ~560th. This module is the
machinery for a default-off knob
(:attr:`komugi.config.SelfPlayConfig.early_finish_prob`): in a small share of
games one seat finishes its draft early, so the opponent, and the finisher's
own continuation, are trained on it.

The plan (:class:`EarlyFinish`). Per eligible game, with probability ``prob``:
a colour ``c ~ U{0 white, 1 black}``, a placement count ``k ~ U{1..9}`` and a
kind (``"own"`` or ``"uniform"``, even odds). ``{1..9}`` tiles the gap between
a one-piece finish (``k = 1``) and masked self-play's smallest army (11).

The trigger (:func:`should_finish`): the first root where ``c`` is to move, is
still drafting and has placed at least ``k`` pieces. There the worker plays a
block-C id instead of the searched move:

* kind ``"own"``: :func:`finish_action` of the searched (or tempered) move --
  the block-C twin of the same piece on the same square;
* kind ``"uniform"``: :func:`uniform_finish_action` -- a legal block-C id
  drawn uniformly from the ENGINE mask with ``int(rng.integers(n))`` from the
  same :func:`early_finish_rng`, continued after the plan draw.

RNG. Own stream, :data:`EARLY_FINISH_DOMAIN`, composed exactly like
:func:`komugi.selfplay.random_openings.random_opening_rng`. The plan draw order
is pinned (:func:`draw_early_finish`), so :func:`recompute_early_finish`
yields any game's plan offline from its key, with no state.

This module is pure machinery; the self-play worker's ``play_game`` wires it
(KOM-1323).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from komugi.engine.action_encoding import ACTION_SIZE, B_START, C_START
from komugi.engine.game import draft_placements
from komugi.selfplay.adapter import GameState
from komugi.selfplay.records import game_seed

EARLY_FINISH_DOMAIN: Final[int] = 0x9320_0001
"""Spawn-key domain of the early-finish stream.

Below ``2**32`` and distinct from every other domain a game's streams use
(records.py's book/draft-threshold domains, seed_openings, random_openings,
play_temperature, mirror, the campaign probe and gauntlet), so the stream is
disjoint by composition from all of them.
"""

EARLY_FINISH_K_MIN: Final[int] = 1
"""Smallest planned placement count before the scripted 終 (a one-piece finish)."""

EARLY_FINISH_K_MAX: Final[int] = 9
"""Largest planned placement count: ``k + 1 = 10`` pieces, one short of masked
self-play's smallest army."""

MAX_EARLY_FINISH_PROB: Final[float] = 0.25
"""Upper bound of the per-game plan probability."""

_KINDS: Final[tuple[str, ...]] = ("own", "uniform")


def early_finish_rng(
    run_seed: int, worker_id: int, incarnation: int, game_index: int
) -> np.random.Generator:
    """Return one game's early-finish stream.

    ``Generator(PCG64(SeedSequence(entropy=game_seed(...).entropy,
    spawn_key=(worker_id, incarnation, game_index, EARLY_FINISH_DOMAIN))))`` --
    the composition of :func:`~komugi.selfplay.random_openings.random_opening_rng`
    with this module's domain. The bit generator is named, not taken from
    ``default_rng``, because the draw is recomputed offline.
    """
    seeds = game_seed(run_seed, worker_id, incarnation, game_index)
    return np.random.Generator(
        np.random.PCG64(
            np.random.SeedSequence(
                entropy=seeds.entropy,
                spawn_key=(*seeds.spawn_key, EARLY_FINISH_DOMAIN),
            )
        )
    )


def _is_int(value: object) -> bool:
    """Return whether `value` is an int (numpy ints included), not a bool."""
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, np.integer)
    )


@dataclass(frozen=True, slots=True)
class EarlyFinish:
    """One game's early-finish plan.

    Attributes:
        colour: The finisher, ``0`` white or ``1`` black.
        k: The finisher's own placements before its scripted 終, in
            ``[EARLY_FINISH_K_MIN, EARLY_FINISH_K_MAX]``; the 終 itself places
            one more piece.
        kind: ``"own"`` (twin of the searched move) or ``"uniform"`` (a
            uniformly drawn legal block-C id).

    Raises:
        ValueError: naming the field, unless ``colour`` is an int (not a bool)
            in ``{0, 1}``, ``k`` is an int (not a bool) in ``[1, 9]`` and
            ``kind`` is ``"own"`` or ``"uniform"``.
    """

    colour: int
    k: int
    kind: Literal["own", "uniform"] = "own"

    def __post_init__(self) -> None:
        if not _is_int(self.colour) or self.colour not in (0, 1):
            raise ValueError(
                f"colour must be an int (not bool) in {{0, 1}}, got {self.colour!r}"
            )
        if not _is_int(self.k) or not (
            EARLY_FINISH_K_MIN <= self.k <= EARLY_FINISH_K_MAX
        ):
            raise ValueError(
                f"k must be an int (not bool) in [{EARLY_FINISH_K_MIN}, "
                f"{EARLY_FINISH_K_MAX}], got {self.k!r}"
            )
        if self.kind not in _KINDS:
            raise ValueError(f"kind must be one of {_KINDS}, got {self.kind!r}")


def draw_early_finish(
    rng: np.random.Generator, *, prob: float
) -> EarlyFinish | None:
    """Draw one game's plan from `rng`, in a pinned order.

    Order: ``u = rng.random()``; if ``u >= prob`` return ``None`` (exactly one
    draw consumed); else ``c = int(rng.integers(2))``,
    ``k = int(rng.integers(1, 10))``, and
    ``kind = "uniform" if rng.random() < 0.5 else "own"`` (four draws).

    Raises:
        ValueError: unless `prob` is finite and in ``[0, 0.25]``.
    """
    if not (math.isfinite(prob) and 0.0 <= prob <= MAX_EARLY_FINISH_PROB):
        raise ValueError(f"prob must be finite and in [0, 0.25], got {prob!r}")
    if rng.random() >= prob:
        return None
    colour = int(rng.integers(2))
    k = int(rng.integers(EARLY_FINISH_K_MIN, EARLY_FINISH_K_MAX + 1))
    kind: Literal["own", "uniform"] = "uniform" if rng.random() < 0.5 else "own"
    return EarlyFinish(colour, k, kind)


def recompute_early_finish(
    run_seed: int,
    worker_id: int,
    incarnation: int,
    game_index: int,
    *,
    prob: float,
) -> EarlyFinish | None:
    """Return the plan the worker draws for one game key (offline recompute).

    :func:`draw_early_finish` on a fresh :func:`early_finish_rng`.
    """
    return draw_early_finish(
        early_finish_rng(run_seed, worker_id, incarnation, game_index), prob=prob
    )


def finish_action(played: int) -> int:
    """Return the 終 (block-C) twin of a placement id.

    Blocks B and C share one layout (28 planes x 81 squares), so a block-B id
    maps to ``played + (C_START - B_START)``: same piece, same square, draft
    finished. A block-C id maps to itself (the search already finished).

    Raises:
        ValueError: for any id outside ``[B_START, ACTION_SIZE)``.
    """
    if B_START <= played < C_START:
        return played + (C_START - B_START)
    if C_START <= played < ACTION_SIZE:
        return played
    raise ValueError(
        f"finish_action needs a placement id in [{B_START}, {ACTION_SIZE}), "
        f"got {played}"
    )


def uniform_finish_action(
    rng: np.random.Generator, engine_mask: npt.NDArray[np.bool_]
) -> int:
    """Return a block-C id drawn uniformly from the legal ones (kind "uniform").

    ``legal_c = C_START + flatnonzero(engine_mask[C_START:ACTION_SIZE])``, then
    ``legal_c[int(rng.integers(legal_c.size))]`` -- exactly one draw from
    `rng`. The worker passes the game's :func:`early_finish_rng`, continued
    after the plan draw, and the ENGINE mask (``state.game.valid_moves()``),
    not the DRAFTMIN-masked root mask, which hides block C (KOM-1323).

    Raises:
        ValueError: if `engine_mask` is not of shape ``(ACTION_SIZE,)``, or if
            no block-C id is legal.
    """
    if engine_mask.shape != (ACTION_SIZE,):
        raise ValueError(
            f"uniform_finish_action needs an engine mask of shape "
            f"({ACTION_SIZE},), got {engine_mask.shape}"
        )
    legal_c = C_START + np.flatnonzero(engine_mask[C_START:ACTION_SIZE])
    if legal_c.size == 0:
        raise ValueError("uniform_finish_action: no legal block-C id")
    return int(legal_c[int(rng.integers(legal_c.size))])


def should_finish(state: GameState, plan: EarlyFinish) -> bool:
    """Return whether `state` is `plan`'s trigger root.

    True when the plan's colour is to move, is still drafting and has placed
    at least ``plan.k`` pieces. The order matters: ``draft_placements`` raises
    once that colour's draft is over, so the drafting check short-circuits it.
    """
    return (
        state.to_play() == plan.colour
        and state.in_draft()
        and draft_placements(state.game._board, plan.colour) >= plan.k  # noqa: SLF001
    )
