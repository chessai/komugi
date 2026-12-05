"""Played-move temperature: sample the PLAYED move, never the training target.

Why: Komugi's played move has always been the search's decision, so every
self-play game from one position follows the same trunk. Prior art samples the
played move instead: AlphaZero plays in proportion to root visits for the first
30 moves; KataGo uses a temperature of 0.8 decaying to 0.2 with a half-life of
one board width (arXiv:1902.10565, App. D). The search module deliberately
forbids a temperature inside ``GumbelConfig`` (tests pin that), so it lives here,
in the worker's hands: the training target stays the search's improved policy
(``SearchResult.policy_target`` is never modified) and only the move actually
played is drawn.

Equivalence note: sampling ``softmax(z / T)`` equals ``argmax(z + T * Gumbel)``,
so on a very peaked draft policy a temperature flips few moves; the main
off-trunk lever is the random-opening work (KOM-1295/1296), not this one.

Tempered moves enter the self-play ``action`` column like any other played
move, and therefore future draft books, which :mod:`komugi.selfplay.book` mines
from that column.

This module is pure machinery with no caller yet; KOM-1298 wires it into the
worker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

from komugi.selfplay.records import game_seed

if TYPE_CHECKING:
    from komugi.search.gumbel import SearchResult

PLAY_TEMPERATURE_DOMAIN: Final[int] = 0x9292_0003
"""Spawn-key domain of the played-move temperature stream (KOM-1297)."""

MAX_TEMPERATURE: Final[float] = 2.0
"""Highest accepted temperature: above it, weight lands on lanes that carry only
the improved policy's float32 floor (review S1)."""

MAX_PLIES: Final[int] = 400
"""Upper bound on ``opening_plies`` and ``halflife``."""


def play_temperature_rng(
    run_seed: int, worker_id: int, incarnation: int, game_index: int
) -> np.random.Generator:
    """Return one game's played-move temperature stream.

    ``SeedSequence(entropy=game_seed(...).entropy, spawn_key=(*spawn_key,
    PLAY_TEMPERATURE_DOMAIN))`` -- the composition of
    :func:`komugi.selfplay.book.book_select_rng` with this module's domain, so
    the stream is disjoint from the game's own ``rng``, the per-move Gumbel
    stream and the book stream, and the same seed reproduces the same draws
    offline. ``Generator(PCG64(...))`` with the bit generator named, as book.py
    does.
    """
    seeds = game_seed(run_seed, worker_id, incarnation, game_index)
    return np.random.Generator(
        np.random.PCG64(
            np.random.SeedSequence(
                entropy=seeds.entropy,
                spawn_key=(*seeds.spawn_key, PLAY_TEMPERATURE_DOMAIN),
            )
        )
    )


def _check_temperature(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= MAX_TEMPERATURE:
        raise ValueError(
            f"{name} must be finite and in [0, {MAX_TEMPERATURE}], got {value!r}"
        )


@dataclass(frozen=True, slots=True)
class TemperatureSchedule:
    """When the played move is tempered, and how hot.

    Args:
        draft: Temperature for every move the mover makes while drafting.
        opening: Temperature at k = 0, the first board move after the draft
            has ended (of either side); k counts plies since the draft ended,
            so the other side's first board move is at k = 1.
        opening_plies: Plies since the draft end (``k``) for which the opening
            temperature applies; ``k >= opening_plies`` plays greedily.
        halflife: Plies over which the opening temperature halves; ``0`` keeps
            it constant.
        floor: Lower bound on the decayed opening temperature (``<= opening``).

    Every float is finite and in ``[0, 2]``; ``opening_plies`` and ``halflife``
    are ``int`` (not ``bool``) in ``[0, 400]``. Anything else is a
    ``ValueError``.
    """

    draft: float = 0.0
    opening: float = 0.0
    opening_plies: int = 0
    halflife: int = 0
    floor: float = 0.0

    def __post_init__(self) -> None:
        _check_temperature("draft", self.draft)
        _check_temperature("opening", self.opening)
        _check_temperature("floor", self.floor)
        for name, value in (
            ("opening_plies", self.opening_plies),
            ("halflife", self.halflife),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an int (not bool), got {value!r}")
        if not 0 <= self.opening_plies <= MAX_PLIES:
            raise ValueError(
                f"opening_plies must be in [0, {MAX_PLIES}], got {self.opening_plies}"
            )
        if not 0 <= self.halflife <= MAX_PLIES:
            raise ValueError(
                f"halflife must be in [0, {MAX_PLIES}], got {self.halflife}"
            )
        if self.floor > self.opening:
            raise ValueError(
                f"floor ({self.floor}) must not exceed opening ({self.opening})"
            )

    @property
    def is_off(self) -> bool:
        """True iff no move is ever tempered under this schedule."""
        return self.draft == 0.0 and (self.opening == 0.0 or self.opening_plies == 0)


def temperature_at(
    schedule: TemperatureSchedule,
    *,
    mover_in_draft: bool,
    plies_since_draft_end: int | None,
) -> float:
    """Return the temperature for one move.

    While the mover drafts: ``schedule.draft``. Otherwise ``k =
    plies_since_draft_end`` (``0`` on the first board move; ``None`` or a
    negative value is a ``ValueError``): ``0.0`` once ``k >= opening_plies``,
    else ``max(opening * 0.5 ** (k / halflife), floor)``, with ``halflife == 0``
    meaning the constant ``opening``.
    """
    if mover_in_draft:
        return schedule.draft
    k = plies_since_draft_end
    if k is None or k < 0:
        raise ValueError(
            f"plies_since_draft_end must be a non-negative int when the mover "
            f"is not drafting, got {k!r}"
        )
    if k >= schedule.opening_plies:
        return 0.0
    t: float
    if schedule.halflife > 0:
        t = schedule.opening * 0.5 ** (k / schedule.halflife)
    else:
        t = schedule.opening
    return max(t, schedule.floor)


def choose_played_action(
    policy_target: npt.NDArray[np.floating],
    visit_counts: npt.NDArray[np.integer],
    searched_action: int,
    temperature: float,
    rng: np.random.Generator,
    *,
    proven_win: bool,
) -> int:
    """Return the move to play: the searched one, or a tempered draw.

    The support is ``flatnonzero((policy_target > 0) & (visit_counts > 0))``:
    only lanes the search visited. The improved policy floors every legal lane,
    so an unvisited move (possibly walking into a 1-ply mate) is never sampled
    (review S1).

    Returns ``searched_action`` **without touching** ``rng`` when
    ``temperature == 0``, when ``proven_win`` (a tempered draw must never
    discard a proven win), or when the support has at most one element (the
    forced-move path reports all-zero visits). Otherwise makes exactly one
    ``rng.choice(len(support), p=...)`` call, with ``p`` proportional to
    ``policy_target[a] ** (1 / temperature)`` computed in log space.

    Raises:
        ValueError: shapes differ; ``policy_target`` has a negative or
            non-finite entry; ``visit_counts`` has a negative entry;
            ``temperature`` is negative, non-finite or above 2; or the support
            has two or more elements and ``searched_action`` is not a
            positive-target lane.
    """
    target = np.asarray(policy_target)
    visits = np.asarray(visit_counts)
    if target.shape != visits.shape:
        raise ValueError(
            f"policy_target shape {target.shape} != visit_counts shape {visits.shape}"
        )
    if not np.all(np.isfinite(target)) or np.any(target < 0):
        raise ValueError("policy_target must be finite and non-negative")
    if np.any(visits < 0):
        raise ValueError("visit_counts must be non-negative")
    _check_temperature("temperature", temperature)
    positive = target > 0
    support = np.flatnonzero(positive & (visits > 0))
    if support.size >= 2:
        flat = positive.reshape(-1)
        if not 0 <= searched_action < flat.size or not bool(flat[searched_action]):
            raise ValueError(
                f"searched_action {searched_action} is not a positive-target lane"
            )
    if temperature == 0.0 or proven_win or support.size <= 1:
        return searched_action
    with np.errstate(under="ignore"):
        logits = np.log(target.reshape(-1)[support].astype(np.float64)) / temperature
        weights = np.exp(logits - logits.max())
        probs = weights / weights.sum()
    index = int(rng.choice(len(support), p=probs))
    return int(support[index])


def is_proven_win(result: SearchResult) -> bool:
    """True iff the search's discovery layer proved the root a win.

    Reads ``result.diagnostics.discovery_status == "root_witness"``: the KOM-220
    survey verified a winning root candidate and stopped there. Returns False
    when ``result.diagnostics is None`` (proof off) and for every other status
    (``"off"``, ``"bypassed_forced_root"``, ``"bypassed_n0"``,
    ``"candidate_survey_complete"``).

    In-tree proven wins (exact ``L == 1``) are not detected here: they are
    protected by ``interval_v1``'s admissible set, which zeroes every excluded
    lane of ``policy_target`` so no draw can pick one. That is why the wiring
    unit refuses a non-off schedule unless ``proof_mode`` is ``interval_v1``.
    """
    diagnostics = result.diagnostics
    if diagnostics is None:
        return False
    return diagnostics.discovery_status == "root_witness"
