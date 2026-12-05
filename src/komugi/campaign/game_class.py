"""Recompute-based game classifier: what opening did a game start from (KOM-1305).

A game's rows say only where it began on disk -- ``min(ply)``. Four different
things put that number above 0: a draft-book prefix (KOM-014, ``L ∈ [4, 12]``),
a seed-openings prefix (KOM-254, ``cut >= 52``), a random opening (KOM-1296,
``1 … 40`` plies) and data loss (a skipped shard). The legacy range rule cannot
tell them apart, so this module **recomputes** each game's draws from the
campaign seed, exactly as the worker made them, and answers one of the six
:data:`~komugi.selfplay.book.GameClass` labels:

``unbooked``
    played from ply 0 with no seeded or booked plan (a random plan that played
    zero plies is unbooked too).
``booked``
    the recomputed book entry, and ``min(ply)`` equals its length.
``seeded``
    the recomputed seed entry, and ``min(ply)`` equals the recomputed cut.
``random``
    unseeded, unbooked, a random plan exists and ``0 < min(ply) <= plan.plies``
    (a prefix can stop early, so fewer plies than planned is still random).
``truncated``
    everything else -- a seeded/booked plan whose length does not match, or a
    nonzero ``min(ply)`` no recompute explains. Data loss.

**Precedence is the worker's draw order**: seed first, then book, then random
only for a game that is neither seeded nor booked. A seeded game is never
reclassified as booked or random, whatever ``min(ply)`` says.

**Residuals, stated.** Data loss that leaves ``min(ply)`` inside a random plan's
range still reads ``random``. A ply-0 game that the context predicts as seeded
or booked reads ``truncated`` in the audit while the book builder still mines
it -- that signals a wrong :class:`OpeningContext`, not data loss. Without a
random-openings config nothing is ever ``random``.

``early_finish`` (KOM-1322)
    a ply-0 game the worker drew an early-finish plan for (one seat played a
    scripted 終 after ``k`` own placements). The draw is made for unseeded,
    unbooked games with no random plan or a ``uniform``-kind one, last in the
    draw order. Only ply-0 games can read it: a game composed with a uniform
    random prefix keeps reading ``random`` (the ``min_ply > 0`` precedence is
    unchanged) while :func:`early_finish_of` still returns its plan. Without
    :class:`EarlyFinishParams` nothing is ever ``early_finish``.

The seed every recompute uses is ``iteration_seed(context.run_seed,
context.iteration)`` -- the seed the *worker* was handed -- never the campaign's
own seed directly.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from komugi.campaign.loop import iteration_seed
from komugi.selfplay.book import (
    GameClass,
    SourceClassifier,
    load_book,
    select_book_entry,
)
from komugi.selfplay.early_finish import (
    MAX_EARLY_FINISH_PROB,
    EarlyFinish,
    recompute_early_finish,
)
from komugi.selfplay.random_openings import RandomOpening, recompute_random_opening
from komugi.selfplay.seed_openings import load_seed_openings, recompute_seed_choice
from komugi.selfplay.worker import unpack_game_id

__all__ = [
    "EarlyFinishParams",
    "OpeningContext",
    "RandomOpeningParams",
    "SeedOpeningsParams",
    "classify_game",
    "early_finish_of",
    "opening_context",
    "source_classifier",
]


@dataclass(frozen=True, slots=True)
class SeedOpeningsParams:
    """The seed-openings config one iteration's workers ran under (KOM-254).

    Args:
        prob: ``seed_openings_prob``; finite, in ``[0, 1]``.
        cut_bands: Each entry's ``(cut_min, cut_max)``, in file order; at least
            one, each with ``0 <= cut_min <= cut_max``.

    Raises:
        ValueError: On any violation above.
    """

    prob: float
    cut_bands: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if not (math.isfinite(self.prob) and 0.0 <= self.prob <= 1.0):
            raise ValueError(f"prob must be finite and in [0, 1], got {self.prob!r}")
        if not self.cut_bands:
            raise ValueError("cut_bands needs at least one (cut_min, cut_max) band")
        for low, high in self.cut_bands:
            if not 0 <= low <= high:
                raise ValueError(
                    f"cut band ({low}, {high}) must satisfy 0 <= cut_min <= cut_max"
                )


@dataclass(frozen=True, slots=True)
class RandomOpeningParams:
    """The random-opening config one iteration's workers ran under (KOM-1296).

    Not validated here: :func:`~komugi.selfplay.random_openings.recompute_random_opening`
    raises on an out-of-range value when it is used.
    """

    prob: float
    uniform_share: float
    mean_plies: float
    max_plies: int


@dataclass(frozen=True, slots=True)
class EarlyFinishParams:
    """The early-finish config one iteration's workers ran under (KOM-1322).

    Args:
        prob: ``early_finish_prob``; finite, in ``[0, MAX_EARLY_FINISH_PROB]``.

    Raises:
        ValueError: On any violation above.
    """

    prob: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.prob) and 0.0 <= self.prob <= MAX_EARLY_FINISH_PROB):
            raise ValueError(
                f"prob must be finite and in [0, {MAX_EARLY_FINISH_PROB}], "
                f"got {self.prob!r}"
            )


@dataclass(frozen=True, slots=True)
class OpeningContext:
    """Everything needed to recompute one iteration's opening draws.

    Args:
        run_seed: The **campaign's** seed (``launches.jsonl`` configs.campaign),
            not a worker's; ``>= 0``.
        iteration: The iteration the games belong to; ``>= 0``.
        book_plies: ``book_plies[k]`` is book entry ``k``'s length, in file
            order; empty for a bookless iteration.
        book_fraction: The ``book_fraction`` played at; finite, in ``[0, 1]``.
        seed_openings: The seed-openings config, or ``None`` if unseeded.
        random_openings: The random-opening config, or ``None``.
        early_finish: The early-finish config (KOM-1322), or ``None``.

    Raises:
        ValueError: If `run_seed` or `iteration` is negative or `book_fraction`
            is not finite in ``[0, 1]``.
    """

    run_seed: int
    iteration: int
    book_plies: tuple[int, ...] = ()
    book_fraction: float = 0.0
    seed_openings: SeedOpeningsParams | None = None
    random_openings: RandomOpeningParams | None = None
    early_finish: EarlyFinishParams | None = None

    def __post_init__(self) -> None:
        if self.run_seed < 0:
            raise ValueError(f"run_seed must be >= 0, got {self.run_seed!r}")
        if self.iteration < 0:
            raise ValueError(f"iteration must be >= 0, got {self.iteration!r}")
        if not (math.isfinite(self.book_fraction) and 0.0 <= self.book_fraction <= 1.0):
            raise ValueError(
                f"book_fraction must be finite and in [0, 1], got "
                f"{self.book_fraction!r}"
            )


def _predicted_prefix(
    context: OpeningContext,
    seed: int,
    worker_id: int,
    incarnation: int,
    game_index: int,
) -> tuple[Literal["seeded", "booked"], int | None] | None:
    """Return the seed or book prefix the worker drew, with its length.

    The seed recompute first, then the book recompute (the worker's order);
    ``None`` for an unseeded unbooked game.
    """
    seeds = context.seed_openings
    if seeds is not None:
        bands = seeds.cut_bands
        seeded, entry, _cut = recompute_seed_choice(
            seed,
            worker_id,
            incarnation,
            game_index,
            n_entries=len(bands),
            prob=seeds.prob,
            cut_min=0,
            cut_max=0,
        )
        if seeded:
            assert entry is not None
            cut = recompute_seed_choice(
                seed,
                worker_id,
                incarnation,
                game_index,
                n_entries=len(bands),
                prob=seeds.prob,
                cut_min=bands[entry][0],
                cut_max=bands[entry][1],
            )[2]
            return ("seeded", cut)
    if context.book_plies:
        choice = select_book_entry(
            seed,
            worker_id,
            incarnation,
            game_index,
            entries=len(context.book_plies),
            fraction=context.book_fraction,
        )
        if choice.booked:
            assert choice.entry_index is not None
            return ("booked", context.book_plies[choice.entry_index])
    return None


def _random_plan(
    context: OpeningContext,
    seed: int,
    worker_id: int,
    incarnation: int,
    game_index: int,
) -> RandomOpening | None:
    """Return the recomputed random-opening plan, ``None`` without a config."""
    randoms = context.random_openings
    if randoms is None:
        return None
    return recompute_random_opening(
        seed,
        worker_id,
        incarnation,
        game_index,
        prob=randoms.prob,
        uniform_share=randoms.uniform_share,
        mean_plies=randoms.mean_plies,
        max_plies=randoms.max_plies,
    )


def _early_plan(
    context: OpeningContext,
    seed: int,
    worker_id: int,
    incarnation: int,
    game_index: int,
) -> EarlyFinish | None:
    """Return the early-finish plan of an unseeded unbooked game.

    ``None`` without :class:`EarlyFinishParams` or when the game has a
    policy-kind random plan (the worker never draws then); otherwise the
    recompute on the worker's stream (KOM-1322, RF1(a)).
    """
    params = context.early_finish
    if params is None:
        return None
    plan = _random_plan(context, seed, worker_id, incarnation, game_index)
    if plan is not None and plan.kind != "uniform":
        return None
    return recompute_early_finish(
        seed, worker_id, incarnation, game_index, prob=params.prob
    )


def classify_game(context: OpeningContext, game_id: int, min_ply: int) -> GameClass:
    """Return the :data:`~komugi.selfplay.book.GameClass` of one game.

    The worker's draw order, replayed: the seed draw, then the book draw, then
    -- only for an unseeded unbooked game -- the random plan and, for a ply-0
    game, the early-finish plan (``early_finish`` when :func:`early_finish_of`
    has one, else ``unbooked``). ``min_ply > 0`` precedence is unchanged, so a
    game composed with a uniform random prefix reads ``random``. See the module
    docstring for each label's meaning.

    Raises:
        ValueError: If `min_ply` is negative (and whatever the recomputes raise
            on an invalid config).
    """
    if min_ply < 0:
        raise ValueError(f"min_ply must be >= 0, got {min_ply!r}")
    worker_id, incarnation, game_index = unpack_game_id(game_id)
    seed = iteration_seed(context.run_seed, context.iteration)
    prefix = _predicted_prefix(context, seed, worker_id, incarnation, game_index)
    if prefix is not None:
        label, length = prefix
        return label if min_ply == length else "truncated"
    if min_ply == 0:
        early = _early_plan(context, seed, worker_id, incarnation, game_index)
        return "unbooked" if early is None else "early_finish"
    plan = _random_plan(context, seed, worker_id, incarnation, game_index)
    if plan is not None and min_ply <= plan.plies:
        return "random"
    return "truncated"


def early_finish_of(context: OpeningContext, game_id: int) -> EarlyFinish | None:
    """Return the early-finish plan the worker drew for `game_id` (KOM-1322).

    ``None`` when `context` has no :class:`EarlyFinishParams`, when the seed
    recompute says seeded or the book recompute says booked, or when the game
    has a policy-kind random plan -- the same recomputes, in the same order, as
    :func:`classify_game`. Otherwise (no random plan, or a uniform-kind one)
    :func:`~komugi.selfplay.early_finish.recompute_early_finish` on
    ``iteration_seed(run_seed, iteration)``, which may itself be ``None``.
    """
    if context.early_finish is None:
        return None
    worker_id, incarnation, game_index = unpack_game_id(game_id)
    seed = iteration_seed(context.run_seed, context.iteration)
    prefix = _predicted_prefix(context, seed, worker_id, incarnation, game_index)
    if prefix is not None:
        return None
    return _early_plan(context, seed, worker_id, incarnation, game_index)


def opening_context(
    run_seed: int,
    iteration: int,
    *,
    book_path: str | os.PathLike[str] | None,
    book_fraction: float,
    seed_openings_path: str | os.PathLike[str] | None = None,
    seed_openings_prob: float = 0.0,
    random_openings: RandomOpeningParams | None = None,
    early_finish: EarlyFinishParams | None = None,
) -> OpeningContext:
    """Build an :class:`OpeningContext` from the files one iteration played.

    ``book_plies`` is each :func:`~komugi.selfplay.book.load_book` entry's
    ``plies`` in file order; an empty or ``None`` `book_path` is a bookless
    iteration, so the plies are ``()`` and the fraction is forced to ``0.0``
    (as the campaign loop does). The seed bands are each
    :func:`~komugi.selfplay.seed_openings.load_seed_openings` entry's
    ``(cut_min, cut_max)`` in file order; an empty or ``None`` path gives
    ``seed_openings=None``. `random_openings` and `early_finish` (KOM-1322)
    pass through unchanged.
    """
    book_plies: tuple[int, ...] = ()
    fraction = 0.0
    if book_path is not None and os.fspath(book_path) != "":
        book_plies = tuple(entry.plies for entry in load_book(book_path).entries)
        fraction = book_fraction
    seeds: SeedOpeningsParams | None = None
    if seed_openings_path is not None and os.fspath(seed_openings_path) != "":
        entries, _digest = load_seed_openings(seed_openings_path)
        seeds = SeedOpeningsParams(
            prob=seed_openings_prob,
            cut_bands=tuple((entry.cut_min, entry.cut_max) for entry in entries),
        )
    return OpeningContext(
        run_seed=run_seed,
        iteration=iteration,
        book_plies=book_plies,
        book_fraction=fraction,
        seed_openings=seeds,
        random_openings=random_openings,
        early_finish=early_finish,
    )


def source_classifier(contexts: Mapping[int, OpeningContext]) -> SourceClassifier:
    """Return a :data:`~komugi.selfplay.book.SourceClassifier` over `contexts`.

    ``classify(iteration, game_id, min_ply)`` is
    ``classify_game(contexts[iteration], game_id, min_ply)``; an iteration with
    no context raises ``ValueError`` naming it.
    """

    def classify(iteration: int, game_id: int, min_ply: int) -> GameClass:
        context = contexts.get(iteration)
        if context is None:
            raise ValueError(f"no opening context for iteration {iteration}")
        return classify_game(context, game_id, min_ply)

    return classify
