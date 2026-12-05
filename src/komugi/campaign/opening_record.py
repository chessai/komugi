"""Per-iteration opening record, and the classifiers built from it (KOM-1311).

An iteration's games start from one of several openings -- empty board, a
draft-book prefix, a seed-openings prefix, a random opening -- and only a
recompute from the campaign seed can tell them apart
(:mod:`komugi.campaign.game_class`). That recompute needs the exact config
the workers played under, so the loop writes it down at grant time as
``iter_<i>/openings.json``:

``{"schema_version": 1, "run_seed": int, "iteration": int,
"book_plies": [int, ...], "book_fraction": float,
"seed_openings": null | {"prob": float, "cut_bands": [[lo, hi], ...]},
"random_openings": null | {"prob": float, "uniform_share": float,
"mean_plies": float, "max_plies": int}}``

Schema 2 (KOM-1322) is written only when early finishes are on: the same seven
keys with ``"schema_version": 2`` plus
``"early_finish": {"prob": float, "k_min": 1, "k_max": 9}``. With the knob off
the record is schema 1, byte-identical to before. The reader understands both;
a schema-2 record whose ``k`` range is not this build's ``[1, 9]`` is refused.

The book plies and seed bands are **copied in**, so a later edit of the book
or seed file cannot rewrite history, and reading a record never loads either
file (offline readers stay ``GUNGI_MODE``-independent).

Two classifiers come out of the records:

* :func:`census_classifier` -- for the draft census
  (:func:`komugi.campaign.game_stats.game_stats`); ``None`` unless the record
  has seeds, random openings or early finishes, so the census is today's when
  all are off.
* :func:`source_classifier_for` -- for :func:`komugi.selfplay.book.build_book`
  over one generation's source window; ``None`` unless some window record has
  seeds, random openings or early finishes, so book manifests are
  byte-identical when all are off. Window iterations without an active record keep the legacy range rule.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

from komugi.campaign.game_class import (
    EarlyFinishParams,
    OpeningContext,
    RandomOpeningParams,
    SeedOpeningsParams,
    classify_game,
    opening_context,
)
from komugi.campaign.game_stats import CensusClassifier
from komugi.campaign.loop import iteration_root
from komugi.campaign.pause import write_json_durably
from komugi.config import SelfPlayConfig
from komugi.selfplay.book import (
    MAX_PLIES,
    MIN_PLIES,
    GameClass,
    SourceClassifier,
    _walk_sources,
)
from komugi.selfplay.early_finish import EARLY_FINISH_K_MAX, EARLY_FINISH_K_MIN
from komugi.train.window import WindowConfig

__all__ = [
    "OPENING_RECORD_FILENAME",
    "OPENING_RECORD_SCHEMA_VERSION",
    "OpeningRecordError",
    "census_classifier",
    "context_for_selfplay",
    "opening_record_path",
    "read_opening_context",
    "source_classifier_for",
    "write_opening_context",
]

OPENING_RECORD_FILENAME: Final[str] = "openings.json"
OPENING_RECORD_SCHEMA_VERSION: Final[int] = 1
"""The version written when early finishes are off (KOM-1311's schema)."""

_EARLY_FINISH_SCHEMA_VERSION: Final[int] = 2
"""The version written when early finishes are on (KOM-1322)."""

_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "run_seed",
        "iteration",
        "book_plies",
        "book_fraction",
        "seed_openings",
        "random_openings",
    }
)
_SEED_KEYS: Final[frozenset[str]] = frozenset({"prob", "cut_bands"})
_RANDOM_KEYS: Final[frozenset[str]] = frozenset(
    {"prob", "uniform_share", "mean_plies", "max_plies"}
)
_EARLY_KEYS: Final[frozenset[str]] = frozenset({"prob", "k_min", "k_max"})


class OpeningRecordError(ValueError):
    """A present ``openings.json`` that cannot be read; the message names the path."""


def opening_record_path(root: str | os.PathLike[str], iteration: int) -> Path:
    """Return ``iter_<iteration>/openings.json`` under `root`."""
    return iteration_root(root, iteration) / OPENING_RECORD_FILENAME


def write_opening_context(root: str | os.PathLike[str], ctx: OpeningContext) -> Path:
    """Write `ctx` as ``iter_<ctx.iteration>/openings.json``, atomically and durably.

    Sorted keys, indent 2, trailing newline (``write_json_durably``). Schema 1
    when ``ctx.early_finish`` is ``None``; otherwise schema 2 with the
    ``early_finish`` object (KOM-1322). Returns the path written.
    """
    seeds = ctx.seed_openings
    randoms = ctx.random_openings
    payload: dict[str, Any] = {
        "schema_version": OPENING_RECORD_SCHEMA_VERSION,
        "run_seed": int(ctx.run_seed),
        "iteration": int(ctx.iteration),
        "book_plies": [int(p) for p in ctx.book_plies],
        "book_fraction": float(ctx.book_fraction),
        "seed_openings": None
        if seeds is None
        else {
            "prob": float(seeds.prob),
            "cut_bands": [[int(lo), int(hi)] for lo, hi in seeds.cut_bands],
        },
        "random_openings": None
        if randoms is None
        else {
            "prob": float(randoms.prob),
            "uniform_share": float(randoms.uniform_share),
            "mean_plies": float(randoms.mean_plies),
            "max_plies": int(randoms.max_plies),
        },
    }
    early = ctx.early_finish
    if early is not None:
        payload["schema_version"] = _EARLY_FINISH_SCHEMA_VERSION
        payload["early_finish"] = {
            "prob": float(early.prob),
            "k_min": EARLY_FINISH_K_MIN,
            "k_max": EARLY_FINISH_K_MAX,
        }
    path = opening_record_path(root, ctx.iteration)
    write_json_durably(path, payload)
    return path


_Fail = Callable[[str], OpeningRecordError]
"""Builds an :class:`OpeningRecordError` prefixed with the record's path."""


def _int(value: object, field: str, fail: _Fail) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise fail(f"{field} must be an int, got {value!r}")
    return value


def _number(value: object, field: str, fail: _Fail) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise fail(f"{field} must be a number, got {value!r}")
    return float(value)


def _list(value: object, field: str, fail: _Fail) -> list[Any]:
    if not isinstance(value, list):
        raise fail(f"{field} must be a list, got {value!r}")
    return value


def _object(
    value: object, field: str, keys: frozenset[str], fail: _Fail
) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise fail(f"{field} must be an object or null, got {value!r}")
    if set(value) != keys:
        raise fail(f"{field} expected keys {sorted(keys)}, got {sorted(value)}")
    return value


def read_opening_context(
    root: str | os.PathLike[str], iteration: int
) -> OpeningContext | None:
    """Return iteration `iteration`'s recorded :class:`OpeningContext`, or ``None``.

    ``None`` only when the file does not exist. Anything else wrong -- bad
    JSON, a non-object, an unknown ``schema_version`` (1 and 2 are known), a
    key set other than the schema's (seven for 1, those plus ``early_finish``
    for 2) or the nested objects' exact keys, a null ``early_finish``, a
    schema-2 ``k`` range other than ``[1, 9]``, a wrongly typed field
    (``bool`` is never an int or a number), a value the dataclasses reject, or
    a record of another iteration -- raises :class:`OpeningRecordError` whose
    message starts with the path. Never loads a book or seed file.
    """
    path = opening_record_path(root, iteration)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None

    def fail(message: str) -> OpeningRecordError:
        return OpeningRecordError(f"{path}: {message}")

    try:
        data = json.loads(text)
    except json.JSONDecodeError as err:
        raise fail(f"not valid JSON ({err})") from err
    if not isinstance(data, dict):
        raise fail(f"expected a JSON object, got {type(data).__name__}")
    version = data.get("schema_version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version not in (OPENING_RECORD_SCHEMA_VERSION, _EARLY_FINISH_SCHEMA_VERSION)
    ):
        raise fail(
            f"unknown schema_version {version!r} (this reader understands 1 and 2)"
        )
    keys = _KEYS if version == OPENING_RECORD_SCHEMA_VERSION else _KEYS | {"early_finish"}
    if set(data) != keys:
        raise fail(f"expected keys {sorted(keys)}, got {sorted(data)}")

    run_seed = _int(data["run_seed"], "run_seed", fail)
    recorded = _int(data["iteration"], "iteration", fail)
    book_fraction = _number(data["book_fraction"], "book_fraction", fail)
    book_plies = tuple(
        _int(p, f"book_plies[{k}]", fail)
        for k, p in enumerate(_list(data["book_plies"], "book_plies", fail))
    )

    seed_raw = _object(data["seed_openings"], "seed_openings", _SEED_KEYS, fail)
    random_raw = _object(data["random_openings"], "random_openings", _RANDOM_KEYS, fail)
    early_raw: dict[str, Any] | None = None
    if version == _EARLY_FINISH_SCHEMA_VERSION:
        early_raw = _object(data["early_finish"], "early_finish", _EARLY_KEYS, fail)
        if early_raw is None:
            raise fail("early_finish must be an object, got None")
        k_min = _int(early_raw["k_min"], "early_finish.k_min", fail)
        k_max = _int(early_raw["k_max"], "early_finish.k_max", fail)
        if (k_min, k_max) != (EARLY_FINISH_K_MIN, EARLY_FINISH_K_MAX):
            raise fail(
                f"early_finish k range [{k_min}, {k_max}] is not this build's "
                f"[{EARLY_FINISH_K_MIN}, {EARLY_FINISH_K_MAX}]"
            )
    try:
        seeds: SeedOpeningsParams | None = None
        if seed_raw is not None:
            prob = _number(seed_raw["prob"], "seed_openings.prob", fail)
            bands: list[tuple[int, int]] = []
            raw_bands = _list(seed_raw["cut_bands"], "seed_openings.cut_bands", fail)
            for k, band in enumerate(raw_bands):
                if not (
                    isinstance(band, list)
                    and len(band) == 2
                    and all(isinstance(v, int) and not isinstance(v, bool) for v in band)
                ):
                    raise fail(
                        f"seed_openings.cut_bands[{k}] must be a [cut_min, cut_max] "
                        f"pair of ints, got {band!r}"
                    )
                bands.append((band[0], band[1]))
            seeds = SeedOpeningsParams(prob=prob, cut_bands=tuple(bands))
        randoms: RandomOpeningParams | None = None
        if random_raw is not None:
            randoms = RandomOpeningParams(
                prob=_number(random_raw["prob"], "random_openings.prob", fail),
                uniform_share=_number(
                    random_raw["uniform_share"], "random_openings.uniform_share", fail
                ),
                mean_plies=_number(
                    random_raw["mean_plies"], "random_openings.mean_plies", fail
                ),
                max_plies=_int(random_raw["max_plies"], "random_openings.max_plies", fail),
            )
        early: EarlyFinishParams | None = None
        if early_raw is not None:
            early = EarlyFinishParams(
                prob=_number(early_raw["prob"], "early_finish.prob", fail)
            )
        ctx = OpeningContext(
            run_seed=run_seed,
            iteration=recorded,
            book_plies=book_plies,
            book_fraction=book_fraction,
            seed_openings=seeds,
            random_openings=randoms,
            early_finish=early,
        )
    except OpeningRecordError:
        raise
    except ValueError as err:
        raise OpeningRecordError(f"{path}: {err}") from err
    if ctx.iteration != iteration:
        raise fail(f"records iteration {ctx.iteration}, expected {iteration}")
    return ctx


def context_for_selfplay(
    run_seed: int,
    iteration: int,
    selfplay: SelfPlayConfig,
    *,
    book_path: str,
    book_fraction: float,
) -> OpeningContext:
    """Return the :class:`OpeningContext` one iteration's workers will play under.

    A book is loaded only for a non-empty `book_path` at ``book_fraction > 0``
    (a zero fraction never books, so its path is never read); the seed file
    only for a non-empty ``seed_openings_path`` at a positive prob; random
    params only at a positive ``random_opening_prob`` (prob 0 never draws);
    early-finish params only at a positive ``early_finish_prob`` (KOM-1322).
    """
    use_seeds = bool(selfplay.seed_openings_path) and selfplay.seed_openings_prob > 0
    return opening_context(
        run_seed,
        iteration,
        book_path=book_path if book_path and book_fraction > 0.0 else None,
        book_fraction=book_fraction,
        seed_openings_path=selfplay.seed_openings_path if use_seeds else None,
        seed_openings_prob=selfplay.seed_openings_prob if use_seeds else 0.0,
        random_openings=RandomOpeningParams(
            selfplay.random_opening_prob,
            selfplay.random_opening_uniform_share,
            selfplay.random_opening_mean_plies,
            selfplay.random_opening_max_plies,
        )
        if selfplay.random_opening_prob > 0
        else None,
        early_finish=EarlyFinishParams(selfplay.early_finish_prob)
        if selfplay.early_finish_prob > 0
        else None,
    )


def _active(ctx: OpeningContext | None) -> bool:
    return ctx is not None and (
        ctx.seed_openings is not None
        or ctx.random_openings is not None
        or ctx.early_finish is not None
    )


def census_classifier(
    root: str | os.PathLike[str], iteration: int
) -> CensusClassifier | None:
    """Return iteration `iteration`'s draft-census classifier, or ``None``.

    ``None`` without a record, or when the record has no seed openings, random
    openings or early finishes (the census is then today's). Raises :class:`OpeningRecordError`
    on a malformed record.
    """
    ctx = read_opening_context(root, iteration)
    if ctx is None or not _active(ctx):
        return None
    active: OpeningContext = ctx

    def classify(game_id: int, min_ply: int) -> GameClass:
        return classify_game(active, game_id, min_ply)

    return classify


def _legacy_class(min_ply: int) -> GameClass:
    """Today's range rule (``book._admit_games`` without a classifier)."""
    if min_ply == 0:
        return "unbooked"
    if MIN_PLIES <= min_ply <= MAX_PLIES:
        return "booked"
    return "truncated"


def source_classifier_for(
    root: str | os.PathLike[str], iteration: int
) -> SourceClassifier | None:
    """Return the book-source classifier for building generation `iteration`.

    The window is ``build_book``'s own (``_walk_sources`` at the default
    window size). **Every** window iteration's record is read before this
    returns, so a malformed one raises :class:`OpeningRecordError` here rather
    than mid-build. ``None`` when no window record has seeds, random openings
    or early finishes (book manifests then stay byte-identical). Otherwise
    ``classify(it, game_id, min_ply)`` uses :func:`classify_game` for an
    active window iteration, the legacy range rule for any other window
    iteration, and raises ``ValueError`` for an iteration outside the window.
    """
    sources = _walk_sources(Path(root), iteration, WindowConfig().size, [])
    window = tuple(source.iteration for source in sources)
    active: dict[int, OpeningContext] = {}
    for it in window:
        ctx = read_opening_context(root, it)
        if ctx is not None and _active(ctx):
            active[it] = ctx
    if not active:
        return None

    def classify(source_iteration: int, game_id: int, min_ply: int) -> GameClass:
        ctx = active.get(source_iteration)
        if ctx is not None:
            return classify_game(ctx, game_id, min_ply)
        if source_iteration in window:
            return _legacy_class(min_ply)
        raise ValueError(
            f"iteration {source_iteration} is not in the book window "
            f"{list(window)} of generation {iteration}"
        )

    return classify
