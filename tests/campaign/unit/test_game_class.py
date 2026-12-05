"""The recompute-based game classifier, the audit and the book report (KOM-1305).

A random-opening game's rows start at its prefix length and a seeded game's at
its cut, so the legacy ``min(ply)`` range rule files them as booked or as data
loss. Every game planted here is chosen by scanning ``game_index`` with the
**raw** recomputes (seed, book, random) on ``iteration_seed`` -- never with
:func:`classify_game` -- so each expectation is a fact about the draws, not a
read-back of the code under test.

The 12 mined ply-0 source games use the book-unit helpers, restated (their rows
put mass on legal supports, so the builder can draw from them); the planted
``min(ply) > 0`` games use the audit's row helper, restated, whose columns the
builder never reads.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest
import torch

from komugi.campaign import book_audit
from komugi.campaign.game_class import (
    OpeningContext,
    RandomOpeningParams,
    SeedOpeningsParams,
    classify_game,
    opening_context,
    source_classifier,
)
from komugi.campaign.loop import iteration_seed
from komugi.engine.game import Game
from komugi.engine.observation import CONTROL_EMPTY, CONTROL_SIZE, PLANE_MAP_VERSION
from komugi.selfplay import book
from komugi.selfplay.adapter import GameState
from komugi.selfplay.book import GameClass, build_book, load_book, select_book_entry
from komugi.selfplay.random_openings import RandomOpening, recompute_random_opening
from komugi.selfplay.records import SCHEMA, num_actions
from komugi.selfplay.seed_openings import SEED_OPENINGS_VERSION, recompute_seed_choice
from komugi.selfplay.worker import game_id
from komugi.train.shards import ShardWriter

_RUN_SEED: Final[int] = 20261203
_ITERATION: Final[int] = 3
_WORKER: Final[int] = 3
_INCARNATION: Final[int] = 1
_BOOK_PLIES: Final[tuple[int, ...]] = tuple(4 + k % 9 for k in range(40))
_BOOK_FRACTION: Final[float] = 0.1
_SEED_PROB: Final[float] = 0.04
_SEED_BANDS: Final[tuple[tuple[int, int], ...]] = ((60, 70),) * 32
_RANDOM: Final[RandomOpeningParams] = RandomOpeningParams(0.15, 0.5, 8.0, 40)
_ROWS: Final[int] = 3
_TRUNCATED_FIRST_PLY: Final[int] = 37
_SAMPLES_PER_SHARD: Final[int] = 64

_PEAKED: Final[tuple[float, ...]] = (0.70, 0.10, 0.05) + (0.0115,) * 13
_FLAT: Final[tuple[float, ...]] = (0.30, 0.20, 0.15, 0.10) + (0.0208,) * 12
_SUPPORT_WIDTH: Final[int] = 16

CTX: Final[OpeningContext] = OpeningContext(
    run_seed=_RUN_SEED,
    iteration=_ITERATION,
    book_plies=_BOOK_PLIES,
    book_fraction=_BOOK_FRACTION,
    seed_openings=SeedOpeningsParams(_SEED_PROB, _SEED_BANDS),
    random_openings=_RANDOM,
)


# ---------------------------------------------------------------------------
# Choosing games by the raw recomputes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Draws:
    seeded: bool
    cut: int | None
    booked: bool
    entry_index: int | None
    plan: RandomOpening | None


@functools.lru_cache(maxsize=None)
def _draws(index: int) -> _Draws:
    seed = iteration_seed(_RUN_SEED, _ITERATION)
    seeded, _entry, cut = recompute_seed_choice(
        seed, _WORKER, _INCARNATION, index, n_entries=len(_SEED_BANDS),
        prob=_SEED_PROB, cut_min=60, cut_max=70,
    )
    choice = select_book_entry(
        seed, _WORKER, _INCARNATION, index,
        entries=len(_BOOK_PLIES), fraction=_BOOK_FRACTION,
    )
    plan = recompute_random_opening(
        seed, _WORKER, _INCARNATION, index, prob=_RANDOM.prob,
        uniform_share=_RANDOM.uniform_share, mean_plies=_RANDOM.mean_plies,
        max_plies=_RANDOM.max_plies,
    )
    return _Draws(seeded, cut, choice.booked, choice.entry_index, plan)


def _find(pred: Callable[[_Draws], bool], used: set[int]) -> int:
    for index in range(100_000):
        if index not in used and pred(_draws(index)):
            used.add(index)
            return index
    raise AssertionError("no game_index in 0..99_999 satisfies the predicate")


def _plain(d: _Draws) -> bool:
    return not d.seeded and not d.booked


def _plies_is(n: int) -> Callable[[_Draws], bool]:
    return lambda d: _plain(d) and d.plan is not None and d.plan.plies == n


@functools.lru_cache(maxsize=None)
def _games() -> dict[str, int]:
    """Name -> game_index, chosen in a fixed order with no index reused."""
    used: set[int] = set()
    chosen: dict[str, int] = {}
    for k in range(9):
        chosen[f"U{k}"] = _find(lambda d: _plain(d) and d.plan is None, used)
    chosen["T37"] = _find(lambda d: _plain(d) and d.plan is None, used)
    chosen["R0"] = _find(lambda d: _plain(d) and d.plan is not None, used)
    chosen["B"] = _find(lambda d: not d.seeded and d.booked, used)
    chosen["R7"] = _find(_plies_is(7), used)
    chosen["R20"] = _find(_plies_is(20), used)
    chosen["R20s"] = _find(_plies_is(20), used)
    chosen["S"] = _find(lambda d: d.seeded, used)
    chosen["BR"] = _find(
        lambda d: not d.seeded and d.booked and d.plan is not None, used
    )
    chosen["SR"] = _find(lambda d: d.seeded and d.plan is not None, used)
    return chosen


def _gid(name: str) -> int:
    return game_id(_WORKER, _INCARNATION, _games()[name])


def _cut(name: str) -> int:
    cut = _draws(_games()[name]).cut
    assert cut is not None
    return cut


def _length(name: str) -> int:
    entry = _draws(_games()[name]).entry_index
    assert entry is not None
    return _BOOK_PLIES[entry]


def _first_ply(name: str) -> int:
    """Where a planted game's rows start."""
    starts = {"B": _length("B"), "R7": 7, "R20": 20, "R20s": 13,
              "T37": _TRUNCATED_FIRST_PLY}
    return _cut("S") if name == "S" else starts[name]


# ---------------------------------------------------------------------------
# Rows (restated from test_book_unit.py and test_book_audit.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PlantedGame:
    game_id: int
    actions: tuple[int, ...]
    supports: tuple[tuple[int, ...], ...]
    shape: tuple[float, ...]


def _synthesise(gid: int, plies: int, seed: int, shape: Sequence[float]) -> _PlantedGame:
    """Walk a fresh game forward by legal actions, recording what a row needs."""
    rng = np.random.default_rng(seed)
    state = GameState(Game(), 0.0)
    actions: list[int] = []
    supports: list[tuple[int, ...]] = []
    for _ply in range(plies):
        assert not state.is_terminal()
        legal = np.nonzero(state.legal_mask())[0]
        assert legal.size >= _SUPPORT_WIDTH
        supports.append(tuple(int(a) for a in legal[:_SUPPORT_WIDTH]))
        chosen = int(legal[int(rng.integers(0, legal.size))])
        actions.append(chosen)
        state.play(chosen)
    return _PlantedGame(gid, tuple(actions), tuple(supports), tuple(shape))


def _common(gid: int, ply: int) -> dict[str, torch.Tensor]:
    return {
        "observation": torch.zeros(Game.observation_size(), dtype=torch.float32),
        "wdl_target": torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32),
        "mlh_target": torch.tensor(0.5, dtype=torch.float32),
        "policy_kl": torch.tensor(0.0, dtype=torch.float32),
        "root_value": torch.tensor(0.0, dtype=torch.float32),
        "search_mode": torch.tensor(0, dtype=torch.int64),
        "to_play": torch.tensor(ply % 2, dtype=torch.int64),
        "ply": torch.tensor(ply, dtype=torch.int64),
        "game_id": torch.tensor(gid, dtype=torch.int64),
        "sims_used": torch.tensor(32, dtype=torch.int64),
        "plane_map_version": torch.tensor(PLANE_MAP_VERSION, dtype=torch.int64),
        "final_control": torch.full((CONTROL_SIZE,), CONTROL_EMPTY, dtype=torch.int64),
        "termination": torch.tensor(0, dtype=torch.int64),
        "short_term_value": torch.tensor([0.5, -0.25, 0.75], dtype=torch.float32),
        "draft_outcome": (
            torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
            if ply < 2
            else torch.zeros(3, dtype=torch.float32)
        ),
    }


def _mined_row(game: _PlantedGame, ply: int) -> dict[str, torch.Tensor]:
    """The book-unit row: mass on legal supports, the recorded action."""
    target = torch.zeros(num_actions(), dtype=torch.float32)
    for slot, mass in enumerate(game.shape):
        target[game.supports[ply][slot]] = mass
    row = _common(game.game_id, ply)
    row["policy_target"] = target
    row["action"] = torch.tensor(game.actions[ply], dtype=torch.int64)
    return {name: row[name] for name in SCHEMA.names}


def _audit_row(gid: int, ply: int) -> dict[str, torch.Tensor]:
    """The audit row: only game_id and ply carry meaning."""
    row = _common(gid, ply)
    row["policy_target"] = torch.zeros(num_actions(), dtype=torch.float32)
    row["action"] = torch.tensor(0, dtype=torch.int64)
    return {name: row[name] for name in SCHEMA.names}


def _write(root: Path, worker: int, rows: Sequence[dict[str, torch.Tensor]]) -> None:
    directory = root / f"iter_{_ITERATION}" / "shards" / f"worker_{worker}_r0"
    with ShardWriter(
        directory, SCHEMA, samples_per_shard=_SAMPLES_PER_SHARD,
        flush_every_seconds=86_400.0,
    ) as writer:
        for row in rows:
            writer.append(row)


def _prefixed_rows(names: Sequence[str]) -> list[dict[str, torch.Tensor]]:
    return [
        _audit_row(_gid(name), ply)
        for name in names
        for ply in range(_first_ply(name), _first_ply(name) + _ROWS)
    ]


@pytest.fixture(scope="module")
def audit_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """U x9 and R0 from ply 0; B, R7, R20, R20s, S, T37 from their first plies."""
    root = tmp_path_factory.mktemp("game-class-audit")
    zero = [f"U{k}" for k in range(9)] + ["R0"]
    rows = [
        _mined_row(game, ply)
        for k, name in enumerate(zero)
        for game in [_synthesise(_gid(name), _ROWS, k, _PEAKED)]
        for ply in range(_ROWS)
    ]
    rows += _prefixed_rows(["B", "R7", "R20", "R20s", "S", "T37"])
    _write(root, 0, rows)
    return root


_MINED_IDS: Final[tuple[int, ...]] = tuple(game_id(0, 0, k) for k in range(12))
_BUILD_PLANTED: Final[tuple[str, ...]] = ("B", "R7", "R20", "S", "T37")


def _build_root(root: Path) -> Path:
    mined = [
        _synthesise(gid, 15, 100 + k, _PEAKED if k % 2 == 0 else _FLAT)
        for k, gid in enumerate(_MINED_IDS)
    ]
    _write(root, 0, _prefixed_rows(_BUILD_PLANTED))
    _write(root, 1, [_mined_row(game, ply) for game in mined for ply in range(15)])
    return root


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The classified build's gen_4 path."""
    root = _build_root(tmp_path_factory.mktemp("game-class-build"))
    path = build_book(
        root, 4, _RUN_SEED, cap=16, min_entries=1,
        classify=source_classifier({_ITERATION: CTX}),
    )
    assert path is not None, "the classified build wrote no book"
    return path


# ---------------------------------------------------------------------------
# The classifier
# ---------------------------------------------------------------------------


def test_seeded_and_booked_games_are_classified_by_recompute() -> None:
    assert classify_game(CTX, _gid("S"), _cut("S")) == "seeded"
    assert classify_game(CTX, _gid("B"), _length("B")) == "booked"
    assert classify_game(CTX, _gid("S"), _cut("S") + 1) == "truncated"
    assert classify_game(CTX, _gid("S"), 0) == "truncated"
    assert classify_game(CTX, _gid("B"), _length("B") + 1) == "truncated"


def test_random_opening_games_at_prefix_7_and_20_are_random() -> None:
    assert classify_game(CTX, _gid("R7"), 7) == "random"
    assert classify_game(CTX, _gid("R20"), 20) == "random"
    assert classify_game(CTX, _gid("R20s"), 13) == "random"
    assert classify_game(CTX, _gid("R7"), 8) == "truncated"
    assert classify_game(CTX, _gid("R0"), 0) == "unbooked"


def test_precedence_follows_the_worker_draw_order() -> None:
    assert classify_game(CTX, _gid("BR"), _length("BR")) == "booked"
    assert classify_game(CTX, _gid("BR"), 1) == "truncated"
    assert classify_game(CTX, _gid("SR"), _cut("SR")) == "seeded"
    # A random-first order would say "random" here: the plan has >= 1 ply.
    assert classify_game(CTX, _gid("SR"), 1) == "truncated"


def test_seed_wins_over_book() -> None:
    used = set(_games().values())
    index = _find(lambda d: d.seeded and d.booked, used)
    gid = game_id(_WORKER, _INCARNATION, index)
    draws = _draws(index)
    assert draws.cut is not None and draws.entry_index is not None
    length = _BOOK_PLIES[draws.entry_index]
    assert draws.cut != length
    assert classify_game(CTX, gid, draws.cut) == "seeded"
    assert classify_game(CTX, gid, length) == "truncated"


def test_seed_band_is_the_drawn_entrys() -> None:
    bands = tuple((52 + (7 * k) % 32, 52 + (7 * k) % 32) for k in range(32))
    ctx = OpeningContext(
        run_seed=_RUN_SEED, iteration=_ITERATION, book_plies=_BOOK_PLIES,
        book_fraction=_BOOK_FRACTION,
        seed_openings=SeedOpeningsParams(_SEED_PROB, bands),
        random_openings=_RANDOM,
    )
    seed = iteration_seed(_RUN_SEED, _ITERATION)
    for index in range(100_000):
        seeded, entry, _cut = recompute_seed_choice(
            seed, _WORKER, _INCARNATION, index, n_entries=len(bands),
            prob=_SEED_PROB, cut_min=0, cut_max=0,
        )
        if seeded:
            break
    else:
        raise AssertionError("no seeded game_index in 0..99_999")
    assert entry is not None
    gid = game_id(_WORKER, _INCARNATION, index)
    other = bands[(entry + 1) % 32][0]
    assert other != bands[entry][0]
    assert classify_game(ctx, gid, bands[entry][0]) == "seeded"
    assert classify_game(ctx, gid, other) == "truncated"


def test_without_random_config_a_prefixed_game_is_truncated() -> None:
    bare = OpeningContext(
        run_seed=_RUN_SEED, iteration=_ITERATION, book_plies=_BOOK_PLIES,
        book_fraction=_BOOK_FRACTION,
        seed_openings=SeedOpeningsParams(_SEED_PROB, _SEED_BANDS),
        random_openings=None,
    )
    assert classify_game(bare, _gid("R7"), 7) == "truncated"
    assert classify_game(bare, _gid("U0"), 0) == "unbooked"


# ---------------------------------------------------------------------------
# The audit
# ---------------------------------------------------------------------------


def test_audit_counts_random_and_seeded_outside_the_booked_share(audit_root: Path) -> None:
    audit = book_audit.booked_fraction(audit_root, [3], contexts={3: CTX})
    assert (audit.booked, audit.unbooked, audit.truncated) == (1, 10, 1)
    assert (audit.seeded, audit.random) == (1, 3)
    assert audit.fraction == pytest.approx(1 / 11)
    assert audit.interval == book_audit.clopper_pearson(1, 11)


def test_audit_without_contexts_is_legacy(audit_root: Path) -> None:
    audit = book_audit.booked_fraction(audit_root, [3])
    assert (audit.booked, audit.unbooked, audit.truncated) == (2, 10, 4)
    assert (audit.seeded, audit.random) == (0, 0)


def test_audit_requires_a_context_for_every_iteration(audit_root: Path) -> None:
    with pytest.raises(ValueError, match="4"):
        book_audit.booked_fraction(audit_root, [3, 4], contexts={3: CTX})


# ---------------------------------------------------------------------------
# The book report
# ---------------------------------------------------------------------------


def test_random_opening_games_are_never_mined(built: Path, tmp_path: Path) -> None:
    manifest = load_book(built)
    assert len(manifest.entries) >= 1
    planted = {_gid(name) for name in _BUILD_PLANTED}
    assert all(e.source_game_id not in planted for e in manifest.entries)
    assert all(e.source_game_id in _MINED_IDS for e in manifest.entries)
    stats = manifest.stats
    assert stats["skipped_booked_source_games"] == 1
    assert stats["skipped_random_source_games"] == 2
    assert stats["skipped_seeded_source_games"] == 1
    assert stats["skipped_truncated_source_games"] == 1
    # The mined games are complete 15-ply games: no prefix was ever rejected.
    assert stats["rejected_truncated_prefix"] == 0
    # Classifying changes only the skip counters, never what was mined.
    legacy_path = build_book(_build_root(tmp_path), 4, _RUN_SEED, cap=16, min_entries=1)
    assert legacy_path is not None
    legacy = load_book(legacy_path).stats

    def unskipped(s: Any) -> dict[str, Any]:
        return {k: v for k, v in dict(s).items() if not k.startswith("skipped_")}

    assert unskipped(stats) == unskipped(legacy)


def test_ply0_games_never_reach_the_classifier(tmp_path: Path) -> None:
    real = source_classifier({_ITERATION: CTX})

    def guarded(iteration: int, gid: int, min_ply: int) -> GameClass:
        if min_ply == 0:
            raise AssertionError(f"game {gid} reached the classifier at min_ply 0")
        return real(iteration, gid, min_ply)

    path = build_book(
        _build_root(tmp_path), 4, _RUN_SEED, cap=16, min_entries=1, classify=guarded
    )
    assert path is not None


def test_book_report_without_a_classifier_is_legacy(
    built: Path, tmp_path: Path
) -> None:
    root = _build_root(tmp_path)
    path = build_book(root, 4, _RUN_SEED, cap=16, min_entries=1)
    assert path is not None
    legacy = load_book(path)
    assert "skipped_random_source_games" not in legacy.stats
    assert "skipped_seeded_source_games" not in legacy.stats
    assert legacy.stats["skipped_booked_source_games"] == 2
    assert legacy.stats["skipped_truncated_source_games"] == 3
    assert legacy.entries == load_book(built).entries


def test_a_classifier_cannot_admit_a_prefixed_game(tmp_path: Path) -> None:
    root = _build_root(tmp_path)

    def unbooked(_iteration: int, _game_id: int, _min_ply: int) -> GameClass:
        return "unbooked"

    with pytest.raises(ValueError):
        build_book(root, 4, _RUN_SEED, cap=16, min_entries=1, classify=unbooked)


# ---------------------------------------------------------------------------
# Building contexts from files
# ---------------------------------------------------------------------------


def test_opening_context_reads_the_book_and_zeroes_a_bookless_fraction(
    built: Path,
) -> None:
    ctx = opening_context(_RUN_SEED, 4, book_path=built, book_fraction=0.1)
    assert ctx.book_plies == tuple(e.plies for e in load_book(built).entries)
    assert ctx.book_fraction == 0.1
    bookless = opening_context(_RUN_SEED, 4, book_path=None, book_fraction=0.1)
    assert (bookless.book_plies, bookless.book_fraction) == ((), 0.0)


def _write_seed_file(path: Path, bands: Sequence[tuple[int, int]]) -> Path:
    """Restated from tests/selfplay/unit/test_seed_openings.py's writer."""
    payload: dict[str, Any] = {
        "version": SEED_OPENINGS_VERSION,
        "gungi_mode": book.running_gungi_mode(),
        "action_size": num_actions(),
        "entries": [
            {
                "id": f"seed-{index:06d}",
                "actions": [0] * 200,
                "cut_min": low,
                "cut_max": high,
                "start_ply": 0,
                "source_iteration": 771,
                "source_game_id": 1000 + index,
                "class": "eroded-plateau",
            }
            for index, (low, high) in enumerate(bands)
        ],
    }
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return path


def test_opening_context_reads_seed_bands_in_file_order(tmp_path: Path) -> None:
    # Not monotone, so a reader that sorts the bands fails.
    bands = [(52 + (7 * k) % 32, 60 + 2 * ((7 * k) % 32)) for k in range(32)]
    path = _write_seed_file(tmp_path / "seeds.json", bands)
    ctx = opening_context(
        _RUN_SEED, 3, book_path=None, book_fraction=0.0,
        seed_openings_path=path, seed_openings_prob=0.04,
    )
    assert ctx.seed_openings is not None
    assert ctx.seed_openings.cut_bands == tuple(bands)
    assert ctx.seed_openings.prob == 0.04
    empty = opening_context(
        _RUN_SEED, 3, book_path=None, book_fraction=0.0, seed_openings_path=""
    )
    assert empty.seed_openings is None


# ---------------------------------------------------------------------------
# Invalid inputs
# ---------------------------------------------------------------------------


def _raise_on_read(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("a shard was read before the contexts were validated")


_Case = Callable[[Path, pytest.MonkeyPatch], object]

_INVALID: Final[dict[str, _Case]] = {
    "run_seed_negative": lambda r, m: OpeningContext(run_seed=-1, iteration=3),
    "iteration_negative": lambda r, m: OpeningContext(run_seed=1, iteration=-1),
    "fraction_above_one": lambda r, m: OpeningContext(1, 3, book_fraction=1.5),
    "fraction_nan": lambda r, m: OpeningContext(1, 3, book_fraction=math.nan),
    "seed_prob_above_one": lambda r, m: SeedOpeningsParams(1.5, ((60, 70),)),
    "seed_no_bands": lambda r, m: SeedOpeningsParams(0.04, ()),
    "seed_band_inverted": lambda r, m: SeedOpeningsParams(0.04, ((70, 60),)),
    "seed_band_negative": lambda r, m: SeedOpeningsParams(0.04, ((-1, 60),)),
    "min_ply_negative": lambda r, m: classify_game(CTX, _gid("U0"), -1),
    "classifier_missing_iteration": lambda r, m: source_classifier({3: CTX})(
        4, _gid("U0"), 0
    ),
    "audit_context_wrong_iteration": lambda r, m: book_audit.booked_fraction(
        r, [3], contexts={3: OpeningContext(_RUN_SEED, 5)}
    ),
    "audit_missing_context_before_read": lambda r, m: (
        m.setattr(book, "read_columns", _raise_on_read),
        book_audit.booked_fraction(r, [3, 4], contexts={3: CTX}),
    ),
}


@pytest.mark.parametrize("case", sorted(_INVALID))
def test_invalid_inputs_raise(
    case: str, audit_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    match = "4" if case in {"classifier_missing_iteration",
                            "audit_missing_context_before_read"} else None
    with pytest.raises(ValueError, match=match):
        _INVALID[case](audit_root, monkeypatch)
