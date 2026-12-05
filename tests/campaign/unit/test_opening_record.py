"""The per-iteration opening record and the classifiers built from it (KOM-1311).

Every shard tree here is written by this module: the draft census helpers are
restated from ``test_game_stats.py`` (with a ``first_ply`` so a game can start
deep), the production-schema audit rows from ``test_game_class.py``. Games the
census must classify are chosen with the **raw** recomputes, never with
:func:`classify_game`, so each expectation is a fact about the draws.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import re
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import pytest
import torch

from komugi.campaign import bucket_loop, game_class, loop, opening_record
from komugi.campaign.bucket_loop import ClosedBucket, bucket_census
from komugi.campaign.game_class import (
    OpeningContext,
    RandomOpeningParams,
    SeedOpeningsParams,
    classify_game,
)
from komugi.campaign.game_stats import (
    DRAFT_PLANE_BLACK,
    DRAFT_PLANE_WHITE,
    game_stats,
    stats_for_iteration,
)
from komugi.campaign.loop import CampaignConfig, iteration_seed, shard_root
from komugi.campaign.opening_record import (
    OpeningRecordError,
    census_classifier,
    context_for_selfplay,
    opening_record_path,
    read_opening_context,
    source_classifier_for,
    write_opening_context,
)
from komugi.config import SelfPlayConfig
from komugi.engine.action_encoding import SHU_BLOCK
from komugi.engine.game import Game
from komugi.engine.observation import CONTROL_EMPTY, CONTROL_SIZE, PLANE_MAP_VERSION
from komugi.engine.rules import RulesProfile
from komugi.selfplay import asyncloop, book
from komugi.selfplay.book import GameClass
from komugi.selfplay.random_openings import recompute_random_opening
from komugi.selfplay.records import MLH_SCALE, SCHEMA, num_actions
from komugi.selfplay.seed_openings import SEED_OPENINGS_VERSION, recompute_seed_choice
from komugi.selfplay.worker import TERMINATION_DECISIVE, game_id
from komugi.train.shards import FieldSpec, Schema, ShardWriter

_RUN_SEED: Final[int] = 20261203
_SEED_BANDS: Final[tuple[tuple[int, int], ...]] = ((60, 70),) * 32
_SEEDS: Final[SeedOpeningsParams] = SeedOpeningsParams(0.04, _SEED_BANDS)
_RANDOM: Final[RandomOpeningParams] = RandomOpeningParams(0.15, 0.5, 8.0, 40)

CTX: Final[OpeningContext] = OpeningContext(
    run_seed=_RUN_SEED,
    iteration=3,
    book_plies=tuple(4 + k % 9 for k in range(40)),
    book_fraction=0.1,
    seed_openings=_SEEDS,
    random_openings=_RANDOM,
)


# ---------------------------------------------------------------------------
# Draft-census shards (restated from test_game_stats.py)
# ---------------------------------------------------------------------------

_CENSUS_SCHEMA: Final[Schema] = Schema(
    fields=tuple(
        FieldSpec(name=name, dtype=dtype, shape=())
        for name, dtype in (
            ("game_id", "int64"),
            ("ply", "int64"),
            ("mlh_target", "float32"),
            ("termination", "int64"),
        )
    )
)
_ROWS_PER_SHARD: Final[int] = 7
_PLANES: Final[int] = DRAFT_PLANE_BLACK + 1
_DRAFT_SCHEMA: Final[Schema] = Schema(
    fields=(
        *_CENSUS_SCHEMA.fields,
        FieldSpec(name="to_play", dtype="int64", shape=()),
        FieldSpec(name="action", dtype="int64", shape=()),
        FieldSpec(name="observation", dtype="float32", shape=(_PLANES, 1, 1)),
    )
)
_PLACE: Final[int] = 0
_ARATA: Final[int] = SHU_BLOCK[0] + 1
_Move = tuple[int, bool, bool, int]


def _rows(
    *, game: int, total_plies: int, termination: int, first_ply: int = 0
) -> list[dict[str, torch.Tensor]]:
    return [
        {
            "game_id": torch.tensor(game, dtype=torch.int64),
            "ply": torch.tensor(ply, dtype=torch.int64),
            "mlh_target": torch.tensor(
                float(total_plies - ply) * MLH_SCALE, dtype=torch.float32
            ),
            "termination": torch.tensor(termination, dtype=torch.int64),
        }
        for ply in range(first_ply, total_plies)
    ]


def _write(
    directory: Path,
    rows: list[dict[str, torch.Tensor]],
    *,
    schema: Schema = _CENSUS_SCHEMA,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    with ShardWriter(directory, schema, samples_per_shard=_ROWS_PER_SHARD) as writer:
        for row in rows:
            writer.append(row)
    return directory


def _alternating_draft(
    *, white: int, black: int, white_shu: bool = True, black_shu: bool = True
) -> list[_Move]:
    moves: list[_Move] = []
    placed_w = placed_b = 0
    while placed_w < white or placed_b < black:
        for mover in (0, 1):
            drafting_w = placed_w < white
            drafting_b = placed_b < black
            action = _ARATA
            if mover == 0 and drafting_w:
                placed_w += 1
                action = SHU_BLOCK[0] if (placed_w == white and white_shu) else _PLACE
            elif mover == 1 and drafting_b:
                placed_b += 1
                action = SHU_BLOCK[0] if (placed_b == black and black_shu) else _PLACE
            moves.append((mover, drafting_w, drafting_b, action))
    return moves


def _drafted_rows(
    *,
    game: int,
    moves: Sequence[_Move],
    first_ply: int = 0,
    termination: int = TERMINATION_DECISIVE,
) -> list[dict[str, torch.Tensor]]:
    """Rows ``first_ply .. first_ply + len(moves) - 1``; game total ``first_ply + len(moves)``."""
    rows = _rows(
        game=game,
        total_plies=first_ply + len(moves),
        termination=termination,
        first_ply=first_ply,
    )
    drafted: list[dict[str, torch.Tensor]] = []
    for row, (mover, drafting_w, drafting_b, action) in zip(rows, moves, strict=True):
        observation = torch.zeros((_PLANES, 1, 1), dtype=torch.float32)
        if drafting_w:
            observation[DRAFT_PLANE_WHITE] = 1.0
        if drafting_b:
            observation[DRAFT_PLANE_BLACK] = 1.0
        drafted.append(
            {
                **row,
                "to_play": torch.tensor(mover, dtype=torch.int64),
                "action": torch.tensor(action, dtype=torch.int64),
                "observation": observation,
            }
        )
    return drafted


def _tree(directory: Path, games: Sequence[tuple[int, int, int, int]]) -> Path:
    """Write ``(game, first_ply, white, black)`` games under the draft schema."""
    rows: list[dict[str, torch.Tensor]] = []
    for game, first_ply, white, black in games:
        rows += _drafted_rows(
            game=game,
            moves=_alternating_draft(white=white, black=black),
            first_ply=first_ply,
        )
    return _write(directory, rows, schema=_DRAFT_SCHEMA)


TREE: Final[tuple[tuple[int, int, int, int], ...]] = (
    (1, 0, 3, 12),
    (2, 0, 12, 12),
    (3, 5, 2, 2),
    (4, 60, 1, 1),
)


# ---------------------------------------------------------------------------
# Production-schema audit rows and seed files (restated from test_game_class.py)
# ---------------------------------------------------------------------------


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


def _audit_row(gid: int, ply: int) -> dict[str, torch.Tensor]:
    row = _common(gid, ply)
    row["policy_target"] = torch.zeros(num_actions(), dtype=torch.float32)
    row["action"] = torch.tensor(0, dtype=torch.int64)
    return {name: row[name] for name in SCHEMA.names}


def _write_audit(
    root: Path, iteration: int, rows: Sequence[dict[str, torch.Tensor]]
) -> None:
    directory = root / f"iter_{iteration}" / "shards" / "worker_0_r0"
    with ShardWriter(
        directory, SCHEMA, samples_per_shard=64, flush_every_seconds=86_400.0
    ) as writer:
        for row in rows:
            writer.append(row)


def _write_seed_file(path: Path, bands: Sequence[tuple[int, int]]) -> Path:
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


def _campaign(root: Path, *, iterations: int = 5, run_seed: int = 7) -> CampaignConfig:
    return CampaignConfig(
        iterations=iterations,
        run_seed=run_seed,
        root=str(root),
        steps_per_iteration=4,
        batch_size=2,
        lr=1e-3,
        workers=1,
        games_per_worker=1,
    )


def _fake_book(plies: Sequence[int]) -> Any:
    return SimpleNamespace(entries=[SimpleNamespace(plies=p) for p in plies])


def _expected_ctx_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "run_seed": 20261203,
        "iteration": 3,
        "book_plies": [
            4, 5, 6, 7, 8, 9, 10, 11, 12,
            4, 5, 6, 7, 8, 9, 10, 11, 12,
            4, 5, 6, 7, 8, 9, 10, 11, 12,
            4, 5, 6, 7, 8, 9, 10, 11, 12,
            4, 5, 6, 7,
        ],
        "book_fraction": 0.1,
        "seed_openings": {"prob": 0.04, "cut_bands": [[60, 70]] * 32},
        "random_openings": {
            "prob": 0.15,
            "uniform_share": 0.5,
            "mean_plies": 8.0,
            "max_plies": 40,
        },
    }


# ---------------------------------------------------------------------------
# T1, T2: the file
# ---------------------------------------------------------------------------


def test_opening_record_round_trips(tmp_path: Path) -> None:
    path = write_opening_context(tmp_path, CTX)
    assert path == tmp_path / "iter_3" / "openings.json"
    expected = _expected_ctx_payload()
    assert path.read_text(encoding="utf-8") == (
        json.dumps(expected, sort_keys=True, indent=2) + "\n"
    )
    assert read_opening_context(tmp_path, 3) == CTX

    bare = OpeningContext(7, 0)
    write_opening_context(tmp_path, bare)
    data = json.loads(opening_record_path(tmp_path, 0).read_text(encoding="utf-8"))
    assert data["seed_openings"] is None
    assert data["random_openings"] is None
    assert read_opening_context(tmp_path, 0) == bare

    assert read_opening_context(tmp_path, 5) is None
    assert sorted(p.name for p in (tmp_path / "iter_3").iterdir()) == ["openings.json"]


def _mutate(edit: Callable[[dict[str, Any]], None]) -> str:
    payload = _expected_ctx_payload()
    edit(payload)
    return json.dumps(payload)


def _set(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def edit(payload: dict[str, Any]) -> None:
        payload[key] = value

    return edit


def _drop(key: str) -> Callable[[dict[str, Any]], None]:
    def edit(payload: dict[str, Any]) -> None:
        del payload[key]

    return edit


def _bad_band(payload: dict[str, Any]) -> None:
    payload["seed_openings"]["cut_bands"][0] = [70, 60]


_MALFORMED: Final[list[tuple[str, str]]] = [
    ("{", "not valid JSON"),
    ("[]", "expected a JSON object"),
    (_mutate(_set("schema_version", 3)), "unknown schema_version"),
    (_mutate(_set("schema_version", True)), "unknown schema_version"),
    (_mutate(_drop("book_plies")), "expected keys"),
    (_mutate(_set("book_path", "x")), "expected keys"),
    (_mutate(_set("book_plies", ["4"])), "must be an int"),
    (
        _mutate(_bad_band),
        re.escape("cut band (70, 60) must satisfy 0 <= cut_min <= cut_max"),
    ),
    (
        _mutate(_set("book_fraction", 1.5)),
        re.escape("book_fraction must be finite and in [0, 1], got 1.5"),
    ),
    (_mutate(_set("iteration", 4)), "records iteration 4, expected 3"),
]


@pytest.mark.parametrize(("text", "match"), _MALFORMED)
def test_a_malformed_opening_record_raises(tmp_path: Path, text: str, match: str) -> None:
    path = opening_record_path(tmp_path, 3)
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(OpeningRecordError, match=match) as info:
        read_opening_context(tmp_path, 3)
    assert str(path) in str(info.value)
    with pytest.raises(OpeningRecordError, match=match) as info:
        census_classifier(tmp_path, 3)
    assert str(path) in str(info.value)


# ---------------------------------------------------------------------------
# T3: the config mapping
# ---------------------------------------------------------------------------


def test_context_for_selfplay_maps_the_selfplay_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = SelfPlayConfig(workers=1, process_batch_size=1)
    assert context_for_selfplay(
        11, 2, defaults, book_path="", book_fraction=0.0
    ) == OpeningContext(11, 2)

    bands = [(52 + k, 60 + k) for k in range(32)]
    seeds = _write_seed_file(tmp_path / "seeds.json", bands)
    active = SelfPlayConfig(
        workers=1,
        process_batch_size=1,
        seed_openings_path=str(seeds),
        seed_openings_prob=0.04,
        random_opening_prob=0.15,
        random_opening_uniform_share=0.5,
    )
    ctx = context_for_selfplay(11, 2, active, book_path="", book_fraction=0.0)
    assert ctx.seed_openings == SeedOpeningsParams(0.04, tuple(bands))
    assert ctx.random_openings == RandomOpeningParams(0.15, 0.5, 8.0, 40)

    unseeded = SelfPlayConfig(
        workers=1, process_batch_size=1, seed_openings_path=str(seeds)
    )
    assert (
        context_for_selfplay(11, 2, unseeded, book_path="", book_fraction=0.0).seed_openings
        is None
    )

    assert (
        context_for_selfplay(
            11, 2, defaults, book_path="/nonexistent/gen_1.json", book_fraction=0.0
        ).book_plies
        == ()
    )

    monkeypatch.setattr(game_class, "load_book", lambda path: _fake_book((4, 9, 12)))
    booked = context_for_selfplay(
        11, 2, defaults, book_path="/nonexistent/gen_1.json", book_fraction=0.3
    )
    assert (booked.book_plies, booked.book_fraction) == ((4, 9, 12), 0.3)


# ---------------------------------------------------------------------------
# T4, T5: the classified census
# ---------------------------------------------------------------------------


def test_draft_census_excludes_random_and_seeded_games(tmp_path: Path) -> None:
    directory = _tree(tmp_path / "worker_0_r0", TREE)
    baseline = game_stats(directory)
    labels: dict[int, GameClass] = {1: "unbooked", 2: "unbooked", 3: "random", 4: "seeded"}
    calls: list[tuple[int, int]] = []

    def stub(game: int, min_ply: int) -> GameClass:
        calls.append((game, min_ply))
        return labels[game]

    stats = game_stats(directory, classify=stub)
    assert calls == [(1, 0), (2, 0), (3, 5), (4, 60)]
    assert stats.median_placements_w == pytest.approx(7.5)
    assert stats.median_placements_b == pytest.approx(12.0)
    assert stats.early_shu_games == 1
    assert stats.census_excluded_random == 1
    assert stats.census_excluded_seeded == 1
    assert stats.early_shu_rate == pytest.approx(0.5)
    assert dataclasses.replace(
        stats,
        median_placements_w=baseline.median_placements_w,
        median_placements_b=baseline.median_placements_b,
        early_shu_games=baseline.early_shu_games,
        census_excluded_random=0,
        census_excluded_seeded=0,
    ) == baseline

    everything_random = game_stats(directory, classify=lambda g, p: "random")
    assert everything_random.median_placements_w == 0.0
    assert everything_random.median_placements_b == 0.0
    assert everything_random.early_shu_games == 0
    assert everything_random.census_excluded_random == 4
    assert everything_random.early_shu_rate == 0.0

    def bogus(game: int, min_ply: int) -> Any:
        return "bogus"

    with pytest.raises(ValueError, match="not one of"):
        game_stats(directory, classify=bogus)


def test_census_without_seed_or_random_is_identical(tmp_path: Path) -> None:
    _tree(shard_root(tmp_path, 2) / "worker_0_r0", TREE)
    baseline = stats_for_iteration(tmp_path, 2)
    assert baseline.median_placements_w == pytest.approx(2.5)
    assert baseline.median_placements_b == pytest.approx(7.0)
    assert baseline.early_shu_games == 3
    assert baseline.early_shu_rate == pytest.approx(0.75)
    assert (baseline.census_excluded_random, baseline.census_excluded_seeded) == (0, 0)

    assert census_classifier(tmp_path, 2) is None
    write_opening_context(tmp_path, OpeningContext(7, 2, (4, 9, 12), 0.3))
    assert census_classifier(tmp_path, 2) is None
    assert stats_for_iteration(tmp_path, 2) == baseline

    def legacy(game: int, min_ply: int) -> GameClass:
        return "unbooked" if min_ply == 0 else "truncated"

    assert game_stats(shard_root(tmp_path, 2), classify=legacy) == baseline


# ---------------------------------------------------------------------------
# T6: through the record, and through bucket_census
# ---------------------------------------------------------------------------

_WORKER: Final[int] = 3
_INCARNATION: Final[int] = 1


@functools.lru_cache(maxsize=None)
def _record_games() -> dict[str, tuple[int, int]]:
    """Name -> (game_id, first ply), chosen with the raw recomputes."""
    seed = iteration_seed(_RUN_SEED, 3)
    chosen: dict[str, tuple[int, int]] = {}
    for index in range(100_000):
        seeded, _entry, cut = recompute_seed_choice(
            seed, _WORKER, _INCARNATION, index, n_entries=len(_SEED_BANDS),
            prob=0.04, cut_min=60, cut_max=70,
        )
        plan = recompute_random_opening(
            seed, _WORKER, _INCARNATION, index, prob=0.15, uniform_share=0.5,
            mean_plies=8.0, max_plies=40,
        )
        gid = game_id(_WORKER, _INCARNATION, index)
        if seeded:
            assert cut is not None
            chosen.setdefault("S", (gid, cut))
        elif plan is None:
            if "U1" not in chosen:
                chosen["U1"] = (gid, 0)
            else:
                chosen.setdefault("U2", (gid, 0))
        elif plan.plies >= 1:
            chosen.setdefault("R", (gid, plan.plies))
        if len(chosen) == 4:
            return chosen
    raise AssertionError("no game_index in 0..99_999 fills U1, U2, R and S")


def test_the_census_classifies_through_the_record(tmp_path: Path) -> None:
    games = _record_games()
    write_opening_context(
        tmp_path,
        OpeningContext(_RUN_SEED, 3, seed_openings=_SEEDS, random_openings=_RANDOM),
    )
    shape = {"U1": (3, 12), "U2": (12, 12), "R": (2, 2), "S": (1, 1)}
    _tree(
        shard_root(tmp_path, 3) / "worker_0_r0",
        [(games[n][0], games[n][1], *shape[n]) for n in ("U1", "U2", "R", "S")],
    )

    stats = stats_for_iteration(tmp_path, 3)
    assert stats.games == 4
    assert stats.median_placements_w == pytest.approx(7.5)
    assert stats.median_placements_b == pytest.approx(12.0)
    assert stats.early_shu_games == 1
    assert (stats.census_excluded_random, stats.census_excluded_seeded) == (1, 1)

    census, telemetry = bucket_census(
        tmp_path, 3, ClosedBucket(3, 4, stats.rows, (0,), 1.0), restarts=0
    )
    assert census == stats
    assert telemetry.median_placements_w == pytest.approx(7.5)
    assert telemetry.early_shu_games == 1


# ---------------------------------------------------------------------------
# T7: grant order
# ---------------------------------------------------------------------------


def test_grant_bucket_writes_the_opening_record_before_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    seed_file = _write_seed_file(tmp_path / "seeds.json", _SEED_BANDS)
    selfplay = SelfPlayConfig(
        workers=1,
        process_batch_size=1,
        book_path="/some/book.jsonl",
        book_fraction=0.3,
        seed_openings_path=str(seed_file),
        seed_openings_prob=0.04,
        random_opening_prob=0.15,
        random_opening_uniform_share=0.5,
    )
    gen_2 = tmp_path / "gen_2.json"
    monkeypatch.setattr(bucket_loop, "book_for_iteration", lambda *a, **k: gen_2)
    loaded: list[Any] = []

    def fake_load_book(path: Any) -> Any:
        loaded.append(path)
        return _fake_book((4, 9, 12))

    monkeypatch.setattr(game_class, "load_book", fake_load_book)

    calls: list[str] = []
    # The originals bucket_loop imported, by their home modules (identical objects).
    real_profile = loop.write_iteration_profile
    real_record = opening_record.write_opening_context
    real_spec = asyncloop.write_bucket_spec

    def profile(r: Any, i: int) -> None:
        calls.append("profile")
        real_profile(r, i)

    def record(r: Any, ctx: OpeningContext) -> Path:
        calls.append("record")
        return real_record(r, ctx)

    def spec(r: Any, s: Any) -> Any:
        assert opening_record_path(r, s.bucket).exists()
        calls.append("spec")
        return real_spec(r, s)

    monkeypatch.setattr(bucket_loop, "write_iteration_profile", profile)
    monkeypatch.setattr(bucket_loop, "write_opening_context", record)
    monkeypatch.setattr(bucket_loop, "write_bucket_spec", spec)

    granted = bucket_loop.grant_bucket(
        root, _campaign(root), selfplay, 3, start=0, rules=RulesProfile.LEGACY
    )
    assert granted is not None
    assert calls == ["profile", "record", "spec"]
    assert read_opening_context(root, 3) == OpeningContext(
        7, 3, (4, 9, 12), 0.3, _SEEDS, _RANDOM
    )
    assert loaded == [str(gen_2)]

    calls.clear()
    assert (
        bucket_loop.grant_bucket(
            root, _campaign(root, iterations=2), selfplay, 2, start=0,
            rules=RulesProfile.LEGACY,
        )
        is None
    )
    assert calls == []
    assert not opening_record_path(root, 2).exists()


# ---------------------------------------------------------------------------
# T8, T9: the book-source classifier
# ---------------------------------------------------------------------------


def _source_root(root: Path) -> Path:
    for iteration in (2, 3):
        _write_audit(root, iteration, [_audit_row(game_id(0, 0, 0), p) for p in range(3)])
    return root


def test_source_classifier_falls_back_to_legacy_without_a_record(tmp_path: Path) -> None:
    root = _source_root(tmp_path)
    assert source_classifier_for(root, 4) is None
    write_opening_context(root, OpeningContext(_RUN_SEED, 3, (4, 9, 12), 0.3))
    assert source_classifier_for(root, 4) is None
    write_opening_context(root, OpeningContext(_RUN_SEED, 1, seed_openings=_SEEDS))
    assert source_classifier_for(root, 4) is None

    write_opening_context(root, CTX)
    classify = source_classifier_for(root, 4)
    assert classify is not None
    for k in range(300):
        gid = game_id(3, 1, k)
        for m in (0, 5, 7, 20, 60, 65):
            assert classify(3, gid, m) == classify_game(CTX, gid, m)
    gid = game_id(3, 1, 0)
    assert classify(2, gid, 0) == "unbooked"
    assert classify(2, gid, 4) == "booked"
    assert classify(2, gid, 12) == "booked"
    assert classify(2, gid, 13) == "truncated"
    assert classify(2, gid, 60) == "truncated"
    with pytest.raises(ValueError, match="iteration 1 is not in the book window"):
        classify(1, gid, 7)


def test_source_classifier_reads_every_window_record_up_front(tmp_path: Path) -> None:
    root = _source_root(tmp_path)
    write_opening_context(root, CTX)
    iter_2 = opening_record_path(root, 2)
    iter_2.write_text("{", encoding="utf-8")
    with pytest.raises(OpeningRecordError, match="iter_2"):
        source_classifier_for(root, 4)

    stray = write_opening_context(root, OpeningContext(_RUN_SEED, 7))
    stray.replace(iter_2)
    with pytest.raises(OpeningRecordError, match="records iteration 7, expected 2"):
        source_classifier_for(root, 4)

    write_opening_context(root, OpeningContext(_RUN_SEED, 2))
    iter_9 = opening_record_path(root, 9)
    iter_9.parent.mkdir(parents=True, exist_ok=True)
    iter_9.write_text("{", encoding="utf-8")
    assert source_classifier_for(root, 4) is not None


# ---------------------------------------------------------------------------
# T10: both book-build sites
# ---------------------------------------------------------------------------


def test_both_book_build_sites_pass_the_window_classifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = object()
    built: list[tuple[int, Any]] = []
    asked: list[tuple[Any, int]] = []

    def fake_build_book(root: Any, iteration: int, run_seed: int, **kwargs: Any) -> None:
        built.append((iteration, kwargs.get("classify")))

    def fake_classifier(root: Any, iteration: int) -> Any:
        asked.append((root, iteration))
        return sentinel

    monkeypatch.setattr(loop, "build_book", fake_build_book)
    monkeypatch.setattr(opening_record, "source_classifier_for", fake_classifier)

    assert loop.book_for_iteration(tmp_path, _campaign(tmp_path), 3, 3) is None
    assert built == [(3, sentinel)]
    assert asked == [(tmp_path, 3)]

    built.clear()
    asked.clear()
    assert loop.build_next_book(tmp_path, _campaign(tmp_path, iterations=5), 2) is None
    assert built == [(3, sentinel)]
    assert asked == [(tmp_path, 3)]

    def raising(root: Any, iteration: int) -> Any:
        raise OpeningRecordError("bad record")

    monkeypatch.setattr(opening_record, "source_classifier_for", raising)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert loop.build_next_book(tmp_path, _campaign(tmp_path), 2) is None
    assert any(
        issubclass(w.category, RuntimeWarning)
        and "did not build at the primary site" in str(w.message)
        for w in caught
    )
    with pytest.raises(OpeningRecordError, match="bad record"):
        loop.book_for_iteration(tmp_path, _campaign(tmp_path), 3, 3)
