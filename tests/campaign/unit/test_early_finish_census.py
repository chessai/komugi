"""The ``early_finish`` game class, opening record schema 2 and census (KOM-1324).

KOM-1322 unit c. A ply-0 game the worker drew an early-finish plan for reads
``early_finish``: the draft census drops and counts it, the booked-fraction
audit keeps it in the denominator with its own counter, and ``openings.json``
records the knob as schema 2 only when it is on.

Helpers are restated from ``test_opening_record.py`` (never imported). Every
expectation about which game has a plan comes from the **raw** recomputes
(seed, book, random, early finish), never from :func:`classify_game`.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

import pytest
import torch

from komugi.campaign.game_class import (
    EarlyFinishParams,
    OpeningContext,
    RandomOpeningParams,
    SeedOpeningsParams,
    classify_game,
    early_finish_of,
)
from komugi.campaign.game_stats import (
    DRAFT_PLANE_BLACK,
    DRAFT_PLANE_WHITE,
    game_stats,
)
from komugi.campaign.loop import iteration_seed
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
from komugi.selfplay.book import (
    BookedFraction,
    GameClass,
    booked_fraction,
    clopper_pearson,
    select_book_entry,
)
from komugi.selfplay.early_finish import recompute_early_finish
from komugi.selfplay.random_openings import recompute_random_opening
from komugi.selfplay.records import MLH_SCALE, SCHEMA, num_actions
from komugi.selfplay.seed_openings import recompute_seed_choice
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

_WORKER: Final[int] = 3
_INCARNATION: Final[int] = 1


def _expected_ctx_payload() -> dict[str, Any]:
    """The KOM-1311 literal :data:`CTX` writes (restated)."""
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


def _schema_2_payload(prob: float = 0.05) -> dict[str, Any]:
    payload = _expected_ctx_payload()
    payload["schema_version"] = 2
    payload["early_finish"] = {"k_max": 9, "k_min": 1, "prob": prob}
    return payload


# ---------------------------------------------------------------------------
# Draft-census shards (restated from test_opening_record.py)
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
# Production-schema audit rows (restated from test_opening_record.py)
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


# ---------------------------------------------------------------------------
# The classifier
# ---------------------------------------------------------------------------


def test_ply0_games_with_a_plan_are_early_finish() -> None:
    ctx = OpeningContext(20261204, 3, early_finish=EarlyFinishParams(0.25))
    off = dataclasses.replace(ctx, early_finish=None)
    seed = iteration_seed(20261204, 3)
    seen: set[str] = set()
    for k in range(300):
        gid = game_id(_WORKER, _INCARNATION, k)
        plan = recompute_early_finish(seed, _WORKER, _INCARNATION, k, prob=0.25)
        expected = "unbooked" if plan is None else "early_finish"
        assert classify_game(ctx, gid, 0) == expected
        assert early_finish_of(ctx, gid) == plan
        assert classify_game(ctx, gid, 5) == "truncated"
        assert classify_game(off, gid, 0) == "unbooked"
        assert early_finish_of(off, gid) is None
        seen.add(expected)
    assert seen == {"unbooked", "early_finish"}


def test_early_finish_follows_the_worker_draw_order() -> None:
    seeds = SeedOpeningsParams(0.3, ((60, 70),) * 32)
    book_plies = tuple(range(4, 13))
    randoms = RandomOpeningParams(0.5, 0.5, 8.0, 40)
    ctx = OpeningContext(
        _RUN_SEED,
        3,
        book_plies=book_plies,
        book_fraction=0.3,
        seed_openings=seeds,
        random_openings=randoms,
        early_finish=EarlyFinishParams(0.25),
    )
    seed = iteration_seed(_RUN_SEED, 3)
    branches: dict[str, int] = {}

    def hit(name: str) -> None:
        branches[name] = branches.get(name, 0) + 1

    for k in range(600):
        gid = game_id(_WORKER, _INCARNATION, k)
        seeded = recompute_seed_choice(
            seed, _WORKER, _INCARNATION, k, n_entries=32, prob=0.3,
            cut_min=0, cut_max=0,
        )[0]
        booked = select_book_entry(
            seed, _WORKER, _INCARNATION, k, entries=len(book_plies), fraction=0.3
        ).booked
        plan = recompute_random_opening(
            seed, _WORKER, _INCARNATION, k, prob=0.5, uniform_share=0.5,
            mean_plies=8.0, max_plies=40,
        )
        early = recompute_early_finish(seed, _WORKER, _INCARNATION, k, prob=0.25)
        if seeded or booked:
            hit("seeded" if seeded else "booked")
            assert classify_game(ctx, gid, 0) == "truncated"
            assert early_finish_of(ctx, gid) is None
        elif plan is not None and plan.kind == "policy":
            hit("policy")
            assert early_finish_of(ctx, gid) is None
            assert classify_game(ctx, gid, 0) == "unbooked"
            if plan.plies >= 1:
                assert classify_game(ctx, gid, plan.plies) == "random"
        elif plan is not None:
            hit("uniform" if early is None else "uniform+early")
            assert early_finish_of(ctx, gid) == early
            if plan.plies >= 1:
                assert classify_game(ctx, gid, plan.plies) == "random"
        else:
            hit("unbooked" if early is None else "early_finish")
            assert early_finish_of(ctx, gid) == early
            assert classify_game(ctx, gid, 0) == (
                "unbooked" if early is None else "early_finish"
            )
    assert set(branches) == {
        "seeded",
        "booked",
        "policy",
        "uniform",
        "uniform+early",
        "unbooked",
        "early_finish",
    }, branches


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


def test_opening_record_schema_1_is_unchanged_and_schema_2_round_trips(
    tmp_path: Path,
) -> None:
    path = write_opening_context(tmp_path, CTX)
    assert path.read_text(encoding="utf-8") == (
        json.dumps(_expected_ctx_payload(), sort_keys=True, indent=2) + "\n"
    )
    assert read_opening_context(tmp_path, 3) == CTX

    on = dataclasses.replace(CTX, early_finish=EarlyFinishParams(0.05))
    path = write_opening_context(tmp_path, on)
    assert path.read_text(encoding="utf-8") == (
        json.dumps(_schema_2_payload(0.05), sort_keys=True, indent=2) + "\n"
    )
    assert read_opening_context(tmp_path, 3) == on

    bare = OpeningContext(7, 0, early_finish=EarlyFinishParams(0.1))
    write_opening_context(tmp_path, bare)
    assert read_opening_context(tmp_path, 0) == bare


def _v2(edit: Callable[[dict[str, Any]], None]) -> str:
    payload = _schema_2_payload()
    edit(payload)
    return json.dumps(payload)


def _v1_with_early(payload: dict[str, Any]) -> None:
    payload["schema_version"] = 1


def _v2_without_early(payload: dict[str, Any]) -> None:
    del payload["early_finish"]


def _nested(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def edit(payload: dict[str, Any]) -> None:
        payload["early_finish"][key] = value

    return edit


def _top(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def edit(payload: dict[str, Any]) -> None:
        payload[key] = value

    return edit


_MALFORMED_V2: Final[list[tuple[str, str]]] = [
    (_v2(_v1_with_early), "expected keys"),
    (_v2(_v2_without_early), "expected keys"),
    (
        _v2(_nested("k_max", 8)),
        r"early_finish k range \[1, 8\] is not this build's \[1, 9\]",
    ),
    (_v2(_nested("extra", 1)), "early_finish expected keys"),
    (_v2(_nested("prob", "x")), "early_finish.prob must be a number"),
    (
        _v2(_nested("prob", 0.3)),
        re.escape("prob must be finite and in [0, 0.25], got 0.3"),
    ),
    (
        _v2(_top("schema_version", 3)),
        r"unknown schema_version 3 \(this reader understands 1 and 2\)",
    ),
    (_v2(_top("early_finish", None)), "early_finish must be an object"),
]


@pytest.mark.parametrize(
    ("text", "match"),
    _MALFORMED_V2,
    ids=[f"case{i}" for i in range(len(_MALFORMED_V2))],
)
def test_a_malformed_schema_2_record_raises(
    tmp_path: Path, text: str, match: str
) -> None:
    path = opening_record_path(tmp_path, 3)
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(OpeningRecordError, match=match) as info:
        read_opening_context(tmp_path, 3)
    assert str(path) in str(info.value)
    with pytest.raises(OpeningRecordError, match=match) as info:
        census_classifier(tmp_path, 3)
    assert str(path) in str(info.value)


def test_context_for_selfplay_maps_early_finish_prob() -> None:
    defaults = SelfPlayConfig(workers=1, process_batch_size=1)
    ctx = context_for_selfplay(11, 2, defaults, book_path="", book_fraction=0.0)
    assert ctx.early_finish is None
    assert ctx == OpeningContext(11, 2)

    on = SelfPlayConfig(workers=1, process_batch_size=1, early_finish_prob=0.05)
    ctx = context_for_selfplay(11, 2, on, book_path="", book_fraction=0.0)
    assert ctx.early_finish == EarlyFinishParams(0.05)
    assert dataclasses.replace(ctx, early_finish=None) == OpeningContext(11, 2)


# ---------------------------------------------------------------------------
# The draft census and the audits
# ---------------------------------------------------------------------------


def test_draft_census_excludes_early_finish_games(tmp_path: Path) -> None:
    directory = _tree(tmp_path / "worker_0_r0", TREE)
    with_early: dict[int, GameClass] = {
        1: "unbooked", 2: "early_finish", 3: "random", 4: "seeded",
    }
    as_random: dict[int, GameClass] = {
        1: "unbooked", 2: "random", 3: "random", 4: "seeded",
    }
    early = game_stats(directory, classify=lambda g, p: with_early[g])
    random = game_stats(directory, classify=lambda g, p: as_random[g])

    assert (early.census_excluded_random, early.census_excluded_early_finish) == (1, 1)
    assert (random.census_excluded_random, random.census_excluded_early_finish) == (2, 0)
    assert early.census_excluded_seeded == random.census_excluded_seeded == 1
    assert dataclasses.replace(
        early, census_excluded_random=2, census_excluded_early_finish=0
    ) == random

    assert early.games == 4
    assert early.early_shu_games == 1
    assert early.early_shu_rate == pytest.approx(
        early.early_shu_games / (early.games - 3)
    )

    everything = game_stats(directory, classify=lambda g, p: "early_finish")
    assert everything.median_placements_w == 0.0
    assert everything.median_placements_b == 0.0
    assert everything.early_shu_games == 0
    assert everything.census_excluded_early_finish == 4
    assert everything.early_shu_rate == 0.0


def test_an_early_finish_only_record_activates_the_classifiers(tmp_path: Path) -> None:
    root = tmp_path
    ctx = OpeningContext(_RUN_SEED, 3, early_finish=EarlyFinishParams(0.25))
    write_opening_context(root, ctx)
    classify = census_classifier(root, 3)
    assert classify is not None
    for k in range(64):
        gid = game_id(_WORKER, _INCARNATION, k)
        for m in (0, 5):
            assert classify(gid, m) == classify_game(ctx, gid, m)

    for iteration in (2, 3):
        _write_audit(root, iteration, [_audit_row(game_id(0, 0, 0), p) for p in range(3)])
    source = source_classifier_for(root, 4)
    assert source is not None
    gid = game_id(_WORKER, _INCARNATION, 0)
    assert source(3, gid, 0) == classify_game(ctx, gid, 0)

    write_opening_context(root, OpeningContext(_RUN_SEED, 3))
    assert census_classifier(root, 3) is None
    assert source_classifier_for(root, 4) is None


def test_booked_fraction_counts_early_finish_in_the_denominator(tmp_path: Path) -> None:
    rows = [_audit_row(gid, p) for gid in (1, 2, 3, 4) for p in range(3)]
    rows += [_audit_row(5, p) for p in range(6, 9)]
    _write_audit(tmp_path, 3, rows)
    labels: dict[int, GameClass] = {
        1: "early_finish", 2: "early_finish", 3: "unbooked", 4: "unbooked", 5: "booked",
    }
    calls: list[tuple[int, int, int]] = []

    def stub(iteration: int, gid: int, min_ply: int) -> GameClass:
        calls.append((iteration, gid, min_ply))
        return labels[gid]

    audit = booked_fraction(tmp_path, [3], classify=stub)
    assert sorted(calls) == [(3, 1, 0), (3, 2, 0), (3, 3, 0), (3, 4, 0), (3, 5, 6)]
    assert audit == BookedFraction(
        booked=1,
        unbooked=2,
        truncated=0,
        fraction=1 / 5,
        interval=clopper_pearson(1, 5),
        seeded=0,
        random=0,
        early_finish=2,
    )
    assert audit.classified == 5
