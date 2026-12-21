"""Random openings through the self-play worker (KOM-1296, KOM-1292 Phase 2b).

KOM-1295's :mod:`komugi.selfplay.random_openings` is pure machinery; these
nodes pin how :meth:`SelfPlayWorker.play_game` wires it:

* at ``random_opening_prob == 0`` (the default) no new function is called and
  the rows are the golden bytes of ``test_min_placements_worker``;
* seeded and booked games never draw; a game whose plan is None is byte
  identical to the same game at prob 0;
* a prefix is played on the plan's own stream (never ``rng``), records no row,
  and the first searched ply is ``len(prefix)``;
* one WARNING census line per drawn plan, matching the offline recompute;
* the five ``random_opening_*`` knobs are validated always and travel through
  every pickle arm.

The harness (``_DraftedGame``, ``_ShuBoostEvaluator``, the golden digest) is a
COPY of ``tests/selfplay/unit/test_min_placements_worker.py``'s, not an import
of a test module. GUNGI_MODE is never set: the advanced draft comes from
``_DraftedGame._START_MODE``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import re
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.config import SelfPlayConfig, _config_getstate
from komugi.engine.action_encoding import B_START, C_START, SHU_BLOCK
from komugi.engine.game import Game
from komugi.selfplay import random_openings
from komugi.selfplay.adapter import GameState
from komugi.selfplay.inference import NetEval
from komugi.selfplay.random_openings import RandomOpening, recompute_random_opening
from komugi.selfplay.records import SCHEMA, game_seed, num_actions
from komugi.selfplay.worker import SelfPlayWorker, WorkerConfig, game_id
from komugi.train.shards import ShardReader, ShardWriter

_C_START: Final[int] = SHU_BLOCK[0]
"""First action id of block C -- "arata + draft-finish", the 終 block."""

_THRESHOLD: Final[int] = 10
"""v1's first curriculum rung, and this module's threshold."""

_OPENING_PLACEMENTS: Final[int] = 2
"""Placements each side has made before the worker's first ply."""

_CAP: Final[int] = 40
"""Turn cap for the fixture game."""

_RUN_SEED: Final[int] = 20260910

_GOLDEN_DIGEST: Final[str] = (
    "fc901c24a8504b6215e32dad8fde7e06b0d1e9a37651882299d701822cd2b1f3"
)
"""sha256 of the masked fixture's rows, pinned on the pre-KOM-246 base
(copied from ``test_min_placements_worker``)."""

_LOG_RE: Final[re.Pattern[str]] = re.compile(
    r"random opening worker=1 incarnation=0 game_index=(\d+) "
    r"kind=(\w+) planned=(\d+) played=(\d+)"
)

_FIVE_DEFAULTS: Final[tuple[object, ...]] = (0.0, 0.0, 8.0, 40, 1.0)
_FIVE_NAMES: Final[tuple[str, ...]] = (
    "random_opening_prob",
    "random_opening_uniform_share",
    "random_opening_mean_plies",
    "random_opening_max_plies",
    "random_opening_temperature",
)


class _DraftedGame(Game):
    """Advanced mode, two placements a side already made, a short turn cap.

    ``_START_MODE`` as a class attribute reaches this class only. Each opening
    placement is the first legal id below block C, so both sides are still
    drafting with two pieces down when the worker starts.
    """

    _START_MODE: str = "advanced"

    def __init__(self, board: Any = None, *args: Any, **kwargs: Any) -> None:
        super().__init__(board, *args, **kwargs)
        if board is not None:
            return
        for _ in range(2 * _OPENING_PLACEMENTS):
            mask = np.asarray(self.valid_moves(), dtype=np.bool_)
            legal = np.flatnonzero(mask[:_C_START])
            assert legal.size > 0, "no draft-continuing placement is legal"
            self.play_action(int(legal[0]))

    @staticmethod
    def max_turns() -> int:
        """Return the shortened turn cap."""
        return _CAP


class _ShuBoostEvaluator:
    """A deterministic stub network: uniform logits, block C boosted by 16."""

    _BIAS: Final[float] = 16.0

    def __init__(self, actions: int) -> None:
        self.actions = actions
        self.calls = 0

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        """Return one boosted evaluation per row of `obs`."""
        rows = int(obs.shape[0])
        self.calls += 1
        logits = np.zeros((rows, self.actions), dtype=np.float32)
        logits[:, _C_START:] = self._BIAS
        return NetEval(
            policy_logits=logits,
            wdl=np.tile(np.asarray((0.4, 0.2, 0.4), dtype=np.float32), (rows, 1)),
            moves_left=np.zeros(rows, dtype=np.float32),
        )


def _config(min_placements: int) -> SelfPlayConfig:
    """The two-simulation fixture config of ``test_min_placements_worker``."""
    return SelfPlayConfig(
        workers=1,
        process_batch_size=1,
        gumbel_m_full=2,
        gumbel_n_full=2,
        gumbel_m_fast=2,
        gumbel_n_fast=2,
        prob_fast=0.0,
        draw_score=0.2,
        min_placements=min_placements,
    )


def _knobs(**overrides: Any) -> SelfPlayConfig:
    """The fixture config with `overrides` applied by ``dataclasses.replace``."""
    return dataclasses.replace(_config(_THRESHOLD), **overrides)


def _rows_digest(rows: list[dict[str, torch.Tensor]]) -> str:
    """Return a sha256 over `rows`: row order, sorted keys, key then bytes."""
    digest = hashlib.sha256()
    for row in rows:
        for key in sorted(row):
            digest.update(key.encode("utf-8"))
            digest.update(row[key].contiguous().numpy().tobytes())
    return digest.hexdigest()


def _play_games(
    directory: Path,
    config: SelfPlayConfig,
    monkeypatch: pytest.MonkeyPatch,
    game_indices: tuple[int, ...],
    evaluator: _ShuBoostEvaluator | None = None,
) -> dict[int, list[dict[str, torch.Tensor]]]:
    """Play `game_indices` on ONE worker; return each game's rows by index."""
    monkeypatch.setattr("komugi.selfplay.worker.Game", _DraftedGame)
    writer = ShardWriter(directory, SCHEMA)
    worker = SelfPlayWorker(
        evaluator if evaluator is not None else _ShuBoostEvaluator(num_actions()),
        config,
        WorkerConfig(
            worker_id=1,
            incarnation=0,
            run_seed=_RUN_SEED,
            games=len(game_indices),
            shard_dir=str(directory),
        ),
        writer,
    )
    written = {g: worker.play_game(g) for g in game_indices}
    writer.close()

    reader = ShardReader(directory, schema=SCHEMA)
    assert reader.skipped == ()
    rows = list(reader)
    by_game: dict[int, list[dict[str, torch.Tensor]]] = {}
    for g in game_indices:
        gid = game_id(1, 0, g)
        by_game[g] = [row for row in rows if int(row["game_id"]) == gid]
        assert written[g] == len(by_game[g]) > 0
    return by_game


def _play(
    directory: Path,
    config: SelfPlayConfig,
    monkeypatch: pytest.MonkeyPatch,
    game_index: int = 0,
    evaluator: _ShuBoostEvaluator | None = None,
) -> list[dict[str, torch.Tensor]]:
    """Play one game at `config` and return its recorded rows."""
    return _play_games(directory, config, monkeypatch, (game_index,), evaluator)[
        game_index
    ]


def _explode_all(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the three random-opening entry points raise on contact."""

    def _explode(*args: object, **kwargs: object) -> Any:
        raise AssertionError("play_game reached the random-opening machinery")

    for name in ("random_opening_rng", "draw_random_opening", "play_random_opening"):
        monkeypatch.setattr(f"komugi.selfplay.worker.{name}", _explode)


def _plies(rows: list[dict[str, torch.Tensor]]) -> list[int]:
    return [int(row["ply"]) for row in rows]


def test_default_path_makes_no_random_opening_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At prob 0 nothing new is called and the rows are the golden bytes."""
    _explode_all(monkeypatch)
    rows = _play(tmp_path, _knobs(random_opening_prob=0.0), monkeypatch)
    assert _rows_digest(rows) == _GOLDEN_DIGEST


def test_booked_games_never_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A booked game takes the book branch and never reaches the draw."""
    sentinel = object()
    monkeypatch.setattr(
        SelfPlayWorker, "_book_entry_for", lambda self, game_index: sentinel
    )
    monkeypatch.setattr(
        SelfPlayWorker, "_replay_prefix", lambda self, state, entry: 0
    )
    _explode_all(monkeypatch)
    rows = _play(tmp_path, _knobs(random_opening_prob=0.5), monkeypatch)
    assert len(rows) > 0


def test_none_plan_game_is_byte_identical_to_prob_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A game whose plan is None plays exactly the prob-0 game."""
    knobs: dict[str, Any] = {
        "prob": 0.5,
        "uniform_share": 0.5,
        "mean_plies": 4.0,
        "max_plies": 10,
    }
    g = next(
        g
        for g in range(64)
        if recompute_random_opening(_RUN_SEED, 1, 0, g, **knobs) is None
    )
    on = _play(
        tmp_path / "on",
        _knobs(
            random_opening_prob=0.5,
            random_opening_uniform_share=0.5,
            random_opening_mean_plies=4.0,
            random_opening_max_plies=10,
        ),
        monkeypatch,
        game_index=g,
    )
    off = _play(tmp_path / "off", _knobs(), monkeypatch, game_index=g)
    assert _rows_digest(on) == _rows_digest(off)


def test_forced_uniform_prefix_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 7-ply uniform prefix: block B only, no rows, `rng` untouched."""
    real_play = random_openings.play_random_opening
    played: list[tuple[int, ...]] = []

    def _spy_play(*args: Any, **kwargs: Any) -> tuple[int, ...]:
        result = real_play(*args, **kwargs)
        played.append(result)
        return result

    monkeypatch.setattr(
        "komugi.selfplay.worker.draw_random_opening",
        lambda *a, **k: RandomOpening(kind="uniform", plies=7),
    )
    monkeypatch.setattr("komugi.selfplay.worker.play_random_opening", _spy_play)
    rows = _play(
        tmp_path, _knobs(random_opening_prob=0.5, prob_fast=0.5), monkeypatch
    )

    assert len(played) == 1
    prefix = played[0]
    assert len(prefix) == 7
    assert all(B_START <= a < C_START for a in prefix)
    assert _plies(rows) == list(range(7, 7 + len(rows)))

    fresh = GameState(_DraftedGame(), 0.2, min_placements=_THRESHOLD, is_root=True)
    for action in prefix:
        fresh.play(action, keep_root=True)
    assert np.array_equal(rows[0]["observation"].numpy(), fresh.observation())

    seeds = game_seed(_RUN_SEED, 1, 0, 0)
    draws = np.random.default_rng(seeds).random(len(rows))
    expected = [1 if x < 0.5 else 0 for x in draws]
    assert [int(row["search_mode"]) for row in rows] == expected


def test_played_fewer_than_planned_is_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A plan cut short is logged with both counts; rows start at `played`.

    The fixture's 40-ply cap would end the game inside a 60-ply uniform
    prefix (4 opening plies + 36 prefix plies is terminal, which play_game
    refuses as a zero-row game), so this node alone lifts the cap: the prefix
    then stops on its own rule (block B empty or draft over), not the cap.
    """
    monkeypatch.setattr(_DraftedGame, "max_turns", staticmethod(lambda: 200))
    monkeypatch.setattr(
        "komugi.selfplay.worker.draw_random_opening",
        lambda *a, **k: RandomOpening(kind="uniform", plies=60),
    )
    with caplog.at_level(logging.WARNING):
        rows = _play(tmp_path, _knobs(random_opening_prob=0.5), monkeypatch)
    played = min(_plies(rows))
    assert played < 60
    needle = f"kind=uniform planned=60 played={played}"
    matching = [r for r in caplog.records if needle in r.getMessage()]
    assert len(matching) == 1
    assert matching[0].levelno == logging.WARNING


def test_policy_prefix_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A policy prefix: the draw's own generator, the temperature, raw logits.

    The worker's network is a local stub with one observation-dependent lane
    (``+obs.sum()`` on each row's smallest legal id), so logits computed from
    any observation but the one handed to ``policy_logits`` fail the check.
    """

    class _ObsLaneEvaluator(_ShuBoostEvaluator):
        """`_ShuBoostEvaluator` plus ``obs.sum()`` on the smallest legal id."""

        def evaluate(
            self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
        ) -> NetEval:
            base = super().evaluate(obs, legal)
            logits = np.array(base.policy_logits, dtype=np.float32)
            for row in range(int(obs.shape[0])):
                lane = int(np.flatnonzero(legal[row])[0])
                logits[row, lane] += np.float32(obs[row].sum())
            return NetEval(
                policy_logits=logits, wdl=base.wdl, moves_left=base.moves_left
            )

    real_play = random_openings.play_random_opening
    reference = _ObsLaneEvaluator(num_actions())
    seen: dict[str, Any] = {"calls": 0}

    def _spy_draw(rng: np.random.Generator, **kwargs: Any) -> RandomOpening:
        seen["draw_rng"] = rng
        return RandomOpening(kind="policy", plies=5)

    def _spy_play(
        state: GameState,
        plan: RandomOpening,
        rng: np.random.Generator,
        *,
        policy_logits: Any,
        temperature: float,
    ) -> tuple[int, ...]:
        seen["play_rng"] = rng
        seen["temperature"] = temperature

        def _counted(
            obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
        ) -> Any:
            seen["calls"] += 1
            answer = policy_logits(obs, legal)
            assert answer.shape == (num_actions(),)
            assert answer.dtype == np.float32
            own = reference.evaluate(obs[None], legal[None]).policy_logits
            assert np.array_equal(answer, np.asarray(own).reshape(-1))
            return answer

        result = real_play(
            state, plan, rng, policy_logits=_counted, temperature=temperature
        )
        seen["prefix"] = result
        return result

    monkeypatch.setattr("komugi.selfplay.worker.draw_random_opening", _spy_draw)
    monkeypatch.setattr("komugi.selfplay.worker.play_random_opening", _spy_play)
    rows = _play(
        tmp_path,
        _knobs(random_opening_prob=0.5, random_opening_temperature=2.0),
        monkeypatch,
        evaluator=_ObsLaneEvaluator(num_actions()),
    )
    assert seen["temperature"] == 2.0
    assert seen["play_rng"] is seen["draw_rng"]
    assert seen["calls"] == len(seen["prefix"]) == 5
    assert int(rows[0]["ply"]) == 5


def test_logged_plans_match_recompute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Every census line is the offline recompute's plan; None plans log nothing."""
    knobs: dict[str, Any] = {
        "prob": 0.5,
        "uniform_share": 0.5,
        "mean_plies": 4.0,
        "max_plies": 10,
    }
    games = tuple(range(12))
    plans = {g: recompute_random_opening(_RUN_SEED, 1, 0, g, **knobs) for g in games}
    assert any(p is None for p in plans.values())
    assert any(p is not None for p in plans.values())

    config = _knobs(
        random_opening_prob=0.5,
        random_opening_uniform_share=0.5,
        random_opening_mean_plies=4.0,
        random_opening_max_plies=10,
        random_opening_temperature=2.0,
    )
    with caplog.at_level(logging.WARNING):
        by_game = _play_games(tmp_path, config, monkeypatch, games)

    lines: dict[int, list[tuple[str, int, int]]] = {}
    for record in caplog.records:
        match = _LOG_RE.search(record.getMessage())
        if match is not None:
            assert record.levelno == logging.WARNING
            lines.setdefault(int(match.group(1)), []).append(
                (match.group(2), int(match.group(3)), int(match.group(4)))
            )
    for g in games:
        plan = plans[g]
        min_ply = min(_plies(by_game[g]))
        if plan is None:
            assert g not in lines
            assert min_ply == 0
        else:
            assert lines[g] == [(plan.kind, plan.plies, min_ply)]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("random_opening_prob", -0.1),
        ("random_opening_prob", 0.51),
        ("random_opening_prob", float("nan")),
        ("random_opening_uniform_share", -0.1),
        ("random_opening_uniform_share", 1.1),
        ("random_opening_mean_plies", 0.5),
        ("random_opening_mean_plies", 51.0),
        ("random_opening_max_plies", 0),
        ("random_opening_max_plies", 61),
        ("random_opening_max_plies", True),
        ("random_opening_max_plies", 2.5),
        ("random_opening_temperature", 0.0),
        ("random_opening_temperature", 10.1),
        ("random_opening_temperature", float("inf")),
    ],
)
def test_random_opening_config_validation(field: str, value: object) -> None:
    """Each bound raises naming its field; defaults and inert sub-knobs construct."""
    with pytest.raises(ValueError, match=field):
        _knobs(**{field: value})
    default = _config(_THRESHOLD)
    assert tuple(getattr(default, n) for n in _FIVE_NAMES) == _FIVE_DEFAULTS
    inert = _knobs(
        random_opening_prob=0.0,
        random_opening_uniform_share=1.0,
        random_opening_mean_plies=50.0,
        random_opening_max_plies=60,
        random_opening_temperature=10.0,
    )
    assert inert.random_opening_prob == 0.0


def test_pickle_arms_carry_random_opening_knobs() -> None:
    """40 fields round-trip; every legacy arm restores the five defaults."""
    source = _knobs(
        random_opening_prob=0.3,
        random_opening_uniform_share=0.25,
        random_opening_mean_plies=5.0,
        random_opening_max_plies=12,
        random_opening_temperature=2.5,
    )
    payload = _config_getstate(source)
    assert len(payload) == 45
    restored = SelfPlayConfig.__new__(SelfPlayConfig)
    restored.__setstate__(payload)
    assert restored == source

    for n in (29, 28, 27, 25, 21, 19):
        legacy = SelfPlayConfig.__new__(SelfPlayConfig)
        legacy.__setstate__(payload[:n])
        assert tuple(getattr(legacy, f) for f in _FIVE_NAMES) == _FIVE_DEFAULTS
        assert legacy == _config(_THRESHOLD), f"length {n}"

    bad = SelfPlayConfig.__new__(SelfPlayConfig)
    with pytest.raises(
        ValueError,
        match=r"expects 45 field values \(or the legacy 42, 41, 40, 39, 34, 29, 28, 27, "
        r"25, 21 or 19\), got 26",
    ):
        bad.__setstate__(payload[:26])
