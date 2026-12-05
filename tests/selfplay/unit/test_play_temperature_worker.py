"""Played-move temperature in the self-play worker (KOM-1312).

Off: nothing new is called. On: ``k`` counts from the draft end through every
prefix kind; ``action`` is the tempered move, ``policy_target``/``rng``/move
seeds the search's. Harness COPIED from ``test_random_opening_worker.py``;
GUNGI_MODE is never set (``_DraftedGame._START_MODE``).
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.config import SelfPlayConfig
from komugi.engine.action_encoding import SHU_BLOCK
from komugi.engine.game import Game
from komugi.search.gumbel import GumbelConfig, GumbelSearch, SearchResult
from komugi.selfplay import play_temperature, random_openings
from komugi.selfplay.adapter import GameState
from komugi.selfplay.book import BookEntry
from komugi.selfplay.inference import NetEval
from komugi.selfplay.play_temperature import TemperatureSchedule
from komugi.selfplay.random_openings import RandomOpening
from komugi.selfplay.records import SCHEMA, game_seed, move_seed, num_actions
from komugi.selfplay.seed_openings import SeedChoice, SeedEntry
from komugi.selfplay.worker import (
    SelfPlayWorker,
    WorkerConfig,
    _played_move_temperature,
    game_id,
)
from komugi.train.shards import ShardReader, ShardWriter

_W = "komugi.selfplay.worker."
_MP = pytest.MonkeyPatch
_Rows = list[dict[str, torch.Tensor]]
_Calls = list[tuple[tuple[Any, ...], Any]]

_C_START: Final[int] = SHU_BLOCK[0]  # block C: "arata + draft-finish"
_THRESHOLD: Final[int] = 10
_OPENING_PLACEMENTS: Final[int] = 2  # placements a side before the first ply
_CAP: Final[int] = 40
_LIFTED_CAP: Final[int] = 80  # schedule-on nodes: draft, opening and late fit
_RUN_SEED: Final[int] = 20260910

# sha256 of the masked fixture's rows (copied from test_min_placements_worker).
_GOLDEN_DIGEST: Final[str] = (
    "fc901c24a8504b6215e32dad8fde7e06b0d1e9a37651882299d701822cd2b1f3"
)

_ON: Final[dict[str, Any]] = dict(
    proof_mode="interval_v1", play_temp_draft=1.5, play_temp_opening=1.0,
    play_temp_opening_plies=4, play_temp_halflife=0,
)  # fmt: skip

_FOUR_NAMES: Final[tuple[str, ...]] = (
    "choose_played_action", "is_proven_win", "play_temperature_rng", "temperature_at"
)  # fmt: skip


class _DraftedGame(Game):
    """Advanced mode, two placements a side already made, a short turn cap."""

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

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        """Return one boosted evaluation per row of `obs`."""
        rows = int(obs.shape[0])
        logits = np.zeros((rows, self.actions), dtype=np.float32)
        logits[:, _C_START:] = self._BIAS
        return NetEval(
            policy_logits=logits,
            wdl=np.tile(np.asarray((0.4, 0.2, 0.4), dtype=np.float32), (rows, 1)),
            moves_left=np.zeros(rows, dtype=np.float32),
        )


def _knobs(**overrides: Any) -> SelfPlayConfig:
    """The two-simulation fixture config with `overrides` applied."""
    base = SelfPlayConfig(
        workers=1, process_batch_size=1, gumbel_m_full=2, gumbel_n_full=2,
        gumbel_m_fast=2, gumbel_n_fast=2, prob_fast=0.0, draw_score=0.2,
        min_placements=_THRESHOLD,
    )  # fmt: skip
    return dataclasses.replace(base, **overrides)


def _on(**overrides: Any) -> SelfPlayConfig:
    """The fixture config under ``_ON``, with `overrides` on top."""
    return _knobs(**{**_ON, **overrides})


def _rows_digest(rows: _Rows) -> str:
    """Return a sha256 over `rows`: row order, sorted keys, key then bytes."""
    digest = hashlib.sha256()
    for row in rows:
        for key in sorted(row):
            digest.update(key.encode("utf-8"))
            digest.update(row[key].contiguous().numpy().tobytes())
    return digest.hexdigest()


def _worker(
    directory: Path, config: SelfPlayConfig, games: int, writer: ShardWriter
) -> SelfPlayWorker:
    identity = WorkerConfig(
        worker_id=1, incarnation=0, run_seed=_RUN_SEED, games=games,
        shard_dir=str(directory),
    )  # fmt: skip
    return SelfPlayWorker(_ShuBoostEvaluator(num_actions()), config, identity, writer)


def _play_games(
    directory: Path, config: SelfPlayConfig, mp: _MP, games: tuple[int, ...]
) -> tuple[dict[int, _Rows], SelfPlayWorker]:
    """Play `games` on ONE worker; return rows by game index and the worker."""
    mp.setattr(_W + "Game", _DraftedGame)
    writer = ShardWriter(directory, SCHEMA)
    worker = _worker(directory, config, len(games), writer)
    written = {g: worker.play_game(g) for g in games}
    writer.close()

    reader = ShardReader(directory, schema=SCHEMA)
    assert reader.skipped == ()
    rows = list(reader)
    by_game: dict[int, _Rows] = {}
    for g in games:
        gid = game_id(1, 0, g)
        by_game[g] = [row for row in rows if int(row["game_id"]) == gid]
        assert written[g] == len(by_game[g]) > 0
    return by_game, worker


def _play(directory: Path, config: SelfPlayConfig, mp: _MP) -> _Rows:
    """Play game 0 at `config` and return its recorded rows."""
    return _play_games(directory, config, mp, (0,))[0][0]


def _lift_cap(mp: _MP) -> None:
    mp.setattr(_DraftedGame, "max_turns", staticmethod(lambda: _LIFTED_CAP))


def _explode(mp: _MP, names: tuple[str, ...]) -> None:
    """Make each of the worker module's `names` raise on contact."""

    def _raise(*args: object, **kwargs: object) -> Any:
        raise AssertionError("play_game reached a stubbed-out function")

    for name in names:
        mp.setattr(_W + name, _raise)


def _spy(mp: _MP, name: str, real: Any) -> _Calls:
    """Replace worker.`name` by a wrapper of `real` recording (args, return)."""
    calls: _Calls = []

    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        ret = real(*args, **kwargs)
        calls.append((args, ret))
        return ret

    mp.setattr(_W + name, _wrapper)
    return calls


def _spy_choose(mp: _MP) -> _Calls:
    """args = (target, visits, searched, temperature, rng); return = played."""
    return _spy(mp, "choose_played_action", play_temperature.choose_played_action)


def _spy_rng(mp: _MP) -> _Calls:
    """args = (run_seed, worker_id, incarnation, game_index); return = generator."""
    return _spy(mp, "play_temperature_rng", play_temperature.play_temperature_rng)


def _untouched(gen: np.random.Generator) -> bool:
    """True iff game 0's temperature stream `gen` has never been drawn from."""
    fresh = play_temperature.play_temperature_rng(_RUN_SEED, 1, 0, 0)
    return bool(gen.bit_generator.state == fresh.bit_generator.state)


def _actions(rows: _Rows, key: str = "action") -> list[int]:
    return [int(row[key]) for row in rows]


def _temps(calls: _Calls) -> list[float]:
    return [float(args[3]) for args, _ in calls]


def _replay(actions: list[int]) -> tuple[int | None, list[tuple[int, bool, bool]]]:
    """Replay on a fresh game: (draft end ply, per ply (mover, W drafts, B drafts))."""
    game = _DraftedGame()
    end: int | None = None
    states: list[tuple[int, bool, bool]] = []
    for i, action in enumerate([*actions, None]):
        if end is None and not (game.in_draft(0) or game.in_draft(1)):
            end = i
        if action is not None:
            states.append((int(game.player), game.in_draft(0), game.in_draft(1)))
            game.play_action(int(action))
    return end, states


def _draft_end(actions: list[int]) -> int | None:
    return _replay(actions)[0]


def _expected(actions: list[int], first: int, schedule: SelfPlayConfig) -> list[float]:
    """Per ply >= `first`: drafting -> draft; k < plies -> opening; else 0.0."""
    assert schedule.play_temp_halflife == 0
    end, states = _replay(actions)
    out: list[float] = []
    for i, (mover, white, black) in enumerate(states[first:], start=first):
        if black if mover else white:
            out.append(schedule.play_temp_draft)
        else:
            assert end is not None and i >= end
            opening = i - end < schedule.play_temp_opening_plies
            out.append(schedule.play_temp_opening if opening else 0.0)
    return out


def _reference(directory: Path, mp: _MP) -> list[int]:
    """The schedule-off game's action column (cap lifted)."""
    _lift_cap(mp)
    return _actions(_play(directory, _knobs(), mp))


def _stub_seed(mp: _MP, actions: list[int], cut: int) -> None:
    """One seed entry of `actions`, and every game seeded at `cut`."""
    entry = SeedEntry("seed-0", tuple(actions), cut, cut, 0, 0, 1, "test")
    mp.setattr(_W + "load_seed_openings", lambda p: ((entry,), "0" * 64))
    choice = SeedChoice(True, 0, cut)
    mp.setattr(SelfPlayWorker, "_seed_choice_for", lambda s, g: choice)


def _book_entry(a: list[int]) -> BookEntry:
    n = len(a)
    return BookEntry(
        "gen0001-000000-cafebabe", tuple(a), n, 0, 1, n - 1, True, 16, False,
        0.0, 0.5, 1.0, 2.0, 0.75,
    )  # fmt: skip


def test_default_path_makes_no_play_temperature_call(
    tmp_path: Path, monkeypatch: _MP
) -> None:
    """At the default knobs nothing new is called; the rows are golden."""
    _explode(monkeypatch, _FOUR_NAMES)
    assert _rows_digest(_play(tmp_path, _knobs(), monkeypatch)) == _GOLDEN_DIGEST


def test_an_off_schedule_with_nonzero_knobs_never_draws(
    tmp_path: Path, monkeypatch: _MP
) -> None:
    """opening_plies 0 is off whatever the other knobs say: golden, no schedule."""
    _explode(monkeypatch, _FOUR_NAMES)
    config = _knobs(
        proof_mode="off", play_temp_opening=1.0, play_temp_opening_plies=0,
        play_temp_halflife=3, play_temp_floor=0.5,
    )  # fmt: skip
    by_game, worker = _play_games(tmp_path, config, monkeypatch, (0,))
    assert _rows_digest(by_game[0]) == _GOLDEN_DIGEST
    assert worker._play_temperature is None


def test_the_worker_holds_the_configured_schedule(tmp_path: Path) -> None:
    """The five knobs become one TemperatureSchedule, in order."""
    config = _on(play_temp_halflife=2, play_temp_floor=0.25)
    worker = _worker(tmp_path, config, 1, ShardWriter(tmp_path, SCHEMA))
    assert worker._play_temperature == TemperatureSchedule(1.5, 1.0, 4, 2, 0.25)


def test_played_move_temperature_rule() -> None:
    """Drafting -> draft; k = ply - draft_end; a missing draft end asserts."""
    schedule = TemperatureSchedule(1.5, 1.0, 4, 0, 0.0)

    def rule(mover_in_draft: bool, ply: int, end: int | None) -> float:
        return _played_move_temperature(
            schedule, mover_in_draft=mover_in_draft, ply=ply, draft_end_ply=end
        )

    assert rule(True, 7, None) == 1.5
    with pytest.raises(AssertionError):
        rule(False, 9, None)
    assert rule(False, 18, 18) == 1.0
    assert rule(False, 21, 18) == 1.0
    assert rule(False, 22, 18) == 0.0


def test_temperatures_follow_the_draft_end_on_a_ply0_game(
    tmp_path: Path, monkeypatch: _MP
) -> None:
    """Draft, opening and late temperatures land where the draft end says."""
    _lift_cap(monkeypatch)
    monkeypatch.setattr(_W + "draft_thresholds", lambda *a: (10, 14))
    calls = _spy_choose(monkeypatch)
    config = _on(min_placements_max=14)
    rows = _play(tmp_path, config, monkeypatch)
    actions = _actions(rows)
    temps = _temps(calls)
    assert len(temps) == len(rows)
    assert temps == _expected(actions, 0, config)
    assert {1.5, 1.0, 0.0} <= set(temps)

    # Black alone drafting after White's finish: consecutive Black rows, hot.
    end, states = _replay(actions)
    black_only = [i for i, (p, w, b) in enumerate(states) if p == 1 and b and not w]
    assert len(black_only) >= 2
    assert black_only == list(range(black_only[0], black_only[-1] + 1))
    assert all(int(rows[i]["to_play"]) == 1 and temps[i] == 1.5 for i in black_only)
    assert end is not None and end == black_only[-1] + 1
    assert int(rows[end]["to_play"]) == 0
    assert temps[end] == 1.0


def test_a_tempered_move_is_played_and_recorded_with_the_searchs_target(
    tmp_path: Path, monkeypatch: _MP
) -> None:
    """`action` is the tempered move; target, `rng` and move seeds are the search's."""
    _lift_cap(monkeypatch)
    calls = _spy_choose(monkeypatch)
    searches: list[tuple[int, SearchResult]] = []

    class _Recording(GumbelSearch):
        def __init__(self, evaluator: Any, config: GumbelConfig, **kw: Any) -> None:
            super().__init__(evaluator, config, **kw)
            self._recorded_seed = config.seed

        def search(self, state: Any) -> SearchResult:
            result = super().search(state)
            searches.append((self._recorded_seed, result))
            return result

    monkeypatch.setattr(_W + "GumbelSearch", _Recording)
    config = _on(
        play_temp_draft=2.0, play_temp_opening=2.0, play_temp_opening_plies=10,
        prob_fast=0.5,
    )  # fmt: skip
    rows = _play(tmp_path, config, monkeypatch)
    seeds = game_seed(_RUN_SEED, 1, 0, 0)
    assert len(searches) == len(calls) == len(rows)
    for (seed, _), ply in zip(searches, _actions(rows, "ply"), strict=True):
        assert seed == move_seed(seeds, ply)
    draws = np.random.default_rng(seeds).random(len(rows))
    assert [int(r["search_mode"]) for r in rows] == [int(x < 0.5) for x in draws]
    for row, (_, result), (args, ret) in zip(rows, searches, calls, strict=True):
        assert np.array_equal(row["policy_target"].numpy(), result.policy_target)
        assert int(row["action"]) == ret
        assert args[2] == int(result.action)
    assert any(ret != int(r.action) for (_, r), (_, ret) in zip(searches, calls))

    fresh = GameState(_DraftedGame(), 0.2, min_placements=_THRESHOLD, is_root=True)
    for row in rows:
        assert np.array_equal(row["observation"].numpy(), fresh.observation())
        fresh.play(int(row["action"]), keep_root=True)


def test_a_proven_win_is_never_tempered(tmp_path: Path, monkeypatch: _MP) -> None:
    """proven_win short-circuits every draw: the zero-knob game, stream untouched."""
    _lift_cap(monkeypatch)
    # interval_v1 with all five knobs at zero (halflife and floor already are).
    zero = _on(play_temp_draft=0.0, play_temp_opening=0.0, play_temp_opening_plies=0)
    assert zero.play_temp_halflife == 0 and zero.play_temp_floor == 0.0
    off = _play(tmp_path / "off", zero, monkeypatch)

    # Non-vacuity: unstubbed, the same game draws at least once.
    with monkeypatch.context() as m:
        free_rngs = _spy_rng(m)
        _play(tmp_path / "free", _on(), m)
        assert not _untouched(free_rngs[0][1])

    proven_args: list[Any] = []

    def _proven(result: Any) -> bool:
        proven_args.append(result)
        return True

    monkeypatch.setattr(_W + "is_proven_win", _proven)
    rngs = _spy_rng(monkeypatch)
    rows = _play(tmp_path / "proven", _on(), monkeypatch)
    assert _rows_digest(rows) == _rows_digest(off)
    assert _untouched(rngs[0][1])
    assert len(proven_args) == len(rows)
    assert all(isinstance(a, SearchResult) for a in proven_args)


def test_one_stream_per_game(tmp_path: Path, monkeypatch: _MP) -> None:
    """Each game draws from its own play_temperature_rng generator."""
    _lift_cap(monkeypatch)
    rngs = _spy_rng(monkeypatch)
    calls = _spy_choose(monkeypatch)
    by_game, _ = _play_games(tmp_path, _on(), monkeypatch, (0, 3))
    assert [args for args, _ in rngs] == [(_RUN_SEED, 1, 0, 0), (_RUN_SEED, 1, 0, 3)]
    n0 = len(by_game[0])
    assert len(calls) == n0 + len(by_game[3])
    assert all(args[4] is rngs[0][1] for args, _ in calls[:n0])
    assert all(args[4] is rngs[1][1] for args, _ in calls[n0:])


def test_k_counts_through_a_book_prefix(tmp_path: Path, monkeypatch: _MP) -> None:
    """A book prefix's plies count toward the draft end and k."""
    ref = _reference(tmp_path / "ref", monkeypatch)
    end = _draft_end(ref)
    assert end is not None and end + 2 < len(ref)
    config = _on()
    for length in (6, end + 2):
        prefix = ref[:length]
        entry = _book_entry(prefix)
        with monkeypatch.context() as m:
            m.setattr(SelfPlayWorker, "_book_entry_for", lambda s, g, e=entry: e)
            calls = _spy_choose(m)
            rows = _play(tmp_path / f"book{length}", config, m)
        assert min(_actions(rows, "ply")) == length
        temps = _temps(calls)
        assert temps == _expected(prefix + _actions(rows), length, config)
        if length == end + 2:
            assert temps[0] == 1.0
            assert temps[2] == 0.0


def test_a_seeded_game_past_its_draft_makes_no_draw(
    tmp_path: Path, monkeypatch: _MP
) -> None:
    """A seed cut past the opening window never draws; one inside it does."""
    ref = _reference(tmp_path / "ref", monkeypatch)
    end = _draft_end(ref)
    assert end is not None and end + 12 < len(ref)
    config = _on(
        play_temp_draft=0.0, play_temp_opening=1.0, play_temp_opening_plies=10,
        seed_openings_path="seeds.json", seed_openings_prob=0.5,
    )  # fmt: skip
    for cut in (end + 12, end + 3):
        with monkeypatch.context() as m:
            _stub_seed(m, ref, cut)
            rngs = _spy_rng(m)
            calls = _spy_choose(m)
            rows = _play(tmp_path / f"seed{cut}", config, m)
        temps = _temps(calls)
        assert min(_actions(rows, "ply")) == cut
        if cut == end + 12:
            assert _untouched(rngs[0][1])
            assert len(temps) == len(rows)
            assert all(t == 0.0 for t in temps)
        else:
            assert temps == _expected(ref[:cut] + _actions(rows), cut, config)
            assert temps[:7] == [1.0] * 7


@pytest.mark.parametrize(("kind", "plies"), [("uniform", 7), ("policy", 60)])
def test_k_counts_through_a_random_prefix(
    tmp_path: Path, monkeypatch: _MP, kind: Literal["uniform", "policy"], plies: int
) -> None:
    """A random-opening prefix's plies count toward the draft end and k."""
    _lift_cap(monkeypatch)
    plan = RandomOpening(kind=kind, plies=plies)
    monkeypatch.setattr(_W + "draw_random_opening", lambda *a, **k: plan)
    real_play = random_openings.play_random_opening
    played = _spy(monkeypatch, "play_random_opening", real_play)
    calls = _spy_choose(monkeypatch)
    config = _on(random_opening_prob=0.5)
    rows = _play(tmp_path, config, monkeypatch)
    assert len(played) == 1
    prefix = list(played[0][1])
    assert min(_actions(rows, "ply")) == len(prefix)
    temps = _temps(calls)
    assert temps == _expected(prefix + _actions(rows), len(prefix), config)
    if kind == "policy":
        assert _draft_end(prefix) is not None
        assert temps[0] == 1.0


def test_seeded_games_never_draw_a_random_opening(
    tmp_path: Path, monkeypatch: _MP
) -> None:
    """A seeded game at random_opening_prob 0.5 never reaches the draw."""
    ref = _reference(tmp_path / "ref", monkeypatch)
    names = ("random_opening_rng", "draw_random_opening", "play_random_opening")
    _explode(monkeypatch, names)
    _stub_seed(monkeypatch, ref, 6)
    config = _knobs(
        seed_openings_path="seeds.json", seed_openings_prob=0.5,
        random_opening_prob=0.5,
    )  # fmt: skip
    rows = _play(tmp_path / "seeded", config, monkeypatch)
    assert min(_actions(rows, "ply")) == 6
