"""Early draft finishes through the self-play worker (KOM-1323, KOM-1322 b).

:mod:`komugi.selfplay.early_finish` is pure machinery; these nodes pin how
:meth:`SelfPlayWorker.play_game` wires it:

* at ``early_finish_prob == 0`` (the default) no early-finish function is
  called and the rows are the golden bytes of ``test_min_placements_worker``;
* seeded, booked and policy-prefix games never draw; a uniform-prefix game
  does and composes; a game whose plan is None is byte identical to prob 0;
* at the trigger root the played move becomes the block-C twin (kind "own")
  or a uniformly drawn engine-legal block-C id (kind "uniform"), the row keeps
  the search's target, and an illegal scripted finish raises;
* one WARNING census line per planned game, matching the offline recompute.

The harness (``_DraftedGame``, ``_ShuBoostEvaluator``, the golden digest, the
seed stub) is a COPY of ``test_random_opening_worker`` /
``test_play_temperature_worker``, not an import of a test module. GUNGI_MODE
is never set: the advanced draft comes from ``_DraftedGame._START_MODE``. In
this fixture (two placements a side, White to move at ply 0) a plan
``(c, k)`` fires at ply ``s = 2 * max(0, k - 2) + c``.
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

from komugi.config import SelfPlayConfig
from komugi.engine.action_encoding import ACTION_SIZE, C_START, SHU_BLOCK
from komugi.engine.game import Game, draft_placements
from komugi.selfplay import play_temperature, random_openings
from komugi.selfplay.adapter import GameState
from komugi.selfplay.early_finish import (
    EarlyFinish,
    early_finish_rng,
    finish_action,
    recompute_early_finish,
    uniform_finish_action,
)
from komugi.selfplay.inference import NetEval
from komugi.selfplay.random_openings import RandomOpening
from komugi.selfplay.records import SCHEMA, game_seed, num_actions
from komugi.selfplay.seed_openings import SeedChoice, SeedEntry
from komugi.selfplay.worker import SelfPlayWorker, WorkerConfig, game_id
from komugi.train.shards import ShardReader, ShardWriter

_Rows = list[dict[str, torch.Tensor]]
_W: Final[str] = "komugi.selfplay.worker."
_C_START: Final[int] = SHU_BLOCK[0]
_THRESHOLD: Final[int] = 10
_OPENING_PLACEMENTS: Final[int] = 2
_CAP: Final[int] = 40
_LIFTED_CAP: Final[int] = 80
_RUN_SEED: Final[int] = 20260910

_GOLDEN_DIGEST: Final[str] = (
    "fc901c24a8504b6215e32dad8fde7e06b0d1e9a37651882299d701822cd2b1f3"
)
"""sha256 of the masked fixture's rows (copied from test_min_placements_worker)."""

_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"early finish worker=1 incarnation=0 game_index=(\d+) run_seed=(\d+) "
    r"colour=([wb]) k=(\d+) kind=(\w+) army=(-?\d+) fired=(\d) ply=(-?\d+)$"
)
"""The UB6 census line."""

_END_TARGETS: Final[frozenset[str]] = frozenset(
    {"wdl_target", "mlh_target", "final_control", "termination",
     "short_term_value", "draft_outcome"}
)  # fmt: skip

_FOUR: Final[tuple[str, ...]] = (
    "early_finish_rng", "draw_early_finish", "should_finish", "finish_action"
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


def _config(min_placements: int) -> SelfPlayConfig:
    """The two-simulation fixture config of ``test_min_placements_worker``."""
    return SelfPlayConfig(
        workers=1, process_batch_size=1, gumbel_m_full=2, gumbel_n_full=2,
        gumbel_m_fast=2, gumbel_n_fast=2, prob_fast=0.0, draw_score=0.2,
        min_placements=min_placements,
    )  # fmt: skip


def _knobs(**overrides: Any) -> SelfPlayConfig:
    """The fixture config with `overrides` applied by ``dataclasses.replace``."""
    return dataclasses.replace(_config(_THRESHOLD), **overrides)


def _rows_digest(rows: _Rows) -> str:
    """Return a sha256 over `rows`: row order, sorted keys, key then bytes."""
    digest = hashlib.sha256()
    for row in rows:
        for key in sorted(row):
            digest.update(key.encode("utf-8"))
            digest.update(row[key].contiguous().numpy().tobytes())
    return digest.hexdigest()


def _play_games(
    directory: Path, config: SelfPlayConfig, mp: pytest.MonkeyPatch,
    game_indices: tuple[int, ...],
) -> dict[int, _Rows]:  # fmt: skip
    """Play `game_indices` on ONE worker; return each game's rows by index."""
    mp.setattr(_W + "Game", _DraftedGame)
    writer = ShardWriter(directory, SCHEMA)
    worker = SelfPlayWorker(
        _ShuBoostEvaluator(num_actions()),
        config,
        WorkerConfig(
            worker_id=1, incarnation=0, run_seed=_RUN_SEED,
            games=len(game_indices), shard_dir=str(directory),
        ),  # fmt: skip
        writer,
    )
    written = {g: worker.play_game(g) for g in game_indices}
    writer.close()
    reader = ShardReader(directory, schema=SCHEMA)
    assert reader.skipped == ()
    rows = list(reader)
    by_game: dict[int, _Rows] = {}
    for g in game_indices:
        gid = game_id(1, 0, g)
        by_game[g] = [row for row in rows if int(row["game_id"]) == gid]
        assert written[g] == len(by_game[g]) > 0
    return by_game


def _play(
    directory: Path, config: SelfPlayConfig, mp: pytest.MonkeyPatch, g: int = 0
) -> _Rows:
    """Play one game at `config` and return its recorded rows."""
    return _play_games(directory, config, mp, (g,))[g]


def _lift_cap(mp: pytest.MonkeyPatch) -> None:
    mp.setattr(_DraftedGame, "max_turns", staticmethod(lambda: _LIFTED_CAP))


def _reference(directory: Path, mp: pytest.MonkeyPatch) -> list[int]:
    """The default game's action column (cap lifted)."""
    _lift_cap(mp)
    return _actions(_play(directory, _knobs(), mp))


def _stub_seed(mp: pytest.MonkeyPatch, actions: list[int], cut: int) -> None:
    """One seed entry of `actions`, and every game seeded at `cut`."""
    entry = SeedEntry("seed-0", tuple(actions), cut, cut, 0, 0, 1, "test")
    mp.setattr(_W + "load_seed_openings", lambda p: ((entry,), "0" * 64))
    choice = SeedChoice(True, 0, cut)
    mp.setattr(SelfPlayWorker, "_seed_choice_for", lambda s, g: choice)


def _explode(mp: pytest.MonkeyPatch, names: tuple[str, ...]) -> None:
    """Make each of the worker module's `names` raise on contact."""

    def _raise(*args: object, **kwargs: object) -> Any:
        raise AssertionError("play_game reached the early-finish machinery")

    for name in names:
        mp.setattr(_W + name, _raise)


def _force(mp: pytest.MonkeyPatch, plan: EarlyFinish | None) -> None:
    mp.setattr(_W + "draw_early_finish", lambda *a, **k: plan)


def _actions(rows: _Rows, key: str = "action") -> list[int]:
    return [int(row[key]) for row in rows]


def _lines(caplog: pytest.LogCaptureFixture) -> list[tuple[str, ...]]:
    """Every census line as its eight groups; asserts WARNING level."""
    out: list[tuple[str, ...]] = []
    for record in caplog.records:
        match = _LINE_RE.search(record.getMessage())
        if match is not None:
            assert record.levelno == logging.WARNING
            out.append(match.groups())
    return out


def _line(g: int, colour: int, k: int, kind: str, army: int, ply: int) -> tuple[str, ...]:
    fired = "0" if ply < 0 else "1"
    return (
        str(g), str(_RUN_SEED), "wb"[colour], str(k), kind, str(army), fired, str(ply)
    )  # fmt: skip


def _s(colour: int, k: int) -> int:
    return 2 * max(0, k - 2) + colour


def _fresh() -> GameState:
    return GameState(_DraftedGame(), 0.2, min_placements=_THRESHOLD, is_root=True)


def _engine_mask(state: GameState) -> npt.NDArray[np.bool_]:
    return np.asarray(state.game.valid_moves(), dtype=np.bool_)


def test_default_path_makes_no_early_finish_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At prob 0 nothing new is called and the rows are the golden bytes."""
    _explode(monkeypatch, (*_FOUR, "uniform_finish_action"))
    rows = _play(tmp_path, _knobs(early_finish_prob=0.0), monkeypatch)
    assert _rows_digest(rows) == _GOLDEN_DIGEST


def test_prefixed_games_never_draw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Booked, policy-prefix and seeded games never reach the early draw."""
    with monkeypatch.context() as m:
        sentinel = object()
        m.setattr(SelfPlayWorker, "_book_entry_for", lambda s, g: sentinel)
        m.setattr(SelfPlayWorker, "_replay_prefix", lambda s, st, e: 0)
        _explode(m, _FOUR)
        assert _play(tmp_path / "book", _knobs(early_finish_prob=0.25), m)

    with monkeypatch.context() as m:
        m.setattr(
            _W + "draw_random_opening", lambda *a, **k: RandomOpening("policy", 3)
        )
        _explode(m, _FOUR)
        config = _knobs(early_finish_prob=0.25, random_opening_prob=0.5)
        rows = _play(tmp_path / "random", config, m)
        assert min(_actions(rows, "ply")) == 3

    with monkeypatch.context() as m:
        ref = _reference(tmp_path / "ref", m)
        _explode(m, _FOUR)
        _stub_seed(m, ref, 6)
        config = _knobs(
            early_finish_prob=0.25, seed_openings_path="seeds.json",
            seed_openings_prob=0.5,
        )  # fmt: skip
        rows = _play(tmp_path / "seeded", config, m)
        assert min(_actions(rows, "ply")) == 6


def test_none_plan_game_is_byte_identical_to_prob_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A game whose plan is None plays exactly the prob-0 game."""
    g = next(
        g for g in range(64)
        if recompute_early_finish(_RUN_SEED, 1, 0, g, prob=0.25) is None
    )  # fmt: skip
    on = _play(tmp_path / "on", _knobs(early_finish_prob=0.25), monkeypatch, g)
    off = _play(tmp_path / "off", _knobs(), monkeypatch, g)
    assert _rows_digest(on) == _rows_digest(off)


@pytest.mark.parametrize(("colour", "k"), [(0, 3), (1, 3), (0, 5), (1, 1)])
def test_scripted_finish_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture, colour: int, k: int,
) -> None:  # fmt: skip
    """Rows before s are the reference's; row s is the twin with the search's target."""
    s = _s(colour, k)
    ref = _play(tmp_path / "ref", _knobs(), monkeypatch)
    _force(monkeypatch, EarlyFinish(colour, k))
    with caplog.at_level(logging.WARNING):
        rows = _play(tmp_path / "on", _knobs(early_finish_prob=0.25), monkeypatch)

    assert len(ref) > s and len(rows) > s
    for got, want in zip(rows[:s], ref[:s], strict=True):
        assert set(got) == set(want)
        for key in set(got) - _END_TARGETS:
            assert torch.equal(got[key], want[key]), key
    same = ("observation", "policy_target", "policy_kl", "root_value",
            "search_mode", "to_play", "ply", "sims_used")  # fmt: skip
    for key in same:
        assert torch.equal(rows[s][key], ref[s][key]), key
    action = int(rows[s]["action"])
    assert action == finish_action(int(ref[s]["action"]))
    assert C_START <= action < ACTION_SIZE
    assert float(rows[s]["policy_target"][C_START:].sum()) == 0.0

    state = _fresh()
    for row in rows[:s]:
        state.play(int(row["action"]), keep_root=True)
    assert state.to_play() == colour
    assert draft_placements(state.game._board, colour) == max(k, 2)
    assert not bool(state.legal_mask()[action])
    assert bool(_engine_mask(state)[action])
    state.play(action, keep_root=True)
    assert not state.game.in_draft(colour)
    if colour == 1:
        assert not state.game.in_draft(0)

    assert _lines(caplog) == [_line(0, colour, k, "own", max(k, 2) + 1, s)]


def test_scripted_finish_composes_with_play_temperature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tempered draw runs as without a plan and is then twinned."""
    calls: list[int] = []
    real = play_temperature.choose_played_action

    def _spy(*args: Any, **kwargs: Any) -> int:
        ret = real(*args, **kwargs)
        calls.append(ret)
        return ret

    monkeypatch.setattr(_W + "choose_played_action", _spy)
    _force(monkeypatch, EarlyFinish(1, 3))
    config = _knobs(
        early_finish_prob=0.25, proof_mode="interval_v1", play_temp_draft=1.5,
        play_temp_opening=1.5, play_temp_opening_plies=8, prob_fast=0.5,
    )  # fmt: skip
    rows = _play(tmp_path, config, monkeypatch)
    s = _s(1, 3)
    assert len(calls) == len(rows)
    assert int(rows[s]["action"]) == finish_action(calls[s])
    draws = np.random.default_rng(game_seed(_RUN_SEED, 1, 0, 0)).random(len(rows))
    assert _actions(rows, "search_mode") == [int(x < 0.5) for x in draws]


def test_a_plan_whose_draft_ends_first_never_fires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """White finishes naturally before 9 placements: no fire, prob-0 bytes."""
    base = _config(0)
    off = _play(tmp_path / "off", base, monkeypatch)

    game = _DraftedGame()
    white_counts: list[int] = []
    ended = False
    for action in _actions(off):
        if int(game.player) == 0 and game.in_draft(0):
            white_counts.append(draft_placements(game._board, 0))
        game.play_action(action)
        ended = ended or not game.in_draft(0)
    assert ended and white_counts and max(white_counts) < 9

    _force(monkeypatch, EarlyFinish(0, 9))
    config = dataclasses.replace(base, early_finish_prob=0.25)
    with caplog.at_level(logging.WARNING):
        on = _play(tmp_path / "on", config, monkeypatch)
    assert _rows_digest(on) == _rows_digest(off)
    assert _lines(caplog) == [_line(0, 0, 9, "own", -1, -1)]


def test_census_lines_match_recompute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One census line per planned game, equal to the recompute; none otherwise."""
    games = tuple(range(16))
    plans = {g: recompute_early_finish(_RUN_SEED, 1, 0, g, prob=0.25) for g in games}
    assert any(p is None for p in plans.values())
    assert any(p is not None for p in plans.values())
    with caplog.at_level(logging.WARNING):
        by_game = _play_games(
            tmp_path, _knobs(early_finish_prob=0.25), monkeypatch, games
        )
    lines = _lines(caplog)
    for g in games:
        mine = [line for line in lines if line[0] == str(g)]
        plan = plans[g]
        if plan is None:
            assert mine == []
            continue
        s = _s(plan.colour, plan.k)
        army = max(plan.k, 2) + 1
        assert mine == [_line(g, plan.colour, plan.k, plan.kind, army, s)]
        row = next(r for r in by_game[g] if int(r["ply"]) == s)
        assert C_START <= int(row["action"]) < ACTION_SIZE


def test_an_illegal_scripted_finish_is_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scripted id the engine refuses raises, naming the id and the ply."""
    monkeypatch.setattr(_W + "finish_action", lambda played: 0)
    _force(monkeypatch, EarlyFinish(0, 3))
    with pytest.raises(RuntimeError, match="scripted finish 0 at ply 2 is not legal"):
        _play(tmp_path, _knobs(early_finish_prob=0.25), monkeypatch)


def test_a_uniform_random_opening_game_draws_and_composes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A uniform prefix, then the finish at the first Black searched root."""
    prefixes: list[tuple[int, ...]] = []
    real_play = random_openings.play_random_opening

    def _spy_play(*args: Any, **kwargs: Any) -> tuple[int, ...]:
        result = real_play(*args, **kwargs)
        prefixes.append(result)
        return result

    draws: list[object] = []

    def _draw(*args: Any, **kwargs: Any) -> EarlyFinish:
        draws.append(args)
        return EarlyFinish(1, 1)

    monkeypatch.setattr(
        _W + "draw_random_opening", lambda *a, **k: RandomOpening("uniform", 3)
    )
    monkeypatch.setattr(_W + "play_random_opening", _spy_play)
    monkeypatch.setattr(_W + "draw_early_finish", _draw)
    config = _knobs(early_finish_prob=0.25, random_opening_prob=0.5)
    with caplog.at_level(logging.WARNING):
        rows = _play(tmp_path, config, monkeypatch)

    assert len(draws) == 1 and len(prefixes) == 1
    prefix = prefixes[0]
    assert len(prefix) == 3
    state = _fresh()
    for action in prefix:
        state.play(action, keep_root=True)
    assert state.to_play() == 1
    army = draft_placements(state.game._board, 1) + 1
    assert int(rows[0]["ply"]) == 3
    assert int(rows[0]["to_play"]) == 1
    assert C_START <= int(rows[0]["action"]) < ACTION_SIZE
    assert _lines(caplog) == [_line(0, 1, 1, "own", army, 3)]


def test_uniform_kind_finishes_with_an_engine_legal_c_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Kind "uniform": the C id comes from the plan's stream after its 4 draws."""
    found = [
        (g, p) for g in range(256)
        if (p := recompute_early_finish(_RUN_SEED, 1, 0, g, prob=0.25)) is not None
        and p.kind == "uniform"
    ]  # fmt: skip
    assert found, "no uniform-kind plan in range(256)"
    g, plan = found[0]
    with caplog.at_level(logging.WARNING):
        rows = _play(tmp_path, _knobs(early_finish_prob=0.25), monkeypatch, g)
    s = _s(plan.colour, plan.k)
    assert _actions(rows, "ply")[: s + 1] == list(range(s + 1))

    state = _fresh()
    for row in rows[:s]:
        state.play(int(row["action"]), keep_root=True)
    mask = _engine_mask(state)
    rng4 = early_finish_rng(_RUN_SEED, 1, 0, g)
    rng4.random()
    rng4.integers(2)
    rng4.integers(1, 10)
    rng4.random()
    action = int(rows[s]["action"])
    assert action == uniform_finish_action(rng4, mask)
    assert bool(mask[action])
    assert C_START <= action < ACTION_SIZE
    army = max(plan.k, 2) + 1
    assert _lines(caplog) == [_line(g, plan.colour, plan.k, "uniform", army, s)]
