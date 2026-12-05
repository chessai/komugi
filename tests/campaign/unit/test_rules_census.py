"""KOM-1130: the runtime proof that ``engine_rules`` reaches every ``Game``.

Design section 6.7 acceptance #2: a keyword scan (``test_rules_profile_
default.py``) proves every ``Game(`` in ``src/komugi`` passes ``rules=`` or is
on a dated allowlist -- but that proves *presence*, not *value*. This module
is the *census* half: ``Game.__init__`` is monkeypatched to record the
*effective* rules profile every construction actually carried, driven with
``SelfPlayConfig(engine_rules="ligungi")`` over the self-play paths KOM-1130
threads (worker, seed pre-flight, book builder), and the recorded set is
asserted to be exactly ``{LIGUNGI}`` and non-empty. The gauntlet/validate/
anchor paths are KOM-1136's census, not this one (design D3 item 2).

It also carries acceptance #3 (a fixture book entry legal only under LEGACY is
rejected_illegal under LIGUNGI) and the ``SearchProfile`` provenance half of
acceptance #4 (a schema-2 line decodes as ``"legacy"``; a legacy -> ligungi
switch is recorded under ``allow_profile_switch=True`` and refused without
it) -- both are "did the declared rules profile actually get recorded"
questions, the same genre as the census above, just for the book replay and
the provenance log rather than for ``Game`` construction.

Every fixture here (seed file, book shards, stub players) is generated
in-test under ``tmp_path`` or an in-memory structure -- the KOM-1130
DEVIATION note on this ticket: no new committed fixture files.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.campaign.loop import CampaignConfig, guard_search_profile
from komugi.campaign.search_profile import profile_of, read_profiles
from komugi.config import SelfPlayConfig
from komugi.engine.game import Game
from komugi.engine.observation import CONTROL_EMPTY, CONTROL_SIZE, PLANE_MAP_VERSION
from komugi.engine.rules import RulesProfile
from komugi.selfplay import book as book_module
from komugi.selfplay.adapter import GameState
from komugi.selfplay.book import _draw_candidate, _Index, build_book, running_gungi_mode
from komugi.selfplay.inference import NetEval
from komugi.selfplay.records import SCHEMA, num_actions
from komugi.selfplay.seed_openings import MIN_CUT, MIN_SEED_ENTRIES, SEED_OPENINGS_VERSION
from komugi.selfplay.worker import SelfPlayWorker, WorkerConfig
from komugi.train.shards import ShardWriter

# ---------------------------------------------------------------------------
# Census rig: a Game.__init__ wrapper that records the effective rules
# ---------------------------------------------------------------------------


def _record_rules(monkeypatch: pytest.MonkeyPatch, seen: list[RulesProfile]) -> None:
    """Wrap ``Game.__init__`` so every construction appends its ``.rules``.

    Delegates to the real constructor rather than stubbing it: a census that
    never ran a real ``Game`` would be a census of nothing. Patched on the
    class itself, which is what every caller under test actually names
    (``komugi.engine.game.Game``, ``komugi.selfplay.worker.Game``,
    ``komugi.selfplay.book.Game`` are the same class object).
    """
    original = Game.__init__

    def patched(self: Game, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        seen.append(self.rules)

    monkeypatch.setattr(Game, "__init__", patched)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


class _StubEvaluator:
    """A deterministic batch evaluator: uniform logits, fixed (w, d, l)."""

    def __init__(self, actions: int) -> None:
        self.actions = actions

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        """Return one evaluation per row of `obs`."""
        rows = int(obs.shape[0])
        return NetEval(
            policy_logits=np.zeros((rows, self.actions), dtype=np.float32),
            wdl=np.tile(np.asarray((0.4, 0.2, 0.4), dtype=np.float32), (rows, 1)),
            moves_left=np.zeros(rows, dtype=np.float32),
        )


def _legal_line(rules: RulesProfile, *, seed: int, plies: int) -> tuple[int, ...]:
    """Replay `plies` of `rules`-legal engine moves from a bare ``Game``.

    Walked through the real engine under the SAME rules the replay will run
    under, rather than under LEGACY and hoped-rule-independent: rule (1) does
    not apply during the draft (KOM-1129), but :data:`MIN_CUT`-length lines
    reach past the draft by construction, and a line drawn from LEGACY's
    pseudo-legal set could by then include a move LIGUNGI's rule (1) filters
    out -- which would make the fixture's own replay raise, not the thing
    under test. Drawing from `rules`'s own legal mask at every ply makes every
    action legal under `rules` by construction.
    """
    rng = np.random.default_rng(seed)
    state = GameState(Game(rules=rules), 0.0)
    actions: list[int] = []
    for _ply in range(plies):
        assert not state.is_terminal(), "the fixture line ended before its budget"
        legal = np.nonzero(np.asarray(state.game.valid_moves()))[0]
        chosen = int(legal[int(rng.integers(0, legal.size))])
        actions.append(chosen)
        state.play(chosen)
    return tuple(actions)


def _write_seed_file(path: Path, actions: tuple[int, ...]) -> None:
    """Write a minimal, loadable seed-openings file holding `actions` once.

    Repeated :data:`MIN_SEED_ENTRIES` times under distinct ids/game ids --
    the loader's own entry-count floor -- all cut at :data:`MIN_CUT`, the
    loader's own floor on where a cut may land (past both drafts).
    """
    entries = [
        {
            "id": f"seed-{index:06d}",
            "actions": list(actions),
            "cut_min": MIN_CUT,
            "cut_max": MIN_CUT,
            "start_ply": 0,
            "source_iteration": 0,
            "source_game_id": 1000 + index,
            "class": "fixture",
        }
        for index in range(MIN_SEED_ENTRIES)
    ]
    payload = {
        "version": SEED_OPENINGS_VERSION,
        "gungi_mode": running_gungi_mode(),
        "action_size": num_actions(),
        "entries": entries,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _shard_row(game_id: int, ply: int, action: int) -> dict[str, torch.Tensor]:
    """Return one schema-shaped row: `action`'s own one-hot ``policy_target``.

    A one-hot target makes the drawn action deterministic (the support is a
    single action), which is all the book-building census needs -- whether
    the candidate is ultimately accepted or rejected is not this test's
    question; whether ``Game`` was constructed under the declared rules is.
    """
    target = torch.zeros(num_actions(), dtype=torch.float32)
    target[action] = 1.0
    return {
        "observation": torch.zeros(Game.observation_size(), dtype=torch.float32),
        "policy_target": target,
        "wdl_target": torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32),
        "mlh_target": torch.tensor(0.5, dtype=torch.float32),
        "policy_kl": torch.tensor(0.0, dtype=torch.float32),
        "root_value": torch.tensor(0.0, dtype=torch.float32),
        "search_mode": torch.tensor(0, dtype=torch.int64),
        "to_play": torch.tensor(ply % 2, dtype=torch.int64),
        "ply": torch.tensor(ply, dtype=torch.int64),
        "game_id": torch.tensor(game_id, dtype=torch.int64),
        "sims_used": torch.tensor(32, dtype=torch.int64),
        "plane_map_version": torch.tensor(PLANE_MAP_VERSION, dtype=torch.int64),
        "final_control": torch.full((CONTROL_SIZE,), CONTROL_EMPTY, dtype=torch.int64),
        "action": torch.tensor(action, dtype=torch.int64),
        "termination": torch.tensor(0, dtype=torch.int64),
        "short_term_value": torch.tensor([0.5, 0.25, -0.75], dtype=torch.float32),
        "draft_outcome": torch.zeros(3, dtype=torch.float32),
    }


def _plant_book_source(root: Path, *, games: int = 6, plies: int = 6) -> None:
    """Write `games` tiny draft-phase games into ``iter_0``, LEGACY-legal.

    Draft-phase lines are rule-independent (rule (1) never applies during the
    draft), so generating them under LEGACY -- the engine's default -- is
    exactly as good a book source as generating them under LIGUNGI, and does
    not need a `rules=` plumbed through this helper.
    """
    directory = root / "iter_0" / "shards" / "worker_0_r0"
    with ShardWriter(
        directory, SCHEMA, flush_every_seconds=86_400.0
    ) as writer:
        for game_id in range(games):
            rng = np.random.default_rng(1000 + game_id)
            state = GameState(Game(), 0.0)
            for ply in range(plies):
                legal = np.nonzero(np.asarray(state.game.valid_moves()))[0]
                chosen = int(legal[int(rng.integers(0, legal.size))])
                writer.append(_shard_row(game_id, ply, chosen))
                state.play(chosen)


def _selfplay(**overrides: object) -> SelfPlayConfig:
    """The smallest valid self-play config, one field at a time varied."""
    fields: dict[str, object] = {"workers": 1, "process_batch_size": 1}
    fields.update(overrides)
    return SelfPlayConfig(**fields)  # type: ignore[arg-type]


def _campaign(root: Path, **overrides: object) -> CampaignConfig:
    """A minimal valid campaign rooted at `root`."""
    fields: dict[str, object] = {
        "iterations": 3,
        "run_seed": 11,
        "root": str(root),
        "steps_per_iteration": 4,
        "batch_size": 2,
        "lr": 1e-3,
        "workers": 1,
        "games_per_worker": 1,
    }
    fields.update(overrides)
    return CampaignConfig(**fields)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The census (acceptance #2)
# ---------------------------------------------------------------------------


def test_the_worker_constructs_every_game_under_the_declared_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Worker._new_game`` -- reached by ``play_game`` and the seed replay alike."""
    seen: list[RulesProfile] = []
    _record_rules(monkeypatch, seen)

    selfplay = _selfplay(engine_rules="ligungi")
    writer = ShardWriter(tmp_path, SCHEMA)
    try:
        worker = SelfPlayWorker(
            _StubEvaluator(num_actions()),
            selfplay,
            WorkerConfig(
                worker_id=1, incarnation=0, run_seed=1, games=1, shard_dir=str(tmp_path)
            ),
            writer,
        )
        game = worker._new_game()
    finally:
        writer.close()

    assert game.rules is RulesProfile.LIGUNGI
    assert set(seen) == {RulesProfile.LIGUNGI}
    assert seen, "the census recorded nothing -- the wrapper is not reaching Game()"


def test_the_seed_preflight_replays_under_the_declared_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_preflight_seed_openings`` -- runs inside ``SelfPlayWorker.__init__``.

    The fixture seed file's line is drawn from LIGUNGI's own legal mask (see
    :func:`_legal_line`), so the preflight's replay -- which happens under
    this run's ``engine_rules`` -- succeeds rather than raising on an action
    that only LEGACY would have allowed.
    """
    # Generated BEFORE the wrapper goes on: the fixture's own `Game(rules=
    # LIGUNGI)` draw (picking a legal line to seed from) is not the
    # construction under test.
    line = _legal_line(RulesProfile.LIGUNGI, seed=0, plies=MIN_CUT + 2)
    seed_path = tmp_path / "seed.json"
    _write_seed_file(seed_path, line)

    seen: list[RulesProfile] = []
    _record_rules(monkeypatch, seen)

    selfplay = _selfplay(
        engine_rules="ligungi",
        seed_openings_path=str(seed_path),
        seed_openings_prob=0.1,
    )
    writer = ShardWriter(tmp_path / "shards", SCHEMA)
    try:
        SelfPlayWorker(
            _StubEvaluator(num_actions()),
            selfplay,
            WorkerConfig(
                worker_id=1,
                incarnation=0,
                run_seed=1,
                games=1,
                shard_dir=str(tmp_path / "shards"),
            ),
            writer,
        )
    finally:
        writer.close()

    assert set(seen) == {RulesProfile.LIGUNGI}
    assert seen, "the census recorded nothing -- the preflight never ran"


def test_build_book_replays_stems_under_the_declared_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``build_book``/``_draw_candidate`` -- the book builder's own replay."""
    # Planted BEFORE the wrapper goes on: the fixture's own `Game()` calls
    # (LEGACY, building the draft-phase source games) are not the construction
    # under test, and the census would otherwise see both.
    _plant_book_source(tmp_path)

    seen: list[RulesProfile] = []
    _record_rules(monkeypatch, seen)
    build_book(tmp_path, 1, 20260905, cap=4, min_entries=1, rules=RulesProfile.LIGUNGI)

    assert set(seen) == {RulesProfile.LIGUNGI}
    assert seen, "the census recorded nothing -- the builder never replayed a stem"


def test_one_worker_game_census_is_not_covered_here() -> None:
    """Deliberately absent: the design's optional "one worker game" case.

    Design section 6.7 acceptance #2 lists a fourth leg -- playing one whole
    worker game end to end through ``play_game`` -- "if the
    tests/selfplay/behavior stub-evaluator harness fits the cap". It does
    not: that harness (``inference_rig.py``/``orchestrate_rig.py``) drives a
    pipelined, multi-process inference server sized for throughput
    measurement, not for a one-shot rules census, and standing up a second,
    parallel single-process rig here would duplicate
    ``tests/selfplay/unit/test_selfplay_search_modes.py``'s own
    ``_play``/``_worker`` fixture (which already plays a real
    ``SelfPlayWorker.play_game`` to completion under a stub evaluator) rather
    than add coverage: that file's worker IS this module's
    ``test_the_worker_constructs_every_game_under_the_declared_rules`` path,
    one ply further. The ticket explicitly permits skipping this leg and
    recording why, which is what this node is.
    """


# ---------------------------------------------------------------------------
# A fixture book entry legal only under LEGACY (acceptance #3)
# ---------------------------------------------------------------------------


def test_a_legacy_only_candidate_is_rejected_illegal_under_ligungi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stem LEGACY allows and LIGUNGI's rule (1) does not, is counted so.

    KOM-1130 threads ``rules=`` through the replay; it does not re-derive the
    rule-(1) differential (that is KOM-1128/1129's oracle fixtures). So this
    fixture does not need a genuine self-exposure position: it stubs
    ``Game.valid_moves`` to depend on ``self.rules``, carving the SAME action
    legal under LEGACY and illegal under LIGUNGI, and proves the WIRING
    propagates that difference into ``build_book``'s own counters -- exactly
    the question KOM-1130 is scoped to answer.
    """
    target_action = int(np.nonzero(np.asarray(Game().valid_moves()))[0][0])

    class _LigungiExcludesOneAction(Game):
        def valid_moves(self) -> np.ndarray:
            mask = super().valid_moves()
            if self.rules is RulesProfile.LIGUNGI:
                mask = mask.copy()
                mask[target_action] = 0
            return mask

    targets = np.zeros((1, num_actions()), dtype=np.float64)
    targets[0, target_action] = 1.0
    index = _Index(
        shards=[(0, Path("fixture"))],
        plies={(0, 0): {0}},
        action_at={(0, 0, 0): target_action},
        row_at={(0, 0, 0): (0, 0)},
    )

    def _rejected() -> dict[str, int]:
        return {
            "rejected_illegal": 0,
            "rejected_terminal": 0,
            "rejected_truncated_prefix": 0,
            "rejected_duplicate": 0,
            "rejected_stem_quota": 0,
            "rejected_empty_support": 0,
        }

    monkeypatch.setattr(book_module, "Game", _LigungiExcludesOneAction)

    legacy_rejected = _rejected()
    legacy_entry = _draw_candidate(
        rng=np.random.default_rng(0),
        index=index,
        targets=targets,
        game=(0, 0),
        deviation=0,
        temperature=2.0,
        generation=1,
        position=0,
        seen=set(),
        quota={},
        entries_per_source_game=8,
        rejected=legacy_rejected,
        rules=RulesProfile.LEGACY,
    )
    ligungi_rejected = _rejected()
    ligungi_entry = _draw_candidate(
        rng=np.random.default_rng(0),
        index=index,
        targets=targets,
        game=(0, 0),
        deviation=0,
        temperature=2.0,
        generation=1,
        position=0,
        seen=set(),
        quota={},
        entries_per_source_game=8,
        rejected=ligungi_rejected,
        rules=RulesProfile.LIGUNGI,
    )

    assert legacy_entry is not None, "legacy accepts the only candidate action"
    assert legacy_rejected["rejected_illegal"] == 0
    assert ligungi_entry is None, "ligungi excludes exactly this action"
    assert ligungi_rejected["rejected_illegal"] == 1


# ---------------------------------------------------------------------------
# SearchProfile provenance (acceptance #4, the part not already pinned by
# tests/campaign/unit/test_search_profile.py's generic schema-2 coverage)
# ---------------------------------------------------------------------------


def test_profile_of_records_the_declared_engine_rules(tmp_path: Path) -> None:
    """``profile_of`` transcribes ``engine_rules``, like every other knob."""
    profile = profile_of(
        _selfplay(engine_rules="ligungi"), _campaign(tmp_path), 0
    )
    assert profile.engine_rules == "ligungi"
    assert profile.schema == 3


def test_a_schema_2_line_decodes_engine_rules_as_legacy(tmp_path: Path) -> None:
    """A payload from before KOM-1130 carries no rules knob at all.

    The only rule such a run could have played: the config field this
    campaign reads did not exist yet.
    """
    profile = profile_of(_selfplay(), _campaign(tmp_path), 0)
    payload = dataclasses.asdict(profile)
    del payload["engine_rules"]
    payload["schema"] = 2
    (tmp_path / "search_profile.jsonl").write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    (decoded,) = read_profiles(tmp_path)
    assert decoded.schema == 2
    assert decoded.engine_rules == "legacy"
    assert decoded == dataclasses.replace(profile, schema=2)


def test_the_guard_authorises_a_rules_switch_and_refuses_it_unauthorised(
    tmp_path: Path,
) -> None:
    """Legacy -> ligungi is a recorded switch under allow, a refusal without."""
    legacy = profile_of(_selfplay(), _campaign(tmp_path), 0)
    assert guard_search_profile(tmp_path, legacy, False) == "appended"

    switched = profile_of(
        _selfplay(engine_rules="ligungi"), _campaign(tmp_path), 50
    )
    with pytest.raises(ValueError, match="allow_profile_switch") as refusal:
        guard_search_profile(tmp_path, switched, False)
    assert "engine_rules: 'legacy' -> 'ligungi'" in str(refusal.value)
    assert read_profiles(tmp_path) == (legacy,), "a refusal writes nothing"

    assert guard_search_profile(tmp_path, switched, True) == "switched"
    recorded = read_profiles(tmp_path)
    assert recorded == (legacy, switched)
    assert recorded[-1].from_iteration == 50
