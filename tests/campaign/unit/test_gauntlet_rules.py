"""KOM-1136: the gauntlet and the campaign's book under the campaign's rules.

Design section 6.8, extended by the ticket's R2 deviation note on AC5. Seven
questions, each a thin runtime proof the way ``test_rules_census.py`` is
KOM-1130's:

1. ``run_shard`` -- a census: does ``ShardRequest.engine_rules`` actually
   reach the ``Game`` both entrants are refereed under?
2. The wire -- a 17-field (pre-KOM-1136) ``ShardRequest`` payload restores
   ``"legacy"``; an 18-field one round-trips whatever it carried.
3. ``AnchorPin`` -- ``engine_rules``/``rules_source`` round-trip through
   ``as_json`` -> pinfile -> ``read_pins``; an old line is read as
   ``legacy``/``legacy_inferred``.
4. ``run_gauntlet`` refuses a pin/``engine_rules`` mismatch, the sibling of
   its existing pin/search-modes refusal.
5. ``_anchor_for`` forces a re-pin on a rules change, ignoring age and
   saturation, and does so completely: the new pin itself records the new
   rules (a), a second call is idempotent (b), the generation-0 branch
   stamps rules too (c), and a missing EMA at the forced boundary is a named
   refusal rather than a silent "not yet" (d).
6. ``validate_book`` -- a census: does the book's own replay check run under
   the configured rules?

Every fixture here is generated in-test under ``tmp_path`` or an in-memory
structure (no committed fixture files), the same deviation KOM-1130's census
module records.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.campaign import gauntlet as gauntlet_module
from komugi.campaign import loop as campaign_loop
from komugi.campaign import pinned
from komugi.campaign.gauntlet import (
    AnchorPin,
    ShardRequest,
    pin_anchor,
    pinfile_path,
    read_pins,
    run_gauntlet,
    run_shard,
)
from komugi.config import SelfPlayConfig
from komugi.engine.game import Game
from komugi.engine.observation import CONTROL_EMPTY, CONTROL_SIZE, PLANE_MAP_VERSION
from komugi.engine.rules import RulesProfile
from komugi.eval.arena import ArenaPlayer
from komugi.eval.records import Player
from komugi.selfplay.adapter import GameState
from komugi.selfplay.book import build_book
from komugi.selfplay.inference import NetEval
from komugi.selfplay.records import SCHEMA, num_actions
from komugi.train.checkpoint import save_checkpoint
from komugi.train.shards import ShardWriter

M = 8
N = 32


# ---------------------------------------------------------------------------
# Shared fixtures (the KOM-1130 census pattern, reused rather than imported
# across test modules that carry no ``__init__.py``)
# ---------------------------------------------------------------------------


def _record_rules(monkeypatch: pytest.MonkeyPatch, seen: list[RulesProfile]) -> None:
    """Wrap ``Game.__init__`` so every construction appends its ``.rules``."""
    original = Game.__init__

    def patched(self: Game, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        seen.append(self.rules)

    monkeypatch.setattr(Game, "__init__", patched)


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


def _stub_checkpoint_player(
    path: Any,
    player_id: str,
    *,
    device: str = "cpu",
    m: int,
    n: int,
    proof_mode: str = "off",
    discovery_mode: str = "off",
) -> ArenaPlayer:
    """A ``checkpoint_player`` substitute that opens no file and loads no net.

    ``m=1, n=0`` (``run_shard``'s own ``ShardRequest`` picks the budget, this
    just builds whatever it names): the cheapest real game the arena can play
    -- one root evaluation, no simulations -- which is what makes a census
    over an ACTUAL ``run_shard`` call affordable in a unit test.
    """
    del path
    return ArenaPlayer(
        player=Player(id=player_id, family="komugi"),
        evaluator_factory=lambda: _StubEvaluator(num_actions()),
        m=m,
        n=n,
        proof_mode=proof_mode,
        discovery_mode=discovery_mode,
    )


def _shard_row(game_id: int, ply: int, action: int) -> dict[str, torch.Tensor]:
    """One schema-shaped row whose ``policy_target`` is `action`'s one-hot."""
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
    draft), so a book entry mined from them replays identically under LEGACY
    and LIGUNGI -- which is what lets :func:`validate_book`'s census below
    run without a fixture drawn from LIGUNGI's own legal mask.
    """
    directory = root / "iter_0" / "shards" / "worker_0_r0"
    with ShardWriter(directory, SCHEMA, flush_every_seconds=86_400.0) as writer:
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


def write_pinfile(root: Path, lines: list[dict[str, Any]]) -> None:
    """Write `lines` as the root's pinfile, one compact JSON object each."""
    path = pinfile_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(line, sort_keys=True, separators=(",", ":")) + "\n"
            for line in lines
        ),
        encoding="utf-8",
    )


def _tiny_checkpoint(directory: Path, step: int) -> Path:
    """Publish the cheapest checkpoint :func:`pin_anchor` can verify.

    One small tensor, no net: :func:`~komugi.train.digest.canonical_digest`
    and :func:`~komugi.train.digest.bn_digest` only need a ``Mapping[str,
    Tensor]`` and the matching `param_keys` -- :data:`_KEYS` below -- not a
    real :class:`~komugi.net.KomugiNet`.
    """
    return save_checkpoint(
        directory, step, {"w": torch.zeros(2)}, {}, {"iteration": 0, "role": "train"}
    )


_KEYS: tuple[str, ...] = ("w",)


# ---------------------------------------------------------------------------
# AC1: run_shard constructs only the declared rules' Games
# ---------------------------------------------------------------------------


def test_run_shard_constructs_only_the_declared_rules_games(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``ShardRequest.engine_rules`` reaches every ``Game`` the shard builds.

    RED on main (``run_shard`` rebuilds ``ArenaConfig`` from three fields and
    drops ``engine_rules`` entirely) and RED on a version that threads only
    ``ArenaConfig.engine_rules`` without also passing
    ``engine_rules=request.engine_rules`` at the ``run_shard`` call site --
    both leave every ``Game`` this shard plays at the engine's LEGACY
    default, which the census below would catch.
    """
    seen: list[RulesProfile] = []
    _record_rules(monkeypatch, seen)
    monkeypatch.setattr(gauntlet_module, "checkpoint_player", _stub_checkpoint_player)

    request = ShardRequest(
        challenger_path="/fake/challenger.pt",
        challenger_id="challenger",
        anchor_path="/fake/anchor.pt",
        anchor_id="anchor-g0",
        pairs_start=0,
        pairs_stop=1,
        games=2,
        seed=20261115,
        draw_score=0.0,
        m=1,
        n=0,
        device="cpu",
        net_env="",
        engine_rules="ligungi",
    )

    run_shard(request)

    assert seen, "the census recorded nothing -- run_shard never built a Game"
    assert set(seen) == {RulesProfile.LIGUNGI}


# ---------------------------------------------------------------------------
# AC2: the ShardRequest wire
# ---------------------------------------------------------------------------


def test_a_17_field_shard_request_payload_restores_as_legacy_rules() -> None:
    """A payload from before ``engine_rules`` existed is LEGACY, not a guess."""
    full = ShardRequest(
        challenger_path="/runs/c6/challenger.pt",
        challenger_id="ema-000000900",
        anchor_path="/runs/c6/anchors/gen_0/anchor.pt",
        anchor_id="anchor-g0",
        pairs_start=0,
        pairs_stop=8,
        games=64,
        seed=12345,
        draw_score=0.0,
        m=M,
        n=N,
        device="cpu",
        net_env="",
        engine_rules="ligungi",
    ).__getstate__()
    assert len(full) == 18

    restored = object.__new__(ShardRequest)
    restored.__setstate__(full[:17])

    assert restored.engine_rules == "legacy"


def test_an_18_field_shard_request_payload_round_trips_its_rules() -> None:
    """The current payload carries whatever ``engine_rules`` it was built with."""
    full = ShardRequest(
        challenger_path="/runs/c6/challenger.pt",
        challenger_id="ema-000000900",
        anchor_path="/runs/c6/anchors/gen_0/anchor.pt",
        anchor_id="anchor-g0",
        pairs_start=0,
        pairs_stop=8,
        games=64,
        seed=12345,
        draw_score=0.0,
        m=M,
        n=N,
        device="cpu",
        net_env="",
        engine_rules="ligungi",
    )

    restored = object.__new__(ShardRequest)
    restored.__setstate__(full.__getstate__())

    assert restored == full
    assert restored.engine_rules == "ligungi"


# ---------------------------------------------------------------------------
# AC3: AnchorPin.engine_rules / rules_source
# ---------------------------------------------------------------------------


def test_new_anchor_pin_round_trips_engine_rules_through_read_pins(
    tmp_path: Path,
) -> None:
    """``as_json`` -> pinfile -> ``read_pins`` preserves rules and source."""
    pin = AnchorPin(
        generation=2,
        pinned_at_iteration=571,
        path="/runs/c6/checkpoints/checkpoint-000000900-0123456789abcdef.pt",
        name_digest="0123456789abcdef",
        weight_sha256="a" * 64,
        bn_sha256="b" * 64,
        m=M,
        n=N,
        games=64,
        floor=0.35,
        draw_score=0.0,
        engine_rules="ligungi",
    )
    write_pinfile(tmp_path, [pin.as_json()])

    (restored,) = read_pins(tmp_path)

    assert restored == pin
    assert restored.engine_rules == "ligungi"
    assert restored.rules_source == "recorded"


def test_an_old_pin_line_without_engine_rules_is_legacy_inferred(
    tmp_path: Path,
) -> None:
    """A line written before KOM-1136 is read as LEGACY, marked inferred."""
    write_pinfile(
        tmp_path,
        [
            {
                "gen": 0,
                "pinned_at_iteration": 3,
                "path": "/runs/c6/checkpoints/checkpoint-000000900-abc.pt",
                "name_digest": "abc",
                "weight_sha256": "a" * 64,
                "bn_sha256": "b" * 64,
                "m": M,
                "n": N,
                "games": 64,
                "floor": 0.35,
                "draw_score": 0.0,
            }
        ],
    )

    (pin,) = read_pins(tmp_path)

    assert pin.engine_rules == "legacy"
    assert pin.rules_source == "legacy_inferred"


# ---------------------------------------------------------------------------
# AC4: run_gauntlet refuses a pin/engine_rules mismatch
# ---------------------------------------------------------------------------


def test_run_gauntlet_refuses_a_rules_mismatch(tmp_path: Path) -> None:
    """A gauntlet played under rules the pin was not pinned with is refused.

    Raised before any shard is submitted -- `verify_anchor` succeeds (the
    anchor copy is real and durable, from :func:`pin_anchor`), but the
    challenger path ("``/fake/...``") is never opened, because the refusal
    happens first.
    """
    source = _tiny_checkpoint(tmp_path / "src", 100)
    pin = pin_anchor(
        tmp_path, 0, 0, source, _KEYS, m=1, n=0, games=2, floor=0.35, draw_score=0.0
    )
    assert pin.engine_rules == "legacy"

    with pytest.raises(ValueError, match="engine_rules"):
        run_gauntlet(
            tmp_path,
            "/fake/challenger.pt",
            "challenger",
            pin,
            _KEYS,
            seed=1,
            min_decisive=0,
            engine_rules="ligungi",
        )


# ---------------------------------------------------------------------------
# AC5 (+ R2 deviation a-d): _anchor_for's forced re-pin on a rules change
# ---------------------------------------------------------------------------


def test_anchor_for_stamps_rules_on_the_generation_zero_pin(tmp_path: Path) -> None:
    """Deviation (c): the gen-0 branch records rules too, not only a re-pin."""
    _tiny_checkpoint(campaign_loop.checkpoint_dir(tmp_path), 100)
    selfplay = _selfplay(engine_rules="ligungi")

    pin = campaign_loop._anchor_for(tmp_path, 5, _KEYS, selfplay, ())

    assert pin is not None
    assert pin.generation == 0
    assert pin.engine_rules == "ligungi"
    assert pin.rules_source == "recorded"


def test_anchor_for_forces_a_repin_on_a_rules_change_from_the_newest_ema(
    tmp_path: Path,
) -> None:
    """AC5 + deviation (a): ignoring age and saturation, from the newest EMA."""
    source = _tiny_checkpoint(tmp_path / "src", 100)
    current = pin_anchor(
        tmp_path,
        0,
        0,
        source,
        _KEYS,
        m=M,
        n=N,
        games=64,
        floor=0.35,
        draw_score=0.0,
        engine_rules="legacy",
    )
    selfplay = _selfplay(engine_rules="ligungi")
    iteration = current.pinned_at_iteration + 1  # far younger than MIN_ANCHOR_AGE

    _tiny_checkpoint(campaign_loop.ema_dir(tmp_path), 200)
    pin = campaign_loop._anchor_for(tmp_path, iteration, _KEYS, selfplay, ())

    assert pin is not None
    assert pin.generation == current.generation + 1
    assert pin.pinned_at_iteration == iteration
    assert pin.engine_rules == "ligungi"
    assert pin.rules_source == "recorded"


def test_anchor_for_is_idempotent_once_the_rules_agree(tmp_path: Path) -> None:
    """Deviation (b): a second call with matching rules does not re-pin again."""
    source = _tiny_checkpoint(tmp_path / "src", 100)
    pin_anchor(
        tmp_path,
        0,
        0,
        source,
        _KEYS,
        m=M,
        n=N,
        games=64,
        floor=0.35,
        draw_score=0.0,
        engine_rules="legacy",
    )
    selfplay = _selfplay(engine_rules="ligungi")
    iteration = 1
    _tiny_checkpoint(campaign_loop.ema_dir(tmp_path), 200)

    repinned = campaign_loop._anchor_for(tmp_path, iteration, _KEYS, selfplay, ())
    assert repinned is not None
    again = campaign_loop._anchor_for(tmp_path, iteration, _KEYS, selfplay, ())

    assert again == repinned
    assert len(gauntlet_module.read_pins(tmp_path)) == 2, (
        "a second idempotent call must not append a third generation"
    )


def test_anchor_for_refuses_a_forced_repin_with_no_ema_to_pin(tmp_path: Path) -> None:
    """Deviation (d): a named refusal, not the silent 'return current' fallback.

    Without this, a campaign whose rules changed but whose EMA directory is
    (transiently) empty would keep gauntleting its challenger against an
    anchor pinned under rules this run no longer plays -- exactly the
    silent mismatch AC4's refusal exists to catch at the other end.
    """
    source = _tiny_checkpoint(tmp_path / "src", 100)
    current = pin_anchor(
        tmp_path,
        0,
        0,
        source,
        _KEYS,
        m=M,
        n=N,
        games=64,
        floor=0.35,
        draw_score=0.0,
        engine_rules="legacy",
    )
    selfplay = _selfplay(engine_rules="ligungi")
    # No checkpoint published under ema_dir(tmp_path) at all.

    with pytest.raises(ValueError, match="engine_rules"):
        campaign_loop._anchor_for(
            tmp_path, current.pinned_at_iteration + 1, _KEYS, selfplay, ()
        )


# ---------------------------------------------------------------------------
# AC6: validate_book replays under the configured rules
# ---------------------------------------------------------------------------


def test_validate_book_replays_under_the_declared_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``validate_book``'s one-entry replay is a census like ``build_book``'s."""
    # Planted BEFORE the wrapper goes on: the source games' own Game() calls
    # (LEGACY, building the draft-phase fixture) are not the construction
    # under test.
    _plant_book_source(tmp_path)
    built = build_book(
        tmp_path, 1, 20261115, cap=4, min_entries=1, rules=RulesProfile.LIGUNGI
    )
    assert built is not None

    seen: list[RulesProfile] = []
    _record_rules(monkeypatch, seen)

    campaign_loop.validate_book(built, 1, rules=RulesProfile.LIGUNGI)

    assert seen, "the census recorded nothing -- validate_book never replayed"
    assert set(seen) == {RulesProfile.LIGUNGI}


# ---------------------------------------------------------------------------
# KOM-1149 (KOM-1136 review F1): engine_rules threading,
# run_gauntlet -> _shard_requests -> ShardRequest
# ---------------------------------------------------------------------------


class _ShardRequestsBuilt(Exception):
    """Raised by the spy once ``_shard_requests`` is called: no shard is
    submitted past this point."""


def test_run_gauntlet_threads_engine_rules_into_shard_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run_gauntlet`` (gauntlet.py:1304) passes its own ``engine_rules``
    through to ``_shard_requests``, by keyword.

    RED if that keyword is dropped from the call site: ``_shard_requests``'s
    own default (``"legacy"``) would then reach the spy below instead of the
    ``"ligungi"`` this gauntlet is launched with -- the exact silent failure
    review finding F1 names (every shard would play LEGACY under a ligungi
    pin, without run_gauntlet's own pin/engine_rules refusal ever firing,
    since that check compares `pin.engine_rules` to the *caller's*
    `engine_rules`, not to whatever `_shard_requests` was actually given).
    """
    source = _tiny_checkpoint(tmp_path / "src", 100)
    pin = pin_anchor(
        tmp_path,
        0,
        0,
        source,
        _KEYS,
        m=1,
        n=0,
        games=2,
        floor=0.35,
        draw_score=0.0,
        engine_rules="ligungi",
    )

    seen: list[str] = []

    def spy(*args: Any, engine_rules: str, **kwargs: Any) -> tuple[Any, ...]:
        seen.append(engine_rules)
        raise _ShardRequestsBuilt

    monkeypatch.setattr(gauntlet_module, "_shard_requests", spy)

    with pytest.raises(_ShardRequestsBuilt):
        run_gauntlet(
            tmp_path,
            "/fake/challenger.pt",
            "challenger",
            pin,
            _KEYS,
            seed=1,
            min_decisive=0,
            engine_rules="ligungi",
        )

    assert seen == ["ligungi"]


def test_shard_requests_threads_engine_rules_into_every_shard_request() -> None:
    """``_shard_requests`` (gauntlet.py:1104) passes its own ``engine_rules``
    through to every ``ShardRequest`` it builds, by keyword.

    RED if that keyword is dropped from the call site: ``ShardRequest``'s own
    default (``"legacy"``) would then land in every shard instead of the
    ``"ligungi"`` `_shard_requests` was called with -- the other half of
    review finding F1.
    """
    pin = AnchorPin(
        generation=0,
        pinned_at_iteration=0,
        path="/runs/c6/anchors/gen_0/anchor.pt",
        name_digest="0123456789abcdef",
        weight_sha256="a" * 64,
        bn_sha256="b" * 64,
        m=M,
        n=N,
        games=64,
        floor=0.35,
        draw_score=0.0,
        engine_rules="ligungi",
    )

    requests = gauntlet_module._shard_requests(
        "/fake/challenger.pt",
        "challenger",
        "/fake/anchor.pt",
        "anchor-g0",
        pin,
        (range(0, 4), range(4, 8)),
        seed=1,
        device="cpu",
        engine_rules="ligungi",
    )

    assert len(requests) == 2, "two non-empty ranges, two requests"
    assert {request.engine_rules for request in requests} == {"ligungi"}


# ---------------------------------------------------------------------------
# KOM-1149 (KOM-1136 review F3): the re-pin lands on the iteration
# _anchor_for is CALLED at, not on the iteration a rules switch targeted
# ---------------------------------------------------------------------------


def test_anchor_for_pins_at_the_iteration_it_is_called_with_not_a_cadence_boundary(
    tmp_path: Path,
) -> None:
    """Documents review finding F3: ``pinned_at_iteration`` is whatever
    iteration ``_anchor_for`` is called at -- it has no notion of the
    gauntlet's own cadence (:func:`~komugi.campaign.pinned.gauntlet_iteration`,
    cadence :data:`~komugi.campaign.pinned.GAUNTLET_EVERY` = 4).

    In ``run_campaign``, ``_anchor_for`` is reached only from inside
    ``_run_gauntlet``, itself gated by ``pinned.gauntlet_iteration(iteration)``
    (loop.py ~2088). So a rules switch whose first self-play iteration is some
    S does not re-pin AT S unless S happens to be a gauntlet iteration: it
    re-pins at the first gauntlet iteration >= S, which can be S, S+1, S+2 or
    S+3 -- and :data:`~komugi.campaign.pinned.MIN_ANCHOR_AGE` then counts from
    THAT iteration, not from S.

    This test calls ``_anchor_for`` directly at S=5, which cadence 4 makes
    deliberately NOT a gauntlet iteration (the next one is 7), to show the
    function itself pins at exactly the iteration it is given -- the gap
    review F3 names lives entirely in `run_campaign`'s cadence gate, not here.
    """
    s = 5
    assert not pinned.gauntlet_iteration(s), (
        "S must not itself be a gauntlet iteration for this test to "
        "document the gap between 'rules switch requested at S' and "
        "'re-pinned at S'"
    )
    assert pinned.gauntlet_iteration(s + 2), (
        "the first gauntlet iteration >= S is S+2 at cadence "
        f"{pinned.GAUNTLET_EVERY}"
    )

    source = _tiny_checkpoint(tmp_path / "src", 100)
    pin_anchor(
        tmp_path,
        0,
        0,
        source,
        _KEYS,
        m=M,
        n=N,
        games=64,
        floor=0.35,
        draw_score=0.0,
        engine_rules="legacy",
    )
    selfplay = _selfplay(engine_rules="ligungi")
    _tiny_checkpoint(campaign_loop.ema_dir(tmp_path), 200)

    pin = campaign_loop._anchor_for(tmp_path, s, _KEYS, selfplay, ())

    assert pin is not None
    assert pin.pinned_at_iteration == s, (
        "_anchor_for pins at the iteration it is called with, full stop -- "
        "run_campaign's own cadence gate (not this function) is what "
        "decides which iteration that actually is, which is the runbook "
        "choice review finding F3 is about"
    )
