"""``root_win_v2`` reaches every consumer that names a discovery mode (KOM-1321 U2).

KOM-1321 D9: arena, gauntlet, ``checkpoint_player`` and ``SelfPlayConfig`` pass
the discovery mode straight through
:func:`~komugi.search.modes.validate_search_modes`, so appending
``"root_win_v2"`` to :data:`~komugi.search.modes.DISCOVERY_MODES` is the whole
wiring. These tests prove it seam by seam:

* an :class:`~komugi.eval.arena.ArenaPlayer` accepts the pair
  ``("interval_v1", "root_win_v2")`` and names it: the decision/target ids are
  the interval ones (D6), and the identity differs from ``root_win_v1``'s;
* :func:`~komugi.eval.arena._wire` builds the production tactical provider for
  it, before the evaluator factory runs;
* :func:`~komugi.eval.arena.move_search` forwards the mode and the provider to
  the search, and the search it builds runs the refutation pass;
* the gauntlet's entrant, profile switch, pin reader and shard request all take
  the pair; ``checkpoint_player`` reads no file to do so (the loader is in the
  lazy factory);
* the rated seam (:class:`~komugi.eval.gumbel_mover.GumbelMover`,
  :func:`~komugi.eval.gumbel_mover.komugi_entrant`) still refuses it, before its
  evaluator factory is called;
* :class:`~komugi.config.SelfPlayConfig` accepts it, and its defaults stay
  ``off``/``off``.

Stubs are copied from ``test_arena_profiles.py`` / ``test_arena_unit.py``
rather than imported: test modules are not imported by other test modules.
"""

from __future__ import annotations

import dataclasses
import pickle
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import pytest

pytest.importorskip("torch")
pytest.importorskip("komugi.net")
pytest.importorskip("komugi.selfplay")

from komugi.campaign import gauntlet as gauntlet_module
from komugi.campaign.gauntlet import (
    GAUNTLET_PROFILE_LEGACY,
    GAUNTLET_PROFILE_SELFPLAY,
    PROFILE_SOURCE_RECORDED,
    ShardRequest,
    checkpoint_player,
    gauntlet_modes,
)
from komugi.config import SelfPlayConfig
from komugi.engine.action_encoding import ACTION_SIZE
from komugi.engine.game import Game
from komugi.eval import arena
from komugi.eval.gumbel_mover import GumbelMover, komugi_entrant
from komugi.eval.records import Player
from komugi.search import gumbel, modes
from komugi.search.gumbel import GumbelConfig, GumbelSearch
from komugi.search.state import Evaluator, WaveEvaluator
from komugi.search.tactical import TacticalProvider
from komugi.selfplay.adapter import GameState, make_evaluator
from komugi.selfplay.inference import BatchEvaluator, NetEval
from komugi.selfplay.tactical import GameMarshalCaptureProvider

PRODUCTION_PROVIDER_ID: str = "game-marshal-capture-v1"
"""The provider id the arena's discovery mode is allowed to consult."""

V2: tuple[str, str] = ("interval_v1", "root_win_v2")
"""The pair under test."""

V1: tuple[str, str] = ("interval_v1", "root_win_v1")
"""Its predecessor, whose identity v2 must not share."""

DRAW_SCORE: float = 0.20
"""``DESIGN.html`` section 3.3's contempt, as in ``test_arena_unit``."""

TINY_M: int = 2
TINY_N: int = 4
"""The smallest budget whose first halving round carries two leaves."""

M: int = 8
N: int = 32
"""The gauntlet suite's fast budget."""

REFUTATION_STATUSES: frozenset[str] = frozenset(
    {
        "bypassed_forced_root",
        "bypassed_n0",
        "cleared",
        "no_reply",
        "draft_skipped",
        "all_lost",
        "truncated",
    }
)
"""Every status a v2 search may report (KOM-1321 SCOPE (h)), ``off`` excluded."""


class StubEvaluator:
    """A deterministic batch evaluator (copied from ``test_arena_unit``).

    Deterministic in ``obs`` alone: a fixed prior plus a bounded, position-
    dependent tilt, row by row, and a ``(0.5, 0, 0.5)`` WDL whose utility is
    zero for any ``draw_score``.
    """

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self._base = rng.standard_normal(ACTION_SIZE).astype(np.float32)
        self._tilt = (rng.standard_normal(ACTION_SIZE) * 0.25).astype(np.float32)

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        """Evaluate a ``(N, planes, 9, 9)`` batch; the mask is the search's job."""
        del legal
        array = np.asarray(obs, dtype=np.float32)
        rows = int(array.shape[0])
        keys = array.reshape(rows, -1).astype(np.float64).sum(axis=1)
        mix = (np.remainder(keys, 8.0) / 8.0).astype(np.float32)
        policy = (self._base[None, :] + mix[:, None] * self._tilt[None, :]).astype(
            np.float32
        )
        wdl = np.tile(np.asarray([0.5, 0.0, 0.5], dtype=np.float32), (rows, 1))
        return NetEval(
            policy_logits=policy,
            wdl=wdl,
            moves_left=np.full((rows,), 8.0, dtype=np.float32),
        )


def stub_factory(seed: int = 0) -> BatchEvaluator:
    """Return a fresh deterministic stub network, in the factory shape."""
    evaluator: BatchEvaluator = StubEvaluator(seed)
    return evaluator


class CountingFactory:
    """An evaluator factory that records how often it was called."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> BatchEvaluator:
        """Count this build and return a stub network."""
        self.calls += 1
        return stub_factory(0)


class SearchCall(NamedTuple):
    """What one ``GumbelSearch`` construction was asked for."""

    proof_mode: str
    discovery_mode: str
    m: int
    provider_id: str | None


class SearchSpy:
    """A stand-in for ``arena.GumbelSearch`` that records, then delegates."""

    def __init__(self) -> None:
        self.calls: list[SearchCall] = []

    def __call__(
        self,
        evaluator: Evaluator,
        config: GumbelConfig,
        *,
        wave_evaluator: WaveEvaluator | None = None,
        tactical_provider: TacticalProvider | None = None,
    ) -> GumbelSearch:
        """Record this construction's modes and provider, then build it."""
        provider_id = (
            None if tactical_provider is None else tactical_provider.provider_id
        )
        self.calls.append(
            SearchCall(
                proof_mode=config.proof_mode,
                discovery_mode=config.discovery_mode,
                m=config.m,
                provider_id=provider_id,
            )
        )
        return GumbelSearch(
            evaluator,
            config,
            wave_evaluator=wave_evaluator,
            tactical_provider=tactical_provider,
        )


def v2_entrant(factory: CountingFactory | None = None) -> arena.ArenaPlayer:
    """One arena entrant under the v2 pair at the tiny budget."""
    proof_mode, discovery_mode = V2
    return arena.ArenaPlayer(
        player=Player(id="refuter", family="komugi"),
        evaluator_factory=factory if factory is not None else stub_factory,
        m=TINY_M,
        n=TINY_N,
        proof_mode=proof_mode,
        discovery_mode=discovery_mode,
    )


def gauntlet_request(**overrides: str) -> ShardRequest:
    """A shard request with legacy modes unless overridden."""
    return ShardRequest(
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
        **overrides,
    )


def test_arena_player_accepts_root_win_v2_and_names_it() -> None:
    """The pair constructs and names the interval ids under its own identity."""
    player = v2_entrant()
    assert (player.proof_mode, player.discovery_mode) == V2
    identity = player.search_identity
    assert identity.decision_id == "gumbel_sh_interval_v1"
    assert identity.target_id == "completed_q_proof_support_v1"
    assert identity == modes.search_algorithm_identity(*V2)
    assert identity != modes.search_algorithm_identity(*V1)
    # Discovery still needs the proof layer, v2 included.
    with pytest.raises(ValueError, match="requires the proof layer"):
        arena.ArenaPlayer(
            player=Player(id="refuter", family="komugi"),
            evaluator_factory=stub_factory,
            discovery_mode="root_win_v2",
        )


def test_wire_builds_the_production_provider_for_root_win_v2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_wire`` builds the published provider, before the evaluator factory."""
    factory = CountingFactory()
    side = arena._wire(v2_entrant(factory), DRAW_SCORE)
    assert side.provider is not None
    assert isinstance(side.provider, GameMarshalCaptureProvider)
    assert side.provider.provider_id == PRODUCTION_PROVIDER_ID
    assert factory.calls == 1

    class WrongId:
        """A provider whose id is not the one the arena publishes."""

        provider_id: str = "other-v1"

    refused = CountingFactory()
    monkeypatch.setattr(arena, "GameMarshalCaptureProvider", WrongId)
    with pytest.raises(ValueError, match=PRODUCTION_PROVIDER_ID):
        arena._wire(v2_entrant(refused), DRAW_SCORE)
    assert refused.calls == 0


def test_move_search_forwards_root_win_v2(monkeypatch: pytest.MonkeyPatch) -> None:
    """The seam forwards the mode and the provider, and the search runs v2."""
    spy = SearchSpy()
    monkeypatch.setattr(arena, "GumbelSearch", spy)
    evaluator = make_evaluator(stub_factory(0), DRAW_SCORE)
    wave = arena.make_batch_wave_evaluator(stub_factory(0), DRAW_SCORE)
    provider = GameMarshalCaptureProvider()
    proof_mode, discovery_mode = V2

    search = arena.move_search(
        evaluator,
        wave,
        m=TINY_M,
        n=TINY_N,
        gumbel_scale=1.0,
        seed=0,
        proof_mode=proof_mode,
        discovery_mode=discovery_mode,
        tactical_provider=provider,
    )

    assert spy.calls == [
        SearchCall(
            proof_mode="interval_v1",
            discovery_mode="root_win_v2",
            m=TINY_M,
            provider_id=PRODUCTION_PROVIDER_ID,
        )
    ]
    result = search.search(GameState(Game(), DRAW_SCORE))
    diagnostics = result.diagnostics
    assert diagnostics is not None
    assert diagnostics.refutation_status in REFUTATION_STATUSES
    assert diagnostics.refutation_truncated == (
        diagnostics.refutation_status == "truncated"
    )
    assert diagnostics.refutation_transitions <= gumbel.REFUTATION_TRANSITION_CAP


def test_checkpoint_player_forwards_root_win_v2(tmp_path: Path) -> None:
    """The gauntlet entrant carries v2, and its factory has read no file."""
    path = tmp_path / "checkpoint-000000900-0123456789abcdef.pt"
    proof_mode, discovery_mode = V2
    player = checkpoint_player(
        path,
        "challenger",
        m=M,
        n=N,
        proof_mode=proof_mode,
        discovery_mode=discovery_mode,
    )
    assert (player.proof_mode, player.discovery_mode) == V2
    assert player.search_identity == modes.search_algorithm_identity(*V2)
    # Lazy: the path does not exist and nothing tried to create or read it.
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_gauntlet_profiles_and_pins_accept_root_win_v2() -> None:
    """Profile switch, pin reader and shard request all take the pair."""
    assert gauntlet_modes(GAUNTLET_PROFILE_SELFPLAY, V2) == V2
    assert gauntlet_modes(GAUNTLET_PROFILE_LEGACY, V2) == ("off", "off")

    line = {
        "gen": 1,
        "proof_mode": "interval_v1",
        "discovery_mode": "root_win_v2",
    }
    assert gauntlet_module._pin_search_profile(line) == (
        "interval_v1",
        "root_win_v2",
        PROFILE_SOURCE_RECORDED,
    )
    with pytest.raises(ValueError):
        gauntlet_module._pin_search_profile(
            {"gen": 1, "proof_mode": "off", "discovery_mode": "root_win_v2"}
        )

    request = gauntlet_request(
        challenger_proof_mode="interval_v1",
        challenger_discovery_mode="root_win_v2",
        anchor_proof_mode="interval_v1",
        anchor_discovery_mode="root_win_v2",
    )
    restored = pickle.loads(pickle.dumps(request, protocol=4))
    assert restored == request
    assert (restored.challenger_proof_mode, restored.challenger_discovery_mode) == V2
    assert (restored.anchor_proof_mode, restored.anchor_discovery_mode) == V2
    with pytest.raises(ValueError):
        gauntlet_request(challenger_discovery_mode="root_win_v2")


def test_rated_mover_still_refuses_root_win_v2() -> None:
    """The rated seam refuses v2 before building its evaluator (D9)."""
    proof_mode, discovery_mode = V2
    factory = CountingFactory()
    with pytest.raises(ValueError, match="discovery_mode"):
        GumbelMover(
            factory,
            draw_score=DRAW_SCORE,
            player_id="ckpt-test",
            m=TINY_M,
            n=TINY_N,
            proof_mode=proof_mode,
            discovery_mode=discovery_mode,
        )
    assert factory.calls == 0

    entrant_factory = CountingFactory()
    with pytest.raises(ValueError, match="discovery_mode"):
        komugi_entrant(
            "ckpt-test",
            entrant_factory,
            draw_score=DRAW_SCORE,
            m=TINY_M,
            n=TINY_N,
            proof_mode=proof_mode,
            discovery_mode=discovery_mode,
        )
    assert entrant_factory.calls == 0


def test_selfplay_config_accepts_root_win_v2_without_changing_defaults() -> None:
    """``SelfPlayConfig`` takes v2 by string; its defaults stay ``off``."""
    proof_mode, discovery_mode = V2
    config = SelfPlayConfig(
        workers=1,
        process_batch_size=1,
        proof_mode=proof_mode,
        discovery_mode=discovery_mode,
    )
    assert (config.proof_mode, config.discovery_mode) == V2
    assert config.search_identity == modes.search_algorithm_identity(*V2)

    default = SelfPlayConfig(workers=1, process_batch_size=1)
    assert (default.proof_mode, default.discovery_mode) == ("off", "off")
    assert default.search_identity == modes.LEGACY_IDENTITY
    declared = {field.name: field.default for field in dataclasses.fields(SelfPlayConfig)}
    assert declared["proof_mode"] == "off"
    assert declared["discovery_mode"] == "off"

    with pytest.raises(ValueError):
        SelfPlayConfig(workers=1, process_batch_size=1, discovery_mode="root_win_v2")
