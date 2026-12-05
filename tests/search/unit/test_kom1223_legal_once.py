"""KOM-1223 unit 3a: the legal set is computed once per expanded leaf.

``GumbelSearch._make_node`` already computes a leaf's legal mask to build the
node; before unit 3a the adapter's evaluator called ``legal_mask()`` -- and so
``Game.valid_moves`` -- a second time on the same leaf (about 2 calls per
expanded leaf). The search now hands its mask to an evaluator that declares the
optional ``mask`` parameter (``make_evaluator``'s closures), and an evaluator
that does not is called exactly as before.

Runs through the real :class:`~komugi.selfplay.adapter.GameState`, the real
:func:`~komugi.selfplay.adapter.make_evaluator` and the campaign search modes
(``interval_v1`` proofs, ``root_win_v1`` discovery, the tactical provider) on a
post-draft ligungi root, with a counting wrapper around ``Game.valid_moves``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from komugi.engine.action_encoding import ACTION_SIZE
from komugi.engine.game import Game
from komugi.search.gumbel import GumbelConfig, GumbelSearch, SearchResult
from komugi.search.state import SearchState
from komugi.selfplay.adapter import make_evaluator
from komugi.selfplay.tactical import GameMarshalCaptureProvider

# Imported by name at runtime: a static import makes mypy follow positions.py
# into tests.search.unit.test_gumbel_root_win_positions, which it also sees as
# the top-level module of the same file ("Source file found twice").
import importlib

POSITIONS: Any = importlib.import_module("tests.search.golden.positions").POSITIONS
ObsHashBatchEvaluator: Any = importlib.import_module(
    "tests.search.golden.stub"
).ObsHashBatchEvaluator

#: The post-draft ligungi root of the golden corpus.
_POSITION = next(p for p in POSITIONS if p.name == "post_draft_ligungi")


def _campaign_config() -> GumbelConfig:
    return GumbelConfig(
        num_actions=ACTION_SIZE,
        m=32,
        n=256,
        seed=1223,
        proof_mode="interval_v1",
        discovery_mode="root_win_v1",
    )


class _Counters:
    def __init__(self) -> None:
        self.valid_moves = 0
        self.evaluations = 0
        #: ``valid_moves`` calls made inside each ``_make_node`` that evaluated.
        self.per_expanded_leaf: list[int] = []


def _instrument(monkeypatch: pytest.MonkeyPatch, counters: _Counters) -> None:
    """Count ``Game.valid_moves`` calls, and attribute them to expanded leaves."""
    real_valid_moves = Game.valid_moves
    real_make_node = GumbelSearch._make_node

    def counting_valid_moves(self: Game) -> Any:
        counters.valid_moves += 1
        return real_valid_moves(self)

    def recording_make_node(
        self: GumbelSearch, state: SearchState, *, want_wdl: bool = False
    ) -> Any:
        moves_before = counters.valid_moves
        evals_before = counters.evaluations
        node = real_make_node(self, state, want_wdl=want_wdl)
        if counters.evaluations != evals_before:
            counters.per_expanded_leaf.append(counters.valid_moves - moves_before)
        return node

    monkeypatch.setattr(Game, "valid_moves", counting_valid_moves)
    monkeypatch.setattr(GumbelSearch, "_make_node", recording_make_node)


def _counted(evaluator: Any, counters: _Counters, *, forward_mask: bool) -> Any:
    """Wrap `evaluator`, counting calls; forward the mask only if asked."""
    if forward_mask:

        def with_mask(state: SearchState, mask: Any = None) -> Any:
            counters.evaluations += 1
            return evaluator(state, mask)

        return with_mask

    def without_mask(state: SearchState) -> Any:
        counters.evaluations += 1
        return evaluator(state)

    return without_mask


def _search(evaluator: Any) -> SearchResult:
    search = GumbelSearch(
        evaluator,
        _campaign_config(),
        tactical_provider=GameMarshalCaptureProvider(),
    )
    return search.search(_POSITION.build())


def test_one_valid_moves_call_per_expanded_leaf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counters = _Counters()
    _instrument(monkeypatch, counters)
    evaluator = make_evaluator(ObsHashBatchEvaluator(), 0.0, with_wdl=True)

    _search(_counted(evaluator, counters, forward_mask=True))

    leaves = counters.per_expanded_leaf
    assert len(leaves) >= 10, f"too few expanded leaves to measure: {len(leaves)}"
    assert leaves == [1] * len(leaves), (
        f"valid_moves calls per expanded leaf must be 1, got "
        f"{sum(leaves) / len(leaves):.2f} on average ({leaves[:20]}...)"
    )


def test_make_evaluator_closure_is_handed_the_mask_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unwrapped production closure is detected as mask-accepting."""
    calls = [0]
    real_valid_moves = Game.valid_moves
    real_make_node = GumbelSearch._make_node
    expanded: list[int] = []

    def counting_valid_moves(self: Game) -> Any:
        calls[0] += 1
        return real_valid_moves(self)

    def recording(
        self: GumbelSearch, state: SearchState, *, want_wdl: bool = False
    ) -> Any:
        terminal = bool(state.is_terminal())
        before = calls[0]
        node = real_make_node(self, state, want_wdl=want_wdl)
        if not terminal:
            expanded.append(calls[0] - before)
        return node

    monkeypatch.setattr(Game, "valid_moves", counting_valid_moves)
    monkeypatch.setattr(GumbelSearch, "_make_node", recording)
    evaluator = make_evaluator(ObsHashBatchEvaluator(), 0.0, with_wdl=True)
    search = GumbelSearch(
        evaluator, _campaign_config(), tactical_provider=GameMarshalCaptureProvider()
    )
    search.search(_POSITION.build())

    assert len(expanded) >= 10
    assert expanded == [1] * len(expanded)


def test_evaluator_without_mask_still_works_and_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An evaluator called WITHOUT the mask computes it itself (2 calls per
    leaf, today's behaviour) and the search result is identical."""
    with_counters = _Counters()
    without_counters = _Counters()

    with monkeypatch.context() as patch:
        _instrument(patch, with_counters)
        with_mask = _search(
            _counted(
                make_evaluator(ObsHashBatchEvaluator(), 0.0, with_wdl=True),
                with_counters,
                forward_mask=True,
            )
        )
    with monkeypatch.context() as patch:
        _instrument(patch, without_counters)
        without_mask = _search(
            _counted(
                make_evaluator(ObsHashBatchEvaluator(), 0.0, with_wdl=True),
                without_counters,
                forward_mask=False,
            )
        )

    leaves = without_counters.per_expanded_leaf
    assert len(leaves) >= 10
    assert leaves == [2] * len(leaves)
    assert with_counters.evaluations == without_counters.evaluations

    assert with_mask.action == without_mask.action
    np.testing.assert_array_equal(with_mask.visit_counts, without_mask.visit_counts)
    np.testing.assert_array_equal(with_mask.policy_target, without_mask.policy_target)
    assert with_mask.root_value == without_mask.root_value
    np.testing.assert_array_equal(with_mask.root_wdl, without_mask.root_wdl)
    np.testing.assert_array_equal(with_mask.root_wdl_pi, without_mask.root_wdl_pi)
    np.testing.assert_array_equal(with_mask.played_wdl, without_mask.played_wdl)
