"""KOM-1321: ``root_win_v2``, the decision-driven reply refutation, on a toy.

After the search, v2 checks the edge it is about to play against EVERY legal
reply, strikes it if one wins for the opponent, and lets the unchanged KOM-221
rule pick again. The toy: root mover 0 with legal ``{0, 1, 2, 3}``, then mover
1 with replies ``{8, 9, 10}``; ``W`` maps an edge to its winning replies; A =
16. The provider is silent and ``terminal_winner`` reads the toy. Stub logits
rank root edges ``0 > 1 > 2 > 3`` (gaps of 10) and bury winning replies at
``-30``, so neither the v1 survey nor the tree ever sees a refutation.

Every v2 test calls :func:`_v2_diagnostics` (AC4 invariants, enforced by AST),
and SearchResults are compared by :func:`_assert_same_result` (``eq=False``).
"""

from __future__ import annotations

import ast
import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pytest

from komugi.search import GumbelConfig, GumbelSearch, SearchResult, SearchState
from komugi.search import gumbel
from komugi.search.proofs import root_edge_bounds

A: Final[int] = 16
ROOT_EDGES: Final[tuple[int, ...]] = (0, 1, 2, 3)
REPLIES: Final[tuple[int, ...]] = (8, 9, 10)
ROOT_LOGITS: Final[dict[int, float]] = {0: 30.0, 1: 20.0, 2: 10.0, 3: 0.0}
BURY: Final[float] = -30.0
V1: Final[str] = "root_win_v1"
V2: Final[str] = "root_win_v2"
M: Final[int] = 4
N: Final[int] = 32
SEED: Final[int] = 0
NEW_FIELDS: Final[tuple[str, ...]] = (
    "refutation_status",
    "refuted_actions",
    "refutation_scans",
    "refutation_transitions",
    "refutation_truncated",
    "refutation_overridden",
)


@dataclass(frozen=True)
class _Spec:
    """The toy's shape: who wins where, and which edges are special."""

    wins: dict[int, frozenset[int]] = field(default_factory=dict)
    same_mover: frozenset[int] = frozenset()
    root_wins: frozenset[int] = frozenset()
    traps: frozenset[tuple[int, int]] = frozenset()
    mates: frozenset[tuple[int, int]] = frozenset()
    forced: bool = False
    boost: dict[tuple[int, ...], dict[int, float]] = field(default_factory=dict)


class _Toy:
    """The toy position: a history over :class:`_Spec`.

    Terminal at depth 1 on a root win (winner 0), at depth 2 on a ``W`` reply
    (winner: the replier), and at depth 3 below a trap ``(edge, reply)``, whose
    depth-2 node has one legal move that loses at once for its mover, or below
    a mate ``(edge, reply)``, whose depth-2 node has one legal move that wins
    at once for its mover (the root mover).
    """

    def __init__(self, spec: _Spec, history: tuple[int, ...] = ()) -> None:
        self.spec = spec
        self.history = history

    def clone(self) -> _Toy:
        return _Toy(self.spec, self.history)

    def to_play(self) -> int:
        h = self.history
        shift = 1 if h and h[0] in self.spec.same_mover else 0
        return (len(h) - shift) % 2

    def winner(self) -> int | None:
        h = self.history
        if len(h) == 1 and h[0] in self.spec.root_wins:
            return 0
        if len(h) == 2 and h[1] in self.spec.wins.get(h[0], frozenset()):
            return _Toy(self.spec, h[:1]).to_play()
        if len(h) == 3 and (h[0], h[1]) in self.spec.traps:
            return 1 - _Toy(self.spec, h[:2]).to_play()
        if len(h) == 3 and (h[0], h[1]) in self.spec.mates:
            return _Toy(self.spec, h[:2]).to_play()
        return None

    def is_terminal(self) -> bool:
        return self.winner() is not None

    def terminal_value(self) -> float:
        winner = self.winner()
        assert winner is not None, "terminal_value on a live position"
        return 1.0 if winner == self.to_play() else -1.0

    def terminal_wdl(self) -> npt.NDArray[np.float64]:
        value = self.terminal_value()
        return np.array([1.0, 0.0, 0.0] if value > 0 else [0.0, 0.0, 1.0])

    def legal_mask(self) -> npt.NDArray[np.bool_]:
        mask = np.zeros(A, dtype=np.bool_)
        if self.is_terminal():
            return mask
        h = self.history
        if not h:
            mask[[0] if self.spec.forced else list(ROOT_EDGES)] = True
        elif len(h) == 2 and (
            (h[0], h[1]) in self.spec.traps or (h[0], h[1]) in self.spec.mates
        ):
            mask[0] = True
        elif len(h) % 2 == 1:
            mask[list(REPLIES)] = True
        else:
            mask[list(ROOT_EDGES)] = True
        return mask

    def play(self, action: int) -> None:
        assert bool(self.legal_mask()[action]), f"illegal {action} at {self.history}"
        self.history = (*self.history, action)


class _Evaluator:
    """Two-tuple stub: root edges ranked by :data:`ROOT_LOGITS`, ``W`` replies buried."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, state: SearchState) -> tuple[npt.NDArray[np.float32], float]:
        assert isinstance(state, _Toy)
        assert not state.is_terminal(), "the evaluator was handed a terminal state"
        self.calls += 1
        logits = np.zeros(A, dtype=np.float32)
        h = state.history
        if not h:
            for edge, logit in ROOT_LOGITS.items():
                logits[edge] = logit
        elif len(h) == 1:
            for reply in state.spec.wins.get(h[0], frozenset()):
                logits[reply] = BURY
        for action, delta in state.spec.boost.get(h, {}).items():
            logits[action] += delta
        return logits, 0.0

    def wave(
        self, states: Sequence[SearchState]
    ) -> Sequence[tuple[npt.NDArray[np.float32], float]]:
        return [self(state) for state in states]


class _SilentProvider:
    """Names nothing anywhere; reads the winner off the toy (or answers `poison`).

    `disagree` makes ``terminal_winner`` contradict ``terminal_value``:
    ``"flip"`` answers ``1 - winner``, ``"none"`` answers ``None`` on a real
    win.
    """

    provider_id = "toy-refutation-silent-v1"

    def __init__(self, poison: Any = None, disagree: str | None = None) -> None:
        self._poison = poison
        self._disagree = disagree

    def validate_state(self, state: SearchState) -> None:
        if not isinstance(state, _Toy):
            raise TypeError(f"not a toy: {type(state).__name__}")

    def candidate_actions(
        self, state: SearchState, legal_mask: npt.NDArray[np.bool_]
    ) -> tuple[int, ...]:
        self.validate_state(state)
        return ()

    def terminal_winner(self, terminal_state: SearchState) -> int | None:
        self.validate_state(terminal_state)
        if self._poison is not None:
            return self._poison  # type: ignore[no-any-return]
        assert isinstance(terminal_state, _Toy)
        winner = terminal_state.winner()
        if winner is not None and self._disagree == "flip":
            return 1 - winner
        if self._disagree == "none":
            return None
        return winner


def _search(
    spec: _Spec,
    *,
    mode: str,
    m: int = M,
    n: int = N,
    seed: int = SEED,
    wave: bool = False,
    provider: Any = None,
) -> tuple[SearchResult, _Evaluator]:
    """Search a fresh toy under `mode` (``"off"`` = proof only)."""
    evaluator = _Evaluator()
    search = GumbelSearch(
        evaluator,
        GumbelConfig(
            num_actions=A,
            m=m,
            n=n,
            seed=seed,
            proof_mode="interval_v1",
            discovery_mode=mode,
        ),
        wave_evaluator=evaluator.wave if wave else None,
        tactical_provider=(
            None if mode == "off" else (provider or _SilentProvider())
        ),
    )
    return search.search(_Toy(spec)), evaluator


def _diagnostics(result: SearchResult) -> gumbel.SearchDiagnostics:
    assert result.diagnostics is not None, "an active layer reported no diagnostics"
    return result.diagnostics


def _v2_diagnostics(result: SearchResult) -> gumbel.SearchDiagnostics:
    """Return a v2 result's diagnostics after asserting the AC4 v2 invariants."""
    diagnostics = _diagnostics(result)
    assert diagnostics.identity.discovery_mode == V2
    assert diagnostics.refutation_truncated == (
        diagnostics.refutation_status == "truncated"
    )
    assert diagnostics.refutation_transitions <= gumbel.REFUTATION_TRANSITION_CAP
    return diagnostics


_ARRAYS: Final[tuple[str, ...]] = (
    "policy_target",
    "root_prior_logits",
    "visit_counts",
    "root_wdl",
    "root_wdl_pi",
    "played_wdl",
)


def _assert_same_result(
    left: SearchResult, right: SearchResult, *, diagnostics: bool = True
) -> None:
    """Compare two SearchResults field by field (the class is ``eq=False``)."""
    assert left.action == right.action
    assert left.sims_used == right.sims_used
    assert left.root_value == right.root_value
    for name in _ARRAYS:
        assert np.array_equal(
            getattr(left, name), getattr(right, name), equal_nan=True
        ), name
    if diagnostics:
        assert left.diagnostics == right.diagnostics


def _old_fields(
    diagnostics: gumbel.SearchDiagnostics, exclude: frozenset[str]
) -> dict[str, object]:
    return {
        f.name: getattr(diagnostics, f.name)
        for f in dataclasses.fields(diagnostics)
        if f.name not in exclude and f.name not in NEW_FIELDS
    }


def _refute(*edges: int) -> _Spec:
    return _Spec(wins={edge: frozenset({10}) for edge in edges})


# --------------------------------------------------------------------------
# The decision-driven pass
# --------------------------------------------------------------------------


@pytest.mark.parametrize("wave", (False, True), ids=("seq", "wave"))
def test_v2_strikes_a_refuted_survivor_and_plays_the_next_candidate(wave: bool) -> None:
    spec = _refute(0)
    v1, _ = _search(spec, mode=V1, wave=wave)
    v2, _ = _search(spec, mode=V2, wave=wave)
    diagnostics = _v2_diagnostics(v2)

    assert v1.action == 0
    assert v2.action == 1
    assert diagnostics.refuted_actions == (0,)
    assert diagnostics.refutation_status == "cleared"
    assert diagnostics.rescue_scope == "original_candidates"
    assert float(v2.policy_target[0]) == 0.0
    assert diagnostics.refutation_overridden == 0


def test_v2_widens_to_the_full_root_when_every_candidate_is_refuted() -> None:
    result, _ = _search(_refute(0, 1, 2), mode=V2, m=2)
    diagnostics = _v2_diagnostics(result)

    assert result.action == 3
    assert diagnostics.rescue_scope == "full_root"
    assert diagnostics.refuted_actions == (0, 1, 2)
    assert diagnostics.refutation_status == "cleared"


def test_nothing_refuted_returns_the_v1_decision_and_target_verbatim() -> None:
    v1, _ = _search(_Spec(), mode=V1)
    v2, _ = _search(_Spec(), mode=V2)
    diagnostics = _v2_diagnostics(v2)

    _assert_same_result(v1, v2, diagnostics=False)
    assert diagnostics.refutation_scans == 1
    assert diagnostics.refutation_transitions == 1 + len(REPLIES)
    assert diagnostics.refutation_overridden is None
    assert diagnostics.refutation_status == "cleared"
    assert diagnostics.refuted_actions == ()


def test_every_edge_refuted_keeps_the_v1_result() -> None:
    spec = _refute(*ROOT_EDGES)
    v1, _ = _search(spec, mode=V1)
    v2, _ = _search(spec, mode=V2)
    diagnostics = _v2_diagnostics(v2)

    assert v2.action == v1.action
    assert np.array_equal(v2.policy_target, v1.policy_target)
    assert diagnostics.refutation_status == "all_lost"
    assert diagnostics.refuted_actions == (0, 1, 2, 3)
    assert diagnostics.refutation_overridden is None
    assert diagnostics.rescue_scope == _diagnostics(v1).rescue_scope


def test_a_tree_lost_survivor_does_not_mask_all_lost() -> None:
    """R1: edge 0 is lost by a 3-ply proof in the tree; 1, 2, 3 are 1-ply refuted.

    Reply 8 (boosted, so the tree walks it) reaches a node whose one legal move
    loses at once. The root boost makes the tree-lost edge 0 the SH survivor.
    Once 1, 2 and 3 are refuted no offered edge is alive, so the v1 result
    stands, rather than the scan "clearing" the tree-lost edge 0 (B1: the old
    ``decision in refuted -> all_lost`` rule plays 0 here).
    """
    spec = _Spec(
        wins={edge: frozenset({10}) for edge in (1, 2, 3)},
        traps=frozenset({(0, 8)}),
        boost={(): {0: 200.0}, (0,): {8: 10.0}},
    )
    v1, _ = _search(spec, mode=V1)
    v2, _ = _search(spec, mode=V2)
    diagnostics = _v2_diagnostics(v2)

    assert _diagnostics(v1).legacy_action == 0, "edge 0 is not the SH survivor"
    assert v1.action != 0, "the tree did not prove edge 0 lost"
    assert float(v1.policy_target[0]) == 0.0
    assert diagnostics.refutation_status == "all_lost"
    assert diagnostics.refuted_actions == (1, 2, 3)
    assert v2.action == v1.action
    assert np.array_equal(v2.policy_target, v1.policy_target)


def test_the_pass_attaches_nothing_and_asks_the_network_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = {"make_node": 0, "backup": 0}
    make_node = GumbelSearch._make_node
    backup = gumbel._backup

    def spy_make_node(self: GumbelSearch, state: SearchState, **kw: Any) -> Any:
        counts["make_node"] += 1
        return make_node(self, state, **kw)

    def spy_backup(path: Any, leaf: Any) -> None:
        counts["backup"] += 1
        backup(path, leaf)

    monkeypatch.setattr(GumbelSearch, "_make_node", spy_make_node)
    monkeypatch.setattr(gumbel, "_backup", spy_backup)
    spec = _refute(0)

    v1, v1_eval = _search(spec, mode=V1)
    v1_counts = dict(counts)
    counts.update(make_node=0, backup=0)
    v2, v2_eval = _search(spec, mode=V2)
    diagnostics = _v2_diagnostics(v2)

    assert counts == v1_counts
    assert v2_eval.calls == v1_eval.calls
    assert np.array_equal(v2.visit_counts, v1.visit_counts)
    assert v2.sims_used == v1.sims_used
    assert v2.action != v1.action, "the pass changed nothing, so this pins nothing"
    exclude = frozenset(
        {"identity", "legacy_action", "rescue_scope", "proof_excluded_actions"}
    )
    assert _old_fields(diagnostics, exclude) == _old_fields(_diagnostics(v1), exclude)


def test_the_reply_scan_stops_at_the_first_refutation() -> None:
    result, _ = _search(_Spec(wins={0: frozenset({9, 10})}), mode=V2)
    diagnostics = _v2_diagnostics(result)

    assert diagnostics.refuted_actions == (0,)
    assert diagnostics.refutation_transitions == 3 + 4
    assert diagnostics.refutation_scans == 2


def test_a_same_mover_edge_has_no_reply() -> None:
    result, _ = _search(_Spec(same_mover=frozenset({0})), mode=V2)
    diagnostics = _v2_diagnostics(result)

    assert result.action == 0
    assert diagnostics.refutation_status == "no_reply"
    assert diagnostics.refutation_scans == 0
    assert diagnostics.refutation_transitions == 1


def test_a_root_witness_costs_the_pass_nothing() -> None:
    result, _ = _search(_Spec(root_wins=frozenset({2})), mode=V2)
    diagnostics = _v2_diagnostics(result)

    assert result.action == 2
    assert diagnostics.discovery_status == "root_witness"
    assert diagnostics.refutation_status == "no_reply"
    assert diagnostics.refutation_transitions == 0
    assert diagnostics.refutation_scans == 0


def test_forced_and_zero_budget_roots_bypass_the_pass() -> None:
    forced, _ = _search(_Spec(forced=True), mode=V2)
    forced_diagnostics = _v2_diagnostics(forced)
    assert forced_diagnostics.refutation_status == "bypassed_forced_root"
    assert forced_diagnostics.refutation_transitions == 0

    zero, _ = _search(_refute(0), mode=V2, n=0)
    zero_diagnostics = _v2_diagnostics(zero)
    assert zero_diagnostics.refutation_status == "bypassed_n0"
    assert zero_diagnostics.refutation_transitions == 0
    assert zero_diagnostics.refuted_actions == ()


@pytest.mark.parametrize("mode", ("off", "root_marshal_v1", "root_win_v1"))
def test_v1_modes_keep_every_refutation_field_at_its_default(mode: str) -> None:
    defaults = {
        f.name: f.default
        for f in dataclasses.fields(gumbel.SearchDiagnostics)
        if f.name in NEW_FIELDS
    }
    assert set(defaults) == set(NEW_FIELDS)
    for spec in (_refute(0), _Spec(forced=True)):
        for n in (N, 0):
            diagnostics = _diagnostics(_search(spec, mode=mode, n=n)[0])
            assert {name: getattr(diagnostics, name) for name in NEW_FIELDS} == defaults


def test_sequential_and_wave_schedules_agree_under_v2() -> None:
    spec = _refute(0, 1)
    sequential, _ = _search(spec, mode=V2)
    wave, _ = _search(spec, mode=V2, wave=True)
    _v2_diagnostics(sequential)
    _v2_diagnostics(wave)
    _assert_same_result(sequential, wave)


def test_the_transition_cap_truncates_and_admits_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gumbel, "REFUTATION_TRANSITION_CAP", 2)
    result, _ = _search(_refute(0), mode=V2)
    diagnostics = _v2_diagnostics(result)

    assert diagnostics.refutation_status == "truncated"
    assert diagnostics.refutation_truncated is True
    assert diagnostics.refutation_transitions == 2
    assert result.action == 0
    assert diagnostics.refuted_actions == ()


def test_a_poisoned_winner_is_refused_by_the_pass() -> None:
    spec = _refute(0)
    control, _ = _search(spec, mode=V1, provider=_SilentProvider(poison=True))
    assert control.action == 0
    with pytest.raises(ValueError, match="terminal_winner"):
        _v2_diagnostics(_search(spec, mode=V2, provider=_SilentProvider(poison=True))[0])


@pytest.mark.parametrize("disagree", ("flip", "none"))
def test_a_provider_that_disagrees_with_terminal_value_is_refused(
    disagree: str,
) -> None:
    """B2 (R6): the winner AND the value side must agree, or the pass raises."""
    spec = _refute(0)
    control, _ = _search(spec, mode=V1, provider=_SilentProvider(disagree=disagree))
    assert control.action == 0
    with pytest.raises(ValueError, match="terminal_value"):
        _v2_diagnostics(
            _search(spec, mode=V2, provider=_SilentProvider(disagree=disagree))[0]
        )


def test_the_cap_counts_the_root_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """B3: edge 0 costs 1 + 3 = 4; the cap check before edge 1's replay stops."""
    monkeypatch.setattr(gumbel, "REFUTATION_TRANSITION_CAP", 4)
    result, _ = _search(_refute(0), mode=V2)
    diagnostics = _v2_diagnostics(result)

    assert diagnostics.refutation_status == "truncated"
    assert diagnostics.refutation_truncated is True
    assert diagnostics.refutation_transitions == 4
    assert diagnostics.refuted_actions == (0,)
    assert result.action == 1
    assert float(result.policy_target[0]) == 0.0


def test_a_proven_win_decision_short_circuits() -> None:
    """B4 (R11): every reply to edge 0 is mated, so the tree proves L(0) == 1.0."""
    spec = _Spec(
        mates=frozenset((0, reply) for reply in REPLIES),
        boost={(): {0: 10.0}},
    )
    v1, _ = _search(spec, mode=V1)
    v2, _ = _search(spec, mode=V2)
    diagnostics = _v2_diagnostics(v2)

    one_hot = np.zeros(A, dtype=np.float32)
    one_hot[0] = 1.0
    assert np.array_equal(v1.policy_target, one_hot), "the tree did not prove 0 won"
    assert v2.action == 0
    assert diagnostics.refutation_status == "no_reply"
    assert diagnostics.refutation_transitions == 0
    assert diagnostics.refutation_scans == 0


def test_an_already_lost_tree_is_all_lost_without_scanning() -> None:
    """B9: every root edge is tree-lost by a trap, so the pass scans nothing."""
    spec = _Spec(
        traps=frozenset((edge, 8) for edge in ROOT_EDGES),
        boost={(edge,): {8: 10.0} for edge in ROOT_EDGES},
    )
    v1, _ = _search(spec, mode=V1)
    v2, _ = _search(spec, mode=V2)
    diagnostics = _v2_diagnostics(v2)

    assert diagnostics.refutation_status == "all_lost"
    assert diagnostics.refutation_transitions == 0
    assert diagnostics.refutation_scans == 0
    assert diagnostics.refuted_actions == ()
    assert diagnostics.refutation_overridden is None
    _assert_same_result(v1, v2, diagnostics=False)


def test_v2_resolves_the_tree_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def spy(root: Any) -> Any:
        calls.append(1)
        return root_edge_bounds(root)

    monkeypatch.setattr(gumbel, "root_edge_bounds", spy)
    result, _ = _search(_refute(0, 1, 2), mode=V2, m=2)
    diagnostics = _v2_diagnostics(result)

    assert len(diagnostics.refuted_actions) == 3
    assert len(calls) == 1


# --------------------------------------------------------------------------
# The proof layer's overlay
# --------------------------------------------------------------------------


def _node(
    *, to_play: int, terminal: bool = False, value: float = 0.0, legal_n: int = 0
) -> gumbel._Node:
    legal = np.zeros(A, dtype=np.bool_)
    legal[:legal_n] = True
    return gumbel._Node(
        to_play=to_play,
        is_terminal=terminal,
        value=value,
        legal=legal,
        logits=np.zeros(A, dtype=np.float32),
        sum_buf=np.zeros(A, dtype=np.float64),
    )


def test_refuted_edges_enter_the_proof_decision_as_exact_losses() -> None:
    config = GumbelConfig(num_actions=A, m=2, n=4, seed=0, proof_mode="interval_v1")
    root = _node(to_play=0, legal_n=3)
    root.child_visits_c[:3] = 4
    root.child_value_sums_c[:3] = (2.0, 0.0, -1.0)
    gumbel_vector = np.zeros(A)

    plain = gumbel._proof_decision(root, [0, 1, 2], 0, gumbel_vector, config)
    empty = gumbel._proof_decision(
        root, [0, 1, 2], 0, gumbel_vector, config, refuted=frozenset()
    )
    assert plain[0] == 0
    assert (empty[0], empty[2], empty[3]) == (plain[0], plain[2], plain[3])
    assert np.array_equal(empty[1], plain[1])

    action, target, scope, excluded = gumbel._proof_decision(
        root, [0, 1, 2], 0, gumbel_vector, config, refuted=frozenset({0})
    )
    assert action != 0
    assert float(target[0]) == 0.0
    assert (scope, excluded) == ("original_candidates", 1)
    assert float(target[1]) > 0.0 and float(target[2]) > 0.0

    root.children[1] = _node(to_play=1, terminal=True, value=0.0)
    with pytest.raises(ValueError, match="root edge 1"):
        gumbel._proof_decision(
            root, [0, 1, 2], 0, gumbel_vector, config, refuted=frozenset({1})
        )


def _mentions_v2(node: ast.AST) -> bool:
    """Whether `node` names :data:`V2` or spells the ``root_win_v2`` string (B8)."""
    return any(
        (isinstance(n, ast.Name) and n.id == "V2")
        or (isinstance(n, ast.Constant) and n.value == V2)
        for n in ast.walk(node)
    )


def test_every_v2_test_checks_the_v2_invariant() -> None:
    """R9/B8: every test naming :data:`V2` or its string calls :func:`_v2_diagnostics`."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    checked = 0
    for node in tree.body:
        if not (isinstance(node, ast.FunctionDef) and node.name.startswith("test_")):
            continue
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        if not _mentions_v2(node):
            continue
        checked += 1
        assert "_v2_diagnostics" in names, f"{node.name} skips _v2_diagnostics"
    assert checked >= 10
