"""KOM-1224 unit 2: the virtual-loss overlay and the while-owed loop (flag ON).

``docs/design/kom1224-virtual-loss.md`` sections 3, 4 and 9 (unit 2) are the
specification. This file pins the invariants that hold *for any* ``B >= 2``
and are independent of the specific numbers any one golden position happens
to produce -- the dense-oracle test (d) and the flag-on goldens
(``recorder_vl.py``, ``test_golden_vl.py``) are unit 2ii, not here.

Everything below reuses the toy fixtures and stub evaluators of
``test_gumbel_waves.py`` (the established cross-test-file import pattern in
this suite, e.g. ``test_pool_books``, ``test_v1bridge_behavior``) so that the
virtual-loss path is exercised against exactly the same deterministic
``_answer`` the ``B = 0`` wave scheduler is pinned against.
"""

# mypy: warn_unused_ignores=False
#
# Both directives above and below exist only for KOM-1224 unit 2ii's narrow,
# explicit-file mypy invocation (`mypy tests/search/unit/test_gumbel_vl.py
# tests/search/golden/recorder_vl.py tests/search/golden/test_golden_vl.py`,
# no `src/komugi` on the command line): without `files = ["src/komugi", ...]`
# from pyproject.toml in effect, mypy resolves `komugi` as an installed
# third-party package lacking a `py.typed` marker rather than as this
# worktree's own source, and the same narrow run reaches `test_gumbel_waves`
# (outside this unit's file allowlist, so its own `komugi` imports can't
# carry matching ignores) through this file's import of it. The project's
# real `mypy` invocation (`ci/check.sh`) passes `src/komugi` and sees none of
# this -- `warn_unused_ignores=False` keeps the two sets of `# type: ignore`
# comments below from becoming errors there instead.

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from komugi.search import GumbelConfig, GumbelSearch, SearchState  # type: ignore[import-untyped]
from komugi.search import gumbel  # type: ignore[import-untyped]
from komugi.search.gumbel import (  # type: ignore[import-untyped]
    _Node,
    _add_pending,
    _completed_q,
    _select_interior,
    _softmax_compact,
    max_wave_width,
)
from komugi.search.state import AnyWaveEvaluator  # type: ignore[import-untyped]

# Dynamic, not `from test_gumbel_waves import (...)`: a static import here
# would make this narrow mypy run also analyze `test_gumbel_waves.py`'s own
# `komugi` imports -- a file outside this unit's allowlist, so its errors
# couldn't be ignored at the source. `ci/check.sh`'s real run still
# type-checks `test_gumbel_waves.py` directly and in full.
_test_gumbel_waves = importlib.import_module("test_gumbel_waves")
SingleStub: Any = _test_gumbel_waves.SingleStub
ToyState: Any = _test_gumbel_waves.ToyState
WaveStub: Any = _test_gumbel_waves.WaveStub
_config: Any = _test_gumbel_waves._config
_deep: Any = _test_gumbel_waves._deep
_midgame: Any = _test_gumbel_waves._midgame


def _vl_config(*, m: int, n: int, b: int, seed: int) -> GumbelConfig:
    """Return a config with the virtual-loss batch set, on the shared toy's action space."""
    return GumbelConfig(num_actions=6, m=m, n=n, seed=seed, virtual_loss_batch=b)


def _snapshot_tree(node: _Node) -> _Node:
    """Return a deep, independent copy of `node` and every descendant.

    Bypasses ``_Node.__init__`` (:func:`object.__new__`) so the copy carries
    exactly the stats the original has -- including a zeroed root, the
    pristine state a search's root is in before the first simulation --
    rather than whatever a fresh construction's softmax would recompute.
    """
    clone = object.__new__(_Node)
    clone.to_play = node.to_play
    clone.is_terminal = node.is_terminal
    clone.value = node.value
    clone.legal = node.legal.copy()
    clone.logits = node.logits.copy()
    clone.legal_actions = node.legal_actions.copy()
    clone._local = dict(node._local)
    clone.prior_c = node.prior_c.copy()
    clone.child_visits_c = node.child_visits_c.copy()
    clone.child_value_sums_c = node.child_value_sums_c.copy()
    clone.children = {edge: _snapshot_tree(child) for edge, child in node.children.items()}
    clone.wdl_net = None if node.wdl_net is None else node.wdl_net.copy()
    clone.child_wdl_sums = (
        None if node.child_wdl_sums is None else node.child_wdl_sums.copy()
    )
    return clone


# `(edges from root, leaf.to_play, leaf.is_terminal, leaf.value, leaf.legal,
#   leaf.logits, leaf.wdl_net-or-None)` -- everything `_backup` reads off a
# `(path, leaf)` pair, and nothing it does not: enough to replay the call
# onto an independently built copy of the tree.
_Blueprint = tuple[
    list[int],
    int,
    bool,
    float,
    "npt.NDArray[np.bool_]",
    "npt.NDArray[np.float32]",
    "npt.NDArray[np.float64] | None",
]


def _blueprint(path: list[tuple[_Node, int]], leaf: _Node) -> _Blueprint:
    """Return the replayable description of one `_backup(path, leaf)` call."""
    return (
        [edge for _, edge in path],
        leaf.to_play,
        leaf.is_terminal,
        leaf.value,
        leaf.legal.copy(),
        leaf.logits.copy(),
        None if leaf.wdl_net is None else leaf.wdl_net.copy(),
    )


def _blueprint_leaf(blueprint: _Blueprint) -> _Node:
    """Return a freshly built, zero-visit `_Node` matching `blueprint`'s leaf."""
    _, to_play, is_terminal, value, legal, logits, wdl = blueprint
    leaf = object.__new__(_Node)
    leaf.to_play = to_play
    leaf.is_terminal = is_terminal
    leaf.value = value
    leaf.legal = legal
    leaf.logits = logits
    leaf.legal_actions = np.flatnonzero(legal)
    leaf._local = {int(action): index for index, action in enumerate(leaf.legal_actions)}
    leaf.prior_c = np.zeros(leaf.legal_actions.shape[0], dtype=np.float64)
    leaf.child_visits_c = np.zeros(leaf.legal_actions.shape[0], dtype=np.int64)
    leaf.child_value_sums_c = np.zeros(leaf.legal_actions.shape[0], dtype=np.float64)
    leaf.children = {}
    leaf.wdl_net = wdl
    leaf.child_wdl_sums = None
    return leaf


def _apply_blueprint(
    root_copy: _Node, blueprint: _Blueprint, backup: Any
) -> None:
    """Resolve `blueprint`'s edge path against `root_copy` and call `backup`.

    Every edge but the last must already have a child -- it was attached by
    an earlier blueprint in the same replay, mirroring how the real search
    can only ever reach a position through an already-expanded ancestor. The
    last edge gets a freshly built leaf the first time it is seen, and the
    already-attached one (unchanged) on every later revisit of the same
    terminal child.
    """
    edges = blueprint[0]
    node = root_copy
    path: list[tuple[_Node, int]] = []
    child: _Node = root_copy
    for index, edge in enumerate(edges):
        path.append((node, edge))
        if index == len(edges) - 1:
            found = node.children.get(edge)
            if found is None:
                child = _blueprint_leaf(blueprint)
                node.children[edge] = child
            else:
                child = found
        else:
            child = node.children[edge]
        node = child
    backup(path, node)


def _trees_equal(a: _Node, b: _Node) -> bool:
    """Return whether `a` and `b` agree on every stat, recursively."""
    if not np.array_equal(a.child_visits_c, b.child_visits_c):
        return False
    if a.child_value_sums_c.tobytes() != b.child_value_sums_c.tobytes():
        return False
    if (a.child_wdl_sums is None) != (b.child_wdl_sums is None):
        return False
    if a.child_wdl_sums is not None and b.child_wdl_sums is not None:
        if a.child_wdl_sums.tobytes() != b.child_wdl_sums.tobytes():
            return False
    if set(a.children) != set(b.children):
        return False
    return all(
        _trees_equal(child, b.children[edge]) for edge, child in a.children.items()
    )


class _VLRecorder:
    """Captures a flag-on search's root and every `_backup` call, in order.

    :meth:`replay_upto` rebuilds a tree from the first `count` recorded
    events applied onto an independent copy of the *pristine* root (the
    all-zero state captured the instant the root was built, before the first
    simulation) -- the mechanism behind tests (a) and (b).
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.events: list[_Blueprint] = []
        self._pristine: _Node | None = None
        self.live_root: _Node | None = None
        self._original_backup = gumbel._backup
        original_make_node = GumbelSearch._make_node

        def recording_make_node(
            self_: GumbelSearch, state: SearchState, *, want_wdl: bool = False
        ) -> _Node:
            node = original_make_node(self_, state, want_wdl=want_wdl)
            if self._pristine is None:
                self._pristine = _snapshot_tree(node)
                self.live_root = node
            return node

        def recording_backup(path: list[tuple[_Node, int]], leaf: _Node) -> None:
            self.events.append(_blueprint(path, leaf))
            self._original_backup(path, leaf)

        monkeypatch.setattr(GumbelSearch, "_make_node", recording_make_node)
        monkeypatch.setattr(gumbel, "_backup", recording_backup)

    def replay_upto(self, count: int) -> _Node:
        """Return a fresh tree built by replaying the first `count` events."""
        assert self._pristine is not None, "no search has run yet"
        root_copy = _snapshot_tree(self._pristine)
        for blueprint in self.events[:count]:
            _apply_blueprint(root_copy, blueprint, self._original_backup)
        return root_copy

    def replay(self) -> _Node:
        """Return a fresh tree built by replaying every recorded event."""
        return self.replay_upto(len(self.events))


class _CheckpointingWaveEvaluator:
    """Wraps a wave evaluator, snapshotting the live tree before delegating.

    At submission time every member about to be evaluated exists only in the
    pass's local ``pending`` overlay (design §3). If a pending adjustment
    ever leaked into a real array, the live snapshot at that instant would
    disagree with the replay of every `_backup` event recorded so far --
    which is exactly what test (b) checks.
    """

    def __init__(self, inner: AnyWaveEvaluator, recorder: _VLRecorder) -> None:
        self._inner = inner
        self._recorder = recorder
        self.checkpoints: list[tuple[_Node, int]] = []

    def __call__(self, states: Sequence[SearchState]) -> Any:
        assert self._recorder.live_root is not None
        self.checkpoints.append(
            (_snapshot_tree(self._recorder.live_root), len(self._recorder.events))
        )
        return self._inner(states)


# ---------------------------------------------------------------------------
# (a) replay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("m", "n", "b"), [(5, 37, 2), (8, 97, 4), (5, 23, 8)])
def test_replaying_every_backup_event_reproduces_the_tree(
    monkeypatch: pytest.MonkeyPatch, m: int, n: int, b: int
) -> None:
    """Every node's stats equal the replay of every `_backup` call, in order.

    F12's canonical order: within a pass, terminal backups land as they occur
    and network leaves land, in `members` order, after the wave call. If
    anything mutated a real array outside of `_backup`, or applied the same
    events in a different order, the live tree and its replay would diverge.
    """
    config = _vl_config(m=m, n=n, b=b, seed=53)
    recorder = _VLRecorder(monkeypatch)
    search = GumbelSearch(SingleStub(), config, wave_evaluator=WaveStub())
    result = search.search(_midgame())

    assert result.sims_used == n
    assert recorder.live_root is not None
    replayed = recorder.replay()
    assert _trees_equal(recorder.live_root, replayed)


# ---------------------------------------------------------------------------
# (b) overlay never written
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("m", "n", "b"), [(5, 37, 2), (8, 97, 4)])
def test_the_overlay_is_never_written_to_a_real_array(
    monkeypatch: pytest.MonkeyPatch, m: int, n: int, b: int
) -> None:
    """At every wave submission, the real tree equals the pre-pass copy plus
    that pass's terminal backups -- never a trace of a pending adjustment.
    """
    config = _vl_config(m=m, n=n, b=b, seed=59)
    recorder = _VLRecorder(monkeypatch)
    checkpointing = _CheckpointingWaveEvaluator(WaveStub(), recorder)
    search = GumbelSearch(SingleStub(), config, wave_evaluator=checkpointing)
    search.search(_midgame())

    assert checkpointing.checkpoints, "no wave was ever submitted"
    for live_snapshot, event_count in checkpointing.checkpoints:
        replayed = recorder.replay_upto(event_count)
        assert _trees_equal(live_snapshot, replayed)


# ---------------------------------------------------------------------------
# (c) budget
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("m", "n", "b"), [(8, 97, 4), (5, 61, 2), (8, 256, 8)])
def test_the_budget_is_spent_exactly_every_round_and_in_total(
    monkeypatch: pytest.MonkeyPatch, m: int, n: int, b: int
) -> None:
    """Each survivor's completed visits per round equal the round's `divmod`
    allocation; `sims_used == n`; the root's total visits equal `n` (no
    tactical discovery runs here, so `tactical_sims_used == 0`).
    """
    config = _vl_config(m=m, n=n, b=b, seed=23)
    search = GumbelSearch(SingleStub(), config, wave_evaluator=WaveStub())

    rounds: list[tuple[list[int], int, int, int, dict[int, int], dict[int, int]]] = []
    original = GumbelSearch._run_waves_vl
    captured_root: list[_Node] = []

    def recording(
        self: GumbelSearch,
        wave_evaluator: AnyWaveEvaluator,
        root: _Node,
        root_state: SearchState,
        survivors: list[int],
        *,
        per_action: int,
        remainder: int,
        b: int,
    ) -> int:
        if not captured_root:
            captured_root.append(root)
        before = {action: int(root.child_visits_c[root._local[action]]) for action in survivors}
        ran = original(
            self, wave_evaluator, root, root_state, survivors,
            per_action=per_action, remainder=remainder, b=b,
        )
        after = {action: int(root.child_visits_c[root._local[action]]) for action in survivors}
        rounds.append((list(survivors), per_action, remainder, ran, before, after))
        return ran  # type: ignore[no-any-return]

    monkeypatch.setattr(GumbelSearch, "_run_waves_vl", recording)
    result = search.search(_midgame())

    assert result.sims_used == n
    assert captured_root
    assert int(captured_root[0].child_visits_c.sum()) == n

    assert rounds, "no round ran through the virtual-loss path"
    for survivors, per_action, remainder, ran, before, after in rounds:
        assert ran == per_action * len(survivors) + remainder
        for position, action in enumerate(survivors):
            expected = per_action + (1 if position < remainder else 0)
            assert after[action] - before[action] == expected


# ---------------------------------------------------------------------------
# (c2) b=1 reproduces the B=0 wave path
# ---------------------------------------------------------------------------


def test_b_equals_1_reproduces_the_b_equals_0_wave_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_run_waves_vl(..., b=1)` matches `_run_waves` byte-for-byte: at width
    one no two descents of the same survivor can ever be in flight at once,
    so no collision is possible and every pass spends exactly one visit per
    active survivor -- precisely what the B=0 schedule already does.
    """
    config = _config(m=8, n=64, seed=61)  # virtual_loss_batch defaults to 0
    baseline = GumbelSearch(SingleStub(), config, wave_evaluator=WaveStub()).search(
        _midgame()
    )

    def redirect(
        self: GumbelSearch,
        wave_evaluator: AnyWaveEvaluator,
        root: _Node,
        root_state: SearchState,
        survivors: list[int],
        *,
        per_action: int,
        remainder: int,
    ) -> int:
        return self._run_waves_vl(  # type: ignore[no-any-return]
            wave_evaluator, root, root_state, survivors,
            per_action=per_action, remainder=remainder, b=1,
        )

    monkeypatch.setattr(GumbelSearch, "_run_waves", redirect)
    redirected = GumbelSearch(SingleStub(), config, wave_evaluator=WaveStub()).search(
        _midgame()
    )

    assert redirected == baseline
    assert redirected.policy_target.tobytes() == baseline.policy_target.tobytes()


# ---------------------------------------------------------------------------
# (d) effective rule oracle
# ---------------------------------------------------------------------------


def _dense_effective_rule(
    *,
    node: _Node,
    pending_c: npt.NDArray[np.int64],
    config: GumbelConfig,
    buf: npt.NDArray[np.float64],
) -> tuple[int, npt.NDArray[np.float64]]:
    """Independent dense implementation of design doc section 3's formula.

    `v_mix`, `N_e`, `W_e`, `q_e` and the final score are all re-derived here
    from the design doc's pseudocode rather than by calling
    `_completed_q`/`_improved_policy`/`_select_interior` -- those are exactly
    the functions this test cross-checks, so nothing below calls them. The
    one piece reused is `_softmax_compact`: it is unchanged by KOM-1224 (the
    pending-free path already shares it, F10, and it has its own oracle in
    `tests/search/oracle/test_policy_improvement.py`), and a second,
    independently written softmax would only risk a spurious ULP-level
    mismatch in the final argmax that has nothing to do with the overlay
    rule this test exists to pin.
    """
    legal_actions = node.legal_actions
    visits_c = node.child_visits_c
    sums_c = node.child_value_sums_c
    prior_c = node.prior_c
    logits_c = node.logits[legal_actions].astype(np.float64)

    visited = visits_c > 0
    real_q = np.zeros(visits_c.shape[0], dtype=np.float64)
    np.divide(sums_c, visits_c.astype(np.float64), out=real_q, where=visited)
    total_real_visits = int(visits_c.sum())
    prior_mass = float(prior_c[visited].sum()) if total_real_visits > 0 else 0.0
    if total_real_visits == 0 or prior_mass <= 0.0:
        v_mix = node.value
    else:
        weighted = float((prior_c[visited] * real_q[visited]).sum())
        v_mix = (node.value + total_real_visits * weighted / prior_mass) / (
            1.0 + total_real_visits
        )

    v = 1.0  # design §3, F11: hard-coded loss, not a config field
    n_e = visits_c + pending_c
    w_e = sums_c - pending_c.astype(np.float64) * v
    visited_e = n_e > 0
    q_e = np.zeros(n_e.shape[0], dtype=np.float64)
    np.divide(w_e, n_e.astype(np.float64), out=q_e, where=visited_e)
    q_e = np.where(visited_e, q_e, v_mix)

    max_n_e = int(n_e.max()) if n_e.size else 0
    scale = (config.c_visit + max_n_e) * config.c_scale
    scores_c = logits_c + q_e * scale
    pi_c = _softmax_compact(scores_c, legal_actions, buf)
    total_n_e = float(n_e.sum())
    score = pi_c - n_e.astype(np.float64) / (1.0 + total_n_e)

    best_local = 0
    for i in range(1, score.shape[0]):
        if score[i] > score[best_local]:
            best_local = i
    return int(legal_actions[best_local]), q_e


@pytest.mark.parametrize("trial", range(500))
def test_the_effective_rule_matches_an_independent_dense_implementation(
    trial: int,
) -> None:
    """500 seeded random nodes and pending maps: the selected edge and `q_e`
    from :func:`_dense_effective_rule` (an independent reading of design doc
    section 3's pseudocode) exactly match `_select_interior`/`_completed_q`,
    the real functions the pending overlay runs through.
    """
    rng = np.random.default_rng(900_000 + trial)
    num_actions = 12
    legal_count = int(rng.integers(1, num_actions + 1))
    legal_global = np.sort(rng.choice(num_actions, size=legal_count, replace=False))
    legal = np.zeros(num_actions, dtype=np.bool_)
    legal[legal_global] = True
    dense_logits = (rng.standard_normal(num_actions) * 3.0).astype(np.float32)

    sum_buf = np.zeros(num_actions, dtype=np.float64)
    node = _Node(
        to_play=0,
        is_terminal=False,
        value=float(rng.uniform(-1.0, 1.0)),
        legal=legal,
        logits=dense_logits,
        sum_buf=sum_buf,
    )
    visits = rng.integers(0, 6, size=legal_count).astype(np.int64)
    node.child_visits_c = visits
    node.child_value_sums_c = rng.uniform(-3.0, 3.0, size=legal_count) * visits
    pending_c = rng.integers(0, 4, size=legal_count).astype(np.int64)

    config = GumbelConfig(
        num_actions=num_actions,
        m=2,
        n=8,
        seed=trial,
        c_visit=float(rng.uniform(0.0, 80.0)),
        c_scale=float(rng.uniform(0.0, 3.0)),
    )

    expected_edge, expected_q_e = _dense_effective_rule(
        node=node,
        pending_c=pending_c,
        config=config,
        buf=np.zeros(num_actions, dtype=np.float64),
    )

    actual_edge = _select_interior(node, config, sum_buf, pending_c)
    actual_q_e, _ = _completed_q(node, pending_c)

    assert actual_edge == expected_edge
    assert np.array_equal(actual_q_e, expected_q_e)


# ---------------------------------------------------------------------------
# (e) overlay removal
# ---------------------------------------------------------------------------


def test_require_overlay_clear_raises_on_a_leaked_decrement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A skipped decrement leaves a nonzero pending count, and the pass-end
    check (`_require_overlay_clear`) is live enough to catch it.
    """
    config = _vl_config(m=8, n=64, b=4, seed=67)
    search = GumbelSearch(SingleStub(), config, wave_evaluator=WaveStub())
    original_add_pending = gumbel._add_pending

    def leaky(
        pending: dict[int, tuple[_Node, npt.NDArray[np.int64]]],
        path: list[tuple[_Node, int]],
        delta: int,
    ) -> None:
        if delta < 0:
            return  # simulate a skipped decrement
        original_add_pending(pending, path, delta)

    monkeypatch.setattr(gumbel, "_add_pending", leaky)

    with pytest.raises(RuntimeError, match="pending"):
        search.search(_midgame())


def test_no_new_attribute_appears_on_the_search_or_any_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Flag on or off, a `GumbelSearch` and every `_Node` have the same
    attribute names: the overlay stays a pure local of one collection pass,
    never bolted onto an instance (design §3, F13).
    """
    off_config = GumbelConfig(num_actions=6, m=8, n=64, seed=71)
    on_config = GumbelConfig(num_actions=6, m=8, n=64, seed=71, virtual_loss_batch=4)

    with monkeypatch.context() as mp:
        recorder = _VLRecorder(mp)
        off_search = GumbelSearch(SingleStub(), off_config, wave_evaluator=WaveStub())
        off_search.search(_midgame())
        assert recorder.live_root is not None
        off_root = recorder.live_root
        off_vars = set(vars(off_search))

    with monkeypatch.context() as mp:
        recorder = _VLRecorder(mp)
        on_search = GumbelSearch(SingleStub(), on_config, wave_evaluator=WaveStub())
        on_search.search(_midgame())
        assert recorder.live_root is not None
        on_root = recorder.live_root
        on_vars = set(vars(on_search))

    assert off_vars == on_vars

    def node_attr_names(node: _Node, seen: set[int] | None = None) -> set[str]:
        seen = seen if seen is not None else set()
        if id(node) in seen:
            return set()
        seen.add(id(node))
        names = set(vars(node))
        for child in node.children.values():
            names |= node_attr_names(child, seen)
        return names

    assert node_attr_names(off_root) == node_attr_names(on_root)


# ---------------------------------------------------------------------------
# (f) collisions
# ---------------------------------------------------------------------------


def test_a_depth_one_collision_stops_the_batch_without_losing_a_visit() -> None:
    """A survivor whose root child is still unexpanded contributes exactly
    one leaf in its first pass: the second descent of the same action finds
    the root edge already pending and collides, spending nothing.
    """
    config = _vl_config(m=5, n=32, b=4, seed=37)
    search = GumbelSearch(SingleStub(), config, wave_evaluator=WaveStub())
    root_state = _midgame()
    root = search._make_node(root_state)
    action = int(root.legal_actions[0])

    pending: dict[int, tuple[_Node, npt.NDArray[np.int64]]] = {}
    kind1, path1, _state1, leaf1 = search._descend_vl(root, root_state, action, pending)
    assert kind1 == "leaf"
    assert leaf1 is None
    assert [edge for _, edge in path1] == [action]

    _add_pending(pending, path1, 1)

    kind2, _path2, _state2, _leaf2 = search._descend_vl(
        root, root_state, action, pending
    )
    assert kind2 == "collision", "the depth-1 root edge is already pending"

    _add_pending(pending, path1, -1)


def test_a_depth_two_collision_is_detected_without_losing_a_visit() -> None:
    """A hand-built tree whose second ply has one dominant action collides
    there on the second descent of the same survivor, not at the root.
    """
    config = _vl_config(m=2, n=8, b=4, seed=41)
    search = GumbelSearch(SingleStub(), config, wave_evaluator=WaveStub())
    root_state = ToyState(num_actions=6, legal=(0, 1), max_depth=6, history=())
    sum_buf = search._sum_buf

    root_legal = np.array([True, True, False, False, False, False])
    root = _Node(
        to_play=0,
        is_terminal=False,
        value=0.0,
        legal=root_legal,
        logits=np.zeros(6, dtype=np.float32),
        sum_buf=sum_buf,
    )

    child_legal = np.array([True, True, False, False, False, False])
    child_logits = np.array([0.0, 100.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    child = _Node(
        to_play=1,
        is_terminal=False,
        value=0.0,
        legal=child_legal,
        logits=child_logits,
        sum_buf=sum_buf,
    )
    root.children[0] = child

    # The huge logit gap must survive one pending visit's perturbation, so
    # both descents pick the same second-ply edge and collide there.
    assert _select_interior(child, config, sum_buf, None) == 1

    pending: dict[int, tuple[_Node, npt.NDArray[np.int64]]] = {}
    kind1, path1, _state1, leaf1 = search._descend_vl(root, root_state, 0, pending)
    assert kind1 == "leaf"
    assert leaf1 is None
    assert [edge for _, edge in path1] == [0, 1]

    _add_pending(pending, path1, 1)

    kind2, _path2, _state2, _leaf2 = search._descend_vl(root, root_state, 0, pending)
    assert kind2 == "collision", "the depth-2 edge is already pending"

    _add_pending(pending, path1, -1)


# ---------------------------------------------------------------------------
# (g) width
# ---------------------------------------------------------------------------


def test_max_wave_width_matches_the_hand_derived_bounds() -> None:
    """The design §6 table, worked by hand for the production full search."""
    assert max_wave_width(32, 256, 8) == 64
    assert max_wave_width(32, 256, 16) == 64
    assert max_wave_width(32, 256, 4) == 51
    assert max_wave_width(32, 256, 0) == 33
    assert max_wave_width(8, 32, 0) == 8


def test_no_submitted_wave_ever_exceeds_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A black-box check over an actual search: every wave `_evaluate_wave`
    is asked to submit stays within `max_wave_width(config.m, config.n, b)`.
    """
    config = _vl_config(m=5, n=193, b=4, seed=43)
    search = GumbelSearch(SingleStub(), config, wave_evaluator=WaveStub())
    wave_sizes: list[int] = []
    original = GumbelSearch._evaluate_wave

    def recording(
        self: GumbelSearch,
        wave_evaluator: AnyWaveEvaluator,
        states: list[SearchState],
        masks: list[npt.NDArray[np.bool_]],
    ) -> Any:
        wave_sizes.append(len(states))
        return original(self, wave_evaluator, states, masks)

    monkeypatch.setattr(GumbelSearch, "_evaluate_wave", recording)
    search.search(_deep())

    assert wave_sizes, "the search never submitted a wave"
    bound = max_wave_width(config.m, config.n, config.virtual_loss_batch)
    assert max(wave_sizes) <= bound
