"""KOM-1223 unit 3b (review F9): proofs._resolve made O(children).

Property test: the new `_resolve` (which calls `_node_bound` over only each
node's ATTACHED children) must agree, bound for bound, with a verbatim copy
of the full-`L`-edge scan `_resolve` replaced by this unit. The oracle below
is that old code, copied as it stood before this unit (not imported, since
the unit removes it from `proofs.py`), reusing only the helpers this unit
left untouched (`_map_to_parent`, `_terminal_interval`, `UNKNOWN`).
"""
from __future__ import annotations

import math
import random
import struct
from dataclasses import dataclass, field

import numpy as np

from komugi.search import proofs
from komugi.search.proofs import Interval, ProofNode, UNKNOWN

_TREES = 600
_SEED = 1223


def _bits(value: float) -> bytes:
    return struct.pack("<d", value)


def _assert_interval_bit_exact(actual: Interval, expected: Interval) -> None:
    assert _bits(actual[0]) == _bits(expected[0]) and _bits(actual[1]) == _bits(
        expected[1]
    ), (actual, expected)


def _is_negative_zero(value: float) -> bool:
    return value == 0.0 and math.copysign(1.0, value) < 0.0


def _is_positive_zero(value: float) -> bool:
    return value == 0.0 and math.copysign(1.0, value) > 0.0


@dataclass
class _FakeNode:
    to_play: int
    is_terminal: bool
    value: float
    legal: np.ndarray
    children: dict[int, "_FakeNode"] = field(default_factory=dict)


# --- oracle: the full-L-edge `_resolve` this unit replaces, copied verbatim ---


def _oracle_offered_edges(node: ProofNode) -> list[int]:
    return [int(action) for action in np.flatnonzero(node.legal)]


def _oracle_edge_interval(
    node: ProofNode, action: int, resolved: dict[int, Interval]
) -> Interval:
    child = node.children.get(action)
    if child is None:
        return UNKNOWN
    return proofs._map_to_parent(node, child, resolved[id(child)])


def _oracle_resolve(root: ProofNode) -> dict[int, Interval]:
    resolved: dict[int, Interval] = {}
    stack: list[tuple[ProofNode, bool]] = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        key = id(node)
        if key in resolved:
            continue
        if node.is_terminal:
            resolved[key] = proofs._terminal_interval(node)
            continue
        edges = _oracle_offered_edges(node)
        if not edges:
            raise ValueError("nonterminal zero-legal")
        if not expanded:
            stack.append((node, True))
            for action in edges:
                child = node.children.get(action)
                if child is not None and id(child) not in resolved:
                    stack.append((child, False))
            continue
        lower = -1.0
        upper = -1.0
        for action in edges:
            edge_lower, edge_upper = _oracle_edge_interval(node, action, resolved)
            lower = max(lower, edge_lower)
            upper = max(upper, edge_upper)
        resolved[key] = (lower, upper)
    return resolved


# --- random tree generation ---


def _make_terminal(rng: random.Random, to_play: int) -> _FakeNode:
    value = rng.choice(
        [-1.0, 0.0, 1.0, rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]
    )
    return _FakeNode(
        to_play=to_play,
        is_terminal=True,
        value=value,
        legal=np.zeros(0, dtype=np.bool_),
    )


def _make_nonterminal(rng: random.Random, to_play: int, remaining_depth: int, force_depth: int) -> _FakeNode:
    width = rng.randint(1, 4)
    legal = np.zeros(width, dtype=np.bool_)
    legal_count = rng.randint(1, width)
    legal_actions = rng.sample(range(width), legal_count)
    for action in legal_actions:
        legal[action] = True

    attached_count = rng.randint(0, min(legal_count, 2))
    attached_actions = rng.sample(legal_actions, attached_count)

    children: dict[int, _FakeNode] = {}
    for action in attached_actions:
        child_to_play = to_play if rng.random() < 0.5 else 1 - to_play
        children[action] = _generate_node(
            rng, child_to_play, remaining_depth - 1, force_depth - 1
        )

    node = _FakeNode(to_play=to_play, is_terminal=False, value=0.0, legal=legal)
    node.children = children
    return node


def _generate_node(
    rng: random.Random, to_play: int, remaining_depth: int, force_depth: int
) -> _FakeNode:
    if remaining_depth <= 0:
        return _make_terminal(rng, to_play)
    if force_depth <= 0 and rng.random() < 0.35:
        return _make_terminal(rng, to_play)
    return _make_nonterminal(rng, to_play, remaining_depth, force_depth)


def _generate_tree(rng: random.Random) -> _FakeNode:
    force_depth = rng.randint(3, 4)
    remaining_depth = force_depth + rng.randint(0, 1)
    to_play = rng.randint(0, 1)
    return _make_nonterminal(rng, to_play, remaining_depth, force_depth)


def _collect(node: _FakeNode, seen: set[int]) -> None:
    if id(node) in seen:
        return
    seen.add(id(node))
    for child in node.children.values():
        _collect(child, seen)


def test_node_bound_matches_full_edge_oracle_on_random_trees() -> None:
    rng = random.Random(_SEED)
    checked_trees = 0
    saw_zero_attached = False
    saw_all_attached = False
    saw_legal_count_one = False
    while checked_trees < _TREES:
        root = _generate_tree(rng)
        expected = _oracle_resolve(root)
        actual = proofs._resolve(root)

        seen: set[int] = set()
        _collect(root, seen)
        assert set(expected.keys()) == seen
        assert set(actual.keys()) == seen
        for key in seen:
            _assert_interval_bit_exact(actual[key], expected[key])

        checked_trees += 1

        def _walk(node: _FakeNode) -> None:
            nonlocal saw_zero_attached, saw_all_attached, saw_legal_count_one
            if not node.is_terminal:
                legal_count = int(node.legal.sum())
                if legal_count == 1:
                    saw_legal_count_one = True
                if len(node.children) == 0:
                    saw_zero_attached = True
                if len(node.children) == legal_count:
                    saw_all_attached = True
            for child in node.children.values():
                _walk(child)

        _walk(root)

    assert checked_trees >= 500
    assert saw_zero_attached
    assert saw_all_attached
    assert saw_legal_count_one


def test_node_bound_matches_oracle_via_node_bounds_and_root_edge_bounds() -> None:
    rng = random.Random(_SEED + 1)
    for _ in range(50):
        root = _generate_tree(rng)
        expected_root = _oracle_resolve(root)[id(root)]
        _assert_interval_bit_exact(proofs.node_bounds(root), expected_root)

        expected_resolved = _oracle_resolve(root)
        expected_edges = {
            action: _oracle_edge_interval(root, action, expected_resolved)
            for action in _oracle_offered_edges(root)
        }
        actual_edges = proofs.root_edge_bounds(root)
        assert set(actual_edges) == set(expected_edges)
        for action in expected_edges:
            _assert_interval_bit_exact(actual_edges[action], expected_edges[action])


# --- deterministic signed-zero tie trees ---
#
# `_resolve` (KOM-1223 unit 3b) walks each node's ATTACHED children in dict
# insertion order. The old full-edge scan this unit replaced visited offered
# edges in ASCENDING ACTION order, and Python's `max` keeps the FIRST of
# equal values. A draw (value 0.0) terminal maps to (0.0, 0.0) when the child
# shares its parent's mover and to (-0.0, -0.0) when it doesn't
# (`_map_to_parent` negates (0.0, 0.0) into (-0.0, -0.0)), so a +0.0/-0.0 tie
# between two attached children resolves to a different SIGN OF ZERO
# depending on which order they are visited in, even though `==` can't see
# the difference. These trees build `children` with insertion order reversed
# from ascending action order so the two orderings disagree, at two
# different depths, and on both signs.


def _draw_leaf(to_play: int) -> _FakeNode:
    return _FakeNode(
        to_play=to_play, is_terminal=True, value=0.0, legal=np.zeros(0, dtype=np.bool_)
    )


def _signed_zero_tree_negative() -> _FakeNode:
    """Root's oracle bound is exactly (-0.0, -0.0): tie resolved at depth 1."""
    opponent_draw = _draw_leaf(to_play=1)  # maps to (-0.0, -0.0) in root's frame
    same_mover_draw = _draw_leaf(to_play=0)  # maps to (0.0, 0.0) in root's frame
    children: dict[int, _FakeNode] = {}
    children[1] = same_mover_draw  # inserted before action 0: reversed order
    children[0] = opponent_draw
    return _FakeNode(
        to_play=0,
        is_terminal=False,
        value=0.0,
        legal=np.array([True, True]),
        children=children,
    )


def _signed_zero_tree_positive() -> _FakeNode:
    """Root's oracle bound is exactly (0.0, 0.0): tie resolved at depth 1."""
    same_mover_draw = _draw_leaf(to_play=0)  # maps to (0.0, 0.0) in root's frame
    opponent_draw = _draw_leaf(to_play=1)  # maps to (-0.0, -0.0) in root's frame
    children: dict[int, _FakeNode] = {}
    children[1] = opponent_draw  # inserted before action 0: reversed order
    children[0] = same_mover_draw
    return _FakeNode(
        to_play=0,
        is_terminal=False,
        value=0.0,
        legal=np.array([True, True]),
        children=children,
    )


def _signed_zero_tree_nested() -> _FakeNode:
    """Same tie as `_signed_zero_tree_negative`, one level deeper (mixed depth)."""
    inner = _signed_zero_tree_negative()
    return _FakeNode(
        to_play=0,
        is_terminal=False,
        value=0.0,
        legal=np.array([True]),
        children={0: inner},
    )


def test_node_bound_signed_zero_tie_order_matches_oracle() -> None:
    """A +0.0/-0.0 tie among attached children must resolve exactly as the old
    ascending-action-order scan did, not whatever dict insertion order gives.
    Fails if `_resolve`/`_node_bound` ever iterate `node.children` out of
    ascending action order again.
    """
    trees = [
        _signed_zero_tree_negative(),
        _signed_zero_tree_positive(),
        _signed_zero_tree_nested(),
    ]
    saw_negative_zero = False
    saw_positive_zero = False
    for root in trees:
        expected = _oracle_resolve(root)
        actual = proofs._resolve(root)

        seen: set[int] = set()
        _collect(root, seen)
        assert set(expected.keys()) == seen
        assert set(actual.keys()) == seen
        for key in seen:
            _assert_interval_bit_exact(actual[key], expected[key])

        root_bound = expected[id(root)]
        if _is_negative_zero(root_bound[0]) and _is_negative_zero(root_bound[1]):
            saw_negative_zero = True
        if _is_positive_zero(root_bound[0]) and _is_positive_zero(root_bound[1]):
            saw_positive_zero = True

    assert saw_negative_zero
    assert saw_positive_zero
