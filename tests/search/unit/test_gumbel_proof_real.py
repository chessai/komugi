"""KOM-221d: the proof-aware decision, pinned on the real 378-action position.

The KOM-221 regressions (``test_gumbel_proof_regressions.py``) drive toy
fixtures: four actions, a hand-built tree, a stub state. They say what the layer
*is*, but nothing about what it does on the position the ticket was opened
about. This module is the other half: the iteration-238 anchor game, white to
move, 378 legal engine actions, searched through the production seam with the
audit's own evaluator stubs.

The oracle is ``tests/search/unit/data/kom219_real_results.jsonl`` (the KOM-219 review's recorded table),
the KOM-215/219 audit's recorded table -- one row per audited configuration
(root filter x policy x budget x seed x schedule). The claims, in order:

* ``proof_mode="off"`` still **reproduces the audit row for row** on this
  position: same initial candidates, same action, same visit counts, same
  network-row count, same ``policy_target[83]``. KOM-221c changed nothing in off
  mode, and this is the statement of it on real move generation rather than on a
  toy;
* the active layer **never returns a refuted edge** and never leaves mass on
  one, on any of the audited configurations, while leaving every number that
  describes the *search* rather than the *decision* bit-identical to off mode;
* on the full root at ``m=32, n=256`` under the uniform policy the survivor
  sequential halving settled on is one the tree itself refutes -- the audit
  records black's marshal capture reached beneath it -- and the layer
  **overrules it**, which is exactly the KOM-219 C3 gap;
* on the filtered root (83 against the escape 5175) the layer **plays the
  escape** once 83 is refuted, with the target's whole mass on it;
* scalar and wave schedules agree **including diagnostics**; and
* at the fast budget, where the audit records no terminal at all, the layer
  cannot and does not act.

Everything is CPU-only. The searches are cached per (configuration, mode) and
the trees are dropped as soon as the edge intervals have been read off them: a
256-simulation tree over a 37341-wide action space is hundreds of megabytes, so
holding all sixty-four of them at once is not an option.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pytest

from komugi.engine.cyboard import board_from_fen
from komugi.engine.game import Game
from komugi.search import GumbelConfig, GumbelSearch, SearchResult, SearchState
from komugi.search.gumbel import _Node
from komugi.search.proofs import Interval, root_edge_bounds
from komugi.selfplay.adapter import GameState


@pytest.fixture(autouse=True, scope="module")
def _advanced_start_mode() -> Iterator[None]:
    """Run this module's tests from the advanced start position, then restore the class-level mode."""
    previous = Game._START_MODE  # noqa: SLF001
    Game.set_start_mode("advanced")
    try:
        yield
    finally:
        Game.set_start_mode(previous)

# ---------------------------------------------------------------------------
# The position, and the audit's fixtures over it (verbatim from
# the KOM-219 review's real_probe.py, re-spelled)
# ---------------------------------------------------------------------------

FEN: Final[str] = (
    "1|N:F|1|g:s:s||j:n:n|m3/3n|r:a|c3/"
    "3|r:w:w|j|i:f|3/1t1|f:k:a|5/9/1N7/"
    "|G:D:I||K:S||A:T|S5/M|D:N|6|R:D:D|/9 J2W1R1F1C1/d4 w 3 - 24"
)
"""The anchor game's position before ply 47. White to move, 378 legal actions."""

NUM_ACTIONS: Final[int] = 37341
"""The engine's action-space width."""

HISTORICAL: Final[int] = 83
"""White's historical ply-47 move, which allows the marshal capture."""

CAPTURE: Final[int] = 2493
"""Black's refutation: the marshal capture, terminal, white loses."""

ESCAPES: Final[tuple[int, int]] = (5175, 5176)
"""The two root moves that do not allow the capture."""

ESCAPE: Final[int] = ESCAPES[0]
"""The escape the filtered root offers beside 83."""

LOST: Final[float] = -1.0
"""An exact refutation, in the root mover's frame."""


class _Real:
    """The engine position as a search state, with the audit's root filter.

    Structurally a :class:`~komugi.search.state.SearchState` -- the protocol is
    matched, not inherited, which is the convention the other search fixtures in
    this directory follow.

    ``filtered`` narrows the *root* to ``[83, 5175]`` and nothing deeper, which
    is how the audit isolated the decision between the historical move and the
    escape from the 378-way draw. The move history is carried because the
    evaluator stubs key on it ("is this the root").
    """

    A: Final[int] = NUM_ACTIONS

    def __init__(
        self,
        state: GameState | None = None,
        history: tuple[int, ...] = (),
        filtered: bool = False,
    ) -> None:
        self.s = (
            state
            if state is not None
            else GameState(Game(board_from_fen(FEN)), 0.0)
        )
        self.h = history
        self.filtered = filtered

    def clone(self) -> _Real:
        return _Real(self.s.clone(), self.h, self.filtered)

    def legal_mask(self) -> npt.NDArray[np.bool_]:
        mask = self.s.legal_mask()
        if self.filtered and not self.h:
            out = np.zeros(self.A, dtype=np.bool_)
            out[[HISTORICAL, ESCAPE]] = mask[[HISTORICAL, ESCAPE]]
            return out
        return mask

    def to_play(self) -> int:
        return self.s.to_play()

    def is_terminal(self) -> bool:
        return self.s.is_terminal()

    def terminal_value(self) -> float:
        return self.s.terminal_value()

    def terminal_wdl(self) -> npt.NDArray[np.float64]:
        return self.s.terminal_wdl()

    def play(self, action: int) -> None:
        self.s.play(action)
        self.h += (action,)


_Answer = tuple[npt.NDArray[np.float32], float, npt.NDArray[np.float64]]


class _Eval:
    """The audit's evaluator stub: ``uniform`` zero logits, or ``misleading``.

    ``misleading`` is the KOM-219 adversary: at the root it prefers the
    historical 83 by ``+10`` and buries both escapes at ``-30``; at any black
    node it buries the marshal capture at ``-30``, so the refutation is the last
    move an ordinary search would look at. The value is a constant ``+1`` for
    the side to move at the root and ``-1`` for the other, i.e. the network is
    certain and wrong -- only a reached terminal can contradict it.
    """

    def __init__(self, policy: str) -> None:
        self.policy = policy
        self.calls = 0
        self.waves: list[int] = []

    def __call__(self, state: SearchState) -> _Answer:
        assert isinstance(state, _Real)
        assert not state.is_terminal()
        self.calls += 1
        logits = np.zeros(state.A, dtype=np.float32)
        if self.policy == "misleading":
            if not state.h:
                logits[HISTORICAL] = 10
                logits[list(ESCAPES)] = -30
            elif state.to_play() == 1:
                logits[CAPTURE] = -30
        value = 1.0 if state.to_play() == 0 else -1.0
        wdl = (
            np.array([1.0, 0.0, 0.0]) if value == 1 else np.array([0.0, 0.0, 1.0])
        )
        return logits, value, wdl

    def wave(self, states: Sequence[SearchState]) -> list[_Answer]:
        self.waves.append(len(states))
        return [self(state) for state in states]


class _Spy(GumbelSearch):
    """A search that keeps the root node and the *initial* candidate set.

    Sequential halving cuts ``survivors`` down in place, so the set the draw
    originally offered -- the proof layer's rescue pool -- has to be copied on
    this side of the call, which is also where the audit took it.
    """

    candidates: list[int]
    root: _Node

    def _sequential_halving(
        self,
        root: _Node,
        root_state: SearchState,
        survivors: list[int],
        gumbel: npt.NDArray[np.float64],
    ) -> int:
        self.candidates = list(survivors)
        self.root = root
        return super()._sequential_halving(root, root_state, survivors, gumbel)


# ---------------------------------------------------------------------------
# The recorded table, and the runs it is compared against
# ---------------------------------------------------------------------------

_EVIDENCE: Final[Path] = (
    Path(__file__).resolve().parent / "data" / "kom219_real_results.jsonl"
)


def _load_rows() -> list[dict[str, Any]]:
    """Return the audited configurations, dropping the leading control line.

    The recorded file begins with the dev-shell banner emitted by the capture
    run, so non-JSON lines are skipped rather than parsed.
    """
    rows: list[dict[str, Any]] = []
    with _EVIDENCE.open() as handle:
        for line in handle:
            if not line.strip().startswith("{"):
                continue
            row: dict[str, Any] = json.loads(line)
            if "control" in row:
                continue
            rows.append(row)
    assert rows, f"no audited rows in {_EVIDENCE}"
    return rows


ROWS: Final[list[dict[str, Any]]] = _load_rows()

FAST: Final[tuple[int, int]] = (8, 32)
FULL: Final[tuple[int, int]] = (32, 256)


def _id(row: dict[str, Any]) -> str:
    """Return a stable, readable parametrisation id for `row`."""
    return (
        f"{'filtered' if row['filtered_root_83_5175'] else 'full'}"
        f"-{row['policy']}-m{row['m']}n{row['n']}-seed{row['seed']}"
        f"-{'wave' if row['wave'] else 'scalar'}"
    )


def _key(row: dict[str, Any]) -> tuple[bool, str, int, int, int, bool]:
    """Return the configuration `row` names, without its recorded answers."""
    return (
        bool(row["filtered_root_83_5175"]),
        str(row["policy"]),
        int(row["m"]),
        int(row["n"]),
        int(row["seed"]),
        bool(row["wave"]),
    )


def _select(
    *,
    filtered: bool | None = None,
    policy: str | None = None,
    budget: tuple[int, int] | None = None,
    seed: int | None = None,
    wave: bool | None = None,
    predicate: str | None = None,
) -> list[dict[str, Any]]:
    """Return the audited rows matching every constraint given."""
    chosen: list[dict[str, Any]] = []
    for row in ROWS:
        if filtered is not None and bool(row["filtered_root_83_5175"]) != filtered:
            continue
        if policy is not None and row["policy"] != policy:
            continue
        if budget is not None and (row["m"], row["n"]) != budget:
            continue
        if seed is not None and row["seed"] != seed:
            continue
        if wave is not None and bool(row["wave"]) != wave:
            continue
        if predicate == "no_terminal" and row["terminal_backups"] != 0:
            continue
        chosen.append(row)
    assert chosen, "empty selection: the audit table changed shape"
    return chosen


def _twin(row: dict[str, Any]) -> dict[str, Any]:
    """Return `row`'s counterpart under the other evaluation schedule."""
    wanted = (*_key(row)[:5], not bool(row["wave"]))
    for other in ROWS:
        if _key(other) == wanted:
            return other
    raise AssertionError(f"no schedule twin for {_id(row)}")


@dataclass(frozen=True)
class _Run:
    """One finished search, reduced to what the assertions need.

    The tree itself is **not** kept: :attr:`bounds` is read off the root while
    it is still alive and the node graph is dropped with the local, because a
    ``n=256`` tree over this action space costs hundreds of megabytes and the
    module runs sixty-four of them.
    """

    result: SearchResult
    candidates: list[int]
    bounds: dict[int, Interval]
    eval_rows: int
    wave_sizes: list[int]


_RUNS: Final[dict[tuple[bool, str, int, int, int, bool, str], _Run]] = {}


def _run(row: dict[str, Any], proof_mode: str) -> _Run:
    """Return the search `row` names under `proof_mode`, computed once."""
    cache_key = (*_key(row), proof_mode)
    cached = _RUNS.get(cache_key)
    if cached is not None:
        return cached
    filtered, policy, m, n, seed, wave = _key(row)
    evaluator = _Eval(policy)
    search = _Spy(
        evaluator,
        GumbelConfig(NUM_ACTIONS, m, n, seed, proof_mode=proof_mode),
        wave_evaluator=evaluator.wave if wave else None,
    )
    result = search.search(_Real(filtered=filtered))
    run = _Run(
        result=result,
        candidates=list(search.candidates),
        bounds=root_edge_bounds(search.root),
        eval_rows=evaluator.calls,
        wave_sizes=list(evaluator.waves),
    )
    _RUNS[cache_key] = run
    return run


def _visits(result: SearchResult) -> dict[int, int]:
    """Return the nonzero root visit counts of `result` as ``{action: count}``."""
    return {
        int(action): int(result.visit_counts[action])
        for action in np.flatnonzero(result.visit_counts)
    }


def _recorded_visits(row: dict[str, Any]) -> dict[int, int]:
    """Return `row`'s recorded visit counts with integer keys (JSON has strings)."""
    return {int(action): int(count) for action, count in row["visits"].items()}


def _refuted(bounds: dict[int, Interval]) -> list[int]:
    """Return the root edges the tree proves lost, i.e. those with ``U == -1``."""
    return [action for action, (_, upper) in bounds.items() if upper == LOST]


# ---------------------------------------------------------------------------
# off mode is still the audited search, on the real position
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", ROWS, ids=_id)
def test_off_reproduces_the_audit(row: dict[str, Any]) -> None:
    """``proof_mode="off"`` reproduces the KOM-219 table row for row.

    Every number the audit recorded about the *search* -- the candidate set the
    draw offered, the action, the visit counts, the network rows spent, the
    mass the target put on the historical move -- and not a re-derivation of
    them: the file on disk is the oracle, so a KOM-221 change that perturbed the
    legacy path on real move generation fails here even if the toy fixtures
    still agree.
    """
    run = _run(row, "off")
    assert run.candidates == row["candidates"]
    assert run.result.action == row["action"]
    assert _visits(run.result) == _recorded_visits(row)
    assert run.eval_rows == row["eval_rows"]
    # The wave schedule's chunk sizes as the audit recorded them: the scalar
    # rows recorded none, so this also pins that the schedule seam is the one
    # the configuration asked for.
    assert run.wave_sizes == row["wave_sizes"]
    assert float(run.result.policy_target[HISTORICAL]) == pytest.approx(
        row["policy83"]
    )
    assert run.result.diagnostics is None


# ---------------------------------------------------------------------------
# the active layer, over the whole audited matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", ROWS, ids=_id)
def test_active_never_plays_a_refuted_edge(row: dict[str, Any]) -> None:
    """No configuration plays, or trains on, an edge the tree proves lost.

    The refutations are read from the finished tree by
    :func:`komugi.search.proofs.root_edge_bounds` -- reached terminals only, no
    evaluator value and no visit count -- so this is the layer's own evidence
    used against it. Alongside: everything that describes the search rather than
    the decision is bit-identical to the off-mode run of the same configuration,
    which is what "the layer reads the tree and does not touch it" means
    operationally.
    """
    active = _run(row, "interval_v1").result
    off = _run(row, "off").result
    bounds = _run(row, "interval_v1").bounds
    refuted = _refuted(bounds)

    assert active.action not in refuted
    for action in refuted:
        assert float(active.policy_target[action]) == 0.0, (
            f"action {action} is proved lost yet keeps target mass"
        )
    assert float(active.policy_target.sum()) == pytest.approx(1.0, abs=1e-6)

    assert np.array_equal(active.visit_counts, off.visit_counts)
    assert active.sims_used == off.sims_used
    assert active.root_value == off.root_value
    assert np.array_equal(active.root_prior_logits, off.root_prior_logits)

    assert active.diagnostics is not None
    assert active.diagnostics.identity.decision_id == "gumbel_sh_interval_v1"
    assert active.diagnostics.ordinary_sims_used == off.sims_used
    assert active.diagnostics.root_nn_rows == 1
    assert (
        active.diagnostics.root_nn_rows + active.diagnostics.ordinary_nn_rows
        == row["eval_rows"]
    )


@pytest.mark.parametrize(
    "row", _select(filtered=False, policy="uniform", budget=FULL), ids=_id
)
def test_full_root_uniform_rescue(row: dict[str, Any]) -> None:
    """On the full root at ``m=32, n=256`` the refuted survivor is overruled.

    This is the KOM-219 C3 gap on the real position: the audit records the
    marshal capture reached beneath the very edge sequential halving settled on
    (``terminal_paths``), and the pre-KOM-221 search played it anyway because
    the halving's elimination is irreversible.

    Deliberately **not** asserted: that the replacement is safe. Interval
    inference over reached terminals can only exclude the proved-lost edges; the
    edge it falls back to is ``UNKNOWN``, and calling it safe would be a claim
    this layer does not make (KOM-220 is where a searched guarantee comes from).
    """
    off = _run(row, "off").result
    run = _run(row, "interval_v1")
    active = run.result

    assert off.action in _refuted(run.bounds), (
        "the audit's premise changed: the legacy survivor is no longer refuted"
    )
    assert active.diagnostics is not None
    assert active.diagnostics.legacy_action == off.action
    assert active.action != off.action
    assert active.diagnostics.rescue_scope in ("original_candidates", "full_root")
    assert active.diagnostics.proof_excluded_actions >= 1


@pytest.mark.parametrize("row", _select(filtered=True), ids=_id)
def test_filtered_control(row: dict[str, Any]) -> None:
    """With the root cut to ``[83, 5175]``, a refuted 83 hands everything to 5175.

    **5175 is UNKNOWN, not proved safe.** The tree reaches no terminal beneath
    it, so the layer has no evidence about it at all; it is chosen because it is
    the only edge left once 83 is proved lost, which is a statement about 83 and
    not about 5175.

    ``rescue_scope`` is ``original_candidates`` exactly when the ordinary search
    picked the refuted 83 and the layer had to bring the eliminated escape back.
    Under the uniform policy at the full budget the halving already settles on
    5175, so there is nothing to rescue and the documented scope is ``none``
    ("the layer changed nothing") -- see tickets/KOM-221.md (221d)
    ticket.
    """
    off = _run(row, "off").result
    run = _run(row, "interval_v1")
    active = run.result
    # The premise is the audit's, not this run's: the interval layer must refute
    # 83 exactly when the recorded search reached the capture beneath it, so a
    # tree that stopped finding the refutation fails here rather than skipping.
    reached = f"[{HISTORICAL}, {CAPTURE}]" in row["terminal_paths"]
    assert (run.bounds[HISTORICAL][1] == LOST) == reached
    if not reached:
        pytest.skip("the capture is not reached at this budget: 83 is UNKNOWN")

    assert active.action == ESCAPE
    # The escape is UNKNOWN, not proved safe: the layer must not have narrowed it
    # (verifier finding, 2026-09-17).
    assert run.bounds[ESCAPE] == (-1.0, 1.0)
    assert float(active.policy_target[ESCAPE]) == 1.0
    assert float(active.policy_target[HISTORICAL]) == 0.0
    assert active.diagnostics is not None
    assert active.diagnostics.rescue_scope == (
        "original_candidates" if off.action == HISTORICAL else "none"
    )


@pytest.mark.parametrize(
    "row", _select(filtered=False, policy="misleading", budget=FULL), ids=_id
)
def test_misleading_full_root(row: dict[str, Any]) -> None:
    """The adversarial prior gets 83 searched -- and dropped once it is refuted.

    The prior pushes 83 into the candidate set at the root and buries the
    capture beneath it, which is the whole point of the fixture. Whether 256
    simulations over a 378-way root actually reach the capture is a property of
    the *budget*, not of this layer: where the audit records no terminal the
    case is reported ``xfail``, because the guarantee that the refutation is
    found belongs to KOM-220's verification playouts.
    """
    run = _run(row, "interval_v1")
    assert HISTORICAL in run.candidates
    if run.bounds[HISTORICAL][1] != LOST:
        pytest.xfail("capture not reached at this seed")
    assert float(run.result.policy_target[HISTORICAL]) == 0.0
    assert run.result.action != HISTORICAL


@pytest.mark.parametrize("row", _select(wave=False), ids=_id)
def test_scalar_wave_equal(row: dict[str, Any]) -> None:
    """The two schedules agree on every active configuration, diagnostics included.

    :class:`SearchResult` equality covers the decision, the target, the counts,
    the readouts *and* :attr:`SearchResult.diagnostics`, so a wave schedule that
    reordered simulations into a different tree -- and therefore into different
    intervals, a different rescue scope or a different excluded count -- fails
    here rather than silently training on a second distribution.
    """
    scalar = _run(row, "interval_v1").result
    wave = _run(_twin(row), "interval_v1").result
    assert scalar == wave
    assert scalar.diagnostics is not None and wave.diagnostics is not None
    assert scalar.diagnostics == wave.diagnostics


@pytest.mark.parametrize(
    "row", _select(budget=FAST, predicate="no_terminal"), ids=_id
)
def test_fast_unchanged(row: dict[str, Any]) -> None:
    """Where no terminal was reached, the layer cannot act -- and does not.

    A proof layer with no proof has nothing to exclude: the admissible set is
    every offered edge, so the decision and the target have to be the ordinary
    search's. The one thing that does differ is the provenance -- off mode
    reports ``diagnostics is None``, active mode reports a filled record naming
    the algorithm -- because "which layer produced this row" is a fact about the
    run even when the layer changed nothing.
    """
    assert row["terminal_backups"] == 0
    run = _run(row, "interval_v1")
    off = _run(row, "off").result
    active = run.result

    assert not _refuted(run.bounds)
    assert active.action == off.action
    assert np.array_equal(active.visit_counts, off.visit_counts)
    np.testing.assert_allclose(
        active.policy_target, off.policy_target, rtol=1e-6, atol=1e-8
    )
    assert off.diagnostics is None
    assert active.diagnostics is not None
    assert active.diagnostics.legacy_action is None
    assert active.diagnostics.rescue_scope == "none"
    assert active.diagnostics.proof_excluded_actions == 0
