"""KOM-220b: the tactical survey, pinned on the real 378-action position.

``test_gumbel_tactical_discovery.py`` drives the KOM-220 survey over toy
providers and hand-built states: it says what the layer *is*. This module is the
other half, and the one the ticket was opened about -- the iteration-238 anchor
game, white to move, 378 legal engine actions, searched through the production
seam with the **production provider**
(:class:`komugi.selfplay.tactical.GameMarshalCaptureProvider`, KOM-222) and the
KOM-219 audit's own evaluator stubs.

The claims, in order:

* the survey **finds the refutation the ordinary search misses**. Under the
  adversarial prior at ``m=32, n=256`` the audit records *no terminal at all*
  (``terminal_backups == 0``, ``eval_rows == 257``): 256 simulations over a
  378-way root never reach black's marshal capture, because the prior buries it
  at ``-30``. With discovery on, ``83 -> 2493`` is in the tree **before the
  first simulation**, backed up as a real terminal, and the proof layer drops
  83 from the decision and from the training target;
* on the filtered root (83 against the escape 5175) the same survey refutes 83
  at every budget, seed and schedule, and the escape takes the whole target --
  5175 being **UNKNOWN, not proved safe**;
* under the uniform prior the survey covers its whole declared scope -- one
  clone/play per initial candidate, a child attached for each -- and counts a
  witness only where a verified capture was actually found;
* the **row ceiling** holds on real move generation: a survey that finds
  nothing costs one network row per initial candidate and not one more, so the
  whole search is ``1 + K + n`` rows (41 at the fast budget, 289 at the full
  one), and the production provider can only spend fewer;
* scalar and wave agree on every configuration, diagnostics included;
* the audited ``proof_mode="off"`` rows still reproduce byte for byte -- KOM-220
  added a layer, it did not move the floor; and
* the production provider **refuses a state that is not a**
  :class:`~komugi.selfplay.adapter.GameState`, at wiring time, before the
  evaluator is asked anything.

The position, the evaluator stubs and the recorded table are the audit's own,
loaded out of ``test_gumbel_proof_real.py`` by path rather than re-spelled here:
``tests/`` is not a package, so the import goes through
``importlib.util.spec_from_file_location``. What this module cannot reuse is the
audit's ``_Real`` wrapper -- the production provider accepts ``GameState``
instances *only* -- so the states below are ``GameState`` **subclasses**, which
is also what makes the root filter of the control a real state rather than a
structural stand-in.

Everything is CPU-only, every search is cached per configuration, and no tree
outlives the call that built it: a 256-simulation tree over a 37341-wide action
space is hundreds of megabytes, so the assertions read off a small snapshot
taken between the survey and sequential halving plus the finished result.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Self

import numpy as np
import numpy.typing as npt
import pytest

from komugi.engine.cyboard import board_from_fen
from komugi.engine.game import Game
from komugi.search import GumbelConfig, GumbelSearch, SearchResult, SearchState
from komugi.search.gumbel import _Node
from komugi.search.proofs import Interval, root_edge_bounds
from komugi.search.tactical import TacticalProvider
from komugi.selfplay.adapter import GameState
from komugi.selfplay.tactical import GameMarshalCaptureProvider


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
# The audit's fixtures, loaded from the file that already spells them
# ---------------------------------------------------------------------------

_AUDIT_PATH: Final[Path] = Path(__file__).with_name("test_gumbel_proof_real.py")


def _load_audit() -> Any:
    """Return ``test_gumbel_proof_real`` as a module, loaded by path.

    ``tests/`` is not a package and has no ``conftest`` that makes it one, so
    the sibling module is loaded the way a non-package file has to be: a spec
    from its location, registered in ``sys.modules`` under a name that cannot
    collide with pytest's own import of the same file, then executed. Loading
    it rather than copying the FEN, the evaluator stubs and the jsonl reader
    keeps ONE definition of the audited position in the tree -- a second copy
    that drifted would make this module agree with itself about a position the
    audit no longer describes.
    """
    spec = importlib.util.spec_from_file_location(
        "kom220b_audit_fixtures", _AUDIT_PATH
    )
    assert spec is not None and spec.loader is not None, (
        f"cannot load the audit fixtures from {_AUDIT_PATH}"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_AUDIT: Final[Any] = _load_audit()

FEN: Final[str] = _AUDIT.FEN
"""The anchor game's position before ply 47. White to move, 378 legal actions."""

NUM_ACTIONS: Final[int] = _AUDIT.NUM_ACTIONS
HISTORICAL: Final[int] = _AUDIT.HISTORICAL
CAPTURE: Final[int] = _AUDIT.CAPTURE
ESCAPE: Final[int] = _AUDIT.ESCAPE
ESCAPES: Final[tuple[int, int]] = _AUDIT.ESCAPES
LOST: Final[float] = _AUDIT.LOST
ROWS: Final[list[dict[str, Any]]] = _AUDIT.ROWS
FAST: Final[tuple[int, int]] = _AUDIT.FAST
FULL: Final[tuple[int, int]] = _AUDIT.FULL

NUM_LEGAL: Final[int] = 378
"""Legal engine actions at the unfiltered root, as the KOM-215/219 audit found.

Pinned as a constant because every row-count claim below is arithmetic over
``K = min(m, num_legal)``: a position that stopped offering 378 actions would
make ``1 + K + n`` describe a different search, and
:func:`test_the_position_is_the_audited_one` fails rather than letting the
ceilings quietly re-derive themselves.
"""

SEEDS: Final[tuple[int, int]] = (0, 7)
"""The audit's two seeds. Both, everywhere: a survey that only works on one
draw is a coincidence, not a layer."""


# ---------------------------------------------------------------------------
# The position as a real GameState (the production provider accepts nothing else)
# ---------------------------------------------------------------------------


class _RealState(GameState):
    """The engine position as a :class:`GameState` that counts its own plies.

    Two reasons it is a **subclass** rather than the audit's structural
    ``_Real`` wrapper:

    * :meth:`GameMarshalCaptureProvider.validate_state` narrows with
      ``isinstance``, so only a real ``GameState`` reaches the provider at all
      -- which is the contract :func:`test_provider_refuses_the_audit_wrapper`
      pins from the other side; and
    * the audit's evaluator stubs key on "is this the root", which the wrapper
      answered from a move history it kept itself. ``GameState`` keeps none, so
      the ply counter below is that history reduced to the one bit the stubs
      use.

    :meth:`GameState.clone` hard-codes its own class, so it is overridden here:
    a clone that dropped back to the base would lose the counter (and, in
    :class:`FilteredRoot`, the root filter) at the first ``clone().play()`` the
    search performs, which is every interior node of both trees.
    """

    def __init__(self, game: Game, draw_score: float, *, plies: int = 0) -> None:
        super().__init__(game, draw_score)
        self.plies = plies
        """Moves played since this state was built, i.e. ``0`` at the root."""

    def clone(self) -> Self:
        """Return an independent copy of this state, counter and class kept."""
        return type(self)(self.game.clone(), self.draw_score, plies=self.plies)

    def play(self, action: int, *, keep_root: bool = False) -> None:
        """Advance the engine and the ply counter together."""
        super().play(action, keep_root=keep_root)
        self.plies += 1


class FilteredRoot(_RealState):
    """The audit's root filter as a real state: only ``[83, 5175]``, at the root.

    The narrowing applies while no move has been played and nowhere deeper --
    ``plies`` is the test, and it is carried across ``clone`` and bumped by
    ``play``, so the child of either edge sees the engine's true legal set. This
    is the audit's ``filtered_root_83_5175`` column, re-expressed as a
    ``GameState`` subclass so that the production provider will look at it.

    The filter is an intersection, never a widening: each of the two ids keeps
    whatever the engine said about it, so a position where one of them stopped
    being legal produces a one-action root and not a fabricated move.
    """

    def legal_mask(self) -> npt.NDArray[np.bool_]:
        """Return the engine's mask, cut to ``[83, 5175]`` while at the root."""
        mask = super().legal_mask()
        if self.plies:
            return mask
        out = np.zeros(mask.shape, dtype=np.bool_)
        out[[HISTORICAL, ESCAPE]] = mask[[HISTORICAL, ESCAPE]]
        return out


def _root(*, filtered: bool) -> _RealState:
    """Return the anchor position, optionally wearing the audit's root filter."""
    game = Game(board_from_fen(FEN))
    if filtered:
        return FilteredRoot(game, 0.0)
    return _RealState(game, 0.0)


_Answer = tuple[npt.NDArray[np.float32], float, npt.NDArray[np.float64]]


class _Eval:
    """The audit's evaluator stub: ``uniform`` zero logits, or ``misleading``.

    Verbatim in behaviour with ``test_gumbel_proof_real.py``'s, with the one
    adaptation the production provider forces: "is this the root" is read off
    :attr:`_RealState.plies` rather than off the wrapper's move history.

    ``misleading`` is the KOM-219 adversary: at the root it prefers the
    historical 83 by ``+10`` and buries both escapes at ``-30``; at any black
    node it buries the marshal capture at ``-30``, so the refutation is the last
    move an ordinary search would look at. The value is a constant ``+1`` for
    the side to move at the root and ``-1`` for the other, i.e. the network is
    certain and wrong -- only a reached terminal can contradict it.

    The ``assert not state.is_terminal()`` is a claim about the *survey*: a
    witness is attached from the game's own outcome and must cost no network
    row, so an evaluator that were ever handed a finished position fails here
    rather than in a row count.
    """

    def __init__(self, policy: str) -> None:
        self.policy = policy
        self.calls = 0
        self.waves: list[int] = []

    def __call__(self, state: SearchState) -> _Answer:
        assert isinstance(state, _RealState)
        assert not state.is_terminal()
        self.calls += 1
        logits = np.zeros(NUM_ACTIONS, dtype=np.float32)
        if self.policy == "misleading":
            if state.plies == 0:
                logits[HISTORICAL] = 10
                logits[list(ESCAPES)] = -30
            elif state.to_play() == 1:
                logits[CAPTURE] = -30
        value = 1.0 if state.to_play() == 0 else -1.0
        wdl = np.array([1.0, 0.0, 0.0]) if value == 1 else np.array([0.0, 0.0, 1.0])
        return logits, value, wdl

    def wave(self, states: Sequence[SearchState]) -> list[_Answer]:
        self.waves.append(len(states))
        return [self(state) for state in states]


class _NoCandidates:
    """A provider that is consulted everywhere and offers nothing, ever.

    The control for the row ceiling: it satisfies
    :class:`~komugi.search.tactical.TacticalProvider` and returns the empty
    tuple at every state, so the survey runs its full child pass -- one
    clone/play and one evaluation per initial candidate -- and verifies
    nothing. That isolates the survey's *floor* cost from whatever the real
    provider happens to find on this position.

    :meth:`terminal_winner` raises: with no candidate there is no probe, so a
    call to it would mean the survey verified something nobody proposed.
    """

    provider_id: str = "none-v1"

    def __init__(self) -> None:
        self.calls = 0

    def validate_state(self, state: SearchState) -> None:
        """Accept the same states the production provider does, and no others."""
        if not isinstance(state, GameState):
            raise TypeError(
                f"{self.provider_id} requires a komugi.selfplay.adapter."
                f"GameState, got {type(state).__name__}"
            )

    def candidate_actions(
        self, state: SearchState, legal_mask: npt.NDArray[np.bool_]
    ) -> tuple[int, ...]:
        """Return no candidates, having looked at nothing."""
        self.validate_state(state)
        self.calls += 1
        return ()

    def terminal_winner(self, terminal_state: SearchState) -> int | None:
        """Unreachable: nothing was proposed, so nothing can be verified."""
        raise AssertionError(
            "terminal_winner was called although this provider offered no "
            "candidate to probe"
        )


# ---------------------------------------------------------------------------
# One search, reduced to what the assertions need
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Snapshot:
    """The root as the survey left it, read **between** the survey and halving.

    Everything here is a fact about the KOM-220 layer alone: sequential halving
    has not run yet, so these visits, these value sums and these attached
    children are the survey's and nobody else's. Small by construction -- ids
    and floats, no nodes -- because the tree it was read from is dropped as soon
    as the search returns.

    Args:
        candidates: The candidate list as halving received it, i.e. the draw's
            ``K`` actions plus at most one root witness the survey appended.
        attached: The root actions the survey gave a child node to.
        visits: Nonzero root child visit counts, ``{action: count}``.
        value_sums: The matching root ``W(a)``, in the root mover's frame.
        replies: Per surveyed candidate, the reply ids attached beneath it.
        terminal_replies: The subset of :attr:`replies` whose node is terminal
            -- a witness is terminal evidence or it is nothing.
        reply_q: Per surveyed candidate, ``W/N`` of the attached reply **at the
            child node**, i.e. in the replying player's own frame.
    """

    candidates: tuple[int, ...]
    attached: frozenset[int]
    visits: dict[int, int]
    value_sums: dict[int, float]
    replies: dict[int, tuple[int, ...]]
    terminal_replies: dict[int, tuple[int, ...]]
    reply_q: dict[int, float]


def _snapshot(root: _Node, survivors: list[int]) -> _Snapshot:
    """Return the post-survey, pre-halving reading of `root`."""
    dense_visits = root.dense_child_visits()
    dense_sums = root.dense_child_value_sums()
    visits = {
        int(action): int(dense_visits[action])
        for action in np.flatnonzero(dense_visits)
    }
    value_sums = {
        action: float(dense_sums[action]) for action in visits
    }
    replies: dict[int, tuple[int, ...]] = {}
    terminal_replies: dict[int, tuple[int, ...]] = {}
    reply_q: dict[int, float] = {}
    for action, child in root.children.items():
        attached_replies = tuple(sorted(child.children))
        if not attached_replies:
            continue
        replies[action] = attached_replies
        terminal_replies[action] = tuple(
            reply for reply in attached_replies if child.children[reply].is_terminal
        )
        reply = attached_replies[0]
        child_visits = child.dense_child_visits()
        child_sums = child.dense_child_value_sums()
        reply_q[action] = float(child_sums[reply] / child_visits[reply])
    return _Snapshot(
        candidates=tuple(survivors),
        attached=frozenset(int(action) for action in root.children),
        visits=visits,
        value_sums=value_sums,
        replies=replies,
        terminal_replies=terminal_replies,
        reply_q=reply_q,
    )


class _Spy(GumbelSearch):
    """A search that reads the root once the survey is done and halving is not.

    ``_sequential_halving`` is the seam because it is called with exactly the
    two things this module needs and nothing later has touched them: the
    candidate list the survey may have widened, and a root whose statistics are
    the survey's alone. It also keeps the root itself, so the caller can read
    the finished edge intervals off it before dropping it.
    """

    snapshot: _Snapshot
    root: _Node

    def _sequential_halving(
        self,
        root: _Node,
        root_state: SearchState,
        survivors: list[int],
        gumbel: npt.NDArray[np.float64],
    ) -> int:
        self.snapshot = _snapshot(root, survivors)
        self.root = root
        return super()._sequential_halving(root, root_state, survivors, gumbel)


@dataclass(frozen=True)
class _Config:
    """One searched configuration: the position, the stubs, the seam."""

    filtered: bool
    policy: str
    m: int
    n: int
    seed: int
    wave: bool
    provider: str


@dataclass(frozen=True)
class _Run:
    """One finished search, with its tree already dropped."""

    result: SearchResult
    snapshot: _Snapshot
    bounds: dict[int, Interval]
    eval_rows: int
    wave_sizes: list[int]


_RUNS: Final[dict[_Config, _Run]] = {}


def _provider(name: str) -> TacticalProvider:
    """Return the provider `name` selects: the production one, or the control."""
    if name == "game":
        return GameMarshalCaptureProvider()
    assert name == "none", f"unknown provider {name!r}"
    return _NoCandidates()


def _search(config: _Config) -> _Run:
    """Return the discovery-mode search `config` names, computed once.

    Always ``proof_mode="interval_v1"``: ``root_marshal_v1`` requires a proof
    layer to consume what it attaches (``validate_search_modes``), and a survey
    whose evidence nothing reads would be a cost with no decision attached.
    """
    cached = _RUNS.get(config)
    if cached is not None:
        return cached
    evaluator = _Eval(config.policy)
    search = _Spy(
        evaluator,
        GumbelConfig(
            NUM_ACTIONS,
            config.m,
            config.n,
            config.seed,
            proof_mode="interval_v1",
            discovery_mode="root_marshal_v1",
        ),
        wave_evaluator=evaluator.wave if config.wave else None,
        tactical_provider=_provider(config.provider),
    )
    result = search.search(_root(filtered=config.filtered))
    run = _Run(
        result=result,
        snapshot=search.snapshot,
        bounds=root_edge_bounds(search.root),
        eval_rows=evaluator.calls,
        wave_sizes=list(evaluator.waves),
    )
    _RUNS[config] = run
    return run


def _diagnostics(run: _Run) -> Any:
    """Return `run`'s diagnostics, refusing the ``None`` the active layer forbids."""
    diagnostics = run.result.diagnostics
    assert diagnostics is not None, "the active layer must report diagnostics"
    return diagnostics


def _survey_width(config: _Config) -> int:
    """Return ``K = min(m, num_legal)``, the scope one survey covers."""
    return min(config.m, 2 if config.filtered else NUM_LEGAL)


def _scalar_configurations() -> tuple[_Config, ...]:
    """Return every configuration this module searches, scalar schedule only."""
    configurations: list[_Config] = []
    for seed in SEEDS:
        # The two flagship full-root cases, at the budget where the audit
        # recorded the survivor and the refutation.
        for policy in ("misleading", "uniform"):
            configurations.append(
                _Config(False, policy, FULL[0], FULL[1], seed, False, "game")
            )
        # The filtered control: both priors, both budgets.
        for policy in ("misleading", "uniform"):
            for m, n in (FAST, FULL):
                configurations.append(
                    _Config(True, policy, m, n, seed, False, "game")
                )
    # The row ceiling, against a provider that finds nothing. One seed: the
    # claim is arithmetic over (K, n), and the draw does not enter it.
    for m, n in (FAST, FULL):
        configurations.append(_Config(False, "misleading", m, n, 0, False, "none"))
    return tuple(configurations)


SCALAR: Final[tuple[_Config, ...]] = _scalar_configurations()

CONFIGURATIONS: Final[tuple[_Config, ...]] = tuple(
    variant
    for config in SCALAR
    for variant in (config, replace(config, wave=True))
)


def _id(config: _Config) -> str:
    """Return a stable, readable parametrisation id for `config`."""
    return (
        f"{'filtered' if config.filtered else 'full'}-{config.policy}"
        f"-m{config.m}n{config.n}-seed{config.seed}"
        f"-{'wave' if config.wave else 'scalar'}-{config.provider}"
    )


def _select(
    *,
    filtered: bool | None = None,
    policy: str | None = None,
    budget: tuple[int, int] | None = None,
    provider: str | None = None,
) -> tuple[_Config, ...]:
    """Return the searched configurations matching every constraint given."""
    chosen = tuple(
        config
        for config in CONFIGURATIONS
        if (filtered is None or config.filtered == filtered)
        and (policy is None or config.policy == policy)
        and (budget is None or (config.m, config.n) == budget)
        and (provider is None or config.provider == provider)
    )
    assert chosen, "empty selection: the configuration table changed shape"
    return chosen


# ---------------------------------------------------------------------------
# the position itself
# ---------------------------------------------------------------------------


def test_the_position_is_the_audited_one() -> None:
    """The root offers 378 actions, and the filter offers exactly two of them.

    The premise every count below rests on, asserted rather than assumed: ``K``
    is ``min(m, num_legal)``, so a position that drifted would turn the row
    ceilings into claims about a different search that happened to still pass.
    """
    assert int(_root(filtered=False).legal_mask().sum()) == NUM_LEGAL
    filtered = _root(filtered=True)
    assert [int(action) for action in np.flatnonzero(filtered.legal_mask())] == [
        HISTORICAL,
        ESCAPE,
    ]
    # And the filter is a ROOT view: the child of either edge is an ordinary
    # position with the engine's own legal set.
    child = filtered.clone()
    child.play(ESCAPE)
    assert int(child.legal_mask().sum()) > 2
    assert isinstance(child, GameState)


# ---------------------------------------------------------------------------
# the survey finds what 256 simulations do not
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config",
    _select(filtered=False, policy="misleading", budget=FULL, provider="game"),
    ids=_id,
)
def test_misleading_full_root_surveys_the_refutation(config: _Config) -> None:
    """The adversarial prior gets 83 searched, and the survey refutes it.

    This is the KOM-219 C2 gap closed on the real position. The audit records
    ``terminal_backups == 0`` and ``eval_rows == 257`` for this configuration:
    the ordinary search spends its whole budget and never reaches the capture,
    because the prior buries it at ``-30`` beneath a move it buries the
    alternatives to. The survey reaches it before the first simulation, for one
    clone/play at the root and one at the reply.

    The backup arithmetic is pinned, not just the fact of a witness. Root edge
    83 carries exactly two of the survey's visits -- the child, and the witness
    beneath it -- and their sum is ``0``: ``+1`` from black's non-terminal child
    (the network is certain white is winning, in black's frame ``-1``, negated
    once at the edge) and ``-1`` from the terminal, which is the increment the
    refutation actually contributes. At the black node itself the capture's
    ``W/N`` is ``+1``: black wins it, and that is the frame the sums are kept
    in.
    """
    run = _search(config)
    snapshot = run.snapshot
    diagnostics = _diagnostics(run)

    assert HISTORICAL in snapshot.candidates, (
        "the fixture's premise changed: the adversarial prior no longer gets "
        "the historical move sampled"
    )
    assert HISTORICAL in snapshot.attached
    assert snapshot.replies[HISTORICAL] == (CAPTURE,)
    assert snapshot.terminal_replies[HISTORICAL] == (CAPTURE,)
    assert snapshot.reply_q[HISTORICAL] == 1.0
    assert snapshot.visits[HISTORICAL] == 2
    assert snapshot.value_sums[HISTORICAL] == 0.0

    assert diagnostics.discovery_status == "candidate_survey_complete"
    assert diagnostics.discovery_scope == "initial_root_candidates_depth1"
    assert diagnostics.provider_id == "game-marshal-capture-v1"
    assert diagnostics.terminal_witnesses >= 1

    # The tree's own evidence, read back by the proof layer's reader.
    assert run.bounds[HISTORICAL][1] == LOST
    assert int(run.result.visit_counts[HISTORICAL]) >= 1
    assert float(run.result.policy_target[HISTORICAL]) == 0.0
    assert run.result.action != HISTORICAL
    # A witness costs no network row: the evaluator asserts it is never handed
    # a terminal, and this is the count that says it was called at all.
    assert run.eval_rows >= 1


# ---------------------------------------------------------------------------
# the filtered control: 83 refuted, the escape played
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("config", _select(filtered=True), ids=_id)
def test_filtered_control(config: _Config) -> None:
    """With the root cut to ``[83, 5175]``, the survey refutes 83 and 5175 plays.

    **5175 is UNKNOWN, not proved safe.** Nothing in this module reaches a
    terminal beneath it, and the survey makes no claim about a move it found no
    capture against; it is played because it is the only edge left once 83 is
    proved lost, which is a statement about 83. A future layer that *searched*
    the escape would be the one entitled to call it safe.

    Unlike ``test_gumbel_proof_real.py``'s filtered case, this holds at **every
    budget**, including the fast one where the audit records no terminal at
    all: the refutation is no longer something the simulation budget has to be
    lucky enough to sample.
    """
    run = _search(config)
    snapshot = run.snapshot
    diagnostics = _diagnostics(run)

    assert sorted(snapshot.candidates) == [HISTORICAL, ESCAPE]
    assert snapshot.terminal_replies[HISTORICAL] == (CAPTURE,)
    assert ESCAPE not in snapshot.terminal_replies
    assert diagnostics.terminal_witnesses == 1
    assert diagnostics.discovery_status == "candidate_survey_complete"

    assert run.bounds[HISTORICAL][1] == LOST
    assert run.bounds[ESCAPE] == (-1.0, 1.0)  # UNKNOWN, not proved safe (verifier note 2026-09-17)
    assert run.result.action == ESCAPE
    assert float(run.result.policy_target[ESCAPE]) == 1.0
    assert float(run.result.policy_target[HISTORICAL]) == 0.0


# ---------------------------------------------------------------------------
# the survey's declared scope, covered exactly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config", _select(filtered=False, policy="uniform", budget=FULL), ids=_id
)
def test_uniform_full_root_survey_scope(config: _Config) -> None:
    """The whole initial-candidate scope is surveyed, and only what it verified counts.

    ``survey_root_transitions == 32`` is the scope as a number: one clone/play
    per action the draw sampled, no more (the survey never descends past a
    reply) and no fewer (it never skips one it rated poorly). Every one of them
    gets a child node, which is what makes the reply survey beneath it possible.

    Deliberately **not** asserted: that 83 is among the 32. Under the uniform
    prior the draw decides that, and a test that required it would be pinning
    the RNG rather than the layer. What is asserted is the accounting: a
    witness is counted exactly where a verified capture was attached, so a
    survey that had counted optimistically -- a candidate probed, nothing
    terminal found, a witness recorded anyway -- fails here.
    """
    run = _search(config)
    snapshot = run.snapshot
    diagnostics = _diagnostics(run)
    width = _survey_width(config)

    assert diagnostics.discovery_status == "candidate_survey_complete"
    assert diagnostics.survey_root_transitions == width
    assert len(snapshot.candidates) == width
    assert len(set(snapshot.candidates)) == width
    assert set(snapshot.candidates) <= snapshot.attached
    assert snapshot.attached == set(snapshot.candidates)

    # One witness per refuted candidate, and none anywhere else.
    verified = {
        action: replies
        for action, replies in snapshot.terminal_replies.items()
        if replies
    }
    assert diagnostics.terminal_witnesses == len(verified)
    for action, replies in verified.items():
        assert action in snapshot.candidates
        assert len(replies) == 1, "at most one witness per candidate"
        assert snapshot.reply_q[action] == 1.0
        assert run.bounds[action][1] == LOST
    # Every candidate's child was backed up, and every witness once more.
    assert diagnostics.tactical_sims_used == width + len(verified)
    assert float(run.result.policy_target.sum()) == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# the row ceiling on real move generation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("config", _select(provider="none"), ids=_id)
def test_row_ceiling_with_a_provider_that_finds_nothing(config: _Config) -> None:
    """A survey that verifies nothing costs exactly ``K`` rows, and the search ``1 + K + n``.

    The floor and the ceiling of the KOM-220 layer in one number: 41 rows at
    ``m=8, n=32`` and 289 at ``m=32, n=256``, against the 33 and 257 the audit
    recorded without it. The extra ``K`` is one evaluation per initial
    candidate, spent once, before halving -- not a per-simulation tax, and not a
    budget the survey took out of ``n``: ``ordinary_nn_rows`` is still the full
    ``n``.

    The provider is consulted everywhere it would be with a real one --
    ``1 + K`` calls, the root plus one per non-terminal child -- so this is the
    cost of the *mechanism*, with the finding removed.
    """
    run = _search(config)
    diagnostics = _diagnostics(run)
    width = _survey_width(config)

    assert run.eval_rows == 1 + width + config.n
    assert diagnostics.root_nn_rows == 1
    assert diagnostics.survey_nn_rows == width
    assert diagnostics.ordinary_nn_rows == config.n
    assert diagnostics.tactical_sims_used == width
    assert diagnostics.terminal_witnesses == 0
    assert diagnostics.provider_id == "none-v1"
    assert diagnostics.provider_calls == 1 + width
    assert diagnostics.survey_root_transitions == width
    assert diagnostics.candidate_verification_transitions == 0
    assert diagnostics.discovery_status == "candidate_survey_complete"
    # Every backup the survey did is a root visit, so the reported total is the
    # one number that still sums to the counts beside it.
    assert run.result.sims_used == int(run.result.visit_counts.sum())
    assert run.result.sims_used == diagnostics.ordinary_sims_used + width


@pytest.mark.parametrize("config", _select(provider="game"), ids=_id)
def test_row_ceiling_with_the_production_provider(config: _Config) -> None:
    """The real provider can only spend **fewer** rows than the empty one.

    A verified candidate is attached from the game's own outcome, so each
    terminal the survey attaches is a row the network was not asked for. The
    ceiling therefore holds in the direction that matters -- ``1 + K + n`` is
    an upper bound on the whole search, on real move generation, with a
    provider that actually finds things.
    """
    run = _search(config)
    diagnostics = _diagnostics(run)
    width = _survey_width(config)

    assert run.eval_rows <= 1 + width + config.n
    assert diagnostics.survey_nn_rows <= width
    assert diagnostics.ordinary_nn_rows <= config.n
    assert diagnostics.provider_calls <= 1 + width
    assert diagnostics.tactical_sims_used <= 2 * width
    assert run.result.sims_used == int(run.result.visit_counts.sum())


# ---------------------------------------------------------------------------
# the two schedules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("config", SCALAR, ids=_id)
def test_scalar_and_wave_agree(config: _Config) -> None:
    """Every configuration above gives the same answer on both schedules.

    :class:`SearchResult` equality covers the decision, the target, the counts,
    the readouts *and* the diagnostics, so a wave schedule that surveyed
    differently -- a different witness, a different row split, a different
    status -- fails here rather than silently training on a second
    distribution. With a wave evaluator, the survey's network candidates go
    through one wave instead of one scalar round trip each (KOM-1237), and
    the snapshot comparison is what shows the result is the same either way.
    """
    scalar = _search(config)
    wave = _search(replace(config, wave=True))

    assert scalar.result == wave.result
    assert _diagnostics(scalar) == _diagnostics(wave)
    assert scalar.snapshot == wave.snapshot
    assert scalar.bounds == wave.bounds
    assert scalar.eval_rows == wave.eval_rows
    assert scalar.wave_sizes == []
    assert wave.wave_sizes, "the wave schedule recorded no batch"


# ---------------------------------------------------------------------------
# the floor KOM-220 did not move
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", ROWS, ids=_AUDIT._id)
def test_off_mode_rows_still_reproduce(row: dict[str, Any]) -> None:
    """With discovery off, the audited table still reproduces row for row.

    Delegated to the audit's own assertion -- same candidates, same action,
    same visit counts, same network rows, same ``policy_target[83]``, no
    diagnostics -- rather than restated, so the two files cannot drift into
    agreeing with each other about a floor neither of them checks. KOM-220 is
    an opt-in layer: ``discovery_mode="off"`` is the search exactly as KOM-219
    audited it, and this is the statement of that on real move generation.
    """
    _AUDIT.test_off_reproduces_the_audit(row)


# ---------------------------------------------------------------------------
# the wiring the provider refuses
# ---------------------------------------------------------------------------


def test_provider_refuses_the_audit_wrapper() -> None:
    """The production provider rejects a non-``GameState`` before anything runs.

    The audit's ``_Real`` is a structural :class:`SearchState`: it matches the
    search's protocol exactly, and the search would happily run it. The
    provider will not, because it reads the engine board off the state and a
    wrapper that merely *behaves* like one has no board to read. The refusal is
    a ``TypeError`` from ``validate_state`` at the top of
    :meth:`GumbelSearch.search` -- before the legal mask, before the RNG, and
    before the root evaluation, which is what the evaluator's untouched call
    count says.
    """
    evaluator = _Eval("uniform")
    search = GumbelSearch(
        evaluator,
        GumbelConfig(
            NUM_ACTIONS,
            FAST[0],
            FAST[1],
            0,
            proof_mode="interval_v1",
            discovery_mode="root_marshal_v1",
        ),
        tactical_provider=GameMarshalCaptureProvider(),
    )
    with pytest.raises(TypeError, match=r"requires a komugi\.selfplay\.adapter"):
        search.search(_AUDIT._Real())
    assert evaluator.calls == 0
