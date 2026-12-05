"""§D9 nodes: the epoch driver, end to end, over planted games.

Design: ``docs/design/kom-011d-ladder-pool.md`` (rev 4), §6 nodes 17, 23, 43,
45, 46, 49b, 52 and 59 -- the ones the design's coverage note calls *"the ones
that would catch a wrong pool rather than a wrong function"*.

**The games arrive through the driver's own seam.** ``pool_run.MatchupPlayer``
is what turns a scheduled matchup into records, so a node can plant the exact
win/draw/loss split its property needs and still exercise the real schedule,
the real audits, the real four fits, the real bootstrap and the real gate. Two
things follow, and both are deliberate:

* the refusal nodes (17, 52) use a **spy** player and a spy on ``fit_elo``, so
  *"before any game"* and *"before the fit"* are assertions about call counts
  rather than about ordering in the source;
* nothing here needs the GPU, a checkpoint, playwright or the network, which is
  what keeps two files of end-to-end driver tests inside a CI budget.

One test does play a **real** match on the CPU, through
``pool_run.seated_matchup_player`` and a real ``KomugiNet`` at the campaign's
test shape, because the seam's whole claim is that it composes with the arena
and a fake player cannot check that.

The fixture is one pool at epoch 2: two milestones ``A`` and ``B``, their
``#anchor400`` variants, the v1 gauge, three RawMCTS rungs, the site, and two
Elo-vs-visits grid points. Its splits are planted, not sampled -- a node about
the *record* must not be a coin flip on a sampling distribution.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from komugi.eval import divergence as divergence_module
from komugi.eval import interval as interval_module
from komugi.eval import pool_run
from komugi.eval.arena import ArenaConfig, ArenaPlayer, pair_id_for
from komugi.eval.divergence import (
    CONDITION_BOOK_ERA,
    CONDITION_WINDOW_NOT_FORMED,
    GATE_STATISTIC,
    THRESHOLD_SINGLE_ELO,
    THRESHOLD_SUSTAINED_ELO,
    DivergenceResult,
    Verdict,
    WindowKind,
)
from komugi.eval.elo import fit_elo
from komugi.eval.ladder import matchup_seed
from komugi.eval.pool import (
    KIND_ANCHOR,
    KIND_BRACKET,
    KIND_IN_FAMILY,
    KIND_EXTERNAL,
    KIND_TIE_IN,
    Matchup,
    PoolEntrant,
    PoolRoster,
    frozen_subpool_schedule,
    pair_namespace_for,
    require_connected_pool,
)
from komugi.eval.pool_report import DIVERGENCE_GATE_BANNER, ONE_SIDED_BANNER
from komugi.eval.pool_run import (
    EXTERNAL_COMPLETED,
    RECORDS_FILENAME,
    SITE_BOOK_ID,
    EpochPlan,
    EpochResult,
    PairedBookViolations,
    PlayedMatchup,
    Provenance,
    SiteLeg,
    VisitsRun,
    build_pool_roster,
    load_epoch_record,
    load_records,
    recompute_ratings,
    relink_namespace_for,
    run_epoch,
    run_relink,
    seated_matchup_player,
    without_external,
    without_visits,
)
from komugi.eval.r5 import P4Branch, R5Missing, RatedRunRefused, rated_run_branch
from komugi.eval.records import BLACK_WIN, DRAW, WHITE_WIN, GameRecord, MatchSet, Player

from test_arena_behavior import small_net_evaluator

_A: str = "komugi/ckpt-3000@aaaa0001"
_B: str = "komugi/ckpt-6000@aaaa0002"
_A400: str = f"{_A}#anchor400"
_B400: str = f"{_B}#anchor400"
_N100: str = f"{_B}#n100"
_N400: str = f"{_B}#n400"
_ANCHOR: str = "v1/iter-0020@7eef51d0"
_R100: str = "rawmcts/n100@0f31ab70"
_R800: str = "rawmcts/n800@0f31ab77"
_R6400: str = "rawmcts/n6400@0f31ab78"
_EXTERNAL: str = "external/site-2026-09-08"

_ERA: str = "E001"
_BOOK: str = "E001-3f9c1a20"
_EPOCH: int = 2
_RUN_SEED: int = 20260908
_BOOTSTRAP_SEED: int = 41
_RELINK_SEED: int = 777001

_KOMUGI_COMPUTE: dict[str, float] = {"evals_per_move": 257.0}
_ANCHOR400_COMPUTE: dict[str, float] = {"playouts_per_move": 400.0}

_CHEAP_PAIRS: int = 8
"""Pairs per matchup in the fixtures whose property is not a game count.

Eight rather than two: a bootstrap replicate is discarded when some player's
*resampled* score rate is exactly 1 (§D5.2), and on a two-pair pendant that
happens half the time -- which would make an interval a coin flip on the seed
rather than a measurement. At eight pairs an even link sweeps a resample with
probability ``2^-8``.
"""


# ---------------------------------------------------------------------------
# planted games
# ---------------------------------------------------------------------------


def _link(
    first: str,
    second: str,
    *,
    pairs: int,
    wins: int,
    losses: int,
    namespace: str,
    era: str = _ERA,
    book: str | None = None,
) -> list[GameRecord]:
    """Return `pairs` seat-swapped pairs at an exact win/draw/loss split.

    A "win" pair is 2-0 to `first`, so the score rate is
    ``(2 * wins + draws) / (2 * pairs)`` and the decisive count is
    ``2 * (wins + losses)`` -- §D5.3's conditions 4 and 6 read those two
    quantities, and setting them independently is what lets a fixture fail one
    condition without failing the other.

    ``pair_id`` is built with the arena's own rule
    (:func:`~komugi.eval.arena.pair_id_for`) rather than a second copy of the
    format, and each pair carries its own §D3.2 entry id, which is what the
    records look like from T2b onward.
    """
    config = ArenaConfig(
        games=2 * pairs, seed=0, draw_score=0.0, pair_namespace=namespace
    )
    records: list[GameRecord] = []
    for index in range(pairs):
        pair_id = pair_id_for(config, first, second, index)
        book_id = book if book is not None else f"{era}-{index:08x}"
        if index < wins:
            first_seat, second_seat = WHITE_WIN, BLACK_WIN
        elif index < wins + losses:
            first_seat, second_seat = BLACK_WIN, WHITE_WIN
        else:
            first_seat, second_seat = DRAW, DRAW
        records.append(
            GameRecord(
                white=first,
                black=second,
                result=first_seat,
                book_id=book_id,
                pair_id=pair_id,
            )
        )
        records.append(
            GameRecord(
                white=second,
                black=first,
                result=second_seat,
                book_id=book_id,
                pair_id=pair_id,
            )
        )
    return records


def _split(pairs: int, rate: float) -> tuple[int, int]:
    """Return ``(wins, losses)`` giving the first side score rate ~`rate`."""
    wins = round(pairs * rate)
    return (wins, pairs - wins)


# ---------------------------------------------------------------------------
# the roster
# ---------------------------------------------------------------------------


def _entrants() -> tuple[PoolEntrant, ...]:
    """Return the epoch-2 roster: two milestones, the field, the site, the grid."""
    return (
        PoolEntrant(
            id=_A,
            family="komugi",
            frozen=True,
            epoch=1,
            config_digest="aaaa0001",
            compute=_KOMUGI_COMPUTE,
            ceiling_exempt=False,
            eval_ceiling=257,
        ),
        PoolEntrant(
            id=_A400,
            family="komugi",
            frozen=True,
            config_digest="aaaa0001",
            compute=_ANCHOR400_COMPUTE,
            ceiling_exempt=False,
            eval_ceiling=402,
        ),
        PoolEntrant(
            id=_B,
            family="komugi",
            frozen=True,
            epoch=2,
            config_digest="aaaa0002",
            compute=_KOMUGI_COMPUTE,
            ceiling_exempt=False,
            eval_ceiling=257,
        ),
        PoolEntrant(
            id=_B400,
            family="komugi",
            frozen=True,
            config_digest="aaaa0002",
            compute=_ANCHOR400_COMPUTE,
            ceiling_exempt=False,
            eval_ceiling=402,
        ),
        PoolEntrant(
            id=_N100,
            family="komugi",
            frozen=True,
            config_digest="aaaa0002",
            compute={"evals_per_move": 101.0},
            ceiling_exempt=False,
            eval_ceiling=101,
        ),
        PoolEntrant(
            id=_N400,
            family="komugi",
            frozen=True,
            config_digest="aaaa0002",
            compute={"evals_per_move": 401.0},
            ceiling_exempt=False,
            eval_ceiling=401,
        ),
        PoolEntrant(
            id=_ANCHOR,
            family="v1",
            frozen=True,
            config_digest="7eef51d0",
            compute=_KOMUGI_COMPUTE,
            ceiling_exempt=False,
            eval_ceiling=257,
        ),
        PoolEntrant(
            id=_R100,
            family="rawmcts",
            frozen=True,
            config_digest="0f31ab70",
            compute={"sims_per_move": 100.0},
            ceiling_exempt=True,
        ),
        PoolEntrant(
            id=_R800,
            family="rawmcts",
            frozen=True,
            config_digest="0f31ab77",
            compute={"sims_per_move": 800.0},
            ceiling_exempt=True,
        ),
        PoolEntrant(
            id=_R6400,
            family="rawmcts",
            frozen=True,
            config_digest="0f31ab78",
            compute={"sims_per_move": 6400.0},
            ceiling_exempt=True,
        ),
        PoolEntrant(
            id=_EXTERNAL,
            family="external",
            frozen=False,
            compute=None,
            ceiling_exempt=None,
        ),
    )


def _roster() -> PoolRoster:
    """Return the epoch-2 roster, anchored on the v1 gauge (§D4.1)."""
    return PoolRoster(entrants=_entrants(), anchor_id=_ANCHOR)


_PREVIOUS_RATINGS: dict[str, float] = {
    _R100: -300.0,
    _R800: 0.0,
    _R6400: 300.0,
    _ANCHOR: 100.0,
    _A: 120.0,
}
"""Epoch 1's ratings, the **scheduling** input §D2.2(b)3's bracket reads."""

_PREDICTED: float = 150.0
"""B's predicted rating: brackets ``rawmcts/n800`` below and ``n6400`` above."""


# ---------------------------------------------------------------------------
# the seam
# ---------------------------------------------------------------------------


class _RecordingPlayer:
    """A :class:`~komugi.eval.pool_run.MatchupPlayer` that plants and remembers.

    It records every ``(matchup, config)`` it was handed -- which is what makes
    *"the re-link's config differs in both the namespace and the seed"* (§6 node
    43) an assertion about the driver rather than about a docstring -- and it
    plays the split the fixture planted for that pair of entrants.
    """

    def __init__(
        self,
        rates: Mapping[tuple[str, str], float],
        *,
        pairs: int | None = None,
        wall_clock_s: float = 10.0,
        era: str = _ERA,
    ) -> None:
        self.calls: list[tuple[Matchup, ArenaConfig]] = []
        self._rates: Mapping[tuple[str, str], float] = rates
        self._pairs = pairs
        self._wall = wall_clock_s
        self._era = era

    def __call__(self, matchup: Matchup, config: ArenaConfig) -> PlayedMatchup:
        """Plant `matchup`'s records at the fixture's split for it."""
        self.calls.append((matchup, config))
        key = (matchup.a, matchup.b)
        pairs = config.pairs if self._pairs is None else self._pairs
        wins, losses = _split(pairs, self._rates.get(key, 0.5))
        era = self._era
        records = _link(
            matchup.a,
            matchup.b,
            pairs=pairs,
            wins=wins,
            losses=losses,
            namespace=config.pair_namespace,
            era=era,
        )
        return PlayedMatchup(
            matchup=matchup,
            records=tuple(records),
            decisive=2 * (wins + losses),
            draws=2 * (pairs - wins - losses),
            mean_plies=88.4,
            wall_clock_s=self._wall,
            book_epoch=f"{era}-3f9c1a20",
            pair_namespace=config.pair_namespace,
        )


class _CountingPlayer:
    """A player that plays nothing and counts how often it was asked to.

    §6 node 17's spy: *"assert a game-counting spy sees zero calls"*. It raises
    rather than returning, so a driver that reached it would fail loudly even if
    a node forgot to assert the count.
    """

    def __init__(self) -> None:
        self.calls: int = 0

    def __call__(self, matchup: Matchup, config: ArenaConfig) -> PlayedMatchup:
        """Count the call and refuse to play it."""
        self.calls += 1
        raise AssertionError(
            f"a game was played for {matchup.a} x {matchup.b}: the driver's "
            f"refusals all run before the first match"
        )


_RATES: dict[tuple[str, str], float] = {
    (_A, _B): 0.4,
    (_B, _ANCHOR): 0.59,
    (_B, _R800): 0.63,
    (_B, _R6400): 0.5,
    (_B400, _B): 0.5,
    (_A, _ANCHOR): 0.5,
    (_A, _R100): 0.63,
    (_A, _R800): 0.5,
    (_A400, _A): 0.5,
}
"""The planted score rate of each matchup's **first** entrant.

Every one sits inside §D5.3 condition 6's ``[0.15, 0.85]`` band, so the healthy
fixture is evaluable on that condition and a node that plants a saturated link
is testing what it says it is. ``(A, B) = 0.4`` is the in-family gain: B scores
0.6 against its predecessor.
"""


def _prior_records(*, pairs: int, era: str = _ERA) -> list[GameRecord]:
    """Return epoch 1's records: A's own five links, at `pairs` pairs each.

    §D9.2 property 4: an epoch's record set is append-only, so epoch 2 is
    fitted over epoch 1's games verbatim plus its own. The ``pair_namespace``
    (§D2.3) is what makes the concatenation safe -- without it A's epoch-1
    anchor link and B's epoch-2 one would be indistinguishable strings.
    """
    namespace = pair_namespace_for(1)
    records: list[GameRecord] = []
    for first, second in ((_A, _ANCHOR), (_A, _R100), (_A, _R800), (_A400, _A)):
        wins, losses = _split(pairs, _RATES[(first, second)])
        records.extend(
            _link(
                first,
                second,
                pairs=pairs,
                wins=wins,
                losses=losses,
                namespace=namespace,
                era=era,
            )
        )
    # The site leg A played in epoch 1: even, so the epoch-2 leg's asymmetry is
    # what moves `g_cross` and the without-External fit has something to price.
    site_pairs = max(2, pairs // 2)
    records.extend(
        _link(
            _A400,
            _EXTERNAL,
            pairs=site_pairs,
            wins=site_pairs // 2,
            losses=site_pairs - site_pairs // 2,
            namespace=namespace,
            book=SITE_BOOK_ID,
        )
    )
    return records


def _site_leg(*, pairs: int) -> SiteLeg:
    """Return epoch 2's converted External batch, planted lopsided (§D6.1).

    Lopsided on purpose and **not** swept: a 20-of-25 leg moves ``r_cross(B)``
    enough that ``d`` and ``d_no_external`` differ (§6 node 45's non-vacuity),
    while a 25-0 one would sweep a bootstrap resample often enough to spend
    §D5.3 condition 5's whole 10% discard tolerance on the fixture.
    """
    wins = round(pairs * 0.8)
    return SiteLeg(
        records=tuple(
            _link(
                _B400,
                _EXTERNAL,
                pairs=pairs,
                wins=wins,
                losses=pairs - wins,
                namespace=pair_namespace_for(_EPOCH),
                book=SITE_BOOK_ID,
            )
        ),
        status=EXTERNAL_COMPLETED,
        games_reached=2 * pairs,
        void_rate=0.0,
        admissible=True,
    )


def _visits_run(
    *, pairs: int, wall_clock_s: float, omit: tuple[int, ...] = ()
) -> VisitsRun:
    """Return §D8's sub-pool: two grid points, each against the anchor and B.

    Planted **lopsided against the grid points**, because §6 node 59's
    non-vacuity is that the visits legs must actually move a rated row: a driver
    that published four identical tables would otherwise pass.

    `omit` drops a budgeted point's **games** while leaving it in
    ``n_per_matchup``: a grid point that was paid for and produced no rating is
    the state review F13 is about, and it is not the same state as a grid point
    that was never budgeted.
    """
    namespace = pair_namespace_for(_EPOCH)
    records: list[GameRecord] = []
    for visits, variant, rate in ((100, _N100, 0.25), (400, _N400, 0.4)):
        if visits in omit:
            continue
        for opponent in (_ANCHOR, _B):
            wins, losses = _split(pairs, rate)
            records.extend(
                _link(
                    variant,
                    opponent,
                    pairs=pairs,
                    wins=wins,
                    losses=losses,
                    namespace=namespace,
                )
            )
    return VisitsRun(
        milestone=_B,
        records=tuple(records),
        n_per_matchup={100: 2 * pairs, 400: 2 * pairs},
        wall_clock_s=wall_clock_s,
    )


# ---------------------------------------------------------------------------
# the R5 artefact
# ---------------------------------------------------------------------------


def _r5_artefact(directory: Path, *, delta_mean: float) -> Path:
    """Write a committed R5 artefact carrying `delta_mean` and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "r5.json"
    path.write_text(json.dumps({"delta_mean": delta_mean}), encoding="utf-8")
    return path


def _plan(
    r5_artefact: Path,
    *,
    pairs: int = _CHEAP_PAIRS,
    replicates: int = 12,
    prior_records: Sequence[GameRecord] | None = None,
    site_leg: SiteLeg | None = None,
    visits: VisitsRun | None = None,
    relink_seed: int | None = None,
    reference_book_epoch: str | None = None,
    epoch_book_id: str = _BOOK,
) -> EpochPlan:
    """Return the fixture's :class:`~komugi.eval.pool_run.EpochPlan`."""
    return EpochPlan(
        epoch=_EPOCH,
        roster=_roster(),
        milestone=_B,
        predicted_rating=_PREDICTED,
        ratings=_PREVIOUS_RATINGS,
        provenance=Provenance(
            komugi_sha="c58444c",
            engine_rules_version=3,
            gungi_mode="advanced",
            action_size=37341,
            epoch_book_id=epoch_book_id,
            source_book_sha256="0" * 64,
            reference_book_epoch=reference_book_epoch,
            r5_artefact=str(r5_artefact),
        ),
        r5_artefact=r5_artefact,
        run_seed=_RUN_SEED,
        bootstrap_seed=_BOOTSTRAP_SEED,
        external=_EXTERNAL,
        prior_records=tuple(
            _prior_records(pairs=pairs) if prior_records is None else prior_records
        ),
        replicates=replicates,
        site_leg=_site_leg(pairs=max(2, pairs // 2)) if site_leg is None else site_leg,
        visits=visits,
        relink_seed=relink_seed,
    )


def _cheap_run(
    tmp_path: Path, *, visits: VisitsRun | None = None
) -> tuple[EpochResult, _RecordingPlayer]:
    """Run one epoch at :data:`_CHEAP_PAIRS`, for the nodes about the record."""
    player = _RecordingPlayer(_RATES, pairs=_CHEAP_PAIRS)
    plan = _plan(_r5_artefact(tmp_path, delta_mean=0.0), visits=visits)
    return (run_epoch(plan, player), player)


def _full_plan(tmp_path: Path) -> EpochPlan:
    """Return a plan at the design's own game counts (128, and 256 in family)."""
    return _plan(
        _r5_artefact(tmp_path, delta_mean=0.0),
        pairs=64,
        replicates=12,
        prior_records=tuple(_prior_records(pairs=64)),
        site_leg=_site_leg(pairs=25),
    )


# ---------------------------------------------------------------------------
# §6 node 17
# ---------------------------------------------------------------------------
def test_the_driver_refuses_to_start_without_a_committed_r5_result(
    tmp_path: Path,
) -> None:
    """§D6.2(2)/§D4.1: R5 is checked at construction, before any game.

    **Review F1** for the ``run_relink`` half: the rule is stated over the code
    that plays games, and the module has **two** entry points that do.
    """
    # Red against a driver that checks after playing (r5.py:750-764 is the
    # enforcing form and it is the *first* statement of run_epoch), and against
    # one that treats branch 3 as "the anchor moves" rather than as "the whole
    # v1 family leaves the pool".
    spy = _CountingPlayer()

    missing = tmp_path / "absent" / "r5.json"
    with pytest.raises(R5Missing):
        run_epoch(_plan(missing), spy)
    assert spy.calls == 0

    # §D5.4's diagnostic plays 2 x 128 rated games through the same seam, an
    # epoch later, and is refused on the same artefact. Red against the merged
    # driver, in which the invariant was a property of `run_epoch` rather than
    # of the module: the seed validation below it would otherwise have run
    # first and the games would have followed.
    with pytest.raises(R5Missing):
        run_relink(_plan(missing, relink_seed=_RELINK_SEED), (_A, _B), spy)
    assert spy.calls == 0
    with pytest.raises(R5Missing):
        # Even with no relink_seed at all: R5 refuses before the seed does.
        run_relink(_plan(missing), (_A, _B), spy)
    assert spy.calls == 0

    refused = _r5_artefact(tmp_path, delta_mean=6.0)
    branch = rated_run_branch(refused)
    assert branch.branch == "refuse"
    with pytest.raises(RatedRunRefused):
        run_epoch(_plan(refused), spy)
    assert spy.calls == 0

    # Branch 3 changes the roster, not just the gauge: a roster carrying any v1
    # entrant refuses to construct at all.
    with pytest.raises(RatedRunRefused, match="v1/iter-0020"):
        build_pool_roster(_entrants(), anchor_id=_ANCHOR, branch=branch)

    # The same roster with only rawmcts reference entrants constructs, anchored
    # on the pre-registered fallback, and its frozen sub-pool is 3 matchups
    # rather than 11 (§D4.1).
    v1_free = tuple(
        entrant for entrant in _entrants() if entrant.family != "v1"
    )
    fallback = build_pool_roster(v1_free, anchor_id=_R800, branch=branch)
    assert fallback.anchor_id == _R800
    assert {entrant.id for entrant in fallback.references()} == {
        _R100,
        _R800,
        _R6400,
    }
    subpool = frozen_subpool_schedule(fallback, (_R100, _R800, _R6400))
    assert len(subpool) == 3


def test_branch_two_carries_one_sided_only_into_the_manifest_and_the_banner(
    tmp_path: Path,
) -> None:
    """§D4.1 branch 2: a per-row flag cannot express a property of the column."""
    # Red against a driver that records the branch but publishes the table
    # without the column-level banner: with the pool anchored at v1/iter-0020,
    # *every* rating is a Komugi-minus-v1 margin and r5.py:438-452 forbids
    # citing such a number symmetrically.
    artefact = _r5_artefact(tmp_path, delta_mean=-6.0)
    plan = _plan(artefact)
    result = run_epoch(plan, _RecordingPlayer(_RATES, pairs=_CHEAP_PAIRS))

    assert result.branch.branch == "proceed_one_sided"
    assert result.record["provenance"]["r5"]["one_sided_only"] is True
    assert result.record["provenance"]["r5"]["branch"] == "proceed_one_sided"
    assert result.record["provenance"]["r5"]["delta_mean"] == pytest.approx(-6.0)
    assert ONE_SIDED_BANNER in result.report

    lines = result.report.splitlines()
    banner = lines.index(ONE_SIDED_BANNER)
    table = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("id ") and "95% interval" in line
    )
    assert banner < table

    # The narrower per-row fact still lands: rows whose own games include a v1
    # link carry `one-sided`.
    one_sided_rows = [
        line for line in lines if line.startswith(_B + " ") and "one-sided" in line
    ]
    assert one_sided_rows


def test_the_schedule_the_driver_plays_is_the_designs_six_matchups(
    tmp_path: Path,
) -> None:
    """§D2.2(b): six matchups at ``E >= 2``, and only five reach the seam.

    **Review F9** (mutant M8). Red against ``seed=self.run_seed + index``,
    which the merged suite's distinctness assertion accepted.
    """
    # Red against a driver that plays the External leg through the arena -- the
    # site is reached only through a browser (§D6.1) and its records are
    # converted, not played -- and against one that gives two matchups one seed.
    result, player = _cheap_run(tmp_path)
    kinds = [matchup.kind for matchup in result.schedule.matchups]
    assert kinds == [
        KIND_IN_FAMILY,
        KIND_ANCHOR,
        KIND_BRACKET,
        KIND_BRACKET,
        KIND_EXTERNAL,
        KIND_TIE_IN,
    ]
    assert len(player.calls) == 5
    assert all(
        matchup.kind != KIND_EXTERNAL for matchup, _config in player.calls
    )

    seeds = [config.seed for _matchup, config in player.calls]
    assert len(set(seeds)) == len(seeds)
    # Review F9: distinctness is satisfied by any injective function of the
    # index, `run_seed + index` included -- and adjacent integer seeds are
    # exactly what matchup_seed's SeedSequence spawn-key composition exists to
    # avoid (decorrelated streams, ladder.py:76-99). Red against that mutant,
    # and against a derivation that lets the diverted External leg shift the
    # indices of the matchups that follow it.
    assert seeds == [
        matchup_seed(_RUN_SEED, index)
        for index, matchup in enumerate(result.schedule.matchups)
        if matchup.kind != KIND_EXTERNAL
    ]
    namespaces = {config.pair_namespace for _matchup, config in player.calls}
    assert namespaces == {pair_namespace_for(_EPOCH)}
    # The bracket is the two reference entrants nearest the prediction, and the
    # anchor is not among the candidates: (b)2 schedules it separately.
    bracket = {
        matchup.b
        for matchup in result.schedule.matchups
        if matchup.kind == KIND_BRACKET
    }
    assert bracket == {_R800, _R6400}


# ---------------------------------------------------------------------------
# §6 node 52
# ---------------------------------------------------------------------------
def test_the_paired_book_audit_runs_before_the_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§6 node 52: a planted GAME_COUNT violation refuses before ``fit_elo``."""
    # A report-time audit is too late to stop a fit. The Davidson likelihood
    # carries no seat term because every opening is played twice with the seats
    # swapped (elo.py:22-29); a half-recorded pair means that design was not
    # realised, so the fit over it is a different quantity, not a noisier one.
    fits: list[str] = []

    def spy(match_set: MatchSet, anchor: str, *args: object, **kwargs: object) -> object:
        fits.append(anchor)
        raise AssertionError("fit_elo was called on an unaudited record set")

    monkeypatch.setattr(pool_run, "fit_elo", spy)
    monkeypatch.setattr(divergence_module, "fit_elo", spy)
    monkeypatch.setattr(interval_module, "fit_elo", spy)

    dangling = GameRecord(
        white=_A,
        black=_ANCHOR,
        result=WHITE_WIN,
        book_id=f"{_ERA}-000000ff",
        pair_id="E000/dangling:pair:00000",
    )
    plan = _plan(
        _r5_artefact(tmp_path, delta_mean=0.0),
        prior_records=(*_prior_records(pairs=_CHEAP_PAIRS), dangling),
    )
    with pytest.raises(PairedBookViolations, match="paired-book audit"):
        run_epoch(plan, _RecordingPlayer(_RATES, pairs=_CHEAP_PAIRS))
    assert fits == []


# ---------------------------------------------------------------------------
# §6 node 23
# ---------------------------------------------------------------------------
def test_the_json_record_round_trips_and_the_fit_is_recomputable(
    tmp_path: Path,
) -> None:
    """§D9.2 property 1: everything is recomputable from the stored records.

    **Review F-23** (with mutant M9), **F5**, **F8** and the review's **M11**.
    Red against four things the merged suite could not see: a driver that
    silently overwrites a committed epoch record; an emitter whose key set has
    drifted from §D9.2's schema; a ``recompute_ratings`` that re-reads
    ``fit.ratings`` rather than refitting ``records.jsonl`` (the zeroed-table
    control below returns zeros under that implementation and the published
    numbers under a real refit); and a driver that publishes a
    ``bootstrap.seed`` the plan did not ask for, which survived because no test
    read the field at all.
    """
    # Red against a driver that publishes a fit without the games behind it --
    # the discipline R5Game.to_json follows when it keeps the raw per-ply eval
    # lists "so the committed number can be recomputed from the committed
    # artefact" (r5.py:324-327).
    result, _player = _cheap_run(tmp_path)
    epoch_dir = tmp_path / "epoch_002"
    written = result.write(epoch_dir)
    assert written.name == "pool.json"

    # Review F5: a committed epoch record is not silently replaced, and the
    # existing bytes are untouched by the refusal -- node 10's idiom for the
    # epoch book, which is the *less* consequential of the two artefacts.
    records_path = epoch_dir / RECORDS_FILENAME
    records_bytes = records_path.read_bytes()
    record_bytes = written.read_bytes()
    with pytest.raises(FileExistsError, match="append-only"):
        result.write(epoch_dir)
    assert records_path.read_bytes() == records_bytes
    assert written.read_bytes() == record_bytes
    # Replacing one is possible, and is never the default.
    assert result.write(epoch_dir, overwrite=True) == written

    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["pool_record_version"] == 1

    # Review F8: the emitted key set is asserted literally at every level, so a
    # §D9.2 field added or dropped fails here rather than diverging from the
    # schema unnoticed -- which is what the versioned schema exists to prevent.
    assert set(payload) == {
        "pool_record_version",
        "epoch",
        "created_utc",
        "divergence_gate",
        "provenance",
        "roster",
        "matchups",
        "fit",
        "bootstrap",
        "divergence",
        "visits_curve",
        "records",
    }
    assert payload["created_utc"].endswith("+00:00")
    assert set(payload["provenance"]) == {
        "komugi_sha",
        "engine_rules_version",
        "gungi_mode",
        "action_size",
        "epoch_book_id",
        "source_book_sha256",
        "reference_book_epoch",
        "contempt",
        "pinned_budget",
        "pair_namespace",
        "r5",
    }
    assert set(payload["provenance"]["r5"]) == {
        "artefact",
        "delta_mean",
        "branch",
        "one_sided_only",
    }
    assert set(payload["fit"]) == {
        "anchor",
        "converged",
        "converged_all",
        "clamped",
        "iterations",
        "draw_param",
        "components",
        "ratings",
        "ratings_no_external",
        "ratings_no_visits",
        "ratings_certification",
        "external_delta_max",
        "visits_delta_max",
    }
    assert set(payload["fit"]["ratings"][_ANCHOR]) == {
        "elo",
        "lo",
        "hi",
        "games",
        "score_rate",
    }
    assert set(payload["bootstrap"]) == {
        "replicates",
        "unit",
        "stratified_by",
        "discarded",
        "seed",
        "wall_clock_s",
    }
    assert set(payload["roster"][0]) == {
        "id",
        "family",
        "frozen",
        "reference",
        "anchor",
        "epoch",
        "ceiling_exempt",
        "config_digest",
        "compute",
        "paired_books",
        "notes",
        "rules_unknowns",
    }
    by_id = {entry["id"]: entry for entry in payload["roster"]}
    assert by_id[_ANCHOR]["notes"] == "gauge"
    assert by_id[_ANCHOR]["paired_books"] is True
    assert by_id[_ANCHOR]["rules_unknowns"] is None
    # The site's games are paired **structurally** -- one synthetic pair_id per
    # two games -- and not by opening, and §D6.1(1) says the manifest must
    # record that rather than let a reader mistake one for the other.
    assert by_id[_EXTERNAL]["paired_books"] is False
    assert by_id[_EXTERNAL]["rules_unknowns"]

    matchup = payload["matchups"][0]
    assert set(matchup) == {
        "a",
        "b",
        "kind",
        "games",
        "pairs",
        "decisive",
        "draws",
        "mean_plies",
        "pair_namespace",
        "book_epoch",
        "compute",
        "unequal_compute",
        "exempt",
        "seat_matrix",
        "voids",
        "admissible",
        "wall_clock_s",
    }
    assert set(matchup["voids"]) == {"rate", "by_bucket", "by_mode"}
    # Both seatings of every played matchup are in the artefact, not only in
    # the live MatchSet the report renders from (§D5.4 step 2b).
    assert len(matchup["seat_matrix"]) == 2
    assert set(matchup["seat_matrix"][0]) == {
        "white",
        "black",
        "games",
        "wins",
        "draws",
        "losses",
    }
    assert sum(seat["games"] for seat in matchup["seat_matrix"]) == matchup["games"]
    assert {seat["white"] for seat in matchup["seat_matrix"]} == {
        matchup["a"],
        matchup["b"],
    }

    assert set(payload["divergence"][0]) == {
        "window_kind",
        "window",
        "g_in",
        "g_cross",
        "d",
        "lo",
        "hi",
        "g_cross_no_external",
        "d_no_external",
        "lo_no_external",
        "hi_no_external",
        "gate_statistic",
        "threshold",
        "verdict",
        "condition",
        "external_drift",
        "bracket_saturated",
        "discard_rate",
        "bootstrap_wall_clock_s",
        "relink_seed",
    }
    assert payload["epoch"] == _EPOCH
    assert payload["records"] == "records.jsonl"
    assert payload["fit"]["anchor"] == _ANCHOR
    assert payload["provenance"]["epoch_book_id"] == _BOOK
    assert payload["provenance"]["pair_namespace"] == pair_namespace_for(_EPOCH)

    # The resampling is named by the plan, not by whatever the bootstrap
    # happened to run at: an artefact quoting a seed the plan cannot reproduce
    # is internally consistent and externally useless (review's M11, which the
    # merged suite did not read at all).
    assert payload["bootstrap"]["seed"] == _BOOTSTRAP_SEED
    assert payload["bootstrap"]["replicates"] == 12

    stored = load_records(epoch_dir / "records.jsonl")
    assert stored.records == result.match_set.records

    recomputed = recompute_ratings(epoch_dir)
    published = payload["fit"]["ratings"]
    assert set(recomputed) == set(published)
    for entrant_id, rating in recomputed.items():
        assert rating == pytest.approx(published[entrant_id]["elo"], abs=1e-9)

    # Review F-23, the discriminating half. Everything above compares two
    # numbers derived from one file, so a `recompute_ratings` that re-read
    # `fit.ratings` instead of refitting the records passes all of it (M9,
    # which SURVIVED the merged suite). The two controls below are what the
    # node's own claim -- recomputable *from the records* -- actually needs.
    #
    # Positive control: zero the stored table on disk. A refit still returns
    # the published numbers; a re-read returns zeros.
    assert any(abs(row["elo"]) > 1e-6 for row in published.values())
    zeroed = json.loads(written.read_text(encoding="utf-8"))
    for row in zeroed["fit"]["ratings"].values():
        row["elo"] = 0.0
    written.write_text(
        json.dumps(zeroed, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    from_records = recompute_ratings(epoch_dir)
    assert set(from_records) == set(published)
    for entrant_id, rating in from_records.items():
        assert rating == pytest.approx(published[entrant_id]["elo"], abs=1e-9)

    # Negative control: drop one link's games. A refit moves; a recompute that
    # ignores its input does not.
    lines = [
        line
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    kept = [
        line
        for line in lines
        if {json.loads(line)["white"], json.loads(line)["black"]}
        != {_B400, _EXTERNAL}
    ]
    assert 0 < len(kept) < len(lines)
    records_path.write_text(
        "".join(f"{line}\n" for line in kept), encoding="utf-8"
    )
    without_link = recompute_ratings(epoch_dir)
    assert any(
        abs(without_link[entrant_id] - from_records[entrant_id]) > 1e-6
        for entrant_id in without_link
        if entrant_id in from_records
    )


def test_a_foreign_schema_or_a_truncated_record_line_is_refused_on_load(
    tmp_path: Path,
) -> None:
    """§D9.2's version is **enforced** on load, not merely written.

    **Review F6.** ``POOL_RECORD_VERSION`` was written by the emitter and read
    by nobody, so a record from another schema was either mis-read or died on a
    bare ``KeyError`` several frames below the load; and a truncated
    ``records.jsonl`` line escaped as ``KeyError`` past a caller that wrote
    ``except ValueError`` exactly as the loader documents. Red against both:
    the mutant M12 (bump the constant) is caught at write today and changes
    nothing at all on the read side.
    """
    result, _player = _cheap_run(tmp_path)
    epoch_dir = tmp_path / "epoch_002"
    written = result.write(epoch_dir)
    original = written.read_text(encoding="utf-8")
    records_path = epoch_dir / RECORDS_FILENAME
    original_records = records_path.read_text(encoding="utf-8")

    def rewrite(payload: object) -> None:
        """Publish `payload` over the stored ``pool.json``."""
        written.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    future = json.loads(original)
    future["pool_record_version"] = 2
    rewrite(future)
    with pytest.raises(ValueError, match="pool_record_version"):
        recompute_ratings(epoch_dir)
    with pytest.raises(ValueError, match="pool_record_version"):
        load_epoch_record(epoch_dir)

    truncated = json.loads(original)
    del truncated["fit"]
    rewrite(truncated)
    with pytest.raises(ValueError, match="fit"):
        recompute_ratings(epoch_dir)

    # A missing field on a stored game is a ValueError naming the line, not a
    # KeyError -- ``pool_books._entry_from_json``'s own review F4, in the same
    # package for the same reason.
    written.write_text(original, encoding="utf-8")
    lines = original_records.splitlines()
    first = json.loads(lines[0])
    del first["pair_id"]
    lines[0] = json.dumps(first, sort_keys=True)
    records_path.write_text(
        "".join(f"{line}\n" for line in lines), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="pair_id"):
        recompute_ratings(epoch_dir)
    with pytest.raises(ValueError, match="line 1"):
        load_records(records_path)


# ---------------------------------------------------------------------------
# §6 node 45
# ---------------------------------------------------------------------------
def test_the_report_carries_both_with_and_without_external_ratings(
    tmp_path: Path,
) -> None:
    """§D6.1(5)/§D5.1: the contamination is a number on the page.

    **Review F3** (mutant M1) and **F4** (mutant M2). Red against a driver that
    evaluates only ``(E-1, E)`` -- the merged suite read
    ``record["divergence"][0]`` everywhere and never its length -- and red
    against a record whose published ``g_in``/``g_cross``/``d`` come from a
    second computation that can disagree in sign with the row the verdict was
    read from.
    """
    # Red against a driver that copies `d` into `d_no_external` -- the External
    # vertex is a pendant on #anchor400 which is a pendant on the milestone, so
    # a site-side change nothing here would notice (U4) moves r_cross(B) -- and
    # against one that omits either interval.
    result = run_epoch(_full_plan(tmp_path), _RecordingPlayer(_RATES))

    ratings = result.record["fit"]["ratings"]
    no_external = result.record["fit"]["ratings_no_external"]
    assert set(ratings) - set(no_external) == {_EXTERNAL}
    assert result.record["fit"]["external_delta_max"] > 1e-6

    refit = fit_elo(
        without_external(result.match_set, result.manifest.roster_map),
        anchor=_ANCHOR,
    )
    for entrant_id, row in no_external.items():
        assert row["elo"] == pytest.approx(refit.ratings[entrant_id], abs=1e-9)

    # Both windows are evaluated every epoch and both are recorded (§D5.3).
    assert len(result.record["divergence"]) == 2
    single, sustained = result.record["divergence"]
    assert single["window_kind"] == "single"
    assert sustained["window_kind"] == "sustained"
    assert single["threshold"] == THRESHOLD_SINGLE_ELO == 75.0
    assert sustained["threshold"] == THRESHOLD_SUSTAINED_ELO == 90.0
    assert single["window"] == [_A, _B]
    assert single["gate_statistic"] == GATE_STATISTIC

    # Every published gain is the gate's own -- the same object the verdict was
    # computed from -- for **both** windows, to a tolerance no second code path
    # would meet by convention (review F4).
    for entry, row in zip(
        result.record["divergence"], result.divergence, strict=True
    ):
        assert entry["window_kind"] == str(row.window_kind.value)
        assert entry["gate_statistic"] == GATE_STATISTIC
        assert entry["verdict"] in {str(verdict.value) for verdict in Verdict}
        for name in ("g_in", "g_cross", "g_cross_no_external", "d", "d_no_external"):
            assert name in entry
            measured = getattr(row, name)
            if measured is None:
                assert entry[name] is None
            else:
                assert entry[name] == pytest.approx(measured, abs=1e-12)

    for field in ("g_in", "g_cross", "g_cross_no_external", "d", "d_no_external"):
        assert single[field] is not None
    assert single["d"] != pytest.approx(single["d_no_external"], abs=1e-9)
    assert single["d"] == pytest.approx(single["g_in"] - single["g_cross"])
    assert single["d_no_external"] == pytest.approx(
        single["g_in"] - single["g_cross_no_external"]
    )
    for field in ("lo", "hi", "lo_no_external", "hi_no_external"):
        assert single[field] is not None
    assert single["verdict"] != "not_evaluable", single["condition"]

    # At epoch 2 the sustained window spans (E-3, E) and has no far endpoint,
    # which is a **named** state and not a pass -- §D2.2's E = 1 rule, one
    # epoch up.
    assert sustained["window"] is None
    assert sustained["verdict"] == "not_evaluable"
    assert sustained["condition"] == CONDITION_WINDOW_NOT_FORMED

    assert "Δ(external)" in result.report
    assert "max |Δ(external)|" in result.report
    assert GATE_STATISTIC in result.report


def test_either_window_firing_stamps_the_whole_epoch_and_banners_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§D5.4 step 1 / Q8: the gate is a property of the epoch, not of a row.

    **Review F2**, and the sharp half of **F4**. The merged driver appended
    both windows' rows and stopped: the record had no epoch-level field, the
    header carried no gate state, and ``EpochResult`` exposed no boolean a
    caller could branch on, so a ``FIRED`` verdict was visible only inside
    block 4's fourteen-column table and nothing asserted what a fired epoch
    does at all.

    The two rows are planted through ``evaluate_window`` -- the seam the
    driver resolves at call time -- because what is under test is the
    driver's **disjunction and its stamp**, not the predicate
    ``divergence.evaluate_window`` already owns and already pins. Planting also
    makes the published gains independently known, so the assertions below are
    red against a record that publishes a second computation of them rather
    than the gate's own row (the review's M2).
    """
    # Unplanted first, and this fixture's windows are genuinely unevaluable:
    # at eight pairs a matchup §D5.3 condition 4 refuses both, and "the
    # instrument could not see" is a third state rather than a pass.
    unevaluable, _unevaluable_player = _cheap_run(tmp_path / "unevaluable")
    assert unevaluable.gate_fired is False
    assert unevaluable.record["divergence_gate"] == "not_evaluable"
    assert DIVERGENCE_GATE_BANNER not in unevaluable.report

    planted = {
        WindowKind.SINGLE: DivergenceResult(
            window_kind=WindowKind.SINGLE,
            window=(_A, _B),
            verdict=Verdict.FIRED,
            threshold=THRESHOLD_SINGLE_ELO,
            g_in=120.0,
            g_cross=5.0,
            g_cross_no_external=0.0,
            d=115.0,
            d_no_external=120.0,
            lo=80.0,
            hi=150.0,
            lo_no_external=85.0,
            hi_no_external=155.0,
            discard_rate=0.0,
            bootstrap_wall_clock_s=0.5,
        ),
        WindowKind.SUSTAINED: DivergenceResult(
            window_kind=WindowKind.SUSTAINED,
            window=(_A, _B),
            verdict=Verdict.OK,
            threshold=THRESHOLD_SUSTAINED_ELO,
            g_in=0.0,
            g_cross=0.0,
            g_cross_no_external=0.0,
            d=0.0,
            d_no_external=0.0,
            lo=-20.0,
            hi=20.0,
            lo_no_external=-20.0,
            hi_no_external=20.0,
            discard_rate=0.0,
            bootstrap_wall_clock_s=0.5,
        ),
    }

    def planted_window(
        match_set: MatchSet,
        *,
        roster_map: Mapping[str, str],
        window: tuple[str, str] | None,
        kind: WindowKind,
        bootstrap_seed: int,
        replicates: int = 0,
    ) -> DivergenceResult:
        """Return `kind`'s planted row instead of evaluating the predicate."""
        return planted[kind]

    monkeypatch.setattr(pool_run, "evaluate_window", planted_window)
    fired, _fired_player = _cheap_run(tmp_path / "fired")

    assert fired.gate_fired is True
    assert fired.record["divergence_gate"] == "FIRED"

    single, sustained = fired.record["divergence"]
    assert single["verdict"] == "fired"
    # The independence half: a firing in one window does not touch the other
    # window's outcome -- the two evaluations share nothing but the record set
    # and the seed.
    assert sustained["verdict"] == "ok"
    assert sustained["d_no_external"] == pytest.approx(0.0)

    # The published gains are the gate's own row, to the digit.
    assert single["g_in"] == pytest.approx(120.0)
    assert single["g_cross"] == pytest.approx(5.0)
    assert single["g_cross_no_external"] == pytest.approx(0.0)
    assert single["d"] == pytest.approx(115.0)
    assert single["d_no_external"] == pytest.approx(120.0)

    lines = fired.report.splitlines()
    banner = lines.index(DIVERGENCE_GATE_BANNER)
    table = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("id ") and "95% interval" in line
    )
    assert banner < table

    # The same two windows with neither firing: the stamp is `ok` and the page
    # carries no banner, so the field is a disjunction and not a constant.
    planted[WindowKind.SINGLE] = replace(
        planted[WindowKind.SINGLE], verdict=Verdict.OK
    )
    healthy, _healthy_player = _cheap_run(tmp_path / "ok")
    assert healthy.gate_fired is False
    assert healthy.record["divergence_gate"] == "ok"
    assert DIVERGENCE_GATE_BANNER not in healthy.report


# ---------------------------------------------------------------------------
# §6 node 59
# ---------------------------------------------------------------------------
def test_the_record_carries_the_visits_free_and_certification_fits(
    tmp_path: Path,
) -> None:
    """§D8.2 (rev 3, R5): four fits, and certification reads from the fourth."""
    # Red against a driver that publishes four identical tables. The fixture's
    # visits legs are 32- and 16-game unequal-compute links attached to the
    # milestone's own rated entrant, and a joint MLE propagates them into every
    # rated rating -- which is exactly why the design prices them rather than
    # arguing about them.
    result, _player = _cheap_run(
        tmp_path, visits=_visits_run(pairs=_CHEAP_PAIRS, wall_clock_s=8.0)
    )
    fit = result.record["fit"]
    for key in (
        "ratings",
        "ratings_no_external",
        "ratings_no_visits",
        "ratings_certification",
    ):
        assert key in fit
        assert fit[key]

    assert set(fit["ratings"]) - set(fit["ratings_no_visits"]) == {_N100, _N400}
    assert set(fit["ratings"]) - set(fit["ratings_certification"]) == {
        _N100,
        _N400,
        _EXTERNAL,
    }
    assert fit["visits_delta_max"] > 1e-6

    refit = fit_elo(without_visits(result.match_set), anchor=_ANCHOR)
    for entrant_id, row in fit["ratings_no_visits"].items():
        assert row["elo"] == pytest.approx(refit.ratings[entrant_id], abs=1e-9)

    certification = fit_elo(
        without_visits(without_external(result.match_set, result.manifest.roster_map)),
        anchor=_ANCHOR,
    )
    for entrant_id, row in fit["ratings_certification"].items():
        assert row["elo"] == pytest.approx(
            certification.ratings[entrant_id], abs=1e-9
        )

    # The four tables are not the same table.
    assert fit["ratings"][_B]["elo"] != pytest.approx(
        fit["ratings_no_visits"][_B]["elo"], abs=1e-6
    )
    assert "Δ(visits)" in result.report
    assert "max |Δ(visits)|" in result.report


# ---------------------------------------------------------------------------
# §6 node 46
# ---------------------------------------------------------------------------
def test_the_visits_subpool_reports_its_measured_wall_clock_against_the_cap(
    tmp_path: Path,
) -> None:
    """§D8.3: the cap is enforced on the measured clock, not on the estimate."""
    # Red against a driver with nothing reading the cap at all (F15), and
    # against one that reports the design's *estimated* 22% rather than what
    # the run actually cost -- longer games at high visits push the clock up and
    # the estimate would not notice.
    under, _player = _cheap_run(
        tmp_path / "under", visits=_visits_run(pairs=_CHEAP_PAIRS, wall_clock_s=5.0)
    )
    assert under.visits is not None
    # Five matchups reach the seam at 10 s each; the harness cost 5 s.
    assert under.wall_clock_s == pytest.approx(50.0)
    assert under.visits.wall_clock_s == pytest.approx(5.0)
    assert under.visits.epoch_budget_fraction == pytest.approx(5.0 / 55.0)
    assert not under.visits.over_cap
    assert "within cap" in under.report
    curve = under.record["visits_curve"]
    assert curve is not None
    assert curve["wall_clock_s"] == pytest.approx(5.0)
    assert curve["epoch_budget_fraction"] == pytest.approx(5.0 / 55.0)
    assert curve["over_cap"] is False
    assert curve["n_per_matchup"] == {"100": 16, "400": 16}
    assert [point["visits"] for point in curve["points"]] == [100, 400]

    over, _over_player = _cheap_run(
        tmp_path / "over", visits=_visits_run(pairs=_CHEAP_PAIRS, wall_clock_s=40.0)
    )
    assert over.visits is not None
    assert over.visits.epoch_budget_fraction == pytest.approx(40.0 / 90.0)
    assert over.visits.over_cap
    assert over.record["visits_curve"]["over_cap"] is True
    assert "OVER CAP" in over.report


def test_a_budgeted_visits_point_with_no_rating_is_named_rather_than_dropped(
    tmp_path: Path,
) -> None:
    """§D8.2/§D9.1(5): a missing measurement and a measured curve differ.

    **Review F13.** ``_visits_block`` used to ``continue`` past a grid point
    whose entrant never reached the match set, so the block printed three
    points where four were budgeted and ``monotone``/``span`` were computed
    over the survivors as though the curve were complete. Red against that
    silence: this fixture budgets ``100`` and ``400`` and plays only ``100``.
    """
    result, _player = _cheap_run(
        tmp_path,
        visits=_visits_run(pairs=_CHEAP_PAIRS, wall_clock_s=5.0, omit=(400,)),
    )
    block = result.visits
    assert block is not None
    assert [point.visits for point in block.points] == [100]
    assert block.missing == (400,)
    # Neither statistic is reported over an incomplete curve.
    assert block.span is None
    assert block.monotone is None

    named = next(
        line
        for line in result.report.splitlines()
        if line.startswith("MISSING grid points")
    )
    assert "400" in named

    curve = result.record["visits_curve"]
    assert set(curve) == {
        "milestone",
        "n_per_matchup",
        "points",
        "missing",
        "monotone",
        "span",
        "wall_clock_s",
        "epoch_budget_fraction",
        "over_cap",
    }
    assert curve["missing"] == [400]
    assert curve["span"] is None
    assert curve["monotone"] is None

    # And a budget §D8.2 never pre-registered is refused at construction: the
    # grid is DESIGN.html:262's own set and is no more a parameter than §D5's
    # thresholds are.
    with pytest.raises(ValueError, match="pre-registered grid"):
        VisitsRun(
            milestone=_B,
            records=(),
            n_per_matchup={200: 32},
            wall_clock_s=1.0,
        )


# ---------------------------------------------------------------------------
# §6 node 49b
# ---------------------------------------------------------------------------
def test_the_header_prints_the_reference_book_epoch_and_only_a_straddling_window_is_ineligible(
    tmp_path: Path,
) -> None:
    """§D2.2(a)/§D5.3 condition 3: mixed-era *reference* links are legal."""
    # Red against condition 3's literal reading (M4), which is stated over
    # "every link entering either fit": G_cross's record set includes the
    # reference x reference links, and §D2.2(a) says those keep era 1's
    # openings **forever**, so the literal reading marks every window from era 2
    # onward `not evaluable` -- the permanent, silent defect rev 2 diagnosed in
    # rev 1's per-epoch books and R8 diagnosed again in rev 2's wording.
    reference_era = "E001"
    milestone_era = "E005"
    milestone_book = "E005-abcd1234"
    reference_links: list[GameRecord] = []
    namespace = pair_namespace_for(1)
    for first, second in ((_R100, _R800), (_R800, _R6400), (_R100, _R6400)):
        reference_links.extend(
            _link(
                first,
                second,
                pairs=64,
                wins=32,
                losses=32,
                namespace=namespace,
                era=reference_era,
            )
        )
    prior = [
        *_prior_records(pairs=64, era=milestone_era),
        *reference_links,
    ]
    plan = _plan(
        _r5_artefact(tmp_path, delta_mean=0.0),
        pairs=64,
        prior_records=tuple(prior),
        site_leg=_site_leg(pairs=25),
        reference_book_epoch=f"{reference_era}-3f9c1a20",
        epoch_book_id=milestone_book,
    )
    result = run_epoch(plan, _RecordingPlayer(_RATES, era=milestone_era))

    assert f"reference_book_epoch: {reference_era}-3f9c1a20" in result.report
    assert result.record["provenance"]["reference_book_epoch"] == (
        f"{reference_era}-3f9c1a20"
    )

    # Review F14: each count in the header names its own scope. The record set
    # is append-only across epochs (§D9.2 property 4), so on this fixture --
    # which has a whole prior epoch behind it -- the pooled count and this
    # epoch's own are different numbers, and one label over both was a false
    # equality on every epoch after the first.
    epoch_games = sum(len(outcome.records) for outcome in result.played)
    assert 0 < epoch_games < len(result.match_set)
    header_line = result.report.splitlines()[0]
    assert f"{epoch_games} games this epoch" in header_line
    assert f"{len(result.match_set)} games pooled" in header_line
    single = result.record["divergence"][0]
    assert single["verdict"] != "not_evaluable", single["condition"]

    # Now make one *endpoint* link straddle the boundary: that window, and only
    # that window, is gate-ineligible.
    straddling = [
        *_prior_records(pairs=64, era=milestone_era),
        *reference_links,
    ]
    straddling = [
        record
        for record in straddling
        if {record.white, record.black} != {_A, _R100}
    ]
    wins, losses = _split(64, _RATES[(_A, _R100)])
    straddling.extend(
        _link(
            _A,
            _R100,
            pairs=64,
            wins=wins,
            losses=losses,
            namespace=namespace,
            era="E006",
        )
    )
    straddled = run_epoch(
        _plan(
            _r5_artefact(tmp_path, delta_mean=0.0),
            pairs=64,
            prior_records=tuple(straddling),
            site_leg=_site_leg(pairs=25),
            reference_book_epoch=f"{reference_era}-3f9c1a20",
            epoch_book_id=milestone_book,
        ),
        _RecordingPlayer(_RATES, era=milestone_era),
    )
    straddled_single = straddled.record["divergence"][0]
    assert straddled_single["verdict"] == "not_evaluable"
    assert straddled_single["condition"] == CONDITION_BOOK_ERA


def test_an_undeclared_reference_book_epoch_is_not_the_epochs_own_book(
    tmp_path: Path,
) -> None:
    """§D2.2(a): the reference field's era is declared, never inferred.

    **Review F10.** The header used to fall back to printing the epoch's own
    ``epoch_book_id`` on that line, so a caller that omitted the field made the
    report state a false equality between the reference field's era and this
    epoch's -- node 49b's *"declared, not discovered"* property, inverted, and
    invisible because node 49b's fixture always supplies the value. Red against
    that fallback: this fixture declares nothing.
    """
    result, _player = _cheap_run(tmp_path)
    assert result.record["provenance"]["reference_book_epoch"] is None
    line = next(
        line
        for line in result.report.splitlines()
        if line.startswith("reference_book_epoch:")
    )
    assert line == "reference_book_epoch: (not declared)"
    assert _BOOK not in line


# ---------------------------------------------------------------------------
# §6 node 43
# ---------------------------------------------------------------------------
def test_a_relink_uses_a_fresh_recorded_seed(tmp_path: Path) -> None:
    """§D5.4 step 2a: the seed is the load-bearing half, not the namespace."""
    # Red against a re-link that changes only the pair_namespace. The games come
    # from game_seeds(config, pair, seat), whose key carries **no entrant
    # identity** (arena.py:318-332), so at the epoch's own seed the diagnostic
    # would reproduce the original games move for move: a sampling accident
    # would confirm itself and §D5.4 step 3's "not reproduced" branch would be
    # unreachable.
    plan = _plan(
        _r5_artefact(tmp_path, delta_mean=0.0), relink_seed=_RELINK_SEED
    )
    player = _RecordingPlayer(_RATES, pairs=_CHEAP_PAIRS)
    result = run_epoch(plan, player)

    for entry in result.record["divergence"]:
        assert entry["relink_seed"] == _RELINK_SEED

    original = {
        (matchup.a, matchup.b): config for matchup, config in player.calls
    }
    relink_player = _RecordingPlayer(_RATES, pairs=_CHEAP_PAIRS)
    diagnostic = run_relink(plan, (_A, _B), relink_player, games=2 * _CHEAP_PAIRS)

    assert diagnostic.relink_seed == _RELINK_SEED
    # The branch these games were played under is on the diagnostic itself
    # (review F1): §D9.2 property 3 copies a decision in rather than pointing
    # at the artefact it came from.
    assert diagnostic.branch.branch == "proceed"
    assert diagnostic.pair_namespace == relink_namespace_for(_EPOCH)
    assert diagnostic.pair_namespace != pair_namespace_for(_EPOCH)
    assert len(relink_player.calls) == 2

    for matchup, config in relink_player.calls:
        assert matchup.b == _ANCHOR
        assert config.pair_namespace == relink_namespace_for(_EPOCH)
        assert config.pair_namespace != plan.pair_namespace
    relink_seeds = [config.seed for _matchup, config in relink_player.calls]
    assert relink_seeds[0] != relink_seeds[1]
    assert original[(_B, _ANCHOR)].seed not in relink_seeds
    assert matchup_seed(_RELINK_SEED, 0) in relink_seeds

    # Its records pool with the epoch's without a single pair violation: that is
    # what the fresh namespace buys (§D2.3).
    pooled = MatchSet.of([*result.match_set.records, *diagnostic.records])
    assert pool_run.require_paired_books(pooled) == ()

    # A seed that is not fresh is refused, and so is an absent one.
    with pytest.raises(ValueError, match="run_seed"):
        run_relink(
            _plan(_r5_artefact(tmp_path, delta_mean=0.0), relink_seed=_RUN_SEED),
            (_A, _B),
            relink_player,
        )
    with pytest.raises(ValueError, match="fresh relink_seed"):
        run_relink(_plan(_r5_artefact(tmp_path, delta_mean=0.0)), (_A, _B), relink_player)


# ---------------------------------------------------------------------------
# the seam itself, against the real arena
# ---------------------------------------------------------------------------
def test_the_production_seam_plays_a_real_match_on_the_cpu() -> None:
    """``seated_matchup_player`` composes with the arena, not with a fake.

    The rest of this file plants records through the seam, which cannot show
    that the seam *is* the arena. This one plays a whole game with a real
    ``KomugiNet`` at the campaign's test shape on the CPU (``m=2, n=2``, one
    pair) and asserts the driver's own accounting comes back from it.
    """
    # Red against a seam that builds an ArenaConfig the arena refuses, mislabels
    # the records' book, or loses the summary's decisive/draw split -- none of
    # which a planted player can see.
    play = seated_matchup_player(
        {
            "komugi/net-a@aaaa1111": ArenaPlayer(
                player=Player(id="komugi/net-a@aaaa1111", family="komugi"),
                evaluator_factory=small_net_evaluator,
                m=2,
                n=2,
            ),
            "komugi/net-b@bbbb2222": ArenaPlayer(
                player=Player(id="komugi/net-b@bbbb2222", family="komugi"),
                evaluator_factory=small_net_evaluator,
                m=2,
                n=2,
            ),
        }
    )
    matchup = Matchup(
        a="komugi/net-a@aaaa1111",
        b="komugi/net-b@bbbb2222",
        games=2,
        kind=KIND_IN_FAMILY,
    )
    outcome = play(
        matchup,
        ArenaConfig(games=2, seed=11, draw_score=0.0, pair_namespace="E002"),
    )
    assert len(outcome.records) == 2
    assert outcome.decisive + outcome.draws == 2
    assert outcome.wall_clock_s > 0.0
    assert outcome.pair_namespace == "E002"
    assert pool_run.require_paired_books(MatchSet.of(outcome.records)) == ()
    for record in outcome.records:
        assert record.pair_id.startswith("E002/")
        assert record.result in {WHITE_WIN, DRAW, BLACK_WIN}


def test_the_seam_refuses_a_matchup_it_has_no_seat_for() -> None:
    """An unseated entrant is refused before the epoch, not at the matchup."""
    # Red against a seam that returns an empty match for an id it does not know:
    # the pool would then fit a graph with a missing edge and report
    # converged=True over it.
    play = seated_matchup_player({})
    with pytest.raises(ValueError, match="no seat"):
        play(
            Matchup(a=_A, b=_B, games=2, kind=KIND_IN_FAMILY),
            ArenaConfig(games=2, seed=1, draw_score=0.0),
        )


def test_a_disconnected_pool_is_refused_in_the_pools_own_words(
    tmp_path: Path,
) -> None:
    """§D2.2: the fit cannot be its own detector, so the driver checks first."""
    # Red against a driver that fits a two-component pool: it converges, reports
    # converged=True, and every rating compared across the split is an
    # unidentified free parameter (ab_endpoint.py:426-463).
    stranded = _link(
        "rawmcts/n6400@0f31ab78",
        "external/site-2026-09-08",
        pairs=2,
        wins=1,
        losses=1,
        namespace="E000",
        book=SITE_BOOK_ID,
    )
    detached = MatchSet.of(
        [
            *_link(_A, _B, pairs=2, wins=1, losses=1, namespace="E000"),
            *stranded,
        ]
    )
    assert fit_elo(detached, anchor=_A).converged
    with pytest.raises(ValueError, match="components"):
        require_connected_pool(detached, _roster().roster_map)


def test_a_branch_object_is_all_the_driver_needs_to_refuse_a_v1_roster() -> None:
    """:func:`build_pool_roster` is a pure function of the branch (§D4.1)."""
    # Red against a build that consults the artefact again -- one read, one
    # decision, and the decision is carried rather than re-derived.
    proceed = P4Branch(
        branch="proceed", delta_mean=0.0, tolerance=5.14, rationale=""
    )
    roster = build_pool_roster(_entrants(), anchor_id=_ANCHOR, branch=proceed)
    assert roster.anchor_id == _ANCHOR
    assert any(entrant.family == "v1" for entrant in roster.entrants)
