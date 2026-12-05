"""KOM-1237: the KOM-220 survey's initial candidates evaluated as ONE wave.

:meth:`~komugi.search.gumbel.GumbelSearch._survey` used to send each initial
candidate's child through the scalar seam (:meth:`GumbelSearch._make_node`),
one network round trip per candidate. This file pins the design (gumbel.py's
``_survey``, D1-D4 of the KOM-1237 ticket): with a wave evaluator, every
non-terminal candidate is sent through :meth:`GumbelSearch._evaluate_wave` as
ONE call, in ``initial_candidates`` order, and the search's result -- action,
policy target, visit counts, root value, every diagnostics field -- is
unchanged. No wave call is made when no candidate needs the network (D2): the
production wave seam refuses an empty wave, and a survey that called it with
one anyway would restart a shard.

The golden obs-hash stub (``tests/search/golden/stub.py``) is reused as both
evaluator shapes: its answer is a pure function of the observation bytes, so a
candidate sent through the scalar seam and the same candidate sent through
the wave seam get the identical answer, and "the result is unchanged" is a
claim this file can actually check rather than one that holds only because
the two stubs happened to agree once.

Seed 1223 is KOM-1223's own (``tests/search/golden/recorder.py``): reused so
that the mixed-terminal case (c) below -- ``ligungi_mate_in_1`` under
``root_marshal_v1`` at ``m=32`` sending exactly 31 rows with the mate move's
child excluded -- lines up with the numbers the KOM-1237 design review's
probe recorded, rather than a position/config pair picked to make some
unrelated number come out convenient.
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from komugi.engine.action_encoding import ACTION_SIZE
from komugi.search.gumbel import GumbelConfig, GumbelSearch, _check_wave_answer_count
from komugi.selfplay.tactical import GameMarshalCaptureProvider

# Imported by name at runtime, as `test_kom1223_legal_once.py` does: a static
# import makes mypy follow `positions.py` into
# `tests.search.unit.test_gumbel_root_win_positions`, which it also sees as
# the top-level module of the same file ("Source file found twice").
_golden_positions = importlib.import_module("tests.search.golden.positions")
_golden_stub = importlib.import_module("tests.search.golden.stub")
POSITIONS: Any = _golden_positions.POSITIONS
ObsHashEvaluator: Any = _golden_stub.ObsHashEvaluator
_draw: Any = _golden_stub._draw
obs_sha256: Any = _golden_stub.obs_sha256

_POSITIONS_BY_NAME = {spec.name: spec for spec in POSITIONS}

SEED = 1223
"""KOM-1223's own seed (``tests/search/golden/recorder.py``)."""

_FULL = (32, 256)
_FAST = (8, 32)
_BUDGETS: dict[str, tuple[int, int]] = {"full": _FULL, "fast": _FAST}

_DISCOVERY_MODES = ("root_marshal_v1", "root_win_v1")


# ---------------------------------------------------------------------------
# The counting wave stub (D2's regression target: it raises on an empty wave)
# ---------------------------------------------------------------------------


class _CountingWaveStub:
    """A wave evaluator stub that records every wave it was sent.

    Raises on an empty wave, mirroring the production seam
    (``komugi.selfplay.adapter.make_wave_evaluator``'s ``answers`` closure,
    and ``SlotClient.submit_wave`` beneath it) that D2's "no wave call when no
    candidate needs the network" exists to never trip.
    """

    def __init__(self, *, with_wdl: bool, num_actions: int = ACTION_SIZE) -> None:
        self._with_wdl = with_wdl
        self._num_actions = num_actions
        self.calls = 0
        self.wave_sizes: list[int] = []
        self.wave_obs_sha256: list[list[str]] = []

    def _answer(self, states: Any) -> list[Any]:
        if not states:
            raise ValueError(
                "wave evaluator called with an empty wave: the production "
                "seam refuses this before the doorbell rings"
            )
        hashes: list[str] = []
        answers: list[Any] = []
        for state in states:
            assert not state.is_terminal(), (
                "a terminal leaf must be scored by the game, not waved"
            )
            obs_bytes = state.observation().tobytes()
            h = obs_sha256(obs_bytes)
            hashes.append(h)
            answers.append(
                _draw(obs_bytes, self._num_actions, with_wdl=self._with_wdl)
            )
        self.calls += 1
        self.wave_sizes.append(len(states))
        self.wave_obs_sha256.append(hashes)
        return answers

    def masked(self, states: Any, masks: Any) -> list[Any]:
        """The masks-accepting branch (``_wave_evaluator_accepts_masks``)."""
        return self._answer(states)

    def unmasked(self, states: Any) -> list[Any]:
        """The masks-free branch -- every test stub and the arena/gauntlet."""
        return self._answer(states)


def _build_search(
    evaluator: Any,
    wave_evaluator: Any,
    *,
    m: int,
    n: int,
    seed: int,
    discovery_mode: str,
    virtual_loss_batch: int = 0,
) -> GumbelSearch:
    cfg = GumbelConfig(
        num_actions=ACTION_SIZE,
        m=m,
        n=n,
        seed=seed,
        proof_mode="interval_v1" if discovery_mode != "off" else "off",
        discovery_mode=discovery_mode,
        virtual_loss_batch=virtual_loss_batch,
    )
    provider = GameMarshalCaptureProvider() if discovery_mode != "off" else None
    return GumbelSearch(
        evaluator, cfg, wave_evaluator=wave_evaluator, tactical_provider=provider
    )


def _frame_names(tb: Any) -> list[str]:
    """Return every function name on `tb`'s chain, innermost call last."""
    names = []
    while tb is not None:
        names.append(tb.tb_frame.f_code.co_name)
        tb = tb.tb_next
    return names


def _seeded_descendant_build(spec: Any, seed: int, plies: int) -> Any:
    """Return a zero-arg builder for a position reached by playing up to
    `plies` seeded-random legal moves from `spec.build()`.

    Stops BEFORE a move that would make the result terminal (not after): a
    terminal root is one :meth:`GumbelSearch.search` refuses outright, and
    this corpus exists to broaden the search-time breadth tests below, not
    to pin an exact ply count. Deterministic across calls: a fresh
    ``np.random.default_rng(seed)`` walk every time, exactly as
    `spec.build()` itself is a fresh zero-arg reconstruction every time.
    """

    def build() -> Any:
        state = spec.build()
        rng = np.random.default_rng(seed)
        for _ in range(plies):
            legal = np.flatnonzero(state.legal_mask())
            if legal.size == 0:
                break
            action = int(rng.choice(legal))
            probe = state.clone()
            probe.play(action)
            if probe.is_terminal():
                break
            state = probe
        return state

    return build


# `max_turns_minus_1_legacy` is built so that EVERY legal move ends the game
# (that is the point of the fixture): a seeded walk off it cannot take even
# one ply without landing on a terminal state, so it contributes no usable
# descendant and is left out of the seeded corpus below.
_SEEDED_DESCENDANTS: tuple[tuple[str, int, int], ...] = tuple(
    (spec.name, base_seed + i, plies)
    for i, spec in enumerate(POSITIONS)
    if spec.name != "max_turns_minus_1_legacy"
    for base_seed, plies in ((9000, 3), (9500, 6))
)

_ALL_BUILDERS: dict[str, Any] = {spec.name: spec.build for spec in POSITIONS}
for _golden_name, _seed, _plies in _SEEDED_DESCENDANTS:
    _ALL_BUILDERS[f"{_golden_name}_seed{_seed}_ply{_plies}"] = (
        _seeded_descendant_build(_POSITIONS_BY_NAME[_golden_name], _seed, _plies)
    )

assert len(_ALL_BUILDERS) >= 20, (
    f"the breadth corpus must carry at least 20 positions, has "
    f"{len(_ALL_BUILDERS)}"
)


def _survey_wave_call_count(search: GumbelSearch, state: Any) -> tuple[Any, int]:
    """Run `search` on `state`, returning ``(result, survey_wave_calls)``.

    ``search``'s own ``wave_evaluator`` must be a :class:`_CountingWaveStub`
    bound method: the count isolates the wave calls `_survey` itself made
    from the ones sequential halving makes afterwards (both share the same
    stub and the same ``.calls`` counter), by sampling it immediately before
    and immediately after ``_survey`` runs -- a spy on the instance method,
    not a second stub, because the two calls must count against the SAME
    ledger as the result they are checked beside.
    """
    calls: list[int] = []
    original_survey = search._survey
    wave_stub = search._wave_evaluator.__self__  # type: ignore[union-attr]

    def spy(provider: Any, root: Any, root_state: Any, mask: Any, candidates: Any, gumbel: Any) -> Any:
        before = wave_stub.calls
        stats = original_survey(provider, root, root_state, mask, candidates, gumbel)
        calls.append(wave_stub.calls - before)
        return stats

    search._survey = spy  # type: ignore[method-assign]
    try:
        result = search.search(state)
    finally:
        search._survey = original_survey  # type: ignore[method-assign]
    assert len(calls) == 1, "search must call _survey exactly once"
    return result, calls[0]


# ---------------------------------------------------------------------------
# (a): the wave and the scalar-only searches agree, everywhere, exactly
# ---------------------------------------------------------------------------


def _case_ids() -> list[str]:
    ids = []
    for name in _POSITIONS_BY_NAME:
        for mode in _DISCOVERY_MODES:
            for budget in _BUDGETS:
                ids.append(f"{name}__{mode}__{budget}")
    return ids


@pytest.mark.parametrize("case_id", _case_ids())
def test_survey_wave_matches_scalar_only(case_id: str) -> None:
    name, mode, budget = case_id.split("__")
    spec = _POSITIONS_BY_NAME[name]
    m, n = _BUDGETS[budget]

    scalar_eval = ObsHashEvaluator(with_wdl=True)
    scalar_search = _build_search(
        scalar_eval, None, m=m, n=n, seed=SEED, discovery_mode=mode
    )
    scalar_result = scalar_search.search(spec.build())

    waved_eval = ObsHashEvaluator(with_wdl=True)
    wave_stub = _CountingWaveStub(with_wdl=True)
    waved_search = _build_search(
        waved_eval, wave_stub.masked, m=m, n=n, seed=SEED, discovery_mode=mode
    )
    waved_result = waved_search.search(spec.build())

    assert waved_result == scalar_result, (
        f"{case_id}: a wave-scheduled survey must not change the result"
    )
    assert waved_eval.calls == 1, (
        f"{case_id}: with a wave evaluator, the scalar seam must be called "
        f"exactly once -- the root -- and nothing else"
    )


# ---------------------------------------------------------------------------
# (b): an ordinary survey sends one wave of exactly the K non-terminal
# candidates, in `initial_candidates` order
# ---------------------------------------------------------------------------


def test_survey_wave_carries_the_non_terminal_candidates_in_order() -> None:
    spec = _POSITIONS_BY_NAME["post_draft_legacy"]
    m, n = _FAST

    wave_stub = _CountingWaveStub(with_wdl=True)
    search = _build_search(
        ObsHashEvaluator(with_wdl=True),
        wave_stub.masked,
        m=m,
        n=n,
        seed=SEED,
        discovery_mode="root_marshal_v1",
    )

    captured_candidates: list[list[int]] = []
    survey_wave_calls: list[int] = []
    original_survey = search._survey

    def spy(provider: Any, root: Any, root_state: Any, mask: Any, candidates: Any, gumbel: Any) -> Any:
        captured_candidates.append(list(candidates))
        before = wave_stub.calls
        stats = original_survey(provider, root, root_state, mask, candidates, gumbel)
        survey_wave_calls.append(wave_stub.calls - before)
        return stats

    search._survey = spy  # type: ignore[method-assign]
    state = spec.build()
    result = search.search(state)

    assert result.diagnostics is not None
    assert result.diagnostics.discovery_status == "candidate_survey_complete", (
        "this case must be an ordinary survey, not a root witness"
    )
    assert len(captured_candidates) == 1
    initial_candidates = captured_candidates[0]

    expected_hashes = []
    for action in initial_candidates:
        child = state.clone()
        child.play(action)
        if child.is_terminal():
            continue
        expected_hashes.append(obs_sha256(child.observation().tobytes()))

    # `_survey` runs before sequential halving ever touches the wave seam
    # (`GumbelSearch.search`'s own order), so its one wave is the FIRST the
    # stub was ever called with.
    assert survey_wave_calls == [1]
    assert wave_stub.wave_sizes[0] == len(expected_hashes)
    assert wave_stub.wave_obs_sha256[0] == expected_hashes, (
        "the survey wave's states must be exactly the non-terminal initial "
        "candidates, in `initial_candidates` order"
    )
    assert len(expected_hashes) == result.diagnostics.survey_nn_rows


# ---------------------------------------------------------------------------
# (c): mixed terminal + non-terminal -- the pinned KOM-1237 review numbers
# ---------------------------------------------------------------------------


def test_survey_wave_excludes_the_terminal_candidate() -> None:
    spec = _POSITIONS_BY_NAME["ligungi_mate_in_1"]
    m, n = _FULL  # (32, 256)

    wave_stub = _CountingWaveStub(with_wdl=True)
    search = _build_search(
        ObsHashEvaluator(with_wdl=True),
        wave_stub.masked,
        m=m,
        n=n,
        seed=SEED,
        discovery_mode="root_marshal_v1",
    )
    result, survey_wave_calls = _survey_wave_call_count(search, spec.build())

    assert result.diagnostics is not None
    d = result.diagnostics
    assert d.discovery_status == "candidate_survey_complete"
    # The KOM-1237 design review's probe, reproduced here (ligungi_mate_in_1,
    # root_marshal_v1, m=32, seed=1223): 32 candidates sampled, exactly one of
    # them (the mate move) terminal.
    assert d.survey_root_transitions == 32
    assert d.survey_nn_rows == 31
    assert survey_wave_calls == 1
    # `_survey` runs before sequential halving ever touches the wave seam,
    # so its one wave is the FIRST the stub was ever called with.
    assert wave_stub.wave_sizes[0] == 31


# ---------------------------------------------------------------------------
# (d): root witness and all-terminal surveys make ZERO waves, and do not raise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ("post_draft_legacy", "post_draft_ligungi", "betrayal_legal",
              "ligungi_mate_in_1", "proof_resolved")
)
@pytest.mark.parametrize("budget", ("full", "fast"))
def test_root_witness_makes_no_survey_wave(name: str, budget: str) -> None:
    spec = _POSITIONS_BY_NAME[name]
    m, n = _BUDGETS[budget]

    wave_stub = _CountingWaveStub(with_wdl=True)
    search = _build_search(
        ObsHashEvaluator(with_wdl=True),
        wave_stub.masked,
        m=m,
        n=n,
        seed=SEED,
        discovery_mode="root_win_v1",
    )
    result, survey_wave_calls = _survey_wave_call_count(search, spec.build())

    assert result.diagnostics is not None
    assert result.diagnostics.discovery_status == "root_witness"
    assert survey_wave_calls == 0


@pytest.mark.parametrize("budget", ("full", "fast"))
def test_all_terminal_survey_makes_no_wave_and_does_not_raise(budget: str) -> None:
    spec = _POSITIONS_BY_NAME["max_turns_minus_1_legacy"]
    m, n = _BUDGETS[budget]

    wave_stub = _CountingWaveStub(with_wdl=True)
    search = _build_search(
        ObsHashEvaluator(with_wdl=True),
        wave_stub.masked,
        m=m,
        n=n,
        seed=SEED,
        discovery_mode="root_win_v1",
    )
    result, survey_wave_calls = _survey_wave_call_count(search, spec.build())

    assert result.diagnostics is not None
    assert result.diagnostics.discovery_status == "candidate_survey_complete"
    assert result.diagnostics.survey_nn_rows == 0
    assert survey_wave_calls == 0


# ---------------------------------------------------------------------------
# (e): a wave returning the wrong answer count raises _run_one_wave's error
# ---------------------------------------------------------------------------


_WRONG_COUNT_RE = re.compile(
    r"^wave evaluator returned \d+ answers for a wave of \d+ positions "
    r"\(root actions \[.*\]\); answers must be positionally aligned with "
    r"the states submitted$"
)


def _lying_wave(states: Any) -> list[Any]:
    """Answer every state but the last -- one short, every time."""
    return [
        _draw(state.observation().tobytes(), ACTION_SIZE, with_wdl=True)
        for state in states[:-1]
    ]


def test_check_wave_answer_count_is_the_one_checkpoint() -> None:
    """:func:`_check_wave_answer_count` raises on a length mismatch (D3)."""
    dummy_answers: list[Any] = [
        (np.zeros(1, dtype=np.float32), 0.0),
        (np.zeros(1, dtype=np.float32), 0.0),
    ]
    with pytest.raises(ValueError, match=_WRONG_COUNT_RE.pattern):
        _check_wave_answer_count([1, 2, 3], dummy_answers)


def test_survey_wave_wrong_answer_count_raises_like_run_one_wave() -> None:
    spec = _POSITIONS_BY_NAME["post_draft_legacy"]
    m, n = _FAST

    survey_search = _build_search(
        ObsHashEvaluator(with_wdl=True),
        _lying_wave,
        m=m,
        n=n,
        seed=SEED,
        discovery_mode="root_marshal_v1",
    )
    with pytest.raises(ValueError, match=_WRONG_COUNT_RE.pattern):
        survey_search.search(spec.build())

    # The same checkpoint, reached through `_run_one_wave`'s own halving wave
    # instead (discovery off): the message is produced by the SAME helper
    # (D3), so it matches the identical pattern.
    halving_search = _build_search(
        ObsHashEvaluator(with_wdl=True),
        _lying_wave,
        m=m,
        n=n,
        seed=SEED,
        discovery_mode="off",
    )
    with pytest.raises(ValueError, match=_WRONG_COUNT_RE.pattern):
        halving_search.search(spec.build())


def test_check_wave_answer_count_also_refuses_too_many_answers() -> None:
    """M13: the helper must refuse a LONG wave too, not just a short one.

    A mutant that relaxes the check to ``len(answers) < len(actions)``
    (refuse-short-only) still raises on the existing short-answers case
    above, but a long-answers case closes the gap: it would sail through
    that mutant silently (the trailing extra answer is simply never zipped
    against an action), so this must raise too, with the identical message
    (D3's one checkpoint, one message).
    """
    dummy_answers: list[Any] = [
        (np.zeros(1, dtype=np.float32), 0.0),
        (np.zeros(1, dtype=np.float32), 0.0),
        (np.zeros(1, dtype=np.float32), 0.0),
        (np.zeros(1, dtype=np.float32), 0.0),
    ]
    with pytest.raises(ValueError, match=_WRONG_COUNT_RE.pattern):
        _check_wave_answer_count([1, 2, 3], dummy_answers)


# ---------------------------------------------------------------------------
# (a): M6b -- a wave wrong only on the SURVEY's own call must be caught by
# `_survey`'s own check, not by `_run_one_wave`'s later on
# ---------------------------------------------------------------------------


class _LyingOnFirstWaveStub:
    """A masks-accepting wave evaluator that lies ONLY on its first call.

    M6b deletes `_survey`'s own ``_check_wave_answer_count`` call and
    relaxes its zip to ``strict=False``. With THAT mutant and the file's
    existing always-lying stub (:func:`_lying_wave`), the survey's own short
    answer is silently absorbed (the missing candidate falls back to a
    scalar `_make_node` call) and the exception that `pytest.raises` catches
    is actually raised later, by `_run_one_wave`'s halving wave -- which
    still has its own, unmutated check. The regex alone cannot tell those
    two raise sites apart, so M6b survives the existing test.

    This stub closes that gap by lying ONLY on the very first wave call --
    which `_survey` always makes before `_run_one_wave` ever touches the
    wave seam (every other test in this file relies on that same ordering)
    -- and answering correctly on every call after. With the mutant applied,
    this stub raises NOTHING at all (the lax zip absorbs the bad first
    answer and the correctly-sized later waves raise nothing either), so
    `pytest.raises` fails with "DID NOT RAISE" and the mutant is caught.
    """

    def __init__(self, mode: str) -> None:
        assert mode in ("short", "long")
        self._mode = mode
        self.calls = 0

    def __call__(self, states: Any, masks: Any) -> list[Any]:
        answers = [
            _draw(state.observation().tobytes(), ACTION_SIZE, with_wdl=True)
            for state in states
        ]
        if self.calls == 0:
            answers = answers[:-1] if self._mode == "short" else [*answers, answers[-1]]
        self.calls += 1
        return answers


@pytest.mark.parametrize("mode", ("short", "long"))
def test_survey_wave_wrong_count_on_first_wave_raises_inside_survey(mode: str) -> None:
    spec = _POSITIONS_BY_NAME["post_draft_legacy"]
    m, n = _FAST

    search = _build_search(
        ObsHashEvaluator(with_wdl=True),
        _LyingOnFirstWaveStub(mode),
        m=m,
        n=n,
        seed=SEED,
        discovery_mode="root_marshal_v1",
    )
    with pytest.raises(ValueError, match=_WRONG_COUNT_RE.pattern) as exc_info:
        search.search(spec.build())

    names = _frame_names(exc_info.tb)
    assert "_survey" in names, (
        f"the exception from a wave wrong only on the FIRST (survey) call "
        f"must unwind through `_survey` itself, not surface later from "
        f"`_run_one_wave`'s halving wave -- frames were {names}"
    )


# ---------------------------------------------------------------------------
# (c): M14 -- a survey with exactly ONE non-terminal initial candidate still
# sends it as a one-row wave, not through the scalar seam
# ---------------------------------------------------------------------------


def test_survey_wave_single_candidate_still_uses_one_row_wave() -> None:
    """M14: ``K == 1`` must still take the wave seam, not the scalar one.

    ``m=1`` makes the root draw sample exactly one candidate, so
    `initial_candidates` -- the survey's own copy of `survivors` -- has
    length 1 on `post_draft_legacy` (a position with no root witness under
    ``root_marshal_v1``, so the survey always reaches its wave pre-pass).
    ``n=1`` keeps the rest of the search's own budget minimal; it does not
    change the survey's row count.
    """
    spec = _POSITIONS_BY_NAME["post_draft_legacy"]

    waved_eval = ObsHashEvaluator(with_wdl=True)
    wave_stub = _CountingWaveStub(with_wdl=True)
    search = _build_search(
        waved_eval,
        wave_stub.masked,
        m=1,
        n=1,
        seed=SEED,
        discovery_mode="root_marshal_v1",
    )
    result, survey_wave_calls = _survey_wave_call_count(search, spec.build())

    assert result.diagnostics is not None
    assert result.diagnostics.discovery_status == "candidate_survey_complete"
    assert result.diagnostics.survey_root_transitions == 1
    assert result.diagnostics.survey_nn_rows == 1, (
        "the lone candidate must be answered by the wave, not a scalar "
        "fallback _make_node call"
    )
    assert survey_wave_calls == 1
    assert wave_stub.wave_sizes[0] == 1
    assert waved_eval.calls == 1, (
        "with a wave evaluator, the scalar seam must be called exactly "
        "once -- the root -- even when the survey's own wave has K == 1"
    )


# ---------------------------------------------------------------------------
# (d): breadth -- with_wdl, masks-accepting vs masks-free, a discovery-off
# control, and >= 20 positions (golden + seeded descendants)
# ---------------------------------------------------------------------------


_BREADTH_COMBOS: tuple[tuple[bool, str], ...] = (
    (False, "masked"),
    (True, "unmasked"),
    (False, "unmasked"),
    (True, "masked"),
)
_BREADTH_MODES: tuple[str, ...] = ("root_marshal_v1", "root_win_v1", "off")
_BREADTH_NAMES: tuple[str, ...] = tuple(_ALL_BUILDERS)


def _breadth_case_ids() -> list[str]:
    return [
        f"{name}__{mode}"
        for name in _BREADTH_NAMES
        for mode in _BREADTH_MODES
    ]


@pytest.mark.parametrize("case_id", _breadth_case_ids())
def test_survey_wave_matches_scalar_only_breadth(case_id: str) -> None:
    """AC2/design S2 breadth: with_wdl, masked vs masks-free, discovery-off,
    and >= 20 positions (9 golden + seeded descendants of 8 of them).

    `with_wdl`/the masked-vs-masks-free stub are cycled across the position
    corpus (:data:`_BREADTH_COMBOS`) rather than fully crossed with every
    position x mode pair -- that would be a four-figure case count for no
    added signal, since the two axes are otherwise independent of the
    position searched. Every combination is still exercised, repeatedly,
    across the >= 20-position corpus.

    `mode == "off"` is the discovery-off control (D2/AC2): no provider, so
    `_survey` is never called (`survey_wave_calls == 0` always holds, not
    just "the result is unaffected").
    """
    name, mode = case_id.split("__")
    index = _BREADTH_NAMES.index(name)
    with_wdl, variant = _BREADTH_COMBOS[index % len(_BREADTH_COMBOS)]
    m, n = _FAST
    build = _ALL_BUILDERS[name]

    scalar_search = _build_search(
        ObsHashEvaluator(with_wdl=with_wdl), None, m=m, n=n, seed=SEED, discovery_mode=mode
    )
    scalar_result = scalar_search.search(build())

    wave_stub = _CountingWaveStub(with_wdl=with_wdl)
    wave_evaluator = wave_stub.masked if variant == "masked" else wave_stub.unmasked
    waved_eval = ObsHashEvaluator(with_wdl=with_wdl)
    waved_search = _build_search(
        waved_eval, wave_evaluator, m=m, n=n, seed=SEED, discovery_mode=mode
    )
    if mode == "off":
        # No provider is built for "off" (`_build_search`), so `_survey` is
        # never called at all -- the `_survey_wave_call_count` spy below
        # requires exactly one call and would fail its own assertion here.
        waved_result = waved_search.search(build())
        survey_wave_calls = 0
    else:
        waved_result, survey_wave_calls = _survey_wave_call_count(
            waved_search, build()
        )

    assert waved_result == scalar_result, (
        f"{case_id} (with_wdl={with_wdl}, variant={variant}): a wave-scheduled "
        f"search -- survey included -- must not change the result"
    )
    assert waved_eval.calls == 1, (
        f"{case_id}: with a wave evaluator, the scalar seam must be called "
        f"exactly once -- the root -- and nothing else"
    )
    if name != "max_turns_minus_1_legacy":
        # `max_turns_minus_1_legacy` is all-terminal (every legal move ends
        # the game at MAX_TURNS): every leaf -- survey candidate and halving
        # alike -- is backed up straight from the game in `_run_one_wave`'s
        # first pass, so the wave stub legitimately sees zero calls there
        # (`test_all_terminal_survey_makes_no_wave_and_does_not_raise`
        # above pins exactly this for the survey half).
        assert wave_stub.calls >= 1, (
            f"{case_id} (variant={variant}): the wave stub must actually be "
            f"called -- a budget this wide always has at least one pending "
            f"leaf to batch"
        )
    if mode == "off":
        assert survey_wave_calls == 0, (
            "discovery off: `_survey` must never run, so it makes zero waves"
        )


# ---------------------------------------------------------------------------
# virtual_loss_batch > 0: the survey's own invariant -- one wave, K rows --
# holds regardless, even though the DECISION itself is not comparable to the
# scalar/B=0 baseline (see this test's docstring)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", _BREADTH_NAMES)
@pytest.mark.parametrize("mode", ("root_marshal_v1", "root_win_v1"))
def test_survey_wave_virtual_loss_batch_still_sends_one_survey_wave(
    name: str, mode: str
) -> None:
    """``virtual_loss_batch > 0`` selects a DIFFERENT search algorithm
    (KOM-1224 design doc S5: its own ``decision_id``/``target_id`` token),
    not a scheduling-only change of the ``virtual_loss_batch == 0`` one --
    confirmed empirically here (not merely by design-doc wording): the same
    seed, position and evaluator pick a different root action at
    ``virtual_loss_batch=8`` than at ``0``. So unlike the breadth test above,
    this does NOT assert `waved_result == scalar_result` -- that claim is
    false for this file's own stub evaluator, not just unproven. What DOES
    hold at any ``virtual_loss_batch`` (the premerge review's finding 2: "the
    survey wave is the first wave, with K rows" is checkable in-tree even
    though "base-vs-branch" is not): `_survey` still either makes no wave
    (root witness, or every initial candidate terminal) or makes exactly one,
    sized to its own `survey_nn_rows`, before virtual-loss halving ever
    touches the wave seam.
    """
    m, n = _FAST
    build = _ALL_BUILDERS[name]

    wave_stub = _CountingWaveStub(with_wdl=True)
    search = _build_search(
        ObsHashEvaluator(with_wdl=True),
        wave_stub.masked,
        m=m,
        n=n,
        seed=SEED,
        discovery_mode=mode,
        virtual_loss_batch=8,
    )
    result, survey_wave_calls = _survey_wave_call_count(search, build())

    assert result.diagnostics is not None
    if result.diagnostics.survey_nn_rows > 0:
        assert survey_wave_calls == 1
        assert wave_stub.wave_sizes[0] == result.diagnostics.survey_nn_rows
    else:
        assert survey_wave_calls == 0
