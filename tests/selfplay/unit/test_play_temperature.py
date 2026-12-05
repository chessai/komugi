"""KOM-1297: played-move temperature core (selfplay/play_temperature.py)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from komugi.search.gumbel import SearchDiagnostics, SearchResult
from komugi.search.modes import search_algorithm_identity
from komugi.selfplay.book import book_select_rng
from komugi.selfplay.play_temperature import (
    PLAY_TEMPERATURE_DOMAIN,
    TemperatureSchedule,
    choose_played_action,
    is_proven_win,
    play_temperature_rng,
    temperature_at,
)
from komugi.selfplay.records import game_seed

MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "komugi"
    / "selfplay"
    / "play_temperature.py"
)


def _f(*values: float) -> npt.NDArray[np.float64]:
    return np.array(values, dtype=np.float64)


def _v(*values: int) -> npt.NDArray[np.int64]:
    return np.array(values, dtype=np.int64)


def _frequencies(
    target: npt.NDArray[np.float64],
    visits: npt.NDArray[np.int64],
    searched: int,
    temperature: float,
    draws: int,
    seed: int = 1297,
) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    counts = np.zeros(target.shape[0], dtype=np.int64)
    for _ in range(draws):
        counts[
            choose_played_action(
                target, visits, searched, temperature, rng, proven_win=False
            )
        ] += 1
    return counts / draws


def test_play_temperature_rng_composition() -> None:
    seeds = game_seed(7, 2, 1, 5)
    expected = np.random.Generator(
        np.random.PCG64(
            np.random.SeedSequence(
                entropy=seeds.entropy,
                spawn_key=(*seeds.spawn_key, PLAY_TEMPERATURE_DOMAIN),
            )
        )
    )
    assert PLAY_TEMPERATURE_DOMAIN == 0x9292_0003
    draws = play_temperature_rng(7, 2, 1, 5).random(8)
    assert np.array_equal(draws, expected.random(8))
    assert np.array_equal(draws, play_temperature_rng(7, 2, 1, 5).random(8))
    assert not np.array_equal(draws, book_select_rng(7, 2, 1, 5).random(8))
    assert not np.array_equal(draws, play_temperature_rng(7, 2, 1, 6).random(8))


def test_schedule_validation() -> None:
    TemperatureSchedule()
    TemperatureSchedule(
        draft=2.0, opening=2.0, opening_plies=400, halflife=400, floor=2.0
    )
    TemperatureSchedule(draft=0.0, opening=0.8, opening_plies=0, halflife=0, floor=0.0)
    bad_floats = [-0.1, 2.0001, float("nan"), float("inf"), float("-inf")]
    for value in bad_floats:
        with pytest.raises(ValueError):
            TemperatureSchedule(draft=value)
        with pytest.raises(ValueError):
            TemperatureSchedule(opening=value)
        with pytest.raises(ValueError):
            TemperatureSchedule(opening=2.0, floor=value)
    for plies in (-1, 401):
        with pytest.raises(ValueError):
            TemperatureSchedule(opening_plies=plies)
        with pytest.raises(ValueError):
            TemperatureSchedule(halflife=plies)
    with pytest.raises(ValueError):
        TemperatureSchedule(opening_plies=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TemperatureSchedule(opening_plies=True)
    with pytest.raises(ValueError):
        TemperatureSchedule(halflife=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TemperatureSchedule(halflife=True)
    with pytest.raises(ValueError):
        TemperatureSchedule(opening=0.5, floor=0.6)
    TemperatureSchedule(opening=0.5, floor=0.5)


def test_temperature_at_values() -> None:
    s = TemperatureSchedule(
        draft=0.7, opening=0.8, opening_plies=20, halflife=4, floor=0.3
    )
    assert temperature_at(s, mover_in_draft=True, plies_since_draft_end=None) == 0.7
    assert temperature_at(s, mover_in_draft=True, plies_since_draft_end=50) == 0.7
    assert temperature_at(s, mover_in_draft=False, plies_since_draft_end=0) == 0.8
    assert temperature_at(
        s, mover_in_draft=False, plies_since_draft_end=4
    ) == pytest.approx(0.4)
    assert temperature_at(
        s, mover_in_draft=False, plies_since_draft_end=2
    ) == pytest.approx(0.8 * 0.5**0.5)
    # 0.8 * 0.5 ** 2 = 0.2 < floor
    assert temperature_at(s, mover_in_draft=False, plies_since_draft_end=8) == 0.3
    assert temperature_at(s, mover_in_draft=False, plies_since_draft_end=19) == 0.3
    assert temperature_at(s, mover_in_draft=False, plies_since_draft_end=20) == 0.0
    assert temperature_at(s, mover_in_draft=False, plies_since_draft_end=100) == 0.0
    with pytest.raises(ValueError):
        temperature_at(s, mover_in_draft=False, plies_since_draft_end=None)
    with pytest.raises(ValueError):
        temperature_at(s, mover_in_draft=False, plies_since_draft_end=-1)
    constant = TemperatureSchedule(opening=0.6, opening_plies=10, halflife=0)
    for k in range(10):
        assert (
            temperature_at(constant, mover_in_draft=False, plies_since_draft_end=k)
            == 0.6
        )
    assert temperature_at(constant, mover_in_draft=False, plies_since_draft_end=10) == 0.0


def test_is_off() -> None:
    assert TemperatureSchedule().is_off
    assert TemperatureSchedule(opening=0.8, opening_plies=0).is_off
    assert TemperatureSchedule(opening=0.0, opening_plies=30).is_off
    assert not TemperatureSchedule(draft=0.1).is_off
    assert not TemperatureSchedule(opening=0.8, opening_plies=1).is_off
    assert not TemperatureSchedule(draft=0.5, opening=0.8, opening_plies=0).is_off


def test_no_draw_when_off_or_proven_or_single_support() -> None:
    target = _f(0.4, 0.3, 0.2, 0.1)
    visits = _v(4, 3, 2, 1)
    cases = [
        (target, visits, 0.0, False),
        (target, visits, 1.0, True),
        (target, _v(4, 0, 0, 0), 1.0, False),
        (target, _v(0, 0, 0, 0), 1.0, False),
    ]
    for case_target, case_visits, temperature, proven in cases:
        rng = np.random.default_rng(11)
        twin = np.random.default_rng(11)
        got = choose_played_action(
            case_target, case_visits, 0, temperature, rng, proven_win=proven
        )
        assert got == 0
        assert rng.random() == twin.random()


def test_exactly_one_draw_when_sampling() -> None:
    target = _f(0.4, 0.3, 0.2, 0.1)
    visits = _v(4, 3, 2, 1)
    for temperature in (0.5, 1.0, 2.0):
        rng = np.random.default_rng(23)
        twin = np.random.default_rng(23)
        choose_played_action(target, visits, 0, temperature, rng, proven_win=False)
        twin.choice(4, p=np.full(4, 0.25))
        assert rng.bit_generator.state == twin.bit_generator.state
        assert rng.random() == twin.random()


def test_distribution_at_t1_matches_policy() -> None:
    pi = _f(0.5, 0.25, 0.15, 0.1)
    freq = _frequencies(pi, _v(9, 5, 3, 2), 0, 1.0, 40_000)
    assert np.all(np.abs(freq - pi) < 0.01), freq


def test_low_temperature_is_argmax_and_high_spreads() -> None:
    peaked = _f(0.1, 0.7, 0.1, 0.1)
    freq = _frequencies(peaked, _v(1, 5, 1, 1), 1, 0.05, 2_000)
    assert freq[1] == 1.0
    pi = _f(0.91, 0.03, 0.03, 0.03)
    freq = _frequencies(pi, _v(10, 1, 1, 1), 0, 2.0, 10_000)
    assert freq[1:].sum() > 0.25, freq


def test_zero_lanes_never_chosen() -> None:
    target = _f(1e-30, 0.0, 1e-30, 0.0)
    freq = _frequencies(target, _v(1, 3, 1, 3), 0, 2.0, 4_000)
    assert freq[1] == 0.0
    assert freq[3] == 0.0
    assert freq[0] > 0.0
    assert freq[2] > 0.0
    target = _f(0.6, 0.0, 0.4, 0.0)
    freq = _frequencies(target, _v(5, 5, 5, 5), 0, 2.0, 4_000)
    assert freq[1] == 0.0
    assert freq[3] == 0.0


def test_support_excludes_unvisited_lanes() -> None:
    target = _f(0.4, 0.3, 0.2, 0.1)
    freq = _frequencies(target, _v(5, 3, 0, 0), 0, 2.0, 40_000)
    assert freq[2] == 0.0
    assert freq[3] == 0.0
    assert freq[0] > 0.0
    assert freq[1] > 0.0
    rng = np.random.default_rng(5)
    twin = np.random.default_rng(5)
    got = choose_played_action(target, _v(0, 7, 0, 0), 1, 2.0, rng, proven_win=False)
    assert got == 1
    assert rng.random() == twin.random()


def test_tiny_probabilities_are_stable() -> None:
    visits = _v(1, 1, 1, 1)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for target, searched in (
            (_f(1e-300, 1e-300, 1.0, 1e-300), 2),
            (_f(1e-300, 1e-300, 1e-300, 1e-300), 0),
        ):
            for temperature in (0.05, 0.5, 1.0, 2.0):
                freq = _frequencies(target, visits, searched, temperature, 400)
                assert np.all(np.isfinite(freq))
                assert freq.sum() == pytest.approx(1.0)
        freq = _frequencies(_f(1e-300, 1e-300, 1e-300, 1e-300), visits, 0, 1.0, 4_000)
        assert np.all(freq > 0.15)


def test_validation_errors_choose() -> None:
    target = _f(0.4, 0.3, 0.2, 0.1)
    visits = _v(4, 3, 2, 1)
    rng = np.random.default_rng(0)

    def call(
        t: npt.NDArray[np.float64],
        v: npt.NDArray[np.int64],
        a: int = 0,
        temperature: float = 1.0,
    ) -> int:
        return choose_played_action(t, v, a, temperature, rng, proven_win=False)

    with pytest.raises(ValueError):
        call(_f(0.5, -0.1, 0.3, 0.3), visits)
    with pytest.raises(ValueError):
        call(_f(0.5, float("nan"), 0.3, 0.2), visits)
    with pytest.raises(ValueError):
        call(_f(0.5, float("inf"), 0.3, 0.2), visits)
    with pytest.raises(ValueError):
        call(target, _v(4, 3, 2))
    with pytest.raises(ValueError):
        call(target, _v(4, -1, 2, 1))
    for bad in (-0.1, 2.0001, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            call(target, visits, temperature=bad)
    with pytest.raises(ValueError):
        call(_f(0.5, 0.0, 0.3, 0.2), visits, a=1)
    with pytest.raises(ValueError):
        call(_f(0.5, 0.0, 0.3, 0.2), visits, a=1, temperature=0.0)
    with pytest.raises(ValueError):
        choose_played_action(
            _f(0.5, 0.0, 0.3, 0.2), visits, 1, 1.0, rng, proven_win=True
        )
    assert call(_f(0.5, 0.0, 0.3, 0.2), _v(4, 0, 0, 0), a=1) == 1
    with pytest.raises(ValueError):
        call(target, visits, a=4)
    with pytest.raises(ValueError):
        call(target, visits, a=-1)
    assert call(target, visits, a=0, temperature=2.0) in (0, 1, 2, 3)


def _result(diagnostics: SearchDiagnostics | None) -> SearchResult:
    wdl = np.full(3, np.nan, dtype=np.float32)
    return SearchResult(
        action=0,
        policy_target=np.array([1.0, 0.0], dtype=np.float32),
        root_prior_logits=np.zeros(2, dtype=np.float32),
        root_value=0.0,
        visit_counts=np.array([1, 0], dtype=np.int64),
        sims_used=1,
        root_wdl=wdl,
        root_wdl_pi=wdl,
        played_wdl=wdl,
        diagnostics=diagnostics,
    )


def test_is_proven_win_reads_the_discovery_field() -> None:
    identity = search_algorithm_identity("interval_v1", "root_win_v1")
    expected = {
        "off": False,
        "bypassed_forced_root": False,
        "bypassed_n0": False,
        "root_witness": True,
        "candidate_survey_complete": False,
    }
    for status, want in expected.items():
        diagnostics = SearchDiagnostics(
            identity=identity, ordinary_sims_used=1, discovery_status=status
        )
        assert is_proven_win(_result(diagnostics)) is want
    assert is_proven_win(_result(None)) is False


def test_module_imports_only_allowed() -> None:
    tree = ast.parse(MODULE_PATH.read_text())
    allowed_komugi = {
        "komugi.search.gumbel",
        "komugi.selfplay.records",
        "komugi.selfplay.book",
    }
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert node.module is not None
            names.append(node.module)
    assert names
    for name in names:
        top = name.split(".")[0]
        if top in sys.stdlib_module_names or top == "__future__":
            continue
        if top == "numpy":
            continue
        assert name in allowed_komugi, name
