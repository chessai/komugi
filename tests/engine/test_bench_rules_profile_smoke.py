"""Smoke test for the KOM-1132 (U7) rules bench script.

docs/design/training-rules-ligungi.md section 6.10 acceptance: the script runs
every mode (positions, playout, rootscan) on 20 golden positions, the JSON
report carries the documented keys, every number in it is finite, and the
LIGUNGI mask matches the naive filter on every position (0 mismatches).
Repetition counts are tiny (CLI flags) so this stays well under two minutes.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "bench" / "bench_rules_profile.py"

N_POSITIONS = 20


def _load_bench_module() -> types.ModuleType:
    """Import ``bench_rules_profile.py`` in-process (for monkeypatching).

    The acceptance tests below exercise the CLI end-to-end via ``subprocess``;
    the review-finding tests need to monkeypatch module internals (the naive
    filter, the clock, ``Game.max_turns``), which only works against an
    in-process import.
    """
    spec = importlib.util.spec_from_file_location("bench_rules_profile", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

POSITION_METRICS = {
    "valid_moves_legacy",
    "valid_moves_ligungi",
    "win_state_legacy",
    "win_state_ligungi",
    "fill_rules0",
    "fill_rules1",
    "fill_rules2",
    "has_legal_move_rules0",
    "has_legal_move_rules1",
    "naive_filter",
    "debug_context",
}
SUMMARY_KEYS = {"mean", "median", "p95", "min", "max"}
RATIO_KEYS = {"ratio_of_means", "median_ratio", "mean_ratio", "p95_ratio"}


def _run(tmp_path: Path, *args: str) -> tuple[subprocess.CompletedProcess[str], Any]:
    out = tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args, "--out", str(out)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc, json.loads(out.read_text(encoding="utf-8"))


def _walk_numbers(obj: Any, path: str = "") -> list[tuple[str, float]]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [(path, float(obj))]
    if isinstance(obj, dict):
        return [n for k, v in obj.items() for n in _walk_numbers(v, f"{path}.{k}")]
    if isinstance(obj, list):
        return [n for i, v in enumerate(obj) for n in _walk_numbers(v, f"{path}[{i}]")]
    return []


def test_every_mode_on_20_golden_positions(tmp_path: Path) -> None:
    _, report = _run(
        tmp_path,
        "--golden", "rules_c_sample",
        "--limit", str(N_POSITIONS),
        "--modes", "positions,playout,rootscan",
        "--repeats", "2",
        "--games", "2",
        "--max-plies", "40",
    )

    assert set(report) >= {"modes", "input", "positions", "playout", "rootscan", "accept"}
    assert report["input"]["n_positions"] == N_POSITIONS

    pos = report["positions"]
    assert pos["n_positions"] == N_POSITIONS
    assert pos["mask_mismatches"] == 0
    assert pos["mismatch_fens"] == []
    assert set(pos["timings_us"]) == POSITION_METRICS
    for summary in pos["timings_us"].values():
        assert set(summary) == SUMMARY_KEYS
        assert summary["mean"] > 0
    assert set(pos["ratios"]) >= {
        "valid_moves_ligungi_over_legacy",
        "win_state_ligungi_over_legacy",
        "fill_rules1_over_rules2",
        "has_legal_move_rules1_over_rules0",
    }
    for ratio in pos["ratios"].values():
        assert set(ratio) == RATIO_KEYS
    assert set(pos["exact_full"]) >= {"total", "positions_with_exact_full", "per_position"}
    assert len(pos["per_position"]) == N_POSITIONS
    for row in pos["per_position"]:
        assert row["mask_matches_naive"] is True
        assert isinstance(row["exact_full"], int) and row["exact_full"] >= 0
        assert {f"{m}_us" for m in POSITION_METRICS} <= set(row)

    play = report["playout"]
    for profile in ("legacy", "ligungi"):
        assert play[profile]["plies"] > 0
        assert play[profile]["engine_us_per_ply"] > 0
        assert sum(play[profile]["outcomes"].values()) == 2
        assert set(play[profile]["game_length"]) == SUMMARY_KEYS
    assert play["engine_us_per_ply_ratio_ligungi_over_legacy"] > 0

    scan = report["rootscan"]
    assert scan["n_positions"] == N_POSITIONS
    assert set(scan["timings_us"]) == {"legacy", "ligungi"}
    assert set(scan["ratio_ligungi_over_legacy"]) == RATIO_KEYS

    assert set(report["accept"]) >= {
        "p1_accept", "p1_correctness", "p2_playout_accept", "p2_rootscan_accept",
    }
    assert report["accept"]["p1_correctness"] is True

    numbers = _walk_numbers(report)
    assert numbers
    bad = [(p, v) for p, v in numbers if not math.isfinite(v)]
    assert bad == []


def test_npz_and_json_inputs(tmp_path: Path) -> None:
    sample = json.loads(
        (REPO_ROOT / "tests" / "engine" / "goldens" / "rules_c_sample.json").read_text("utf-8")
    )
    fens = [row["fen"] for row in sample["rows"][:5]]
    npz = tmp_path / "fens.npz"
    np.savez(npz, fens=np.array(fens))
    js = tmp_path / "fens.json"
    js.write_text(json.dumps([{"fen": f} for f in fens]), encoding="utf-8")

    _, report = _run(
        tmp_path,
        "--input", str(npz),
        "--input", str(js),
        "--modes", "positions",
        "--repeats", "1",
    )
    assert report["input"]["n_read"] == 10
    assert report["positions"]["n_positions"] == 10
    assert report["positions"]["mask_mismatches"] == 0
    assert "playout" not in report and "rootscan" not in report


# ---------------------------------------------------------------------------
# Review KOM-1132 findings F1-F5 (docs/reviews, 2026-11-15)
# ---------------------------------------------------------------------------


def test_f1_broken_naive_filter_is_caught_as_mismatches_and_exit_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1: a naive filter that drops a legal id is a live correctness check.

    Monkeypatching ``naive_filtered_ids`` to disagree with the (independently
    correct) ``fill_legal_mask`` on every position must flip
    ``mask_mismatches`` to the position count and ``main()`` to exit 1 -- a
    smoke test that merely asserts ``mask_mismatches == 0`` on an unmodified
    run would pass even if that comparison were dead code.
    """
    bench = _load_bench_module()
    real_naive = bench.naive_filtered_ids

    def broken_naive(b: Any) -> set[int]:
        ids = real_naive(b)
        return (ids - {next(iter(ids))}) if ids else {0}

    monkeypatch.setattr(bench, "naive_filtered_ids", broken_naive)

    out = tmp_path / "report.json"
    n = 3
    rc = bench.main([
        "--golden", "rules_c_sample", "--limit", str(n),
        "--modes", "positions", "--repeats", "1", "--out", str(out),
    ])
    assert rc == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["positions"]["mask_mismatches"] == n
    assert report["accept"]["p1_correctness"] is False


def test_f1_ratio_summary_median_differs_from_ratio_of_means() -> None:
    """F1: ``median_ratio`` must be the median of per-position ratios, not an
    alias for ``ratio_of_means`` -- a case where the two numbers disagree
    pins the distinction the KOM-1118 ACCEPT literal depends on.
    """
    bench = _load_bench_module()
    num = [1.0, 1.0, 100.0]
    den = [1.0, 1.0, 1.0]
    result = bench.ratio_summary(num, den)
    assert result["ratio_of_means"] == pytest.approx(34.0)
    assert result["median_ratio"] == pytest.approx(1.0)
    assert result["ratio_of_means"] != pytest.approx(result["median_ratio"])


def test_f1_best_of_us_returns_the_minimum_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1: ``best_of_us`` must be a MIN over repeats, not e.g. a mean."""
    bench = _load_bench_module()
    # Three repeats (number=1) of elapsed ns 300_000 / 100_000 / 500_000.
    clock = iter([0, 300_000, 300_000, 400_000, 400_000, 900_000])
    monkeypatch.setattr(bench.time, "perf_counter_ns", lambda: next(clock))
    result = bench.best_of_us(lambda: None, repeats=3, number=1)
    assert result == pytest.approx(100.0)


def test_f1_naive_filter_is_non_vacuous_on_goldens() -> None:
    """F1: the naive filter must actually remove pseudo-legal moves (it is
    not, e.g., ``generate_all_moves(RULES_LIGUNGI_PSEUDO)`` with no filtering
    at all) -- guards the ``mask == naive`` correctness check from being
    vacuously true.
    """
    bench = _load_bench_module()
    fens, _ = bench.select_positions(bench.golden_fens("rules_c_sample"), N_POSITIONS)
    assert len(fens) == N_POSITIONS
    total_removed = 0
    for fen in fens:
        b = bench.board_from_fen(fen)
        n_pseudo = len(bench.cymovegen.generate_all_moves(b, bench.RULES_LIGUNGI_PSEUDO))
        n_legal = len(bench.naive_filtered_ids(b))
        total_removed += n_pseudo - n_legal
    assert total_removed > 0


def test_f2_playout_schedule_interleaves_profiles_per_game_index() -> None:
    """F2: games must alternate LEGACY/LIGUNGI by game index, not run one
    profile's whole batch before the other's (load drift would otherwise
    bias the two profiles differently)."""
    bench = _load_bench_module()
    report = bench.bench_playout(
        games=3, seed=0, start_mode="advanced", max_plies=4,
    )
    assert report["schedule"] == [
        ["legacy", 0], ["ligungi", 0],
        ["legacy", 1], ["ligungi", 1],
        ["legacy", 2], ["ligungi", 2],
    ]


def test_f3_turn_cap_outcome_is_distinct_from_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F3: the engine's own turn cap (``Game.max_turns``, an env invention --
    rules-audit F6) must be reported as ``turn_cap``, never folded into the
    rules-level ``draw`` outcome bucket."""
    bench = _load_bench_module()
    monkeypatch.setattr(bench.Game, "max_turns", staticmethod(lambda: 1))
    report = bench.bench_playout(
        games=3, seed=0, start_mode="advanced", max_plies=None,
    )
    for profile in ("legacy", "ligungi"):
        outcomes = report[profile]["outcomes"]
        assert outcomes["turn_cap"] == 3
        assert outcomes["draw"] == 0
        assert (
            report[profile]["draft_plies"] + report[profile]["play_plies"]
            == report[profile]["plies"]
        )


def test_f4_fen_entry_without_fen_or_komugifen_key_raises_value_error() -> None:
    """F4: a FEN-list JSON object missing both ``fen`` and ``komugiFen`` must
    raise clearly, not silently stringify ``None`` into a bogus FEN."""
    bench = _load_bench_module()
    with pytest.raises(ValueError):
        bench._fens_from_json([{"x": 1}])


def test_f5_rootscan_accept_gates_on_median_ratio_too() -> None:
    """F5: the P2 root-scan accept line must not pass on the ratio of means
    alone -- an unfavorable median ratio must also fail it."""
    bench = _load_bench_module()
    report = {
        "rootscan": {
            "ratio_ligungi_over_legacy": {
                "ratio_of_means": 1.0,
                "median_ratio": 2.0,
                "mean_ratio": 1.0,
                "p95_ratio": 1.0,
            },
        },
    }
    acc = bench.accept_report(report)
    assert acc["p2_rootscan_median_ratio"] == pytest.approx(2.0)
    assert acc["p2_rootscan_accept"] is False
