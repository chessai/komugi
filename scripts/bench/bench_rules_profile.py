#!/usr/bin/env python3
"""KOM-1132 (U7): LEGACY vs LIGUNGI legality/terminal cost bench.

docs/design/training-rules-ligungi.md section 6.10, run by the owner for the
section 7.1 restart gates:

* **P1** (``positions`` mode): per position, best-of-``--repeats`` timings of
  ``Game(LEGACY/LIGUNGI).valid_moves``, ``win_state`` for both profiles,
  ``fill_legal_mask`` at rules 0/1/2, ``has_legal_move`` (rules 0 and 1) and
  the NAIVE filter (slow attack path). It also asserts the rules=1 mask equals
  the naive filter's legal set on every position (CORRECTNESS: 0 mismatches)
  and reports the per-position EXACT(full) decision-path count (review F13)
  from ``cymovegen._debug_context`` together with that position's rules=1
  fill time.
* **P2** (``playout`` mode): seeded random playouts per profile; per ply the
  engine runs ``valid_moves + win_state + clone + play_action``. Reports engine
  microseconds per ply for each profile and the LIGUNGI/LEGACY ratio.
* **root-scan** (``rootscan`` mode, review F8): the ``root_win_v1`` pattern --
  for every legal child of each position, ``clone + play_action +
  win_state().any()`` (is_terminal). Timed per position, per profile, over
  that profile's own legal set.

Every timing is in microseconds. A timing is the MINIMUM over ``--repeats``
repeats of the mean over ``--number`` back-to-back calls. Summaries carry
``mean``/``median``/``p95`` over positions; ratios carry the ratio of means
and the median of per-position ratios (the two numbers the KOM-1118 ACCEPT
literal is written in).

The naive filter (design 4.3) shares no attack code with cymovegen: it plays
every ``generate_all_moves(b, RULES_LIGUNGI_PSEUDO)`` move on a copy with
``cyengine.apply_move`` and rejects it iff the slow, list-based
``cyengine.in_check(copy, mover, RULES_LIGUNGI_PSEUDO)`` says the mover's
marshal is attacked -- except a move capturing the opponent's marshal, which
is always legal.

Input positions are FENs: ``--input`` takes ``.json`` files (a list of FEN
strings, a list of ``{"fen": ...}`` objects, or an object holding such a list
under ``fens``/``rows``/``positions``) or ``.npz`` files (a ``fens`` array,
else the first array). With no ``--input`` the golden corpora are used
(``--golden``). Draft-phase positions are dropped (rule (1) does not apply in
the draft, and P1 is a play-phase census); FEN-only states the LIGUNGI engine
refuses (buried/duplicate/in-hand marshal) are dropped and counted.

Usage (section 7.1 P1/P2; one process, ``nice -n 19``)::

    python scripts/bench/bench_rules_profile.py --input p1_fens.json \\
        --modes positions,rootscan --out p1.json
    python scripts/bench/bench_rules_profile.py --modes playout \\
        --games 200 --seed 1132 --out p2.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from komugi.engine import cyengine, cymovegen
from komugi.engine.action_encoding import encode_cython_move
from komugi.engine.cyboard import Board, board_from_fen
from komugi.engine.game import _MODE_FENS, TERMINATION_TURN_CAP, Game
from komugi.engine.rules import RulesProfile

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDENS_DIR = REPO_ROOT / "tests" / "engine" / "goldens"
GOLDEN_CHOICES = ("rules_c_sample", "ligungi_oracle", "both")
MODES = ("positions", "playout", "rootscan")

RULES_LEGACY = cymovegen.RULES_LEGACY
RULES_LIGUNGI = cymovegen.RULES_LIGUNGI
RULES_LIGUNGI_PSEUDO = cymovegen.RULES_LIGUNGI_PSEUDO
ACTION_SIZE = cymovegen.ACTION_SIZE
MARSHAL_TI = 0

#: The per-position timing metrics of ``positions`` mode, in output order.
POSITION_METRICS = (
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
)

#: ``name -> (numerator, denominator)`` per-position ratios of ``positions``.
POSITION_RATIOS = {
    "valid_moves_ligungi_over_legacy": ("valid_moves_ligungi", "valid_moves_legacy"),
    "win_state_ligungi_over_legacy": ("win_state_ligungi", "win_state_legacy"),
    "fill_rules1_over_rules2": ("fill_rules1", "fill_rules2"),
    "fill_rules1_over_rules0": ("fill_rules1", "fill_rules0"),
    "has_legal_move_rules1_over_rules0": (
        "has_legal_move_rules1", "has_legal_move_rules0",
    ),
    "naive_filter_over_fill_rules1": ("naive_filter", "fill_rules1"),
}

#: The section 7.1 thresholds the report evaluates (it reports, never gates).
P1_ACCEPT_RATIO = 1.5
P2_ACCEPT_RATIO = 1.05


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _fens_from_json(obj: Any) -> list[str]:
    if isinstance(obj, dict):
        for key in ("fens", "rows", "positions"):
            if key in obj:
                return _fens_from_json(obj[key])
        raise ValueError("JSON object has no fens/rows/positions list")
    if not isinstance(obj, list):
        raise ValueError(f"expected a JSON list of FENs, got {type(obj).__name__}")
    fens: list[str] = []
    for item in obj:
        if isinstance(item, str):
            fens.append(item)
        elif isinstance(item, dict):
            fen = item.get("fen", item.get("komugiFen"))
            if fen is None:
                raise ValueError(
                    f"FEN entry has neither 'fen' nor 'komugiFen': {item!r}"
                )
            fens.append(str(fen))
        else:
            raise ValueError(f"unsupported FEN entry {item!r}")
    return fens


def load_fens(path: Path) -> list[str]:
    """Return the FENs stored in a ``.json`` or ``.npz`` file."""
    if path.suffix == ".json":
        return _fens_from_json(json.loads(path.read_text(encoding="utf-8")))
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            key = "fens" if "fens" in data.files else data.files[0]
            return [str(f) for f in data[key].tolist()]
    raise ValueError(f"{path}: expected a .json or .npz FEN file")


def golden_fens(which: str) -> list[str]:
    """Return the FENs of the golden corpora named by *which*."""
    fens: list[str] = []
    if which in ("rules_c_sample", "both"):
        sample = json.loads((GOLDENS_DIR / "rules_c_sample.json").read_text("utf-8"))
        fens.extend(str(row["fen"]) for row in sample["rows"])
    if which in ("ligungi_oracle", "both"):
        oracle = json.loads((GOLDENS_DIR / "ligungi_oracle.json").read_text("utf-8"))
        fens.extend(str(r["komugiFen"]) for r in oracle["records"])
    return fens


def _is_draft(b: Board) -> bool:
    return bool(b.draft_w != 0 or b.draft_b != 0)


def select_positions(
    fens: Sequence[str], limit: int | None
) -> tuple[list[str], dict[str, int]]:
    """Keep the play-phase FENs the LIGUNGI engine accepts, up to *limit*.

    Returns ``(kept, dropped_counts)``.
    """
    kept: list[str] = []
    dropped = {"draft": 0, "ligungi_refused": 0}
    mask = np.zeros(ACTION_SIZE, dtype=np.uint8)
    for fen in fens:
        if limit is not None and len(kept) >= limit:
            break
        b = board_from_fen(fen)
        if _is_draft(b):
            dropped["draft"] += 1
            continue
        try:
            mask.fill(0)
            cymovegen.fill_legal_mask(b, mask, RULES_LIGUNGI)
            Game(b.copy(), rules=RulesProfile.LIGUNGI).win_state()
        except ValueError:
            dropped["ligungi_refused"] += 1
            continue
        kept.append(fen)
    return kept, dropped


# ---------------------------------------------------------------------------
# Timing + summaries
# ---------------------------------------------------------------------------


def best_of_us(fn: Callable[[], object], repeats: int, number: int) -> float:
    """Min over *repeats* of the mean time of *number* calls, in us."""
    best = math.inf
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        for _ in range(number):
            fn()
        elapsed = (time.perf_counter_ns() - t0) / 1000.0 / number
        best = min(best, elapsed)
    return best


def summarize(values: Sequence[float]) -> dict[str, float]:
    """``mean``/``median``/``p95``/``min``/``max`` of *values* (non-empty)."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def ratio_summary(num: Sequence[float], den: Sequence[float]) -> dict[str, float]:
    """Ratio of means plus the median/mean/p95 of per-position ratios."""
    per = [n / d for n, d in zip(num, den) if d > 0]
    return {
        "ratio_of_means": float(statistics.fmean(num) / statistics.fmean(den)),
        "median_ratio": float(statistics.median(per)),
        "mean_ratio": float(statistics.fmean(per)),
        "p95_ratio": float(np.percentile(per, 95)),
    }


# ---------------------------------------------------------------------------
# The naive filter (design 4.3, slow attack path)
# ---------------------------------------------------------------------------


def naive_filtered_ids(b: Board) -> set[int]:
    """The rule-(1) legal set by brute force over the slow attack oracle."""
    out: set[int] = set()
    for m in cymovegen.generate_all_moves(b, RULES_LIGUNGI_PSEUDO):
        captured = m["captured"] or ()
        if any(cap[0] == MARSHAL_TI for cap in captured):
            out.add(encode_cython_move(m))
            continue
        bp = b.copy()
        cyengine.apply_move(bp, m)
        if not cyengine.in_check(bp, m["color"], RULES_LIGUNGI_PSEUDO):
            out.add(encode_cython_move(m))
    return out


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def bench_positions(fens: Sequence[str], repeats: int, number: int) -> dict[str, Any]:
    """P1: per-position timings, EXACT(full) counts, mask == naive."""
    series: dict[str, list[float]] = {name: [] for name in POSITION_METRICS}
    per_position: list[dict[str, Any]] = []
    mismatches: list[str] = []
    exact_full_counts: list[int] = []
    mask = np.zeros(ACTION_SIZE, dtype=np.uint8)

    for fen in fens:
        b = board_from_fen(fen)
        g_legacy = Game(b.copy(), rules=RulesProfile.LEGACY)
        g_ligungi = Game(b.copy(), rules=RulesProfile.LIGUNGI)

        def fill(rules: int) -> None:
            mask.fill(0)
            cymovegen.fill_legal_mask(b, mask, rules)

        fns: dict[str, Callable[[], object]] = {
            "valid_moves_legacy": g_legacy.valid_moves,
            "valid_moves_ligungi": g_ligungi.valid_moves,
            "win_state_legacy": g_legacy.win_state,
            "win_state_ligungi": g_ligungi.win_state,
            "fill_rules0": lambda: fill(RULES_LEGACY),
            "fill_rules1": lambda: fill(RULES_LIGUNGI),
            "fill_rules2": lambda: fill(RULES_LIGUNGI_PSEUDO),
            "has_legal_move_rules0": lambda: cymovegen.has_legal_move(b, RULES_LEGACY),
            "has_legal_move_rules1": lambda: cymovegen.has_legal_move(b, RULES_LIGUNGI),
            "naive_filter": lambda: naive_filtered_ids(b),
            "debug_context": lambda: cymovegen._debug_context(b),
        }
        row: dict[str, Any] = {"fen": fen}
        for name in POSITION_METRICS:
            us = best_of_us(fns[name], repeats, number)
            series[name].append(us)
            row[f"{name}_us"] = us

        fill(RULES_LIGUNGI)
        mask_ids = set(np.flatnonzero(mask).tolist())
        naive_ids = naive_filtered_ids(b)
        row["n_legal_ligungi"] = len(mask_ids)
        row["mask_matches_naive"] = mask_ids == naive_ids
        if mask_ids != naive_ids:
            mismatches.append(fen)
        counters = cymovegen._debug_context(b)[3]
        row["exact_full"] = int(counters["exact_full"])
        exact_full_counts.append(row["exact_full"])
        per_position.append(row)

    with_exact = [r for r in per_position if r["exact_full"] > 0]
    return {
        "n_positions": len(per_position),
        "repeats": repeats,
        "number": number,
        "timings_us": {name: summarize(series[name]) for name in POSITION_METRICS},
        "ratios": {
            name: ratio_summary(series[num], series[den])
            for name, (num, den) in POSITION_RATIOS.items()
        },
        "mask_mismatches": len(mismatches),
        "mismatch_fens": mismatches,
        "exact_full": {
            "total": int(sum(exact_full_counts)),
            "positions_with_exact_full": len(with_exact),
            "per_position": summarize([float(c) for c in exact_full_counts]),
            # Review F13: what the positions that hit EXACT(full) cost under
            # the filter (0.0 when none did).
            "fill_rules1_us_mean_with_exact_full": (
                float(statistics.fmean(r["fill_rules1_us"] for r in with_exact))
                if with_exact else 0.0
            ),
        },
        "per_position": per_position,
    }


def _play_one_game(
    profile: RulesProfile, start_fen: str, seed: int, max_plies: int | None
) -> tuple[int, int, float, str]:
    """One seeded random playout.

    Returns ``(plies, draft_plies, engine_us, outcome)``. ``outcome`` is one
    of ``win``/``draw``/``no_moves``/``turn_cap``/``ply_cap``: review F3 --
    the engine's own turn cap (``Game.max_turns()``) is an env invention
    (rules-audit F6), not a rules draw, so it is reported distinctly from a
    genuine ``draw`` (repetition/insufficient material/stalemate) rather than
    folded into it. ``ply_cap`` means only ``--max-plies`` stopped the game.
    ``draft_plies`` is the prefix of *plies* played while either side still
    held drafting rights (``Game.in_draft``), since draft and play-phase
    plies draw from different position populations and should not be blended
    silently into one ``us/ply`` figure.
    """
    rng = random.Random(seed)
    g = Game(board_from_fen(start_fen), rules=profile)
    plies = 0
    draft_plies = 0
    engine_ns = 0
    outcome = "ply_cap"
    while max_plies is None or plies < max_plies:
        t0 = time.perf_counter_ns()
        ws = g.win_state()
        mask = g.valid_moves()
        engine_ns += time.perf_counter_ns() - t0
        if ws[2]:
            outcome = "turn_cap" if g.termination_reason() == TERMINATION_TURN_CAP else "draw"
            break
        if ws[0] or ws[1]:
            outcome = "win"
            break
        legal = np.flatnonzero(mask)
        if legal.size == 0:
            outcome = "no_moves"
            break
        if g.in_draft(0) or g.in_draft(1):
            draft_plies += 1
        action = int(legal[rng.randrange(legal.size)])
        t0 = time.perf_counter_ns()
        child = g.clone()
        child.play_action(action)
        engine_ns += time.perf_counter_ns() - t0
        g = child
        plies += 1
    return plies, draft_plies, engine_ns / 1000.0, outcome


def bench_playout(
    games: int, seed: int, start_mode: str, max_plies: int | None
) -> dict[str, Any]:
    """P2: engine us per ply of seeded random playouts, per profile.

    Review F2: games alternate LEGACY/LIGUNGI by game index rather than
    running one profile's whole batch before the other's, so load drift over
    the run cannot bias the two profiles differently. ``schedule`` records
    the executed ``[profile, game_index]`` order so that is checkable without
    timing.
    """
    start_fen = _MODE_FENS[start_mode]
    out: dict[str, Any] = {
        "games": games, "seed": seed, "start_mode": start_mode,
        "max_plies": max_plies,
    }
    profiles = (RulesProfile.LEGACY, RulesProfile.LIGUNGI)
    totals: dict[str, dict[str, Any]] = {
        p.value: {
            "plies": 0,
            "draft_plies": 0,
            "us": 0.0,
            "lengths": [],
            "outcomes": {
                "win": 0, "draw": 0, "no_moves": 0, "turn_cap": 0, "ply_cap": 0,
            },
        }
        for p in profiles
    }
    schedule: list[list[Any]] = []
    for i in range(games):
        for profile in profiles:
            schedule.append([profile.value, i])
            plies, draft_plies, us, outcome = _play_one_game(
                profile, start_fen, seed + i, max_plies
            )
            t = totals[profile.value]
            t["plies"] += plies
            t["draft_plies"] += draft_plies
            t["us"] += us
            t["lengths"].append(float(plies))
            t["outcomes"][outcome] += 1
    per_ply: dict[str, float] = {}
    for profile in profiles:
        t = totals[profile.value]
        per_ply[profile.value] = t["us"] / max(t["plies"], 1)
        out[profile.value] = {
            "plies": t["plies"],
            "draft_plies": t["draft_plies"],
            "play_plies": t["plies"] - t["draft_plies"],
            "engine_us_total": t["us"],
            "engine_us_per_ply": per_ply[profile.value],
            "game_length": summarize(t["lengths"]),
            "outcomes": t["outcomes"],
        }
    out["engine_us_per_ply_ratio_ligungi_over_legacy"] = (
        per_ply["ligungi"] / per_ply["legacy"]
    )
    out["schedule"] = schedule
    return out


def _root_scan(g: Game, legal: Sequence[int]) -> None:
    for action in legal:
        child = g.clone()
        child.play_action(action)
        child.win_state().any()


def bench_rootscan(fens: Sequence[str], repeats: int, number: int) -> dict[str, Any]:
    """Review F8: clone + play + is_terminal over every legal child."""
    series: dict[str, list[float]] = {"legacy": [], "ligungi": []}
    children: dict[str, list[float]] = {"legacy": [], "ligungi": []}
    for fen in fens:
        for profile in (RulesProfile.LEGACY, RulesProfile.LIGUNGI):
            g = Game(board_from_fen(fen), rules=profile)
            legal = [int(a) for a in np.flatnonzero(g.valid_moves())]
            us = best_of_us(lambda: _root_scan(g, legal), repeats, number)
            series[profile.value].append(us)
            children[profile.value].append(float(len(legal)))
    return {
        "n_positions": len(fens),
        "timings_us": {k: summarize(v) for k, v in series.items()},
        "children": {k: summarize(v) for k, v in children.items()},
        "ratio_ligungi_over_legacy": ratio_summary(series["ligungi"], series["legacy"]),
    }


def accept_report(report: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the section 7.1 P1/P2 lines on whatever modes ran."""
    acc: dict[str, Any] = {}
    pos = report.get("positions")
    if pos is not None:
        vm = pos["ratios"]["valid_moves_ligungi_over_legacy"]
        fill = pos["ratios"]["fill_rules1_over_rules2"]
        acc["p1_valid_moves_ratio_of_means"] = vm["ratio_of_means"]
        acc["p1_valid_moves_median_ratio"] = vm["median_ratio"]
        acc["p1_accept"] = bool(
            vm["ratio_of_means"] <= P1_ACCEPT_RATIO
            and vm["median_ratio"] <= P1_ACCEPT_RATIO
        )
        acc["p1_fill_rules1_over_rules2_ratio_of_means"] = fill["ratio_of_means"]
        acc["p1_fill_within_target"] = bool(fill["ratio_of_means"] <= P1_ACCEPT_RATIO)
        acc["p1_correctness"] = pos["mask_mismatches"] == 0
    play = report.get("playout")
    if play is not None:
        ratio = play["engine_us_per_ply_ratio_ligungi_over_legacy"]
        acc["p2_playout_ratio"] = ratio
        acc["p2_playout_accept"] = bool(ratio <= P2_ACCEPT_RATIO)
    scan = report.get("rootscan")
    if scan is not None:
        scan_ratio = scan["ratio_ligungi_over_legacy"]
        ratio = scan_ratio["ratio_of_means"]
        median_ratio = scan_ratio["median_ratio"]
        acc["p2_rootscan_ratio"] = ratio
        acc["p2_rootscan_median_ratio"] = median_ratio
        # Review F5: the ratio of means alone hid an unfavorable median.
        acc["p2_rootscan_accept"] = bool(
            ratio <= P2_ACCEPT_RATIO and median_ratio <= P2_ACCEPT_RATIO
        )
    return acc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_modes(text: str) -> list[str]:
    modes = [m.strip() for m in text.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad or not modes:
        raise argparse.ArgumentTypeError(f"modes must be a subset of {MODES}, got {text!r}")
    return modes


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", type=Path, action="append", default=[],
                   help="FEN file (.json/.npz); repeatable. Default: the goldens.")
    p.add_argument("--golden", choices=GOLDEN_CHOICES, default="rules_c_sample",
                   help="golden corpus used when no --input is given")
    p.add_argument("--limit", type=int, default=None,
                   help="benchmark at most this many (kept) positions")
    p.add_argument("--modes", type=_parse_modes, default=list(MODES),
                   help=f"comma-separated subset of {','.join(MODES)}")
    p.add_argument("--repeats", type=int, default=3, help="best-of repeats")
    p.add_argument("--number", type=int, default=1, help="calls per repeat")
    p.add_argument("--games", type=int, default=200, help="playouts per profile")
    p.add_argument("--seed", type=int, default=1132, help="playout base seed")
    p.add_argument("--start-mode", choices=sorted(_MODE_FENS), default="advanced")
    p.add_argument("--max-plies", type=int, default=None,
                   help="per-playout ply cap (default: the game's own cap)")
    p.add_argument("--out", type=Path, default=None, help="JSON report path")
    return p


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run the requested modes; return the JSON-ready report."""
    report: dict[str, Any] = {"modes": list(args.modes)}
    if "positions" in args.modes or "rootscan" in args.modes:
        if args.input:
            raw = [fen for path in args.input for fen in load_fens(path)]
            source = [str(p) for p in args.input]
        else:
            raw = golden_fens(args.golden)
            source = [f"golden:{args.golden}"]
        fens, dropped = select_positions(raw, args.limit)
        if not fens:
            raise SystemExit("no benchmarkable play-phase positions in the input")
        report["input"] = {"source": source, "n_read": len(raw),
                           "n_positions": len(fens), "dropped": dropped}
        if "positions" in args.modes:
            report["positions"] = bench_positions(fens, args.repeats, args.number)
        if "rootscan" in args.modes:
            report["rootscan"] = bench_rootscan(fens, args.repeats, args.number)
    if "playout" in args.modes:
        report["playout"] = bench_playout(
            args.games, args.seed, args.start_mode, args.max_plies
        )
    report["accept"] = accept_report(report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run(args)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    summary = {"accept": report["accept"]}
    if "positions" in report:
        summary["mask_mismatches"] = report["positions"]["mask_mismatches"]
    print(json.dumps(summary, indent=2, sort_keys=True))
    if "positions" in report and report["positions"]["mask_mismatches"]:
        print("FAIL: LIGUNGI mask != naive filter on "
              f"{report['positions']['mask_mismatches']} position(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
