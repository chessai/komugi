"""KOM-1355 Unit 2a: ``cymovegen.generate_checking_moves`` (design section 9).

No test here sets ``GUNGI_MODE``; every position is built with
``board_from_fen`` (``komugi.engine.game`` reads that variable at import
time, which this module never triggers).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from komugi.engine import cyengine, cymovegen
from komugi.engine.cyboard import Board, board_from_fen

# The public tree keeps this corpus (same bytes) beside the TS fixtures.
_FIXTURES = Path(__file__).resolve().parents[2] / "packages" / "engine" / "test" / "fixtures"
_CORPUS_PATH = _FIXTURES / "kom1355_checking_corpus.jsonl"


def _load_corpus_fens() -> list[str]:
    fens: list[str] = []
    with _CORPUS_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            fens.append(json.loads(line)["fen"])
    return fens


def _after(b: Board, m: dict[str, Any]) -> Board:
    c = b.copy()
    cyengine.apply_move(c, m)
    return c


def _filter_oracle(b: Board, rules: int) -> list[dict[str, Any]]:
    opp = 1 - int(b.turn)
    return [
        m
        for m in cymovegen.generate_all_moves(b, rules)
        if cymovegen.in_check_rules(_after(b, m), opp, rules)
    ]


_CORPUS_FENS = _load_corpus_fens()


def test_matches_filter_oracle_corpus() -> None:
    assert len(_CORPUS_FENS) >= 2000
    for fen in _CORPUS_FENS:
        b = board_from_fen(fen)
        for rules in (0, 1):
            got = cymovegen.generate_checking_moves(b, rules)
            want = _filter_oracle(b, rules)
            assert got == want, (fen, rules)


_DISCOVERED_FEN = "4m4/9/4I4/9/4G4/9/9/9/8M -/- w 3 - 40"
_DISCOVERED_SAN = [
    "中(3-5-1)(2-6-1)",
    "中(3-5-1)(1-7-1)",
    "中(3-5-1)(2-5-1)",
    "中(3-5-1)(2-4-1)",
    "中(3-5-1)(1-3-1)",
    "中(3-5-1)(3-6-1)",
    "中(3-5-1)(3-4-1)",
    "中(3-5-1)(4-6-1)",
    "中(3-5-1)(5-7-1)",
    "中(3-5-1)(6-8-1)",
    "中(3-5-1)(7-9-1)",
    "中(3-5-1)(4-4-1)",
    "中(3-5-1)(5-3-1)",
    "中(3-5-1)(6-2-1)",
    "中(3-5-1)(7-1-1)",
    "大(5-5-1)(3-5-2)付",
]

_UNCOVERED_FEN = "4m4/9/4|G:T|4/9/9/9/9/9/8M -/- w 3 - 40"
_UNCOVERED_SAN = [
    "謀(3-5-2)(2-6-1)",
    "謀(3-5-2)(1-7-1)",
    "謀(3-5-2)(2-4-1)",
    "謀(3-5-2)(1-3-1)",
    "謀(3-5-2)(4-5-1)",
    "謀(3-5-2)(5-5-1)",
]


def test_discovered_check() -> None:
    b = board_from_fen(_DISCOVERED_FEN)
    moves = cymovegen.generate_checking_moves(b, 1)
    assert len(moves) == 16
    assert [m["san"] for m in moves] == _DISCOVERED_SAN


def test_uncovered_check() -> None:
    b = board_from_fen(_UNCOVERED_FEN)
    moves = cymovegen.generate_checking_moves(b, 1)
    assert len(moves) == 6
    assert [m["san"] for m in moves] == _UNCOVERED_SAN


def test_profile_divergent_in_check() -> None:
    b = board_from_fen("9/2m6/2|d:d:d|6/9/4|D:A|4/9/9/9/8M -/- w 3 - 40")
    assert [m["san"] for m in cymovegen.generate_checking_moves(b, 0)] == [
        "帥(9-1-1)(8-2-1)", "帥(9-1-1)(8-1-1)", "帥(9-1-1)(9-2-1)"]
    assert [m["san"] for m in cymovegen.generate_checking_moves(b, 1)] == []


def test_arata_betrayal_checking_drop() -> None:
    b = board_from_fen("|g:m|d1k4|t:s|/1|j:A|d1swfrw/1d6i/3F3d1/5N3/9/RINS3W1/2DA3MF/1C1|R:G|S1DJD J1W1N1D1K1T1/j1n3r1f1c1a2 w 3 - 27")
    for rules in (0, 1):
        moves = cymovegen.generate_checking_moves(b, rules)
        assert [m["san"] for m in moves] == ["弓(2-8-2)(3-8-2)付", "新小(2-8-3)付", "新侍(2-8-3)付", "新槍(2-8-3)付", "新謀(2-8-3)付", "新謀(2-8-3)返小"]
        betray = [m for m in moves if m["san"] == "新謀(2-8-3)返小"]
        assert len(betray) == 1 and betray[0]["move_type"] == 4 and betray[0]["captured"] == [(3, 1)]


_REALISTIC_PATH = _FIXTURES / "kom1355_realistic.json"


def _s5p50_children() -> list[Board]:
    """s5p50's 250 rule-1 children (kom1355_realistic.json)."""
    real = json.loads(_REALISTIC_PATH.read_text(encoding="utf-8"))
    root = board_from_fen(real["s5p50"])

    children: list[Board] = []
    for m in cymovegen.generate_all_moves(root, 1):
        c = root.copy()
        cyengine.apply_move(c, m)
        children.append(c)
    return children


def test_s5p50_children_match_oracle() -> None:
    """KOM-1456 review 6: the identity half of the perf test, which CI's
    KOMUGI_SKIP_TIMING=1 would otherwise deselect with the ratio."""
    children = _s5p50_children()
    assert len(children) == 250
    for b in children:
        assert cymovegen.generate_checking_moves(b, 1) == _filter_oracle(b, 1)


@pytest.mark.timing_sensitive  # a wall-time ratio of two runs (pyproject.toml)
def test_perf_ratio_children() -> None:
    children = _s5p50_children()
    assert len(children) == 250

    fast_times: list[float] = []
    oracle_times: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        for b in children:
            cymovegen.generate_checking_moves(b, 1)
        fast_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        for b in children:
            _filter_oracle(b, 1)
        oracle_times.append(time.perf_counter() - t0)

    fast_s = min(fast_times)
    oracle_s = min(oracle_times)
    ratio = oracle_s / fast_s
    print(
        f"perf_ratio_children: {ratio:.2f}x "
        f"(oracle {oracle_s * 1000:.1f} ms, fast {fast_s * 1000:.1f} ms)"
    )
    assert ratio >= 4.0


_JUMPER_W_FEN = "9/9/4m4/4S4/4|S:S|4/4C4/9/9/8M -/- w 3 - 40"
_JUMPER_W_SAN = [
    "忍(5-5-2)(4-6-1)", "忍(5-5-2)(3-7-1)", "忍(5-5-2)(2-8-1)",
    "忍(5-5-2)(4-4-1)", "忍(5-5-2)(3-3-1)", "忍(5-5-2)(2-2-1)",
    "忍(5-5-2)(6-6-1)", "忍(5-5-2)(7-7-1)", "忍(5-5-2)(8-8-1)",
    "忍(5-5-2)(6-4-1)", "忍(5-5-2)(7-3-1)", "忍(5-5-2)(8-2-1)",
]
_JUMPER_B_FEN = "m8/9/9/4c4/4|s:s|4/4s4/4M4/9/9 -/- b 3 - 40"
_JUMPER_B_SAN = [
    "忍(5-5-2)(6-4-1)", "忍(5-5-2)(7-3-1)", "忍(5-5-2)(8-2-1)",
    "忍(5-5-2)(6-6-1)", "忍(5-5-2)(7-7-1)", "忍(5-5-2)(8-8-1)",
    "忍(5-5-2)(4-4-1)", "忍(5-5-2)(3-3-1)", "忍(5-5-2)(2-2-1)",
    "忍(5-5-2)(4-6-1)", "忍(5-5-2)(3-7-1)", "忍(5-5-2)(2-8-1)",
]
_ARCHER_W_FEN = "9/9/4m4/4|S:S|4/5A3/9/9/9/8M -/- w 3 - 40"
_ARCHER_W_SAN = [
    "忍(4-5-2)(3-6-1)", "忍(4-5-2)(2-7-1)", "忍(4-5-2)(1-8-1)",
    "忍(4-5-2)(3-4-1)", "忍(4-5-2)(2-3-1)", "忍(4-5-2)(1-2-1)",
    "忍(4-5-2)(5-6-1)", "忍(4-5-2)(6-7-1)", "忍(4-5-2)(7-8-1)",
]
_ARCHER_B_FEN = "m8/9/9/9/3a5/4|s:s|4/4M4/9/9 -/- b 3 - 40"
_ARCHER_B_SAN = [
    "忍(6-5-2)(7-4-1)", "忍(6-5-2)(8-3-1)", "忍(6-5-2)(9-2-1)",
    "忍(6-5-2)(7-6-1)", "忍(6-5-2)(8-7-1)", "忍(6-5-2)(9-8-1)",
    "忍(6-5-2)(5-4-1)", "忍(6-5-2)(4-3-1)", "忍(6-5-2)(3-2-1)",
]


def test_jumper_blocker_discovered_check() -> None:
    for fen, want in ((_JUMPER_W_FEN, _JUMPER_W_SAN), (_JUMPER_B_FEN, _JUMPER_B_SAN)):
        for rules in (0, 1, 2):
            b = board_from_fen(fen)
            moves = cymovegen.generate_checking_moves(b, rules)
            assert [str(m["san"]) for m in moves] == want, (fen, rules)
            b2 = board_from_fen(fen)
            assert moves == _filter_oracle(b2, rules), (fen, rules)


def test_archer_wing_discovered_check() -> None:
    for fen, want in ((_ARCHER_W_FEN, _ARCHER_W_SAN), (_ARCHER_B_FEN, _ARCHER_B_SAN)):
        for rules in (0, 1, 2):
            b = board_from_fen(fen)
            moves = cymovegen.generate_checking_moves(b, rules)
            assert [str(m["san"]) for m in moves] == want, (fen, rules)
            b2 = board_from_fen(fen)
            assert moves == _filter_oracle(b2, rules), (fen, rules)


_RULES_0_LEN20_FENS = [
    "9/9/9/9/4|m:G|4/9/9/9/8M -/- w 3 - 40",
    "9/9/9/9/4|m:G|4/9/9/m8/8M -/- w 3 - 40",
    "9/9/9/9/4|M:g|4/9/9/M8/9 -/- b 3 - 40",
]

_RULES_2_RAISE_FENS = [
    "9/9/9/9/4|m:G|4/9/9/9/8M -/- w 3 - 40",
    "9/9/4m4/9/9/9/9/D8/M7M -/- w 3 - 40",
    "m8/9/4m4/9/9/9/9/D8/8M -/- w 3 - 40",
    "9/9/4m4/9/9/9/9/D8/9 M1/- w 3 - 40",
    "9/9/9/9/9/9/9/D8/8M -/m1 w 3 - 40",
    "9/9/4m4/9/9/9/9/D8/8M -/m1 w 3 - 40",
]

_RULES_1_AND_2_RAISE_FENS = [
    "m8/9/9/9/9/9/9/9/|M:F|8 D1/d1 w 3 wb 5",
    "9/9/m8/9/9/9/9/9/9 M1D1/d1 b 3 b 5",
]


@pytest.mark.usefixtures("unvalidated_fens")  # inconsistent positions (conftest.py)
def test_p0_invalid_and_draft_fall_back_to_oracle() -> None:
    for fen in _RULES_0_LEN20_FENS:
        b = board_from_fen(fen)
        got = cymovegen.generate_checking_moves(b, 0)
        b2 = board_from_fen(fen)
        want = _filter_oracle(b2, 0)
        assert got == want, fen
        assert len(got) == 20, fen

    for fen in _RULES_2_RAISE_FENS:
        b = board_from_fen(fen)
        with pytest.raises(ValueError):
            cymovegen.generate_checking_moves(b, 2)
        b2 = board_from_fen(fen)
        with pytest.raises(ValueError):
            _filter_oracle(b2, 2)

    for fen in _RULES_1_AND_2_RAISE_FENS:
        for rules in (1, 2):
            b = board_from_fen(fen)
            with pytest.raises(ValueError):
                cymovegen.generate_checking_moves(b, rules)
            b2 = board_from_fen(fen)
            with pytest.raises(ValueError):
                _filter_oracle(b2, rules)
