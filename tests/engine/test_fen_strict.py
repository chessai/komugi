"""validate_fen rejects FENs no game produces, as @komugi-ai/engine's validateFen does.

Ported from packages/engine/test/issue5_rules_fen_{parse,hand,states,marshals}.test.ts
(chessai/komugi#5, engine branch pr-rules-module at 857a20d), error messages
included. validate_fen checks each FEN's own consistency, not that a game can
reach it. It used to accept:

- a tower piece that is not exactly one piece letter (``|fd:D|``, ``|N:|``):
  the check was a substring test, and parse_fen then failed;
- a hand that lists the same piece twice (``D1D1/-``): parse_fen listed it
  twice and board_from_fen generated every drop of it twice;
- a move number below 1 and an empty drafting field;
- a tower taller than the mode allows, a marshal under another piece, a marshal
  on a tower in modes 0-1;
- one side drafting while the other is to move, and a drafting side with an
  empty hand (no legal move, yet not over);
- more than one marshal a side (board and hand), and a marshal in hand while
  its side is not drafting;
- Unicode digits ("²"), which str.isdigit() passes and int() rejects, and a
  move number int() reads but the engine's PY_INT does not ("１"), or one past
  the board's C int (board_from_fen raised OverflowError).
"""

from __future__ import annotations

import gzip
import json
import random
import re
from pathlib import Path
from typing import Any

import pytest

from komugi.engine.cyboard import board_from_fen
from komugi.engine.cymovegen import generate_all_moves
from komugi.engine.fen import (
    MAX_MOVE_NUMBER,
    ADVANCED_POSITION,
    BEGINNER_POSITION,
    INTERMEDIATE_POSITION,
    INTRO_POSITION,
    parse_fen,
    validate_fen,
)

REPO = Path(__file__).resolve().parents[2]
E9 = "9/9/9/9/9/9/9/9/9"
E8 = "9/9/9/9/9/9/9/9"
K = "4m4/9/9/9/9/9/9/9"  # ranks 1-8 with Black's Marshal
PLAY = "4m4/9/9/9/4g4/9/9/4J4/4M4"


def assert_rejected(fen: str, error: str) -> None:
    """validate_fen returns exactly *error*; parse_fen and board_from_fen raise it."""
    assert validate_fen(fen) == {"ok": False, "error": error}, fen
    for parse in (parse_fen, board_from_fen):
        with pytest.raises(ValueError) as info:
            parse(fen)
        assert str(info.value) == f"Invalid FEN: {error}", fen


# --- states no game reaches (issue5_rules_fen_states.test.ts) ----------------

STATES_REJECTED: list[tuple[str, str]] = [
    (f"{K}/4M4 -/- w 3 - -5", "6th field (full move number) is invalid [expected an integer >= 1, received -5]"),
    (f"{K}/4M4 -/- w 3 - 0", "6th field (full move number) is invalid [expected an integer >= 1, received 0]"),
    (f"{K}/4M4 -/- w 3 - 2147483648", "6th field (full move number) is invalid [expected an integer <= 2147483647, received 2147483648]"),
    (
        f"{K}/4M4 -/- w 3 - 99999999999999999999",
        "6th field (full move number) is invalid [expected an integer <= 2147483647, received 99999999999999999999]",
    ),
    (f"{E9} M1/m1 w 3  1", "5th field (drafting availability) is invalid [expected '-', 'w', 'b', or 'wb', received ]"),
    ("4m4/9/9/9/9/9/9/4M4/|D:F:J|8 -/- w 0 - 1", "1st field (piece positions) is invalid [tower of 3 in mode 0] @(9-1)"),
    ("4m4/9/9/9/9/9/9/4M4/|D:F:J|8 -/- w 1 - 1", "1st field (piece positions) is invalid [tower of 3 in mode 1] @(9-1)"),
    ("4m4/9/9/9/9/9/9/4M4/1|D:F:J|7 -/- w 2 - 1", "1st field (piece positions) is invalid [tower of 3 in mode 2] @(9-2)"),
    (f"{K}/|M:D|8 -/- w 3 - 1", "1st field (piece positions) is invalid [marshal under another piece] @(9-1)"),
    (f"{K}/8|M:D:F| -/- w 3 - 1", "1st field (piece positions) is invalid [marshal under another piece] @(9-9)"),
    (f"{K}/|D:M|8 -/- w 0 - 1", "1st field (piece positions) is invalid [marshal on a tower in mode 0] @(9-1)"),
    (f"{K}/|D:M|8 -/- w 1 - 1", "1st field (piece positions) is invalid [marshal on a tower in mode 1] @(9-1)"),
    (f"{E9} -/- b 3 w 1", "5th field (drafting availability) is invalid [only White is drafting, but Black is to move]"),
    (f"{K}/4M4 -/- b 3 w 1", "5th field (drafting availability) is invalid [only White is drafting, but Black is to move]"),
    (f"{E9} M1/m1 w 3 b 1", "5th field (drafting availability) is invalid [only Black is drafting, but White is to move]"),
    (f"{K}/4M4 -/d1 w 3 wb 1", "2nd field (hand pieces) is invalid [White is drafting with an empty hand]"),
    (f"{K}/4M4 D1/- b 3 b 1", "2nd field (hand pieces) is invalid [Black is drafting with an empty hand]"),
    (f"{K}/4M4 D1/d0 b 3 wb 1", "2nd field (hand pieces) is invalid [Black is drafting with an empty hand]"),
]


@pytest.mark.parametrize(("fen", "error"), STATES_REJECTED)
def test_inconsistent_state_is_rejected(fen: str, error: str) -> None:
    assert_rejected(fen, error)


@pytest.mark.parametrize(
    "fen",
    [
        INTRO_POSITION,
        BEGINNER_POSITION,
        INTERMEDIATE_POSITION,
        ADVANCED_POSITION,
        f"{K}/4M4 -/- w 3 - 1",
        f"{K}/4M4 -/- w 3 - +01",
        f"{K}/4M4 -/- w 3 - 1_0",
        f"{K}/4M4 -/- w 3 - 2147483647",  # the largest move number (the board stores a C int)
        "4m4/9/9/9/9/9/9/4M4/|D:F:J|8 -/- w 3 - 1",  # tower of 3 in mode 3
        f"{K}/|D:M|8 -/- w 2 - 1",  # marshal on a tower from mode 2
        f"{K}/|D:F:M|8 -/- w 3 - 1",
        f"{E9} G2/- w 3 w 1",  # only White drafting, White to move (a rules_cases.json.gz case)
        f"{E9} -/m1 b 3 b 1",
        f"{K}/4M4 D1/d1 b 3 wb 1",
        f"{K}/4M4 -/- b 3 - 1",  # nobody drafting: empty hands are fine
    ],
)
def test_consistent_neighbour_stays_valid(fen: str) -> None:
    # The engine's "consistent neighbours" list: strings the rules above must
    # still accept, though not every one is reachable in play.
    assert validate_fen(fen) == {"ok": True}, fen
    board_from_fen(fen)


# --- marshals (issue5_rules_fen_marshals.test.ts) ----------------------------

MARSHALS_REJECTED: list[tuple[str, str]] = [
    ("9/9/9/9/9/9/9/9/3M1M3 -/- w 3 - 1", "1st field (piece positions) is invalid [2 White Marshals]"),
    ("3m1m3/9/9/9/9/9/9/9/4M4 -/- w 3 - 1", "1st field (piece positions) is invalid [2 Black Marshals]"),
    ("4m4/9/9/9/9/9/9/9/|D:M|M7 -/- w 3 - 1", "1st field (piece positions) is invalid [2 White Marshals]"),
    ("4m4/9/9/9/9/9/9/9/4M4 M1/- w 3 wb 1", "2nd field (hand pieces) is invalid [2 White Marshals, counting the hand]"),
    (f"{E9} M2/m1 w 3 wb 1", "2nd field (hand pieces) is invalid [2 White Marshals, counting the hand]"),
    ("4m4/9/9/9/9/9/9/9/4M4 -/m1 b 3 b 1", "2nd field (hand pieces) is invalid [2 Black Marshals, counting the hand]"),
    ("4m4/9/9/9/9/9/9/9/9 M1/- w 3 - 1", "2nd field (hand pieces) is invalid [White Marshal in hand, but White is not drafting]"),
    ("9/9/9/9/9/9/9/9/4M4 D1/m1 w 3 w 1", "2nd field (hand pieces) is invalid [Black Marshal in hand, but Black is not drafting]"),
]


@pytest.mark.parametrize(("fen", "error"), MARSHALS_REJECTED)
def test_extra_marshal_or_marshal_in_hand_outside_the_draft_is_rejected(fen: str, error: str) -> None:
    assert_rejected(fen, error)


@pytest.mark.parametrize(
    "fen",
    [
        "4m4/9/9/9/9/9/9/9/9 -/- w 3 - 1",  # White's Marshal captured
        "9/9/9/9/9/9/9/9/4M4 -/- b 3 - 1",  # Black's Marshal captured
        f"{E9} -/- w 3 - 1",
        f"{E9} M1/m1 w 3 wb 1",
        "9/9/9/9/9/9/9/9/4M4 -/m1 b 3 b 1",  # White done drafting, Black still to place its Marshal
        f"{E9} G2/- w 3 w 1",  # a committed rules fixture case: no Marshal at all
    ],
)
def test_missing_marshal_or_marshal_in_a_drafting_hand_stays_valid(fen: str) -> None:
    assert validate_fen(fen) == {"ok": True}, fen
    board_from_fen(fen)


# --- repeated hand pieces (issue5_rules_fen_hand.test.ts) --------------------

REPEATED = "2nd field (hand pieces) is invalid [repeated piece]"


@pytest.mark.parametrize(
    "fen",
    [
        f"{PLAY} D1D1/- w 3 - 1",
        f"{PLAY} D2N1D1/- w 3 - 1",
        f"{PLAY} -/d1d3 b 3 - 1",
        f"{E9} M1M2/m0 w 3 wb 1",
    ],
)
def test_hand_listing_a_piece_twice_is_rejected(fen: str) -> None:
    assert_rejected(fen, REPEATED)


def test_same_piece_in_both_hands_stays_valid() -> None:
    assert validate_fen(f"{PLAY} D1/d1 w 3 - 1") == {"ok": True}
    assert validate_fen(f"{PLAY} D1N2/n1d4 w 3 - 1") == {"ok": True}


# --- tower pieces (issue5_rules_fen_parse.test.ts) ---------------------------


@pytest.mark.parametrize(
    "fen",
    [
        f"{E8}/|fd:D|8 -/- w 3 - 1",
        f"{E8}/|:|8 -/- w 3 - 1",
        f"{E8}/|M::d|8 -/- w 3 - 1",
        f"{E8}/|M:|8 -/- w 3 - 1",
        f"{E8}/|:M|8 -/- w 3 - 1",
        f"{E8}/|Dd:M|8 -/- w 3 - 1",
    ],
)
def test_tower_piece_must_be_one_letter(fen: str) -> None:
    assert_rejected(fen, "1st field (piece positions) is invalid [invalid piece] @(9-1)")


def test_three_tower_with_marshal_on_top_stays_valid() -> None:
    assert validate_fen(f"{E8}/|d:G:M|8 -/- w 3 - 1") == {"ok": True}


# --- Unicode digits (Python only: str.isdigit() passes them, int() does not) --


def test_unicode_digit_in_placement_is_an_invalid_piece_not_a_crash() -> None:
    assert_rejected(f"{K}/4M²² -/- w 3 - 1", "1st field (piece positions) is invalid [invalid piece] @(9-6)")


def test_unicode_digit_hand_count_is_an_invalid_count() -> None:
    assert_rejected(f"{PLAY} D²/- w 3 - 1", "2nd field (hand pieces) is invalid [invalid count]")


# --- the move number: the engine's PY_INT syntax, capped at a C int ----------


@pytest.mark.parametrize("field", ["\uff11", "\u0661", "1\x85", "1.0", "1e3", "_1", "1__0", ""])
def test_move_number_outside_the_engine_syntax_is_rejected(field: str) -> None:
    assert_rejected(
        f"{K}/4M4 -/- w 3 - {field}",
        f"6th field (full move number) is invalid [expected an integer, received {field}]",
    )


@pytest.mark.parametrize(("field", "value"), [("\ufeff3", 3), ("\u00a03\t", 3), ("+0_1", 1), (str(MAX_MOVE_NUMBER), MAX_MOVE_NUMBER)])
def test_move_number_in_the_engine_syntax_is_accepted(field: str, value: int) -> None:
    fen = f"{K}/4M4 -/- w 3 - {field}"
    assert validate_fen(fen) == {"ok": True}
    assert parse_fen(fen)["moveNumber"] == value
    assert board_from_fen(fen).move_number == value


@pytest.mark.parametrize("field", [str(MAX_MOVE_NUMBER + 1), "9" * 5000])
def test_move_number_past_a_c_int_is_rejected(field: str) -> None:
    assert_rejected(
        f"{K}/4M4 -/- w 3 - {field}",
        f"6th field (full move number) is invalid [expected an integer <= {MAX_MOVE_NUMBER}, received {field}]",
    )


# --- every committed FEN still validates; every move is generated once -------


FEN_RE = re.compile(r"^[0-9a-zA-Z|:/]+ [-0-9a-zA-Z/]+ [wb] [0-3] [-wb]* [-+_0-9]+$")
FIXTURE_DIRS = [
    REPO / "tests",
    REPO / "packages" / "engine" / "test" / "fixtures",
]


def _strings(node: Any) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [s for v in node.values() for s in _strings(v)]
    if isinstance(node, list):
        return [s for v in node for s in _strings(v)]
    return []


def committed_fens() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for root in FIXTURE_DIRS:
        for path in sorted(root.rglob("*.json")) + sorted(root.rglob("*.json.gz")):
            text = gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()
            fens = sorted({s for s in _strings(json.loads(text)) if FEN_RE.match(s)})
            if fens:
                found[str(path.relative_to(REPO))] = fens
    return found


def test_every_committed_fixture_fen_is_still_valid() -> None:
    found = committed_fens()
    # The goldens and the engine's oracle fixtures (about 7900 FENs on 2026-12-01).
    assert "tests/engine/goldens/fen_roundtrip.json" in found
    assert "packages/engine/test/fixtures/ligungi_oracle.json" in found
    assert sum(len(v) for v in found.values()) > 5000
    bad = [(name, fen, validate_fen(fen)) for name, fens in found.items() for fen in fens if not validate_fen(fen)["ok"]]
    assert bad == []


def test_every_move_is_generated_once() -> None:
    fens = committed_fens()["packages/engine/test/fixtures/ligungi_oracle.json"]
    for fen in fens:
        sans = [m["san"] for m in generate_all_moves(board_from_fen(fen))]
        assert len(sans) == len(set(sans)), fen


# --- fuzz: validate_fen accepts exactly what parse_fen / board_from_fen accept --

ALPHABET = "mgijwnrsfdcaktMGIJWNRSFDCAKTxX0123456789|:/- wb+_²"


def _mutate(fen: str, rng: random.Random) -> str:
    s = fen
    for _ in range(1 + rng.randrange(3)):
        at = rng.randrange(len(s) + 1)
        ch = rng.choice(ALPHABET)
        op = rng.random()
        if op < 0.4:
            s = s[:at] + ch + s[at + 1 :]
        elif op < 0.7:
            s = s[:at] + ch + s[at:]
        else:
            s = s[:at] + s[at + 1 :]
    return s


def test_fuzz_validate_fen_agrees_with_parse_fen_and_board_from_fen() -> None:
    seeds = committed_fens()["packages/engine/test/fixtures/ligungi_oracle.json"][::10]
    seeds += [ADVANCED_POSITION, BEGINNER_POSITION, f"{E8}/|d:G:M|8 D1/d1 w 3 - 1"]
    rng = random.Random(5)
    accepted = rejected = 0
    for i in range(20000):
        fen = _mutate(seeds[i % len(seeds)], rng)
        result = validate_fen(fen)  # must return, never raise
        try:
            parse_fen(fen)
            board_from_fen(fen)
            parses = True
        except ValueError as exc:
            parses = False
            assert str(exc) == f"Invalid FEN: {result.get('error')}", fen
        assert parses == result["ok"], fen
        if parses:
            accepted += 1
        else:
            rejected += 1
    assert accepted > 1000 and rejected > 1000, (accepted, rejected)
