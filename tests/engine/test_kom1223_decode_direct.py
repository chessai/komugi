"""KOM-1223 unit 2a-i: differential test of decode_cython_action_direct.

Design docs/design/kom1223-selfplay-perf.md section 5a (review F8) and the
addendum (N1): for every action id in [0, A) at every corpus position, the
direct decoder returns exactly the record the oracle returns (same keys,
values and value types) or raises ValueError where the oracle raises.  The
oracle is one ``generate_all_moves(board, rules)`` call per position mapped
through ``encode_cython_move`` -- equivalent to ``decode_cython_action``
under the encoding's injectivity, which the oracle asserts.  A second test
compares against ``decode_cython_action`` itself on every legal id plus 200
deterministic illegal ids per position.

The corpus is built from fixed seeds (seeded random playouts from the three
self-play start positions, under both rules profiles) and asserts its own
coverage: route, capture, stacking, drop, betrayal and arata-betrayal moves,
draft and post-draft positions, a LIGUNGI play-phase position where the
rule-(1) self-check filter removes a pseudo-legal move, and a position where
the betrayal qualifying mask refuses a conversion (what lets
kom1223_validator_mutant.py's mutant turn this file red).

Intro and Beginner start post-draft (their FENs carry no draft flags), so
their positions are all play-phase; the draft positions come from Advanced.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from komugi.engine import cyengine
from komugi.engine.action_encoding import (
    ACTION_SIZE,
    decode_cython_action,
    decode_cython_action_direct,
    encode_cython_move,
)
from komugi.engine.cyboard import Board, board_from_fen
from komugi.engine.cymovegen import generate_all_moves, validate_single_move
from komugi.engine.fen import ADVANCED_POSITION, BEGINNER_POSITION, INTRO_POSITION


import komugi.engine.fen as _fen_module
from komugi.engine.cyboard import board_from_fen as _checked_board_from_fen


def _board_from_fen_unchecked(fen: str) -> Board:
    """Parse `fen` with the consistency half of ``validate_fen`` switched off.

    The public ``parse_fen`` refuses inconsistent states (two Marshals, a
    Marshal under another piece, a Marshal in hand after the draft). These
    tests build such positions on purpose, to pin the engine's own refusals
    and legality, so the check is bypassed for this parse only and restored
    afterwards. The syntax checks still run.
    """
    original = getattr(_fen_module, "_inconsistent_state")
    setattr(_fen_module, "_inconsistent_state", lambda *args, **kwargs: {"ok": True})
    try:
        return _checked_board_from_fen(fen)
    finally:
        setattr(_fen_module, "_inconsistent_state", original)

LEGACY = 0
LIGUNGI = 1
LIGUNGI_PSEUDO = 2

_START = {
    "intro": INTRO_POSITION,
    "beginner": BEGINNER_POSITION,
    "advanced": ADVANCED_POSITION,
}

# (mode, rules, seed, plies): each seed is one seeded playout from the mode's
# start position; a snapshot is taken at every listed ply.
_PLAYOUTS: list[tuple[str, int, int, tuple[int, ...]]] = [
    ("intro", LEGACY, 0, (0, 20, 60)),
    ("intro", LEGACY, 2, (40,)),
    ("intro", LIGUNGI, 0, (0, 30, 85)),
    ("beginner", LEGACY, 1, (0, 25, 50)),
    ("beginner", LEGACY, 3, (80,)),
    ("beginner", LIGUNGI, 0, (0, 30, 61)),
    ("advanced", LEGACY, 0, (0, 1, 2)),
    ("advanced", LEGACY, 30, (70,)),
    ("advanced", LEGACY, 32, (40,)),
    ("advanced", LEGACY, 45, (51,)),
    # A tactician stack/drop onto an enemy whose type the hand cannot pay for
    # (the qualifying mask refuses a selector): seeds 3, 4 and LIGUNGI seed 0
    # plies 127/153.
    ("advanced", LEGACY, 3, (91,)),
    ("advanced", LEGACY, 4, (44,)),
    ("advanced", LIGUNGI, 0, (0, 1, 2, 4, 127, 153)),
    ("advanced", LIGUNGI, 7, (14,)),
    ("advanced", LIGUNGI, 31, (31,)),
    ("advanced", LIGUNGI, 2, (30,)),
]

_ILLEGAL_PER_POSITION = 200


def _is_draft(b: Board) -> bool:
    return bool(b.draft_w or b.draft_b)


def _playout_positions(mode: str, rules: int, seed: int,
                       plies: tuple[int, ...]) -> list[Board]:
    rng = random.Random(seed)
    b = board_from_fen(_START[mode])
    out: list[Board] = []
    for ply in range(max(plies) + 1):
        if ply in plies:
            out.append(b.copy())
        if ply == max(plies):
            break
        moves = generate_all_moves(b, rules)
        assert moves, f"{mode}/{rules}/seed {seed}: no move at ply {ply}"
        m = rng.choice(moves)
        cyengine.apply_move(b, m)
        assert not any(c[0] == 0 for c in m["captured"]), (
            f"{mode}/{rules}/seed {seed}: game over at ply {ply}"
        )
    return out


class _Pos:
    def __init__(self, label: str, rules: int, board: Board) -> None:
        self.label = label
        self.rules = rules
        self.board = board
        self.draft = _is_draft(board)
        moves = generate_all_moves(board, rules)
        self.oracle = {encode_cython_move(m): m for m in moves}
        assert len(self.oracle) == len(moves), f"{label}: encoding not injective"


@pytest.fixture(scope="module")
def corpus() -> list[_Pos]:
    out: list[_Pos] = []
    for mode, rules, seed, plies in _PLAYOUTS:
        for ply, b in zip(plies, _playout_positions(mode, rules, seed, plies)):
            out.append(_Pos(f"{mode}/rules{rules}/seed{seed}/ply{ply}", rules, b))
    return out


def _shape(rec: dict[str, Any]) -> tuple[Any, ...]:
    """Keys, value types and captured-entry types: dict equality alone would
    accept 1 == True or a numpy int for a python int."""
    return (
        tuple((k, type(v)) for k, v in rec.items()),
        tuple(tuple(type(x) for x in c) for c in rec["captured"]),
        tuple(type(c) for c in rec["captured"]),
    )


def _direct(aid: int, pos: _Pos) -> dict[str, Any] | None:
    try:
        return decode_cython_action_direct(aid, pos.board, rules=pos.rules)
    except ValueError:
        return None


def _selector_refused(pos: _Pos) -> bool:
    """True iff a legal tactician stack or drop lands on a tower holding an
    enemy, yet some conversion of those enemies that the profile's shape
    allows (LEGACY: any non-empty subset; LIGUNGI: all of them) is not
    generated -- the qualifying mask refused it."""
    cells = pos.board.cells_arr
    converts: dict[tuple[Any, ...], set[int]] = {}
    for m in pos.oracle.values():
        if m["move_type"] in (3, 4) and m["captured"]:
            key = (m["from_r"], m["from_f"], m["to_r"], m["to_f"], m["draft_finished"])
            converts.setdefault(key, set()).add(
                sum(1 << (t - 1) for _, t in m["captured"]))
    for m in pos.oracle.values():
        if m["piece_type_index"] != 13 or m["move_type"] not in (1, 4) or m["captured"]:
            continue
        enemies = 0
        for t in range(1 if m["move_type"] == 4 else 3):
            code = int(cells[m["to_r"], m["to_f"], t])
            if code and ((code - 1) & 1) != m["color"]:
                enemies |= 1 << t
        if not enemies:
            continue
        shapes = ({enemies} if pos.rules != LEGACY
                  else {s for s in range(1, 8) if s & ~enemies == 0})
        key = (m["from_r"], m["from_f"], m["to_r"], m["to_f"], m["draft_finished"])
        if shapes - converts.get(key, set()):
            return True
    return False


def test_corpus_coverage(corpus: list[_Pos]) -> None:
    assert len(corpus) >= 24
    seen: dict[str, int] = {}

    def bump(key: str) -> None:
        seen[key] = seen.get(key, 0) + 1

    for pos in corpus:
        bump(f"{pos.label.split('/')[0]}/rules{pos.rules}")
        bump(f"draft/rules{pos.rules}" if pos.draft else f"play/rules{pos.rules}")
        for m in pos.oracle.values():
            mt = m["move_type"]
            if mt == 0:
                bump("route")
            elif mt == 1:
                bump("stack")
            elif mt == 2:
                bump("capture")
            elif mt == 3:
                bump("betray")
            elif m["captured"]:
                bump("arata_betray")
            else:
                bump("arata")
        if _selector_refused(pos):
            bump("selector_refused")
        if pos.rules == LIGUNGI and not pos.draft:
            pseudo = {encode_cython_move(m)
                      for m in generate_all_moves(pos.board, LIGUNGI_PSEUDO)}
            if pseudo - set(pos.oracle):
                bump("filter_removes")
    for key in ("route", "stack", "capture", "betray", "arata", "arata_betray",
                "filter_removes", "selector_refused", "draft/rules0", "draft/rules1",
                "play/rules0", "play/rules1"):
        assert seen.get(key, 0) > 0, f"corpus lacks {key}: {seen}"
    for mode in _START:
        for rules in (LEGACY, LIGUNGI):
            assert seen.get(f"{mode}/rules{rules}", 0) > 0, (mode, rules)


def test_direct_equals_oracle_on_every_id(corpus: list[_Pos]) -> None:
    bad: list[str] = []
    for pos in corpus:
        for aid in range(ACTION_SIZE):
            got = _direct(aid, pos)
            want = pos.oracle.get(aid)
            if want is None:
                if got is not None:
                    bad.append(f"{pos.label} id {aid}: direct decoded {got['san']}, oracle raises")
            elif got is None:
                bad.append(f"{pos.label} id {aid}: direct raises, oracle {want['san']}")
            elif got != want or _shape(got) != _shape(want):
                bad.append(f"{pos.label} id {aid}: {got!r} != {want!r}")
            if len(bad) >= 20:
                break
    assert not bad, "\n".join(bad)


def test_direct_equals_decode_cython_action(corpus: list[_Pos]) -> None:
    bad: list[str] = []
    for i, pos in enumerate(corpus):
        rng = random.Random(1223 + i)
        illegal = [a for a in range(ACTION_SIZE) if a not in pos.oracle]
        ids = sorted(pos.oracle) + rng.sample(illegal, _ILLEGAL_PER_POSITION)
        ids += [-1, ACTION_SIZE]
        for aid in ids:
            try:
                want: dict[str, Any] | None = decode_cython_action(
                    aid, pos.board, rules=pos.rules)
            except ValueError:
                want = None
            got = _direct(aid, pos)
            if (got is None) != (want is None):
                bad.append(f"{pos.label} id {aid}: direct {got!r} vs decode {want!r}")
            elif got is not None and want is not None and (
                    got != want or _shape(got) != _shape(want)):
                bad.append(f"{pos.label} id {aid}: {got!r} != {want!r}")
    assert not bad, "\n".join(bad[:20])


@pytest.mark.parametrize("fen,rules", [
    # LIGUNGI play phase with a marshal in hand: generate_all_moves raises.
    ("9/9/9/9/9/9/9/9/9 M1/m1 w 3 - 1", LIGUNGI),
    # An unknown rules value raises under every profile.
    (ADVANCED_POSITION, 7),
])
def test_generator_errors_raise_for_every_id_kind(fen: str, rules: int) -> None:
    b = _board_from_fen_unchecked(fen)
    with pytest.raises(ValueError):
        generate_all_moves(b, rules)
    with pytest.raises(ValueError):
        validate_single_move(b, {}, rules)
    for aid in (0, 6561, 32805, 35073, ACTION_SIZE - 1, -1):
        with pytest.raises(ValueError):
            decode_cython_action(aid, b, rules=rules)
        with pytest.raises(ValueError):
            decode_cython_action_direct(aid, b, rules=rules)


def test_validate_single_move_contract(corpus: list[_Pos]) -> None:
    """validate_single_move accepts every generated record, and a record
    altered in one field exactly when the altered record is generated too."""
    for pos in corpus[::3]:
        legal = list(pos.oracle.values())
        for m in legal[:40]:
            assert validate_single_move(pos.board, dict(m), pos.rules)
            for key, alt in (("to_tier", m["to_tier"] + 1),
                             ("draft_finished", not m["draft_finished"]),
                             ("color", 1 - m["color"])):
                bent = dict(m)
                bent[key] = alt
                assert validate_single_move(pos.board, bent, pos.rules) == (
                    bent in legal), (pos.label, key, m["san"])
