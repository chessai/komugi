"""The pure-Python LIGUNGI oracle (docs/design/training-rules-ligungi.md D6).

A naive, deliberately slow reference implementation of the LIGUNGI legality
and terminal rules, built entirely on top of ``move_gen.py``'s pseudo-legal
generator (called with ``rules="ligungi"``, which already applies rules (2)
archer diagonal blocking and (3) all-or-nothing betrayal) plus a brute-force
filter for rule (1). It never imports a ``cy*`` module, so it has no shared
code with ``cymovegen``/``cyengine`` and can serve as an independent
differential target for them.

Rule (1) (play phase only): a move or drop is illegal if, after it, the
mover's own marshal is attacked -- except a move that captures the
opponent's marshal, which is always legal. The exception matters because a
marshal capture need not leave the board *marshal-free*: nothing stops the
capturing side's own marshal from already standing in an attacked square.
Rule (1) never applies while either side is still drafting (``move_gen``
only ever generates arata moves then, so there is nothing else to filter).

Rules (1)+(6) (docs/design/training-rules-ligungi.md 1.2) collapse terminal
detection to "no legal move": the filtered set is empty iff the old
cymovegen is_checkmate/is_stalemate predicate would have fired, and both are
now losses for the side to move (no LIGUNGI stalemate).
"""

from __future__ import annotations

from komugi.engine import move_gen
from komugi.engine.action_encoding import encode_move
from komugi.engine.api import Gungi
from komugi.engine.fen import parse_fen
from komugi.engine.utils import MARSHAL

_COLOR_NAME = {"w": "white", "b": "black"}


def _is_marshal_capture(move: dict) -> bool:
    """True iff *move* (a move_gen.py move dict) captures a marshal."""
    return any(p["type"] == MARSHAL for p in (move.get("captured") or ()))


def _legal_moves(fen: str) -> list[dict]:
    """Return the LIGUNGI-legal moves at *fen* (move_gen.py move dicts)."""
    parsed = parse_fen(fen)
    drafting = parsed["drafting"]
    pseudo = move_gen.generate_all_moves(fen, rules="ligungi")

    if drafting["w"] or drafting["b"]:
        # Rule (1) never applies during the draft.
        return pseudo

    turn = parsed["turn"]
    return [
        m
        for m in pseudo
        if _is_marshal_capture(m)
        or not move_gen.in_check(turn, m["after"], rules="ligungi")
    ]


def legal_action_ids(fen: str) -> set[int]:
    """Return the action ids of every LIGUNGI-legal move at *fen*.

    One id per legal move (``action_encoding.encode_move`` is injective over
    a move_gen.py move list, the conversion selector included).
    """
    return {encode_move(m) for m in _legal_moves(fen)}


def outcome(fen: str) -> dict[str, str | None] | None:
    """Return the LIGUNGI terminal verdict at *fen*, or ``None`` if not terminal.

    ``{"reason": ..., "winner": "white" | "black" | None}``, reason one of:

    - ``"marshal_captured"`` -- a marshal is missing from the board (the
      capturing side's prior move already ended the game); winner is
      whichever side still has one.
    - ``"checkmate"`` / ``"no_legal_move"`` -- the mover has no legal move,
      in check or not (rule (1)+(6)); winner is the other side.
    - ``"insufficient_material"`` -- both marshals bare and non-adjacent
      (``api.Gungi.is_insufficient_material``); draw, no winner.

    Repetition is not visible from a single FEN and is never reported here.
    Never terminal during the draft (no marshal-missing/no-legal-move check
    applies: the draft always has arata moves left for every piece in hand).
    """
    parsed = parse_fen(fen)
    drafting = parsed["drafting"]
    if drafting["w"] or drafting["b"]:
        return None

    board = parsed["board"]
    present = {"w": False, "b": False}
    for row in board:
        for cell in row:
            for p in cell:
                if p is not None and p["type"] == MARSHAL:
                    present[p["color"]] = True
    missing = [c for c in ("w", "b") if not present[c]]
    if missing:
        winner = "b" if missing[0] == "w" else "w"
        return {"reason": "marshal_captured", "winner": _COLOR_NAME[winner]}

    turn = parsed["turn"]
    if _legal_moves(fen):
        if Gungi(fen).is_insufficient_material():
            return {"reason": "insufficient_material", "winner": None}
        return None

    reason = (
        "checkmate"
        if move_gen.in_check(turn, fen, rules="ligungi")
        else "no_legal_move"
    )
    winner = "b" if turn == "w" else "w"
    return {"reason": reason, "winner": _COLOR_NAME[winner]}
