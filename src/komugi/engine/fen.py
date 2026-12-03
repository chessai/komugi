"""
gungi.fen — FEN parser, encoder, and validator for Gungi games.
"""

from __future__ import annotations

import re

from komugi.engine.utils import (
    create_hand_piece_from_fen_code,
    create_piece_from_fen_code,
    piece_to_fen_code,
    setup_code_to_mode,
    setup_mode_to_code,
    symbol_to_name,
)

# ---------------------------------------------------------------------------
# Start-position constants
# ---------------------------------------------------------------------------

INTRO_POSITION = (
    "3img3/1s2n2s1/d1fwdwf1d/9/9/9/D1FWDWF1D/1S2N2S1/3GMI3"
    " J2N2R2D1/j2n2r2d1 w 0 - 1"
)
BEGINNER_POSITION = (
    "3img3/1ra1n1as1/d1fwdwf1d/9/9/9/D1FWDWF1D/1SA1N1AR1/3GMI3"
    " J2N2S1R1D1/j2n2s1r1d1 w 1 - 1"
)
INTERMEDIATE_POSITION = (
    "9/9/9/9/9/9/9/9/9"
    " M1G1I1J2W2N3R2S2F2D4C1A2K1T1/m1g1i1j2w2n3r2s2f2d4c1a2k1t1 w 2 wb 1"
)
ADVANCED_POSITION = (
    "9/9/9/9/9/9/9/9/9"
    " M1G1I1J2W2N3R2S2F2D4C1A2K1T1/m1g1i1j2w2n3r2s2f2d4c1a2k1t1 w 3 wb 1"
)

_VALID_PIECES = "mgijwnrsfdcaktMGIJWNRSFDCAKT"
# ASCII only: str.isdigit() also passes "²" and other Unicode digits, which
# int() then rejects (validate_fen used to raise on them, and parse_fen to
# fail on a hand count validate_fen had accepted).
_DIGITS = "0123456789"
_COLOR_NAMES = ("White", "Black")
# The move number: Python's int() syntax restricted to ASCII digits, with the
# whitespace JavaScript's \s matches, as validateFen's PY_INT in
# @komugi-ai/engine (int() alone also takes "１" and "١", and rejects "\ufeff3").
_JS_SPACE = "\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_MOVE_NUMBER_RE = re.compile(f"[{_JS_SPACE}]*([+-]?[0-9]+(?:_[0-9]+)*)[{_JS_SPACE}]*")
# The board stores it as a C int (cyboard.pxd: move_number).
MAX_MOVE_NUMBER = 2**31 - 1

# ---------------------------------------------------------------------------
# validateFen
# ---------------------------------------------------------------------------


def _is_digit(ch: str) -> bool:
    return len(ch) == 1 and ch in _DIGITS


def _move_number(field: str) -> int | None:
    """The move number *field* spells, or None when it is not an integer."""
    match = _MOVE_NUMBER_RE.fullmatch(field)
    if match is None:
        return None
    text = match.group(1).replace("_", "")
    sign = -1 if text.startswith("-") else 1
    digits = text.lstrip("+-").lstrip("0") or "0"
    if len(digits) > 10:  # past any C int; also below int()'s 4300-digit limit
        return sign * (MAX_MOVE_NUMBER + 1)
    return sign * int(digits)


def validate_fen(fen: str) -> dict:
    """Validate a FEN string.

    Returns ``{"ok": True}`` or ``{"ok": False, "error": "..."}``.

    Besides the syntax of each field, it rejects well-formed strings that
    contradict themselves (see ``_inconsistent_state``) and a hand that lists
    the same piece twice. It checks each FEN on its own, not that a game can
    reach it. It accepts exactly the strings ``parse_fen`` and
    ``board_from_fen`` accept, and agrees with the strict ``validateFen`` of
    ``@komugi-ai/engine`` (packages/engine/src/fen.ts, chessai/komugi#5), error
    messages included, the move-number cap at ``MAX_MOVE_NUMBER`` (the board
    stores it as a C int) among them. The one difference: a character outside
    the BMP in a hand, which both reject, with different messages.
    """
    parts = fen.split(" ")
    if len(parts) != 6:
        return {"ok": False, "error": f"expected 6 fields, received {len(parts)}"}

    placement, handpieces, turn, mode, drafting, move_number = parts

    # --- Field 1: piece placement ---
    ranks = placement.split("/")
    if len(ranks) != 9:
        return {
            "ok": False,
            "error": (
                "1st field (piece positions) is invalid "
                f"[expected 9 ranks, received {len(ranks)}]"
            ),
        }

    for i, rank in enumerate(ranks):
        file_parts = rank.split("|")
        file_count = 0

        for file_part in file_parts:
            if ":" in file_part:
                file_count += 1
                tower_pieces = file_part.split(":")
                if len(tower_pieces) > 3:
                    return {
                        "ok": False,
                        "error": (
                            "1st field (piece positions) is invalid "
                            f"[tower size] @({i + 1}-{file_count})"
                        ),
                    }
                # Exactly one piece letter each: `p in _VALID_PIECES` alone is
                # a substring test, which also passes "", "fd" and "Dd".
                if not all(len(p) == 1 and p in _VALID_PIECES for p in tower_pieces):
                    return {
                        "ok": False,
                        "error": (
                            "1st field (piece positions) is invalid "
                            f"[invalid piece] @({i + 1}-{file_count})"
                        ),
                    }
            else:
                for ch in file_part:
                    if _is_digit(ch):
                        file_count += int(ch)
                    else:
                        file_count += 1
                        if ch not in _VALID_PIECES:
                            return {
                                "ok": False,
                                "error": (
                                    "1st field (piece positions) is invalid "
                                    f"[invalid piece] @({i + 1}-{file_count})"
                                ),
                            }

        if file_count != 9:
            return {
                "ok": False,
                "error": (
                    "1st field (piece positions) is invalid "
                    f"[expected 9 squares, received {file_count}] in rank: {i + 1}"
                ),
            }

    # --- Field 2: hand pieces ---
    hands = handpieces.split("/")
    if len(hands) != 2:
        return {
            "ok": False,
            "error": (
                "2nd field (hand pieces) is invalid "
                f"[expected 2 hands, received {len(hands)}]"
            ),
        }

    white_hand, black_hand = hands

    if (len(white_hand) == 1 and white_hand != "-") or (
        len(black_hand) == 1 and black_hand != "-"
    ):
        return {
            "ok": False,
            "error": "2nd field (hand pieces) is invalid [invalid piece]",
        }

    if (len(white_hand) > 1 and len(white_hand) % 2 != 0) or (
        len(black_hand) > 1 and len(black_hand) % 2 != 0
    ):
        return {
            "ok": False,
            "error": "2nd field (hand pieces) is invalid [invalid piece count]",
        }

    for hand, letters in ((white_hand, "MGIJWNRSFDCAKT"), (black_hand, "mgijwnrsfdcakt")):
        if len(hand) > 1:
            for j in range(0, len(hand), 2):
                if hand[j] not in letters:
                    return {
                        "ok": False,
                        "error": "2nd field (hand pieces) is invalid [invalid piece]",
                    }
                if not _is_digit(hand[j + 1]):
                    return {
                        "ok": False,
                        "error": "2nd field (hand pieces) is invalid [invalid count]",
                    }
            # A piece listed twice cannot occur (parse_fen would list it twice,
            # and board_from_fen keep the last count and generate its drops twice).
            if len(set(hand[0::2])) != len(hand) // 2:
                return {
                    "ok": False,
                    "error": "2nd field (hand pieces) is invalid [repeated piece]",
                }

    # --- Field 3: active player ---
    if turn not in ("w", "b"):
        return {
            "ok": False,
            "error": (
                "3rd field (active player) is invalid "
                f"[expected 'w' or 'b', received {turn}]"
            ),
        }

    # --- Field 4: setup mode ---
    if len(mode) != 1 or mode not in "0123":
        return {
            "ok": False,
            "error": (
                "4th field (setup mode) is invalid "
                f"[expected '0', '1', '2', or '3', received {mode}]"
            ),
        }

    # --- Field 5: drafting availability ---
    # `drafting not in "wb"` alone also admits the empty string.
    if drafting == "" or (drafting != "-" and drafting not in "wb"):
        return {
            "ok": False,
            "error": (
                "5th field (drafting availability) is invalid "
                f"[expected '-', 'w', 'b', or 'wb', received {drafting}]"
            ),
        }

    # --- Field 6: full move number ---
    move = _move_number(move_number)
    if move is None:
        return {
            "ok": False,
            "error": (
                "6th field (full move number) is invalid "
                f"[expected an integer, received {move_number}]"
            ),
        }
    if move < 1:
        return {
            "ok": False,
            "error": (
                "6th field (full move number) is invalid "
                f"[expected an integer >= 1, received {move_number}]"
            ),
        }
    if move > MAX_MOVE_NUMBER:
        return {
            "ok": False,
            "error": (
                "6th field (full move number) is invalid "
                f"[expected an integer <= {MAX_MOVE_NUMBER}, received {move_number}]"
            ),
        }

    return _inconsistent_state(ranks, white_hand, black_hand, turn, int(mode), drafting)


def _inconsistent_state(
    ranks: list[str],
    white_hand: str,
    black_hand: str,
    turn: str,
    mode: int,
    drafting: str,
) -> dict:
    """Reject well-formed FENs that contradict themselves.

    A tower taller than the mode allows, a covered marshal, a marshal on a
    tower before mode 2, more than one marshal a side (board and hand), a
    marshal in hand outside its side's draft, the side to move not drafting
    while the other side is, a drafting side with nothing in hand. Move
    generation assumes these away, or they leave a position with no legal move
    that is not over. Called only once every field is well formed.
    """
    max_tier = 3 if mode == 3 else 2
    board_marshals = [0, 0]
    for i, rank in enumerate(ranks):
        column = 0
        for file_part in rank.split("|"):
            towers = [file_part.split(":")] if ":" in file_part else [[ch] for ch in file_part]
            for tower in towers:
                if _is_digit(tower[0]):
                    column += int(tower[0])
                    continue
                column += 1
                where = f"@({i + 1}-{column})"
                if len(tower) > max_tier:
                    return {
                        "ok": False,
                        "error": (
                            "1st field (piece positions) is invalid "
                            f"[tower of {len(tower)} in mode {mode}] {where}"
                        ),
                    }
                marshal_at = next((t for t, p in enumerate(tower) if p.lower() == "m"), -1)
                if 0 <= marshal_at < len(tower) - 1:
                    return {
                        "ok": False,
                        "error": (
                            "1st field (piece positions) is invalid "
                            f"[marshal under another piece] {where}"
                        ),
                    }
                if marshal_at > 0 and mode < 2:
                    return {
                        "ok": False,
                        "error": (
                            "1st field (piece positions) is invalid "
                            f"[marshal on a tower in mode {mode}] {where}"
                        ),
                    }
                if marshal_at >= 0:
                    board_marshals[0 if tower[marshal_at] == "M" else 1] += 1

    # At most one marshal a side: captured pieces never go to hand and a
    # marshal is never converted. None is fine (it was captured).
    hand_marshals = [0, 0]
    for color, hand in enumerate((white_hand, black_hand)):
        for j in range(0, len(hand) - 1, 2):
            if hand[j].lower() == "m":
                hand_marshals[color] = int(hand[j + 1])
        if board_marshals[color] > 1:
            return {
                "ok": False,
                "error": (
                    "1st field (piece positions) is invalid "
                    f"[{board_marshals[color]} {_COLOR_NAMES[color]} Marshals]"
                ),
            }
    for color in (0, 1):
        total = board_marshals[color] + hand_marshals[color]
        if total > 1:
            return {
                "ok": False,
                "error": (
                    "2nd field (hand pieces) is invalid "
                    f"[{total} {_COLOR_NAMES[color]} Marshals, counting the hand]"
                ),
            }

    drafting_by = ("w" in drafting, "b" in drafting)
    mover = 0 if turn == "w" else 1
    if drafting_by[0] != drafting_by[1] and not drafting_by[mover]:
        return {
            "ok": False,
            "error": (
                "5th field (drafting availability) is invalid "
                f"[only {_COLOR_NAMES[1 - mover]} is drafting, "
                f"but {_COLOR_NAMES[mover]} is to move]"
            ),
        }
    # Each side places its marshal first, so one in hand means that side is
    # still drafting.
    for color in (0, 1):
        if hand_marshals[color] > 0 and not drafting_by[color]:
            name = _COLOR_NAMES[color]
            return {
                "ok": False,
                "error": (
                    "2nd field (hand pieces) is invalid "
                    f"[{name} Marshal in hand, but {name} is not drafting]"
                ),
            }
    for color, hand in enumerate((white_hand, black_hand)):
        if drafting_by[color] and sum(int(c) for c in hand[1::2]) == 0:
            return {
                "ok": False,
                "error": (
                    "2nd field (hand pieces) is invalid "
                    f"[{_COLOR_NAMES[color]} is drafting with an empty hand]"
                ),
            }
    return {"ok": True}


# ---------------------------------------------------------------------------
# parseFEN
# ---------------------------------------------------------------------------


def parse_fen(fen: str) -> dict:
    """Parse a FEN string into a dict with board, hand, turn, mode, drafting, moveNumber."""
    result = validate_fen(fen)
    if not result["ok"]:
        raise ValueError(f"Invalid FEN: {result['error']}")

    placement, handpieces, turn, mode_str, drafting, move_number = fen.split(" ")
    move = _move_number(move_number)
    assert move is not None  # validate_fen checked it

    # -- board --
    board: list[list[list]] = []
    for y, rank_str in enumerate(placement.split("/")):
        row: list[list] = []
        for partial in rank_str.split("|"):
            if ":" in partial:
                tower = []
                for z, pc in enumerate(partial.split(":")):
                    tower.append(
                        create_piece_from_fen_code(pc, (y + 1, 9 - len(row), z + 1))
                    )
                row.append(tower)
            else:
                partial_pieces: list = []
                for ch in partial:
                    if ch.isdigit():
                        partial_pieces.extend([None] * int(ch))
                    else:
                        partial_pieces.append(
                            create_piece_from_fen_code(
                                ch,
                                (y + 1, 9 - len(row) - len(partial_pieces), 1),
                            )
                        )
                row.extend([[sq] for sq in partial_pieces])
        board.append(row)

    # -- hand --
    hand: list[dict] = []
    for player_hand in handpieces.split("/"):
        if player_hand != "-":
            for j in range(0, len(player_hand), 2):
                hand.append(
                    create_hand_piece_from_fen_code(
                        player_hand[j], int(player_hand[j + 1])
                    )
                )

    return {
        "board": board,
        "hand": hand,
        "turn": turn,
        "mode": setup_code_to_mode[int(mode_str)],
        "drafting": {
            "w": "w" in drafting,
            "b": "b" in drafting,
        },
        "moveNumber": move,
    }


# ---------------------------------------------------------------------------
# encodeFEN
# ---------------------------------------------------------------------------


def encode_fen(parsed: dict) -> str:
    """Encode a parsed FEN dict back into a FEN string."""
    placement = ""
    empty_count = 0

    for file_idx in range(9):
        for rank_idx in range(9):
            square = parsed["board"][file_idx][rank_idx]
            if not square[0]:
                empty_count += 1
                continue

            if empty_count:
                placement += str(empty_count)
                empty_count = 0

            if len(square) > 1:
                tower_parts = []
                for p in square:
                    if p is None:
                        continue
                    fc = piece_to_fen_code[symbol_to_name[p["type"]]]
                    tower_parts.append(fc.upper() if p["color"] == "w" else fc)
                placement += "|" + ":".join(tower_parts) + "|"
            else:
                p = square[0]
                fc = piece_to_fen_code[symbol_to_name[p["type"]]]
                placement += fc.upper() if p["color"] == "w" else fc

        if empty_count:
            placement += f"{empty_count}/"
        else:
            placement += "/"
        empty_count = 0

    # Strip trailing '/'
    placement = placement[:-1]

    # -- hand --
    hand_str = ""
    white_hand = [p for p in parsed["hand"] if p["color"] == "w"]
    black_hand = [p for p in parsed["hand"] if p["color"] == "b"]

    for p in white_hand:
        fc = piece_to_fen_code[symbol_to_name[p["type"]]]
        hand_str += f"{fc.upper() if p['color'] == 'w' else fc}{p['count']}"
    hand_str += "/" if white_hand else "-/"

    for p in black_hand:
        fc = piece_to_fen_code[symbol_to_name[p["type"]]]
        hand_str += f"{fc.upper() if p['color'] == 'w' else fc}{p['count']}"
    if not black_hand:
        hand_str += "-"

    # -- drafting --
    draft_keys = [k for k in ("w", "b") if parsed["drafting"][k]]
    drafting_str = "".join(draft_keys) if draft_keys else "-"

    return (
        f"{placement} {hand_str} {parsed['turn']}"
        f" {setup_mode_to_code[parsed['mode']]} {drafting_str}"
        f" {parsed['moveNumber']}"
    )
