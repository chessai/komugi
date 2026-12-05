"""Which legality and terminal rules a :class:`komugi.engine.game.Game` plays
under (KOM-1129, docs/design/training-rules-ligungi.md section 6.6).

Two profiles:

* :attr:`RulesProfile.LEGACY` -- the engine's own historical rule set: every
  pseudo-legal move cymovegen generates is legal, and checkmate/stalemate are
  the terminal predicates ``cyengine.is_checkmate``/``is_stalemate`` compute by
  a full escape scan. This is the DEFAULT everywhere (PHASE 1, design D3) --
  nothing in this repo's digest-pinned selfplay/search/campaign tests changes
  until a caller asks for ``RulesProfile.LIGUNGI`` explicitly.
* :attr:`RulesProfile.LIGUNGI` -- the ligungi.io rule set: rule (1) filters
  pseudo-legal moves down to legal ones (a move is legal iff it captures the
  opponent's marshal or leaves the mover's own marshal safe), and rules (1)+(6)
  collapse checkmate/stalemate into one terminal condition, "no legal move" --
  always a LOSS for the side to move, in check or not (design section 1.2/1.3).

A ``str`` enum, the same reason :class:`komugi.engine.repetition.RepetitionRule`
is one: a profile round-trips through a CLI flag, a JSON report or a config
file as its own value with no translation table.

This module is a LEAF, on the same terms ``repetition.py`` documents: it
imports nothing from ``komugi`` and nothing compiled, so a config module can
name a profile without dragging the Cython engine or torch into a config
import. :func:`rules_int_for` is the one place that needs the compiled
extension, and it imports it lazily rather than at module scope.
"""

from __future__ import annotations

from enum import Enum

import numpy as np


class RulesProfile(str, Enum):
    """Which legality/terminal rules a game is refereed under."""

    #: The engine's historical rule set (checkmate/stalemate via escape scan).
    LEGACY = "legacy"
    #: The ligungi.io rule set (rule (1) legality filter, no-legal-move = loss).
    LIGUNGI = "ligungi"


def rules_int_for(profile: RulesProfile) -> int:
    """Map *profile* to the int ``cymovegen``/``cyengine`` take as ``rules=``.

    The one dispatch point, so a Game and the compiled extension it drives
    cannot disagree about which profile an int stands for.  Imported lazily
    (see the module docstring) so importing :class:`RulesProfile` alone never
    requires the compiled extension to be built.

    Raises:
        ValueError: If *profile* is not a :class:`RulesProfile`.
    """
    from komugi.engine import cymovegen

    if profile is RulesProfile.LEGACY:
        return cymovegen.RULES_LEGACY
    if profile is RulesProfile.LIGUNGI:
        return cymovegen.RULES_LIGUNGI
    raise ValueError(
        f"{profile!r} is not a RulesProfile; the known profiles are "
        f"{[member.value for member in RulesProfile]}"
    )


#: A marshal's piece-type index (``cyengine.pyx`` ``MARSHAL = 0``), duplicated
#: here as a magic number rather than imported: the compiled module exposes no
#: piece-type constants at the Python level, and this is the one fact
#: :func:`is_marshal_captured` needs from it.
_MARSHAL_CODES = (1, 2)  # code = type_index * 2 + color + 1 -> {1, 2} for ti=0


def is_marshal_captured(board) -> bool:
    """Return True iff *board* does not carry exactly one marshal per side.

    Duplicates ``cyengine``'s private ``_marshal_captured`` check at the Python
    level. That predicate is not exposed -- it is a ``cdef``, reachable only
    through ``is_checkmate``/``is_stalemate``/``is_game_over``, all three
    LEGACY-only (design T2) -- and this unit's allowlist does not include
    cyengine.pyx. A marshal's code is exactly 1 (white) or 2 (black) under
    ``code = type_index * 2 + color + 1`` with ``type_index == 0``, so counting
    those two values directly off ``cells_arr`` is the same check, without
    touching the compiled module.
    """
    cells = np.asarray(board.cells_arr)
    white_code, black_code = _MARSHAL_CODES
    marshals = int(np.count_nonzero(cells == white_code)) + int(
        np.count_nonzero(cells == black_code)
    )
    return marshals != 2
