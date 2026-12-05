# cython: binding=True
# cython: embedsignature=True
# cython: embedsignature.format=python
# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: nonecheck=False
# cython: cdivision=True
"""
cyobservation — fast-path AlphaZero observation encoder for Gungi (Cython).

KOM-1223 unit 4 (design section 7): a cell-for-cell transliteration of
``komugi.engine.observation.observation_from_cyboard``'s body onto
``cyboard.Board``'s typed memoryviews, so self-play's hot encode path pays no
per-cell Python boxing for the occupancy/hand reads. This module owns no
second definition of what a plane means -- ``observation.py``'s module
docstring is the one plane map, and ``observation.observation_from_cyboard``
is now the thin dispatcher that calls here.
"""

import numpy as np
cimport numpy as np

from komugi.engine.cyboard cimport Board
from komugi.engine import observation as _observation_mod

# Plane-layout constants, duplicated from observation.py (D2-style: no
# cross-module cimport of plain Python constants) -- must track that
# module's PIECE_TYPES/MAX_COUNT exactly. MAX_TURNS is NOT duplicated here:
# it is read off ``_observation_mod.MAX_TURNS`` on every call (not a
# compile-time constant) because it is the single source of the engine's
# turn cap (``Game.max_turns()`` reads the same attribute) and
# tests/search/golden/recorder.py's loop golden monkeypatches it at runtime
# to shorten one golden game -- a baked-in 512 would silently stop tracking
# that patch and desync this encoder from the rest of the engine.
cdef int _TOTAL_PLANES = 128
cdef int _BOARD_H = 9
cdef int _BOARD_W = 9
cdef int _OCCUPANCY_PLANES = 84
cdef int _PLANE_LAST_MOVE_FROM = 118
cdef int _PLANE_LAST_MOVE_TO = 119
cdef int _PLANE_PROGRESS = 120
cdef double _MAX_TIER = 3.0

# Max hand count per piece type, indexed by type_index (0..13) -- matches
# observation.py's PIECE_TYPES order and MAX_COUNT table.
cdef int[14] _MAX_COUNT_BY_IDX
_MAX_COUNT_BY_IDX[:] = [1, 1, 1, 2, 2, 3, 2, 2, 2, 4, 1, 2, 1, 1]


cdef int _plies_from_move_number(int move_number, int turn):
    # Mirrors observation.py's _plies_from_move_number: move_number counts
    # full moves and advances on black's ply, so plies = 2*(move_number-1) + turn.
    cdef int plies = 2 * (move_number - 1) + turn
    if plies < 0:
        return 0
    return plies


cpdef np.ndarray[np.float32_t, ndim=3] observation_from_cyboard_cy(
    Board board,
    int repetition_count = -1,
    int plies = -1,
    tuple last_move = None,
    int progress_plies = 0,
):
    """Encode *board* as a float32 array of shape (128, 9, 9).

    Sentinel ints stand in for the Python dispatcher's ``None`` defaults:
    ``repetition_count = -1`` means "first occurrence" and ``plies = -1``
    means "derive from move_number/turn" -- the dispatcher in observation.py
    maps its own ``None`` defaults onto these before calling here. See
    ``observation.observation_from_cyboard``'s docstring for what each
    parameter means; this is the same function, transliterated.
    """
    cdef np.ndarray[np.float32_t, ndim=3] obs = np.zeros(
        (_TOTAL_PLANES, _BOARD_H, _BOARD_W), dtype=np.float32
    )
    cdef float[:, :, :] obs_view = obs
    cdef signed char[:, :, :] cells = board.cells
    cdef int[:, :] hand = board.hand

    cdef int r, f, t, j, code, ti, ci, tier, plane
    cdef int cnt, mc
    cdef double val
    cdef int plies_eff, count, max_turns
    cdef double turn_clock_num, progress_num
    cdef int from_sq, from_tier, to_sq, to_tier

    max_turns = <int>_observation_mod.MAX_TURNS

    # --- Occupancy planes (0..83) -------------------------------------------
    for r in range(_BOARD_H):
        for f in range(_BOARD_W):
            j = 8 - f  # file_idx in observation space (matches pure-Python board layout)
            for t in range(3):
                code = cells[r, f, t]
                if code == 0:
                    continue
                ti = (code - 1) >> 1
                ci = (code - 1) & 1
                tier = t + 1  # 1-based
                plane = ti * 6 + (tier - 1) * 2 + ci
                obs_view[plane, r, j] = 1.0

    # --- Hand planes (84..111) ----------------------------------------------
    for ti in range(14):
        for ci in range(2):
            cnt = hand[ti, ci]
            if cnt <= 0:
                continue
            mc = _MAX_COUNT_BY_IDX[ti]
            val = <double>cnt / <double>mc
            plane = _OCCUPANCY_PLANES + ti * 2 + ci
            obs[plane, :, :] = val

    # --- Drafting-rights planes (112, 113) ----------------------------------
    if board.draft_w:
        obs[112, :, :] = 1.0
    if board.draft_b:
        obs[113, :, :] = 1.0

    # --- Side-to-move plane (114) -------------------------------------------
    if board.turn == 1:  # black
        obs[114, :, :] = 1.0

    # --- Turn-clock plane (115) ----------------------------------------------
    plies_eff = plies
    if plies_eff < 0:
        plies_eff = _plies_from_move_number(board.move_number, board.turn)
    turn_clock_num = min(plies_eff, max_turns)
    obs[115, :, :] = turn_clock_num / max_turns

    # --- Repetition threshold planes (116, 117) -----------------------------
    count = repetition_count
    if count < 0:
        count = 1
    obs[116, :, :] = 1.0 if count >= 2 else 0.0
    obs[117, :, :] = 1.0 if count >= 3 else 0.0

    # --- Last-move planes (118, 119) -----------------------------------------
    # ``s = r * 9 + (8 - f)`` is BOTH the action encoding's square index and
    # the row-major flat index of an observation plane under the ``j = 8 - f``
    # convention above, so the squares need no translation here.
    if last_move is not None:
        from_sq, from_tier, to_sq, to_tier = last_move
        if from_sq >= 0:
            obs[_PLANE_LAST_MOVE_FROM].reshape(81)[from_sq] = from_tier / _MAX_TIER
        obs[_PLANE_LAST_MOVE_TO].reshape(81)[to_sq] = to_tier / _MAX_TIER

    # --- Progress-clock plane (120) -------------------------------------------
    progress_num = min(progress_plies, max_turns)
    obs[_PLANE_PROGRESS, :, :] = progress_num / max_turns

    # --- Reserved planes (121..127) -------------------------------------------
    # Left at their allocation value, 0.0.

    return obs
