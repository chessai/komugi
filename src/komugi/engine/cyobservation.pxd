# cython: language_level=3
"""
Declaration file for cyobservation — fast-path observation encoder for Gungi.

Allows other .pyx modules to ``cimport observation_from_cyboard_cy`` directly
(no Python overhead), mirroring cyboard.pxd/cyengine.pxd beside Board.
"""

cimport numpy as np

from komugi.engine.cyboard cimport Board

cpdef np.ndarray[np.float32_t, ndim=3] observation_from_cyboard_cy(
    Board board,
    int repetition_count = *,
    int plies = *,
    tuple last_move = *,
    int progress_plies = *,
)
