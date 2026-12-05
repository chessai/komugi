"""Stub for the compiled komugi.engine.cyobservation extension (see
cyobservation.pyx).

Hand-written and kept honest by ci/check.sh's stubtest run. See cyboard.pyi
for why this file lives beside the .pyx instead of under stubs/.
"""

import numpy as np

from komugi.engine.cyboard import Board

def observation_from_cyboard_cy(
    board: Board,
    repetition_count: int = ...,
    plies: int = ...,
    last_move: tuple[int, int, int, int] | None = ...,
    progress_plies: int = ...,
) -> np.ndarray: ...
