# cython: language_level=3
"""
Declaration file for cyengine — move application + terminal detection.

Allows other .pyx modules to ``cimport`` the public helpers.
"""

from komugi.engine.cyboard cimport Board

cpdef bint is_repetition_draw(int count)
cpdef bint is_terminal_nonmate(Board b, int repetition_count)

# KOM-1223 unit 2b (design section 5b): the root-win scan's play/undo seam.
cpdef tuple snapshot_before_move(Board b, dict move)
cpdef void undo_move(Board b, dict move, tuple saved)
