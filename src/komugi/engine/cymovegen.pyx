# cython: binding=True
# cython: embedsignature=True
# cython: embedsignature.format=python
# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: nonecheck=False
# cython: cdivision=True
"""
cymovegen — Cython move generation for Gungi.

Faithful port of gungi/move_gen.py operating on the typed cyboard.Board.
No FEN strings are used inside generation — all work is done on integer
arrays.  FEN is only used at the boundary (board_from_fen).
"""

import numpy as np
cimport numpy as np

from komugi.engine.cyboard cimport Board
from komugi.engine.cyboard import PIECE_TYPES, PIECE_INDEX

# Deferred-style reuse (D2: no cross-module cimport) -- a plain runtime
# import, not cimport; cyengine's own import of this module is itself
# deferred to function scope (see cyengine.pyx), so there is no module-level
# cycle. Needed by generate_checking_moves's apply + in_check_rules verify.
from komugi.engine.cyengine import apply_move as _apply_move

# ---------------------------------------------------------------------------
# Piece-type index constants (canonical order, matches cyboard)
# ---------------------------------------------------------------------------

cdef int MARSHAL     = 0
cdef int GENERAL     = 1
cdef int LT_GENERAL  = 2
cdef int MJ_GENERAL  = 3
cdef int WARRIOR     = 4
cdef int LANCER      = 5
cdef int RIDER       = 6
cdef int SPY         = 7
cdef int FORTRESS    = 8
cdef int SOLDIER     = 9
cdef int CANNON      = 10
cdef int ARCHER      = 11
cdef int MUSKETEER   = 12
cdef int TACTICIAN   = 13

# Kanji lookup (for SAN construction).
cdef tuple _KANJI = PIECE_TYPES  # indexed by type_index

# Move-type codes.
cdef int MT_ROUTE   = 0
cdef int MT_TSUKE   = 1
cdef int MT_CAPTURE = 2
cdef int MT_BETRAY  = 3
cdef int MT_ARATA   = 4

# Move-type name strings (for the dict record).
_MT_NAMES = ("route", "tsuke", "capture", "betray", "arata")

# ---------------------------------------------------------------------------
# Action-encoding constants (mirror action_encoding.py exactly)
#
# The mask filler runs with no python objects per move, so it cannot read the
# constants out of action_encoding at call time — they are duplicated here by
# design.  The underscored C values are what the filler uses; the public
# aliases below exist so a test can assert the duplication has not drifted
# (KOM-128 T4).
# ---------------------------------------------------------------------------

cdef int _A0_START = 0       # board, no-stack (route / capture)
cdef int _A1_START = 6561    # board, stack (tsuke / betray), selector-widened
cdef int _B_START  = 32805   # arata, betray-bit widened
cdef int _C_START  = 35073   # arata + draft-finish, betray-bit widened
cdef int _ACTION_SIZE = 37341  # 461 planes * 81 squares

A0_START = _A0_START
A1_START = _A1_START
B_START = _B_START
C_START = _C_START
ACTION_SIZE = _ACTION_SIZE

# ---------------------------------------------------------------------------
# Rules profile — RulesProfile mirror (docs/design/training-rules-ligungi.md
# D1).  LEGACY stays byte-identical everywhere a rules param defaults to it;
# LIGUNGI_PSEUDO is rules (2) and (3) in reach/combos only, never the rule-(1)
# self-check filter — the input of every naive-filter oracle.
# ---------------------------------------------------------------------------

cdef int _RULES_LEGACY = 0
cdef int _RULES_LIGUNGI = 1
cdef int _RULES_LIGUNGI_PSEUDO = 2

RULES_LEGACY = _RULES_LEGACY
RULES_LIGUNGI = _RULES_LIGUNGI
RULES_LIGUNGI_PSEUDO = _RULES_LIGUNGI_PSEUDO

# Fixed-size checker array cap for the rule-(1) filter context (section 4.2
# point 3): when a position has more than this many simultaneous checkers,
# the (future, U3b) per-move fast path falls back to the exact check for
# every move.  Overridable only through ``_debug_set_checker_cap`` so a test
# can force the overflow branch; production code never changes it.
cdef int _CHECKER_CAP = 16

cdef inline int _sq_index(int rank_1based, int file_1based):
    """Map 1-based (rank, file) to 0..80 matching action_encoding.sq_index."""
    return (rank_1based - 1) * 9 + (9 - file_1based)

# ---------------------------------------------------------------------------
# Direction table: 8 directions — matches gungi.js / move_gen.py exactly.
#   [NW, N, NE, E, W, SE, S, SW]
# Each entry is (dy, dx).
# ---------------------------------------------------------------------------

cdef int _DIRS[8][2]
_DIRS[0][0] = -1; _DIRS[0][1] =  1   # NW
_DIRS[1][0] = -1; _DIRS[1][1] =  0   # N
_DIRS[2][0] = -1; _DIRS[2][1] = -1   # NE
_DIRS[3][0] =  0; _DIRS[3][1] =  1   # E
_DIRS[4][0] =  0; _DIRS[4][1] = -1   # W
_DIRS[5][0] =  1; _DIRS[5][1] =  1   # SE
_DIRS[6][0] =  1; _DIRS[6][1] =  0   # S
_DIRS[7][0] =  1; _DIRS[7][1] = -1   # SW

# ---------------------------------------------------------------------------
# Probe tables: probe_pval[type_index][dir] and probe_pcarry[type_index][dir].
#
# pval=0 means direction is inactive.
# pval=99 is the sentinel for infinity (slider).
# ---------------------------------------------------------------------------

cdef int _PROBE_PVAL[14][8]
cdef int _PROBE_PCARRY[14][8]

# Helper to fill a row.
cdef void _fill_probe(int ti, int v0, int v1, int v2, int v3,
                       int v4, int v5, int v6, int v7,
                       int c0, int c1, int c2, int c3,
                       int c4, int c5, int c6, int c7):
    _PROBE_PVAL[ti][0] = v0; _PROBE_PVAL[ti][1] = v1
    _PROBE_PVAL[ti][2] = v2; _PROBE_PVAL[ti][3] = v3
    _PROBE_PVAL[ti][4] = v4; _PROBE_PVAL[ti][5] = v5
    _PROBE_PVAL[ti][6] = v6; _PROBE_PVAL[ti][7] = v7
    _PROBE_PCARRY[ti][0] = c0; _PROBE_PCARRY[ti][1] = c1
    _PROBE_PCARRY[ti][2] = c2; _PROBE_PCARRY[ti][3] = c3
    _PROBE_PCARRY[ti][4] = c4; _PROBE_PCARRY[ti][5] = c5
    _PROBE_PCARRY[ti][6] = c6; _PROBE_PCARRY[ti][7] = c7

# 0  帥 marshal:       1  1  1  1  1  1  1  1   (all pcarry=1)
_fill_probe( 0,  1, 1, 1, 1, 1, 1, 1, 1,   1,1,1,1,1,1,1,1)
# 1  大 general:       1 inf 1 inf inf 1 inf 1
_fill_probe( 1,  1,99, 1,99,99, 1,99, 1,   1,1,1,1,1,1,1,1)
# 2  中 lt_general:   inf 1 inf 1  1 inf 1 inf
_fill_probe( 2, 99, 1,99, 1, 1,99, 1,99,   1,1,1,1,1,1,1,1)
# 3  小 mj_general:    1  1  1  1  1  0  1  0
_fill_probe( 3,  1, 1, 1, 1, 1, 0, 1, 0,   1,1,1,1,1,1,1,1)
# 4  侍 warrior:       1  1  1  0  0  0  1  0
_fill_probe( 4,  1, 1, 1, 0, 0, 0, 1, 0,   1,1,1,1,1,1,1,1)
# 5  槍 lancer:        1 [1,2] 1  0  0  0  1  0
_fill_probe( 5,  1, 1, 1, 0, 0, 0, 1, 0,   1,2,1,1,1,1,1,1)
# 6  馬 rider:         0 [1,2] 0  1  1  0 [1,2] 0
_fill_probe( 6,  0, 1, 0, 1, 1, 0, 1, 0,   1,2,1,1,1,1,2,1)
# 7  忍 spy:          [1,2] 0 [1,2] 0  0 [1,2] 0 [1,2]
_fill_probe( 7,  1, 0, 1, 0, 0, 1, 0, 1,   2,1,2,1,1,2,1,2)
# 8  砦 fortress:      0  1  0  1  1  1  0  1
_fill_probe( 8,  0, 1, 0, 1, 1, 1, 0, 1,   1,1,1,1,1,1,1,1)
# 9  兵 soldier:       0  1  0  0  0  0  1  0
_fill_probe( 9,  0, 1, 0, 0, 0, 0, 1, 0,   1,1,1,1,1,1,1,1)
# 10 砲 cannon:        0  3  0  1  1  0  1  0
_fill_probe(10,  0, 3, 0, 1, 1, 0, 1, 0,   1,1,1,1,1,1,1,1)
# 11 弓 archer:        2  2  2  0  0  0  1  0
_fill_probe(11,  2, 2, 2, 0, 0, 0, 1, 0,   1,1,1,1,1,1,1,1)
# 12 筒 musketeer:     0  2  0  0  0  1  0  1
_fill_probe(12,  0, 2, 0, 0, 0, 1, 0, 1,   1,1,1,1,1,1,1,1)
# 13 謀 tactician:     1  0  1  0  0  0  1  0
_fill_probe(13,  1, 0, 1, 0, 0, 0, 1, 0,   1,1,1,1,1,1,1,1)

# ---------------------------------------------------------------------------
# SQUARES iteration order — rank 1->9, file 9->1 (matches gungi.js / utils.py)
# Stored as (rank, file) pairs, both 1-based.
# ---------------------------------------------------------------------------

cdef int _SQUARES[81][2]

cdef int _sq_idx = 0
cdef int _sq_rank, _sq_y
for _sq_rank in range(1, 10):
    for _sq_y in range(9):
        _SQUARES[_sq_idx][0] = _sq_rank
        _SQUARES[_sq_idx][1] = 9 - _sq_y
        _sq_idx += 1

# ---------------------------------------------------------------------------
# Inline helpers for board access (1-based rank/file)
# ---------------------------------------------------------------------------

cdef inline int _board_top_code(Board b, int rank, int file):
    """Return the piece code at the top of tower at 1-based (rank, file), or 0."""
    cdef int t
    cdef int r = rank - 1
    cdef int f = file - 1
    for t in range(2, -1, -1):
        if b.cells[r, f, t] != 0:
            return b.cells[r, f, t]
    return 0

cdef inline int _board_height(Board b, int rank, int file):
    """Return tower height at 1-based (rank, file)."""
    cdef int t
    cdef int r = rank - 1
    cdef int f = file - 1
    for t in range(2, -1, -1):
        if b.cells[r, f, t] != 0:
            return t + 1
    return 0

cdef inline int _type_index(int code):
    return (code - 1) >> 1

cdef inline int _color(int code):
    return (code - 1) & 1


# ---------------------------------------------------------------------------
# _get_available_squares — faithful port of move_gen._get_available_squares
#
# All coordinates are 1-based (rank 1..9, file 1..9).
# Returns a list of (rank, file) tuples for reachable squares.
# ---------------------------------------------------------------------------

cdef list _get_available_squares(
    Board b,
    int dy, int dx,        # direction
    int sy, int sx,        # start position (first square to check)
    int py, int px,        # origin piece position
    int origin_ti,         # origin piece type_index
    int origin_color,      # origin piece color (0=w, 1=b)
    int origin_tier,       # origin piece tier (1-based)
    int length,            # max steps (use 99 for inf)
    int rules,              # RULES_LEGACY/RULES_LIGUNGI/RULES_LIGUNGI_PSEUDO
):
    """Return reachable squares along direction from start, given origin piece."""
    cdef list available = []
    cdef int ry, rx, code, ti, col, tier
    cdef int fy, fx, step
    cdef int side, wing_rank, wing_file, wing_code, wing_tier
    cdef int moving_forward
    cdef int m, chk_y, chk_x
    cdef bint diag_blocked

    # -- Archer diagonal wing check --
    if origin_ti == ARCHER and abs(dy) == 1 and abs(dx) == 1:
        wing_rank = py + dy
        wing_file = px + dx
        if 1 <= wing_rank <= 9 and 1 <= wing_file <= 9:
            wing_code = _board_top_code(b, wing_rank, wing_file)
            if wing_code != 0:
                wing_tier = _board_height(b, wing_rank, wing_file)
                if wing_tier > origin_tier:
                    return []

    # -- Reverse probe: walk backward from start toward origin --
    rx = sx
    ry = sy
    while rx != px or ry != py:
        rx -= dx
        ry -= dy
        if not (1 <= ry <= 9 and 1 <= rx <= 9):
            break
        code = _board_top_code(b, ry, rx)
        if code != 0:
            tier = _board_height(b, ry, rx)
            if tier > origin_tier:
                return []

        # Color-relative "side" step and origin-square break
        side = -1 if origin_color == 1 else 1  # b=-1, w=1
        if 1 <= ry + side <= 9 and 1 <= rx <= 9:
            if ry + side == py and rx == px:
                break

    # -- Forward probe --
    fx = sx
    fy = sy
    step = 0
    while step < length:
        if fx < 1 or fx > 9 or fy < 1 or fy > 9:
            break

        # LIGUNGI rule (2): for a diagonal archer leap beyond the first
        # target, the pure-diagonal squares (m,m) for m = 2..step+1 must
        # also be no taller than the archer — same test as every other
        # archer square (docs/design/training-rules-ligungi.md 1.1). The
        # requirement set for step k contains the one for k-1, so blocking
        # here is exact: no later step can succeed either.
        if (rules != _RULES_LEGACY and origin_ti == ARCHER
                and abs(dy) == 1 and abs(dx) == 1 and step >= 1):
            diag_blocked = False
            for m in range(2, step + 2):
                chk_y = py + m * dy
                chk_x = px + m * dx
                if 1 <= chk_y <= 9 and 1 <= chk_x <= 9:
                    if _board_height(b, chk_y, chk_x) > origin_tier:
                        diag_blocked = True
                        break
            if diag_blocked:
                break

        code = _board_top_code(b, fy, fx)
        if code != 0:
            tier = _board_height(b, fy, fx)
            if tier > origin_tier:
                break

        available.append((fy, fx))

        if code != 0:
            # Piece present — check leap eligibility
            if origin_ti != CANNON and origin_ti != MUSKETEER and origin_ti != ARCHER:
                break
            # Leap pieces can only leap when moving forward
            if origin_color == 0:  # white
                moving_forward = 1 if dy < 0 else 0
            else:  # black
                moving_forward = 1 if dy > 0 else 0
            if not moving_forward:
                break

        fx += dx
        fy += dy
        step += 1

    return available


# ---------------------------------------------------------------------------
# Betrayal combinations — faithful port of move_gen._generate_combinations
# and move_gen._get_betrayal_combos.
# ---------------------------------------------------------------------------

cdef list _generate_combinations(list items):
    """Return all non-empty subsets of *items* in recursive pre-order."""
    cdef list result = []

    def helper(start, current):
        if len(current) > 0:
            result.append(list(current))
        for i in range(start, len(items)):
            current.append(items[i])
            helper(i + 1, current)
            current.pop()

    helper(0, [])
    return result


cdef list _get_betrayal_combos(Board b, int rank, int file, int color,
                               int drop_ti, int rules):
    """Return all betrayal combo subsets for a tactician move to (rank, file).

    Each combo is a list of (type_index, tier) tuples representing enemy
    pieces in the tower that can be betrayed.
    *color* is the moving player's color (0=w, 1=b).
    Coordinates are 1-based.

    *drop_ti* is the type index of the piece the move SPENDS FROM HAND before
    the conversion is paid for — the dropped piece of an arata — or -1 for a
    board move, whose tactician comes off the board and costs the hand nothing.
    See ``_qualifying_tier_mask`` for why the drop has to be counted (KOM-170).

    *rules*: under RULES_LEGACY, every non-empty subset of qualifying enemies
    is offered, as before. Under LIGUNGI (1 or 2), rule (3) is all-or-nothing
    (docs/design/training-rules-ligungi.md section 3.2, B1): the only
    conversion offered converts every enemy in the tower, and only if every
    enemy type qualifies — otherwise none is offered.
    """
    cdef int r = rank - 1
    cdef int f = file - 1
    cdef int h = _board_height(b, rank, file)
    if h == 0:
        return []

    # Collect enemies in the tower (bottom to top, preserving order).
    cdef list enemies = []
    cdef int t, code, ti, col
    for t in range(h):
        code = b.cells[r, f, t]
        if code == 0:
            continue
        ti = _type_index(code)
        col = _color(code)
        if col != color:
            enemies.append((ti, t + 1))  # (type_index, tier 1-based)

    if not enemies:
        return []

    # Count enemies by type.
    cdef dict enemy_count = {}
    for e in enemies:
        eti = e[0]
        if eti in enemy_count:
            enemy_count[eti] = enemy_count[eti] + 1
        else:
            enemy_count[eti] = 1

    # A type qualifies iff hand has count >= number of that type in tower,
    # PLUS the copy an arata of that same type has already spent (KOM-170).
    cdef list betrayal_options = []
    for eti, ecount in enemy_count.items():
        if b.hand[eti, color] >= ecount + (1 if eti == drop_ti else 0):
            for e in enemies:
                if e[0] == eti:
                    betrayal_options.append(e)

    if rules != _RULES_LEGACY:
        # [list(enemies)] is bottom-to-top order, not LEGACY's grouped-by-type
        # order; they differ only with 3 enemies of the pattern (A,B,A), which
        # no tsuke target (height <= 2) or drop target can ever hold, so the
        # order difference is unobservable here.
        if len(betrayal_options) == len(enemies):
            return [list(enemies)]
        return []

    if not betrayal_options:
        return []

    return _generate_combinations(betrayal_options)


cdef inline int _qualifying_tier_mask(Board b, int rank, int file, int color,
                                      int drop_ti):
    """Tier-mask Q of the enemies at (rank, file) that *color* may convert.

    The allocation-free twin of ``_get_betrayal_combos``' ``betrayal_options``:
    the same per-type hand test (hand count >= that type's count in the tower,
    all-or-nothing, over-strictness included), reported as a bit per tier
    instead of a list of combinations.  The legal selectors at this square are
    exactly the submasks of the returned mask, which is what lets the mask
    filler emit them without building a single python object.

    *drop_ti* is the hand type the move spends BEFORE paying for the
    conversion — the arata's dropped piece — or -1 for a board move.

    THE DROPPED PIECE IS SPENT FIRST (KOM-170).  ``cyengine.apply_move``
    applies an arata-betray as ``hand[piece_ti] -= 1`` for the placement and
    then ``hand[cap_ti] -= 1`` per converted enemy — gungi.js ``updateHand``
    semantics, docs/design/betrayal-encoding.md:153-167.  When the dropped type
    IS a converted type those two debits hit the same slot, so a hand holding
    exactly ``count`` copies pays ``count + 1`` and the slot underflows; with
    one 謀 per side that is every drop of the last 謀 onto an enemy 謀, and it
    crashed a self-play worker inside ``repetition_key`` (``hand counts must
    fit in uint8 ... min=-1``).  Requiring the extra copy is what makes the
    generated move affordable by construction.

    DIVERGENCE FROM gungi.js, DELIBERATE.  The reference filters on the hand as
    it stands BEFORE the drop (``getBetrayalCombos``, ``move_gen.ts:402-423``,
    quoted at betrayal-encoding.md:178-192) and so offers the same move; it
    does not underflow only because its hand is a LIST whose entry is deleted
    when the count reaches 0, making the second debit a silent no-op
    (``utils.update_hand``).  The reference therefore lets the mover convert an
    enemy 謀 for free, and ``tests/engine/goldens/playouts_betray.json`` records
    it playing exactly that (``新謀(9-9-3)返謀``).  Komugi's hand is a dense
    array where the same move is a negative count, which is not a position, so
    the move is refused here.  The pure-Python oracle (``move_gen.py``) still
    mirrors the reference; ``tests/rules/test_betrayal_hand_invariant.py``
    states the divergence for the rules-audit U-list.

    Mirrors ``action_encoding.qualifying_mask`` (which is TEST/COMPAT-ONLY and
    still spells the pre-KOM-170 test); coordinates are 1-based and *color* is
    the MOVER's color.
    """
    cdef int r = rank - 1
    cdef int f = file - 1
    cdef int t, u, code, code2, ti, count
    cdef int mask = 0

    for t in range(3):
        code = b.cells[r, f, t]
        if code == 0 or _color(code) == color:
            continue
        ti = _type_index(code)
        # Count this type's enemies across the whole tower (>= 1: itself).
        count = 0
        for u in range(3):
            code2 = b.cells[r, f, u]
            if (code2 != 0 and _color(code2) != color
                    and _type_index(code2) == ti):
                count += 1
        if ti == drop_ti:
            count += 1  # the drop already spent one of this type
        if b.hand[ti, color] >= count:
            mask |= 1 << t

    return mask


# ---------------------------------------------------------------------------
# SAN construction — faithful port of move_gen._create_move's SAN logic.
#
# Does NOT apply the move or produce an after-FEN (that is 5B.3).
# The '#' suffix is derived from the captured list (marshal in captured).
# ---------------------------------------------------------------------------

cdef str _build_san(
    int move_type,         # MT_ROUTE, MT_TSUKE, etc.
    int piece_ti,          # piece type_index
    int from_rank,         # 1-based, or 0 for arata
    int from_file,         # 1-based, or 0 for arata
    int from_tier,         # 1-based, or 0 for arata
    int to_rank,           # 1-based
    int to_file,           # 1-based
    int to_tier,           # 1-based
    list captured,         # list of (type_index, tier) tuples, or None/[]
    bint draft_finished,   # True if 終
):
    cdef str kanji = <str>_KANJI[piece_ti]
    cdef str from_str
    cdef str arata, capture_marker, tsuke_marker, betray_marker, draft_done
    cdef str san_suffix, san, game_over

    # From string
    if from_tier != 0:
        from_str = f"({from_rank}-{from_file}-{from_tier})"
    else:
        from_str = ""

    # Markers
    arata = "\u65b0" if move_type == MT_ARATA else ""          # 新
    capture_marker = "\u53d6" if move_type == MT_CAPTURE else ""  # 取

    # Tsuke marker
    if move_type == MT_TSUKE or (to_tier != 1 and to_tier - from_tier > 0):
        tsuke_marker = "\u4ed8"  # 付
    else:
        tsuke_marker = ""

    # Betray marker
    betray_marker = ""
    if move_type == MT_BETRAY or (move_type == MT_ARATA and captured and len(captured) > 0):
        betray_marker = "\u8fd4"  # 返
        for cap in captured:
            betray_marker += <str>_KANJI[cap[0]]

    # Draft done
    draft_done = "\u7d42" if draft_finished else ""  # 終

    # Betray suppresses tsuke
    san_suffix = betray_marker if betray_marker else tsuke_marker

    san = f"{arata}{kanji}{from_str}{capture_marker}({to_rank}-{to_file}-{to_tier}){san_suffix}{draft_done}"

    # Game-over '#' suffix: if captured list contains a marshal
    game_over = ""
    if captured:
        for cap in captured:
            if cap[0] == MARSHAL:
                game_over = "#"
                break

    return san + game_over


# ---------------------------------------------------------------------------
# Move record builder — returns a dict matching the expected interface.
# ---------------------------------------------------------------------------

cdef dict _make_move_record(
    int move_type,
    int piece_ti,
    int piece_color,
    int from_rank, int from_file, int from_tier,  # 1-based, 0 for arata
    int to_rank, int to_file, int to_tier,         # 1-based
    list captured,         # list of (type_index, tier) tuples
    bint draft_finished,
):
    cdef str san = _build_san(
        move_type, piece_ti,
        from_rank, from_file, from_tier,
        to_rank, to_file, to_tier,
        captured, draft_finished,
    )

    return {
        "from_r": from_rank - 1 if from_rank > 0 else -1,
        "from_f": from_file - 1 if from_file > 0 else -1,
        "to_r": to_rank - 1,
        "to_f": to_file - 1,
        "to_tier": to_tier,
        "move_type": move_type,
        "piece_type_index": piece_ti,
        "color": piece_color,
        "captured": captured if captured else [],
        "draft_finished": draft_finished,
        "san": san,
    }


# ---------------------------------------------------------------------------
# generate_moves_for_square — faithful port of move_gen.generate_moves_for_square
#
# Operates on the typed Board. All coordinates 1-based internally.
# Returns list of move-record dicts.
# ---------------------------------------------------------------------------

cdef list _generate_moves_for_square(Board b, int py, int px, int rules):
    """Generate all pseudo-legal moves for the piece on top of (py, px) [1-based]."""
    cdef int top_code = _board_top_code(b, py, px)
    if top_code == 0:
        return []

    cdef int pc_ti = _type_index(top_code)
    cdef int pc_color = _color(top_code)

    # Must be the side to move.
    if pc_color != b.turn:
        return []

    cdef int pc_tier = _board_height(b, py, px)

    cdef int pval, pcarry, dy, dx, sy, sx, length
    cdef int i
    cdef list reachable = []

    for i in range(8):
        pval = _PROBE_PVAL[pc_ti][i]
        pcarry = _PROBE_PCARRY[pc_ti][i]

        if pval < 1:
            continue

        dy = _DIRS[i][0]
        dx = _DIRS[i][1]

        # Flip direction for black.
        if pc_color == 1:
            dy = -dy
            dx = -dx

        if pval == 99:
            # Slider
            sy = py + dy
            sx = px + dx
            length = 99
        else:
            sy = py + pval * dy
            sx = px + dx
            length = pc_tier + pcarry - 1

        reachable.extend(
            _get_available_squares(b, dy, dx, sy, sx, py, px,
                                   pc_ti, pc_color, pc_tier, length, rules)
        )

    cdef int max_tier = 3 if b.mode == 3 else 2
    cdef bint marshal_can_stack = (b.mode >= 2)  # intermediate or advanced

    cdef list moves = []
    cdef int sr, sf  # target square (1-based)
    cdef int target_code, target_ti, target_color, target_tier, target_h
    cdef int new_tier, t, code2
    cdef list captured
    cdef bint has_enemy
    cdef list combos

    for sq in reachable:
        sr = sq[0]
        sf = sq[1]
        target_code = _board_top_code(b, sr, sf)
        target_h = _board_height(b, sr, sf)

        if target_code == 0:
            # Empty square → route to tier 1.
            moves.append(_make_move_record(
                MT_ROUTE, pc_ti, pc_color,
                py, px, pc_tier,
                sr, sf, 1,
                [], False,
            ))
        else:
            target_ti = _type_index(target_code)
            target_color = _color(target_code)
            target_tier = target_h  # top tier = height

            # -- Tsuke --
            if target_tier < max_tier and target_ti != MARSHAL:
                if pc_ti != MARSHAL or marshal_can_stack:
                    moves.append(_make_move_record(
                        MT_TSUKE, pc_ti, pc_color,
                        py, px, pc_tier,
                        sr, sf, target_tier + 1,
                        [], False,
                    ))

                    # -- Betrayal (tactician only) --
                    if pc_ti == TACTICIAN:
                        # Check if tower has any enemy pieces.
                        has_enemy = False
                        for t in range(target_h):
                            code2 = b.cells[sr - 1, sf - 1, t]
                            if code2 != 0 and _color(code2) != pc_color:
                                has_enemy = True
                                break
                        if has_enemy:
                            # A board betrayal moves the 謀 off the board, so
                            # nothing is spent from hand first: drop_ti = -1.
                            combos = _get_betrayal_combos(
                                b, sr, sf, pc_color, -1, rules
                            )
                            for combo in combos:
                                moves.append(_make_move_record(
                                    MT_BETRAY, pc_ti, pc_color,
                                    py, px, pc_tier,
                                    sr, sf, target_tier + 1,
                                    combo, False,
                                ))

            # -- Capture (enemy on top) --
            if target_color != pc_color:
                # new_tier = count of friendly pieces in tower + 1
                new_tier = 0
                for t in range(target_h):
                    code2 = b.cells[sr - 1, sf - 1, t]
                    if code2 != 0 and _color(code2) == pc_color:
                        new_tier += 1
                new_tier += 1

                # captured = all enemy pieces in tower
                captured = []
                for t in range(target_h):
                    code2 = b.cells[sr - 1, sf - 1, t]
                    if code2 != 0 and _color(code2) != pc_color:
                        captured.append((_type_index(code2), t + 1))

                moves.append(_make_move_record(
                    MT_CAPTURE, pc_ti, pc_color,
                    py, px, pc_tier,
                    sr, sf, new_tier,
                    captured, False,
                ))

    return moves


# ---------------------------------------------------------------------------
# generate_arata — faithful port of move_gen.generate_arata
#
# Generates arata (hand placement) moves for a specific piece type + color.
# All coordinates 1-based internally.
# ---------------------------------------------------------------------------

cdef list _generate_arata(Board b, int piece_ti, int piece_color, int rules):
    """Generate arata moves for piece (piece_ti, piece_color) from hand."""
    return _generate_arata_impl(b, piece_ti, piece_color, rules, 0, 0)


cdef list _generate_arata_impl(Board b, int piece_ti, int piece_color,
                                int rules, int kr, int kf):
    """Generate arata moves for piece (piece_ti, piece_color) from hand.

    Identical to the ``_generate_arata`` body except for one prune (KOM-1386
    SCOPE 1): when *kr* != 0, a placement square is skipped unless the
    dropped piece could itself reach (kr, kf) or it is a tactician dropping
    onto a tower (h > 0), which may still produce a checking betrayal.
    """

    # Must be the side to move and have pieces in hand.
    if piece_color != b.turn:
        return []
    if b.hand[piece_ti, piece_color] <= 0:
        return []

    # If marshal is still in hand, only marshal may be placed.
    if b.hand[MARSHAL, piece_color] > 0 and piece_ti != MARSHAL:
        return []

    cdef bint is_draft = (b.draft_b != 0 or b.draft_w != 0)
    cdef int max_tier = 3 if b.mode == 3 else 2

    # Determine eligible ranks.
    cdef list ranks = []
    cdef list maybe = []
    cdef int rank, file_, start, end, step
    cdef int top_code
    cdef bint has_friendly

    if is_draft:
        if piece_color == 0:  # white
            ranks = [7, 8, 9]
        else:  # black
            ranks = [1, 2, 3]
    else:
        if piece_color == 1:  # black
            start = 1; end = 9; step = 1
        else:  # white
            start = 9; end = 1; step = -1

        rank = start
        while True:
            if piece_color == 1:
                if rank > end:
                    break
            else:
                if rank < end:
                    break

            # Check if any top piece on this rank belongs to the player.
            has_friendly = False
            for file_ in range(1, 10):
                top_code = _board_top_code(b, rank, file_)
                if top_code != 0 and _color(top_code) == piece_color:
                    has_friendly = True
                    break

            if has_friendly:
                ranks.extend(maybe)
                ranks.append(rank)
                maybe = []
            else:
                maybe.append(rank)

            rank += step

    # Generate squares: for each rank, file 1..9.
    # Iterate in the canonical SQUARES order within each rank:
    # file 9, 8, ..., 1 (matching f"{rank}-{9-y}" for y in 0..8).
    # But actually in the Python code it's:
    #   squares = [f"{rank}-{i + 1}" for rank in ranks for i in range(9)]
    # which gives file 1, 2, ..., 9. Let me use that order.

    # Compute player hand count for is_last_piece check.
    cdef int player_hand_count = 0
    cdef int ti2
    for ti2 in range(14):
        player_hand_count += b.hand[ti2, piece_color]
    cdef bint is_last_piece = (player_hand_count == 1)

    cdef bint is_drafting_this_color
    if piece_color == 0:
        is_drafting_this_color = (b.draft_w != 0)
    else:
        is_drafting_this_color = (b.draft_b != 0)

    cdef list moves = []
    cdef int sr, sf, target_tier, h
    cdef int target_code, target_ti, target_color
    cdef list combos

    for rank in ranks:
        for sf in range(1, 10):
            sr = rank
            top_code = _board_top_code(b, sr, sf)
            h = _board_height(b, sr, sf)

            if top_code == 0:
                # Empty → place at tier 1.
                target_tier = 1
            else:
                target_ti = _type_index(top_code)
                target_color = _color(top_code)
                # Can stack only on own pieces, below max_tier, not on marshal.
                if (target_color == piece_color and
                        h < max_tier and
                        target_ti != MARSHAL):
                    target_tier = h + 1
                else:
                    continue
            # -- end placement check --

            if kr != 0 and not (_top_could_reach(piece_ti, piece_color, target_tier, sr, sf, kr, kf)
                                 or (piece_ti == TACTICIAN and h > 0)):
                continue

            # Get betrayal combos (tactician arata only).
            combos = []
            if piece_ti == TACTICIAN and h > 0:
                # The drop spends hand[piece_ti] before the conversion is paid
                # for, so it is counted against the same slot (KOM-170).
                combos = _get_betrayal_combos(
                    b, sr, sf, piece_color, piece_ti, rules
                )

            if is_drafting_this_color:
                if not is_last_piece:
                    # Continue-draft variant (no 終).
                    moves.append(_make_move_record(
                        MT_ARATA, piece_ti, piece_color,
                        0, 0, 0,
                        sr, sf, target_tier,
                        [], False,
                    ))
                    for combo in combos:
                        moves.append(_make_move_record(
                            MT_ARATA, piece_ti, piece_color,
                            0, 0, 0,
                            sr, sf, target_tier,
                            combo, False,
                        ))
                # Draft-finish variant (終) — always available.
                moves.append(_make_move_record(
                    MT_ARATA, piece_ti, piece_color,
                    0, 0, 0,
                    sr, sf, target_tier,
                    [], True,
                ))
                for combo in combos:
                    moves.append(_make_move_record(
                        MT_ARATA, piece_ti, piece_color,
                        0, 0, 0,
                        sr, sf, target_tier,
                        combo, True,
                    ))
            else:
                # Non-draft arata.
                moves.append(_make_move_record(
                    MT_ARATA, piece_ti, piece_color,
                    0, 0, 0,
                    sr, sf, target_tier,
                    [], False,
                ))
                for combo in combos:
                    moves.append(_make_move_record(
                        MT_ARATA, piece_ti, piece_color,
                        0, 0, 0,
                        sr, sf, target_tier,
                        combo, False,
                    ))

    return moves


# ---------------------------------------------------------------------------
# Mask-filling move enumeration (fast path — no python objects per move)
# ---------------------------------------------------------------------------

cdef void _fill_moves_for_square(Board b, int py, int px,
                                  unsigned char[::1] mask, int rules):
    """Set mask bits for all pseudo-legal moves from (py, px) [1-based]."""
    cdef int top_code = _board_top_code(b, py, px)
    if top_code == 0:
        return

    cdef int pc_ti = _type_index(top_code)
    cdef int pc_color = _color(top_code)

    if pc_color != b.turn:
        return

    cdef int pc_tier = _board_height(b, py, px)

    cdef int pval, pcarry, dy, dx, sy, sx, length
    cdef int i
    cdef list reachable = []

    for i in range(8):
        pval = _PROBE_PVAL[pc_ti][i]
        pcarry = _PROBE_PCARRY[pc_ti][i]
        if pval < 1:
            continue
        dy = _DIRS[i][0]
        dx = _DIRS[i][1]
        if pc_color == 1:
            dy = -dy
            dx = -dx
        if pval == 99:
            sy = py + dy
            sx = px + dx
            length = 99
        else:
            sy = py + pval * dy
            sx = px + dx
            length = pc_tier + pcarry - 1
        reachable.extend(
            _get_available_squares(b, dy, dx, sy, sx, py, px,
                                   pc_ti, pc_color, pc_tier, length, rules)
        )

    cdef int max_tier = 3 if b.mode == 3 else 2
    cdef bint marshal_can_stack = (b.mode >= 2)

    cdef int from_sq = _sq_index(py, px)
    cdef int sr, sf, to_sq
    cdef int target_code, target_ti, target_color, target_tier, target_h
    cdef int t, code2
    cdef int qualifying, sel, enemy_mask
    cdef bint has_enemy

    for sq in reachable:
        sr = sq[0]
        sf = sq[1]
        target_code = _board_top_code(b, sr, sf)
        target_h = _board_height(b, sr, sf)
        to_sq = _sq_index(sr, sf)

        if target_code == 0:
            # Empty → route
            mask[_A0_START + from_sq * 81 + to_sq] = 1
        else:
            target_ti = _type_index(target_code)
            target_color = _color(target_code)
            target_tier = target_h

            # Tsuke (+ betray) — A1, one id per conversion selector.
            if target_tier < max_tier and target_ti != MARSHAL:
                if pc_ti != MARSHAL or marshal_can_stack:
                    # The tsuke itself is selector 0: convert nothing.
                    mask[_A1_START + (from_sq * 4) * 81 + to_sq] = 1

                    # Betrayal (tactician only) — every selector naming none
                    # but qualifying enemies is legal, so at most three more
                    # stores and still no python object per move.
                    if pc_ti == TACTICIAN:
                        enemy_mask = 0
                        for t in range(target_h):
                            code2 = b.cells[sr - 1, sf - 1, t]
                            if code2 != 0 and _color(code2) != pc_color:
                                enemy_mask |= 1 << t
                        has_enemy = enemy_mask != 0
                        if has_enemy:
                            qualifying = _qualifying_tier_mask(
                                b, sr, sf, pc_color, -1
                            )
                            if rules == _RULES_LEGACY:
                                for sel in range(1, 4):
                                    if (sel & ~qualifying) == 0:
                                        mask[
                                            _A1_START
                                            + (from_sq * 4 + sel) * 81
                                            + to_sq
                                        ] = 1
                            elif qualifying == enemy_mask:
                                mask[
                                    _A1_START
                                    + (from_sq * 4 + enemy_mask) * 81
                                    + to_sq
                                ] = 1

            # Capture (enemy on top)
            if target_color != pc_color:
                mask[_A0_START + from_sq * 81 + to_sq] = 1


cdef void _fill_arata(Board b, int piece_ti, int piece_color,
                       unsigned char[::1] mask):
    """Set mask bits for arata moves for piece (piece_ti, piece_color).

    No *rules* argument: under LIGUNGI, all-or-nothing betrayal collapses to
    one bit (``bsel``) below because a legal drop target holds at most one
    enemy, and it is always at tier 1 — the all-or-nothing predicate and the
    LEGACY per-type test agree whenever there is only one enemy to test.
    """
    if piece_color != b.turn:
        return
    if b.hand[piece_ti, piece_color] <= 0:
        return
    if b.hand[MARSHAL, piece_color] > 0 and piece_ti != MARSHAL:
        return

    cdef bint is_draft = (b.draft_b != 0 or b.draft_w != 0)
    cdef int max_tier = 3 if b.mode == 3 else 2

    cdef list ranks = []
    cdef list maybe = []
    cdef int rank, file_, start, end, step
    cdef int top_code
    cdef bint has_friendly

    if is_draft:
        if piece_color == 0:
            ranks = [7, 8, 9]
        else:
            ranks = [1, 2, 3]
    else:
        if piece_color == 1:
            start = 1; end = 9; step = 1
        else:
            start = 9; end = 1; step = -1
        rank = start
        while True:
            if piece_color == 1:
                if rank > end:
                    break
            else:
                if rank < end:
                    break
            has_friendly = False
            for file_ in range(1, 10):
                top_code = _board_top_code(b, rank, file_)
                if top_code != 0 and _color(top_code) == piece_color:
                    has_friendly = True
                    break
            if has_friendly:
                ranks.extend(maybe)
                ranks.append(rank)
                maybe = []
            else:
                maybe.append(rank)
            rank += step

    # Player hand count for is_last_piece check
    cdef int player_hand_count = 0
    cdef int ti2
    for ti2 in range(14):
        player_hand_count += b.hand[ti2, piece_color]
    cdef bint is_last_piece = (player_hand_count == 1)

    cdef bint is_drafting_this_color
    if piece_color == 0:
        is_drafting_this_color = (b.draft_w != 0)
    else:
        is_drafting_this_color = (b.draft_b != 0)

    cdef int sr, sf, h, target_ti, target_color, to_sq
    cdef int bsel

    for rank in ranks:
        for sf in range(1, 10):
            sr = rank
            top_code = _board_top_code(b, sr, sf)
            h = _board_height(b, sr, sf)

            if top_code == 0:
                pass  # empty — can place
            else:
                target_ti = _type_index(top_code)
                target_color = _color(top_code)
                if (target_color == piece_color and
                        h < max_tier and
                        target_ti != MARSHAL):
                    pass  # can stack
                else:
                    continue

            to_sq = _sq_index(sr, sf)

            # One-bit conversion selector: a tactician dropping onto a tower
            # whose tier-1 enemy qualifies may flip it.  A legal drop target is
            # empty or friendly on top, so tier 1 is the only enemy the rules
            # can ever offer — hence one bit, not two.
            bsel = 0
            if piece_ti == TACTICIAN and h > 0:
                # Same hand test as the record path, drop included (KOM-170):
                # the filler and _generate_arata must offer the same drops.
                if _qualifying_tier_mask(b, sr, sf, piece_color, piece_ti) & 1:
                    bsel = 1

            if is_drafting_this_color:
                if not is_last_piece:
                    # Continue-draft (no 終)
                    mask[_B_START + (piece_ti * 2) * 81 + to_sq] = 1
                    if bsel:
                        mask[_B_START + (piece_ti * 2 + 1) * 81 + to_sq] = 1
                # Draft-finish (終)
                mask[_C_START + (piece_ti * 2) * 81 + to_sq] = 1
                if bsel:
                    mask[_C_START + (piece_ti * 2 + 1) * 81 + to_sq] = 1
            else:
                mask[_B_START + (piece_ti * 2) * 81 + to_sq] = 1
                if bsel:
                    mask[_B_START + (piece_ti * 2 + 1) * 81 + to_sq] = 1


# ---------------------------------------------------------------------------
# generate_all_moves — public entry point.
#
# Mirrors gungi.move_gen.generate_all_moves exactly:
#   Draft phase → only arata moves (for all hand pieces).
#   Normal play → board moves (SQUARES order) + arata moves.
#
# Hand piece iteration order must match the FEN hand order preserved in
# Board._hand_order (list of (type_index, color) tuples).
# ---------------------------------------------------------------------------

def generate_all_moves(Board b, int rules=0):
    """Generate all pseudo-legal moves for the side to move.

    Returns a list of move-record dicts, each containing at least 'san'.
    *rules* is RULES_LEGACY (0, default), RULES_LIGUNGI (1) or
    RULES_LIGUNGI_PSEUDO (2); every existing caller passes none and gets the
    byte-identical LEGACY behaviour; rules=2 is also unchanged (D1/D2:
    LIGUNGI_PSEUDO never applies the rule-(1) self-check filter). Under
    RULES_LIGUNGI in the play phase only (U3b, docs/design/
    training-rules-ligungi.md section 4), every pseudo-legal move is passed
    through the rule-(1) filter (``_rule1_move_legal_from_record``); the
    draft is exempt (rule (1) never applies there, section 1.2).
    """
    cdef bint is_draft = (b.draft_b != 0 or b.draft_w != 0)
    cdef list result = []
    cdef int i, rank, file_
    cdef int ti, col
    cdef list pseudo
    cdef dict m

    if rules < _RULES_LEGACY or rules > _RULES_LIGUNGI_PSEUDO:
        raise ValueError(f"unknown rules value: {rules!r} (expected 0, 1 or 2)")

    cdef bint use_filter = (rules == _RULES_LIGUNGI and not is_draft)
    cdef _FilterCtx ctx
    if use_filter:
        _build_filter_context_fast(b, b.turn, rules, &ctx)
        if ctx.buried:
            raise ValueError("buried marshal: non-top marshal on the board")
        if ctx.dup_marshal:
            raise ValueError("multiple marshals: a colour has more than one top marshal")
        if ctx.marshal_in_hand:
            raise ValueError("marshal in hand during the play phase")

    if is_draft:
        # Draft phase: only arata moves for all hand pieces (in FEN order).
        for hp in b._hand_order:
            ti = hp[0]
            col = hp[1]
            result.extend(_generate_arata(b, ti, col, rules))
    else:
        # Normal play: board moves in SQUARES order, then arata.
        for i in range(81):
            rank = _SQUARES[i][0]
            file_ = _SQUARES[i][1]
            pseudo = _generate_moves_for_square(b, rank, file_, rules)
            if use_filter:
                for m in pseudo:
                    if _rule1_move_legal_from_record(b, &ctx, rules, m, NULL):
                        result.append(m)
            else:
                result.extend(pseudo)

        for hp in b._hand_order:
            ti = hp[0]
            col = hp[1]
            pseudo = _generate_arata(b, ti, col, rules)
            if use_filter:
                for m in pseudo:
                    if _rule1_move_legal_from_record(b, &ctx, rules, m, NULL):
                        result.append(m)
            else:
                result.extend(pseudo)

    return result


# ---------------------------------------------------------------------------
# fill_legal_mask — native fast path (no python objects per move)
# ---------------------------------------------------------------------------

cpdef void fill_legal_mask(Board b, unsigned char[::1] mask, int rules=0):
    """Fill *mask* (length ACTION_SIZE=37341, pre-zeroed) with 1s for legal moves.

    Same move enumeration as generate_all_moves but emits action ids inline
    via integer arithmetic — no dicts, no SAN strings, no python per-move,
    for rules 0/2 (byte-identical to every prior caller). The conversion
    selectors (KOM-028) are emitted here too: the filler and the record path
    must agree exactly about which of them are legal.
    *rules* is RULES_LEGACY (0, default), RULES_LIGUNGI (1) or
    RULES_LIGUNGI_PSEUDO (2). Under RULES_LIGUNGI in the play phase (U3b),
    each pseudo-legal move record is filtered by the same rule-(1) decision
    the record path uses (``_rule1_move_legal_from_record``) and the
    survivors' ids are set via ``_encode_move_record`` — the mask and the
    record path (``generate_all_moves``) must always agree exactly (D2).
    """
    cdef bint is_draft = (b.draft_b != 0 or b.draft_w != 0)
    cdef int i, rank, file_
    cdef int ti, col
    cdef list pseudo
    cdef dict m

    if rules < _RULES_LEGACY or rules > _RULES_LIGUNGI_PSEUDO:
        raise ValueError(f"unknown rules value: {rules!r} (expected 0, 1 or 2)")

    cdef bint use_filter = (rules == _RULES_LIGUNGI and not is_draft)
    cdef _FilterCtx ctx
    if use_filter:
        _build_filter_context_fast(b, b.turn, rules, &ctx)
        if ctx.buried:
            raise ValueError("buried marshal: non-top marshal on the board")
        if ctx.dup_marshal:
            raise ValueError("multiple marshals: a colour has more than one top marshal")
        if ctx.marshal_in_hand:
            raise ValueError("marshal in hand during the play phase")

    if is_draft:
        for hp in b._hand_order:
            ti = hp[0]
            col = hp[1]
            _fill_arata(b, ti, col, mask)
    elif use_filter:
        for i in range(81):
            rank = _SQUARES[i][0]
            file_ = _SQUARES[i][1]
            pseudo = _generate_moves_for_square(b, rank, file_, rules)
            for m in pseudo:
                if _rule1_move_legal_from_record(b, &ctx, rules, m, NULL):
                    mask[_encode_move_record(m)] = 1
        for hp in b._hand_order:
            ti = hp[0]
            col = hp[1]
            pseudo = _generate_arata(b, ti, col, rules)
            for m in pseudo:
                if _rule1_move_legal_from_record(b, &ctx, rules, m, NULL):
                    mask[_encode_move_record(m)] = 1
    else:
        for i in range(81):
            rank = _SQUARES[i][0]
            file_ = _SQUARES[i][1]
            _fill_moves_for_square(b, rank, file_, mask, rules)

        for hp in b._hand_order:
            ti = hp[0]
            col = hp[1]
            _fill_arata(b, ti, col, mask)


def has_legal_move(Board b, int rules):
    """Return whether the side to move has at least one legal move, with
    early exit (design 4.2 "Entry points"; D8: this is what ``win_state``
    uses instead of a second escape scan). *rules* is RULES_LEGACY (0),
    RULES_LIGUNGI (1) or RULES_LIGUNGI_PSEUDO (2); unlike
    ``generate_all_moves``/``fill_legal_mask`` there is no useful default
    (every caller must say which profile it wants).

    Under RULES_LIGUNGI in the play phase, drops are tried before board
    moves (design: "When not in check it tries drops first: any eligible
    drop square is an immediate accept") — not-in-check drops always pass
    the rule-(1) filter (L4), so this is also the cheapest case to find.
    """
    if rules < _RULES_LEGACY or rules > _RULES_LIGUNGI_PSEUDO:
        raise ValueError(f"unknown rules value: {rules!r} (expected 0, 1 or 2)")

    cdef bint is_draft = (b.draft_b != 0 or b.draft_w != 0)
    cdef int i, rank, file_, ti, col
    cdef dict m
    cdef _FilterCtx ctx

    if rules == _RULES_LIGUNGI and not is_draft:
        _build_filter_context_fast(b, b.turn, rules, &ctx)
        if ctx.buried:
            raise ValueError("buried marshal: non-top marshal on the board")
        if ctx.dup_marshal:
            raise ValueError("multiple marshals: a colour has more than one top marshal")
        if ctx.marshal_in_hand:
            raise ValueError("marshal in hand during the play phase")
        for hp in b._hand_order:
            ti = hp[0]
            col = hp[1]
            for m in _generate_arata(b, ti, col, rules):
                if _rule1_move_legal_from_record(b, &ctx, rules, m, NULL):
                    return True
        for i in range(81):
            rank = _SQUARES[i][0]
            file_ = _SQUARES[i][1]
            for m in _generate_moves_for_square(b, rank, file_, rules):
                if _rule1_move_legal_from_record(b, &ctx, rules, m, NULL):
                    return True
        return False

    if is_draft:
        for hp in b._hand_order:
            ti = hp[0]
            col = hp[1]
            if _generate_arata(b, ti, col, rules):
                return True
        return False

    for i in range(81):
        rank = _SQUARES[i][0]
        file_ = _SQUARES[i][1]
        if _generate_moves_for_square(b, rank, file_, rules):
            return True
    for hp in b._hand_order:
        ti = hp[0]
        col = hp[1]
        if _generate_arata(b, ti, col, rules):
            return True
    return False


# ---------------------------------------------------------------------------
# U3a (KOM-1127): fast-path primitives for the rule-(1) self-check filter
# (docs/design/training-rules-ligungi.md section 4). This unit adds the
# primitives only — ``_ray_reaches``, the fast in-check ``in_check_rules``,
# the per-position filter context, and the test hooks. It does NOT wire any
# filter into ``generate_all_moves``/``fill_legal_mask`` above: their output
# is unchanged for every rules value (that wiring is KOM-1128, U3b).
#
# ``_ray_reaches`` and ``_walk_reaches`` are cymovegen's own copy of the
# direction walk (D7: fast-path helpers live in cymovegen only), matching
# ``_get_available_squares`` move-for-move but specialised to a single
# target square and instrumented to record the readset (section 4.1,
# "Readset definition", review F11) instead of building a move list.
# ---------------------------------------------------------------------------

cdef bint _direction_admits(int sy, int sx, int dy, int dx, int length,
                             int tr, int tf):
    """Cheap geometric prefilter (section 4.2 point 2): would the ray from
    (sy,sx) stepping by (dy,dx) for up to *length* squares ever land on
    (tr,tf), ignoring board content entirely? A safe superset of "reaches" —
    the real walk (``_walk_reaches``) still has to confirm nothing blocks it.
    """
    cdef int y = sy, x = sx, steps = 0
    while steps < length:
        if y < 1 or y > 9 or x < 1 or x > 9:
            return False
        if y == tr and x == tf:
            return True
        y += dy
        x += dx
        steps += 1
    return False


cdef inline void _rs_add(unsigned long long *lo, unsigned long long *hi,
                          int r, int f):
    """Set the bit for 1-based (r,f) in the two-word 81-bit readset mask."""
    cdef int sq = _sq_index(r, f)
    if sq < 64:
        lo[0] |= (<unsigned long long>1) << sq
    else:
        hi[0] |= (<unsigned long long>1) << (sq - 64)


cdef inline bint _rs_get_sq(unsigned long long lo, unsigned long long hi,
                             int sq):
    if sq < 64:
        return (lo >> sq) & 1
    return (hi >> (sq - 64)) & 1


cdef object _mask_to_frozenset(unsigned long long lo, unsigned long long hi):
    """Debug-hook-only conversion of a readset mask to a frozenset of 1-based
    (rank, file) tuples. Never called on the hot path (fill_legal_mask /
    generate_all_moves / has_legal_move) -- only by the ``_debug_*`` hooks,
    which exist to let a test inspect what the non-allocating hot path saw.
    """
    cdef set out = set()
    cdef int sq, r, f
    for sq in range(81):
        if _rs_get_sq(lo, hi, sq):
            r = sq // 9 + 1
            f = 9 - (sq % 9)
            out.add((r, f))
    return frozenset(out)


cdef bint _walk_reaches_fast(Board b, int dy, int dx, int sy, int sx,
                              int py, int px, int origin_ti, int origin_color,
                              int origin_tier, int length, int rules,
                              int tr, int tf, bint record_readset,
                              unsigned long long *out_lo,
                              unsigned long long *out_hi):
    """Non-allocating twin of the old ``_walk_reaches`` (review F5): walks one
    direction from (py,px), exactly like ``_get_available_squares``, stopping
    as soon as (tr,tf) is reached. When *record_readset*, every square
    actually read (wing, reverse-probe, LIGUNGI checkpoint and forward
    squares) is OR'd into the caller's ``(*out_lo, *out_hi)`` mask -- no set,
    frozenset or tuple is built on this path.
    """
    cdef int rx, ry, code, tier
    cdef int fx, fy, step
    cdef int side, wing_rank, wing_file, wing_code, wing_tier
    cdef int moving_forward, m, chk_y, chk_x
    cdef bint diag_blocked

    # -- Archer diagonal wing check --
    if origin_ti == ARCHER and abs(dy) == 1 and abs(dx) == 1:
        wing_rank = py + dy
        wing_file = px + dx
        if 1 <= wing_rank <= 9 and 1 <= wing_file <= 9:
            if record_readset:
                _rs_add(out_lo, out_hi, wing_rank, wing_file)
            wing_code = _board_top_code(b, wing_rank, wing_file)
            if wing_code != 0:
                wing_tier = _board_height(b, wing_rank, wing_file)
                if wing_tier > origin_tier:
                    return False

    # -- Reverse probe --
    rx = sx
    ry = sy
    while rx != px or ry != py:
        rx -= dx
        ry -= dy
        if not (1 <= ry <= 9 and 1 <= rx <= 9):
            break
        if record_readset:
            _rs_add(out_lo, out_hi, ry, rx)
        code = _board_top_code(b, ry, rx)
        if code != 0:
            tier = _board_height(b, ry, rx)
            if tier > origin_tier:
                return False
        side = -1 if origin_color == 1 else 1
        if 1 <= ry + side <= 9 and 1 <= rx <= 9:
            if ry + side == py and rx == px:
                break

    # -- Forward probe --
    fx = sx
    fy = sy
    step = 0
    while step < length:
        if fx < 1 or fx > 9 or fy < 1 or fy > 9:
            break

        if (rules != _RULES_LEGACY and origin_ti == ARCHER
                and abs(dy) == 1 and abs(dx) == 1 and step >= 1):
            diag_blocked = False
            for m in range(2, step + 2):
                chk_y = py + m * dy
                chk_x = px + m * dx
                if 1 <= chk_y <= 9 and 1 <= chk_x <= 9:
                    if record_readset:
                        _rs_add(out_lo, out_hi, chk_y, chk_x)
                    if _board_height(b, chk_y, chk_x) > origin_tier:
                        diag_blocked = True
                        break
            if diag_blocked:
                break

        code = _board_top_code(b, fy, fx)
        if record_readset:
            # Inclusive of the first blocker (section 4.1 readset
            # definition): its height is read and decides the stop, so it
            # must be in the certificate even though it isn't "reached".
            _rs_add(out_lo, out_hi, fy, fx)
        if code != 0:
            tier = _board_height(b, fy, fx)
            if tier > origin_tier:
                break

        if fy == tr and fx == tf:
            return True

        if code != 0:
            if origin_ti != CANNON and origin_ti != MUSKETEER and origin_ti != ARCHER:
                break
            if origin_color == 0:
                moving_forward = 1 if dy < 0 else 0
            else:
                moving_forward = 1 if dy > 0 else 0
            if not moving_forward:
                break

        fx += dx
        fy += dy
        step += 1

    return False


cdef bint _ray_reaches_fast(Board b, int py, int px, int tr, int tf,
                             int rules, bint record_readset,
                             unsigned long long *out_lo,
                             unsigned long long *out_hi):
    """Non-allocating twin of the old ``_ray_reaches`` (review F5): does the
    top at (py,px) [1-based] reach square (tr,tf) under *rules*?

    ``(*out_lo, *out_hi)`` is always reset to 0 and then filled with the
    81-bit readset mask (section 4.1 "Readset definition") when
    *record_readset*; otherwise it stays 0 and no board-read bookkeeping is
    done at all (the ``in_check_rules``/``_in_check_fast`` hot path passes
    False). By L1, at most one of the piece's active directions can contain
    (tr,tf), so at most one direction is ever walked with a real board read.
    This is the ONLY reach primitive in the module -- the hot path
    (``_rule1_move_legal_from_record`` / ``_exact_recheck`` / the fast
    in-check) and the ``_debug_ray_reaches``/``_debug_context`` test hooks
    all call this same function, converting to Python objects only at the
    debug-hook boundary.
    """
    out_lo[0] = 0
    out_hi[0] = 0
    cdef int top_code = _board_top_code(b, py, px)
    if top_code == 0:
        return False

    cdef int ti = _type_index(top_code)
    cdef int color = _color(top_code)
    cdef int tier = _board_height(b, py, px)
    if record_readset:
        _rs_add(out_lo, out_hi, py, px)
        _rs_add(out_lo, out_hi, tr, tf)

    cdef int i, pval, pcarry, dy, dx, sy, sx, length
    cdef bint reaches

    for i in range(8):
        pval = _PROBE_PVAL[ti][i]
        pcarry = _PROBE_PCARRY[ti][i]
        if pval < 1:
            continue

        dy = _DIRS[i][0]
        dx = _DIRS[i][1]
        if color == 1:
            dy = -dy
            dx = -dx

        if pval == 99:
            sy = py + dy
            sx = px + dx
            length = 99
        else:
            sy = py + pval * dy
            sx = px + dx
            length = tier + pcarry - 1

        if not _direction_admits(sy, sx, dy, dx, length, tr, tf):
            continue

        reaches = _walk_reaches_fast(b, dy, dx, sy, sx, py, px, ti, color,
                                      tier, length, rules, tr, tf,
                                      record_readset, out_lo, out_hi)
        if reaches:
            return True

    return False


cdef bint _top_could_reach(int ti, int color, int tier, int pr, int pf,
                            int kr, int kf):
    """Section 4.2 point 2's geometric prefilter, for a top of type *ti*,
    *color*, *tier* at (pr,pf): could any active direction's ray contain
    (kr,kf)? Pure geometry, no board reads.
    """
    cdef int i, pval, pcarry, dy, dx, sy, sx, length
    for i in range(8):
        pval = _PROBE_PVAL[ti][i]
        pcarry = _PROBE_PCARRY[ti][i]
        if pval < 1:
            continue
        dy = _DIRS[i][0]
        dx = _DIRS[i][1]
        if color == 1:
            dy = -dy
            dx = -dx
        if pval == 99:
            sy = pr + dy
            sx = pf + dx
            length = 99
        else:
            sy = pr + pval * dy
            sx = pf + dx
            length = tier + pcarry - 1
        if _direction_admits(sy, sx, dy, dx, length, kr, kf):
            return True
    return False


cdef void _check_p0(Board b, int rules) except *:
    """Precondition P0 (section 4.1): every marshal is the top of its tower.

    LEGACY is unchanged — no raise. Under LIGUNGI/LIGUNGI_PSEUDO, raise
    ``ValueError`` on a buried marshal of either colour, on more than one
    top marshal of the same colour, or on a marshal in hand during the play
    phase (review F4/F5: all three are FEN-only states the oracles disagree
    on; none is reachable from the initial position by playing moves).
    """
    if rules == _RULES_LEGACY:
        return
    cdef int r, f, t, code, h
    cdef int marshal_count[2]
    marshal_count[0] = 0
    marshal_count[1] = 0
    for r in range(9):
        for f in range(9):
            h = 0
            for t in range(3):
                if b.cells[r, f, t] != 0:
                    h = t + 1
            for t in range(3):
                code = b.cells[r, f, t]
                if code != 0 and _type_index(code) == MARSHAL:
                    if (t + 1) != h:
                        raise ValueError(
                            f"buried marshal: color={_color(code)} at "
                            f"({r + 1}-{f + 1}), tier {t + 1} of {h}"
                        )
                    marshal_count[_color(code)] += 1
    if marshal_count[0] > 1 or marshal_count[1] > 1:
        raise ValueError(
            f"multiple marshals: white={marshal_count[0]} "
            f"black={marshal_count[1]}"
        )
    if (b.draft_w == 0 and b.draft_b == 0
            and (b.hand[MARSHAL, 0] > 0 or b.hand[MARSHAL, 1] > 0)):
        raise ValueError("marshal in hand during the play phase")


cdef bint _p0_holds(Board b):
    """Non-raising mirror of ``_check_p0``'s three conditions (KOM-1389):
    returns False exactly where ``_check_p0`` would raise under a non-LEGACY
    rules value (buried marshal, duplicate top marshal, marshal in hand
    during the play phase). Applies independent of *rules* and never raises.
    """
    cdef int r, f, t, code, h
    cdef int marshal_count[2]
    marshal_count[0] = 0
    marshal_count[1] = 0
    for r in range(9):
        for f in range(9):
            h = 0
            for t in range(3):
                if b.cells[r, f, t] != 0:
                    h = t + 1
            for t in range(3):
                code = b.cells[r, f, t]
                if code != 0 and _type_index(code) == MARSHAL:
                    if (t + 1) != h:
                        return False
                    marshal_count[_color(code)] += 1
    if marshal_count[0] > 1 or marshal_count[1] > 1:
        return False
    if (b.draft_w == 0 and b.draft_b == 0
            and (b.hand[MARSHAL, 0] > 0 or b.hand[MARSHAL, 1] > 0)):
        return False
    return True


cdef bint _in_check_fast(Board b, int color, int rules):
    """The fast in-check: locate *color*'s marshal top (if any), then test
    whether any opposite-colour top's ``_ray_reaches_fast`` it.
    """
    cdef int opposite = 1 - color
    cdef int i, rank, file_, top_code
    cdef int kr = -1, kf = -1
    cdef unsigned long long dummy_lo, dummy_hi

    for i in range(81):
        rank = _SQUARES[i][0]
        file_ = _SQUARES[i][1]
        top_code = _board_top_code(b, rank, file_)
        if (top_code != 0 and _type_index(top_code) == MARSHAL
                and _color(top_code) == color):
            kr = rank
            kf = file_
            break

    if kr == -1:
        return False

    for i in range(81):
        rank = _SQUARES[i][0]
        file_ = _SQUARES[i][1]
        top_code = _board_top_code(b, rank, file_)
        if top_code == 0 or _color(top_code) != opposite:
            continue
        if _ray_reaches_fast(b, rank, file_, kr, kf, rules, False,
                              &dummy_lo, &dummy_hi):
            return True

    return False


def in_check_rules(Board b, int color, int rules):
    """Public: the FAST in-check for *color* (0=w, 1=b) under *rules*.

    *rules* is RULES_LEGACY (0), RULES_LIGUNGI (1) or RULES_LIGUNGI_PSEUDO
    (2). D2: this stays the fast path for every rules value — unlike
    ``cyengine.in_check``, which stays the slow list-based oracle. Under
    LIGUNGI/LIGUNGI_PSEUDO, raises ``ValueError`` on a buried marshal (P0);
    LEGACY is unchanged (same top-only blind spot as every other oracle
    here).
    """
    if rules < _RULES_LEGACY or rules > _RULES_LIGUNGI_PSEUDO:
        raise ValueError(f"unknown rules value: {rules!r} (expected 0, 1 or 2)")
    _check_p0(b, rules)
    return _in_check_fast(b, color, rules)


cdef list _checking_moves_oracle(Board b, int rules):
    """2a's body verbatim (KOM-1389 fallback): ``[m for m in
    generate_all_moves(b, rules) if in_check_rules(c, 1 - b.turn, rules)]``,
    where ``c = b.copy(); _apply_move(c, m)``. Exact on every input,
    including P0-invalid and draft positions, and raises whatever
    ``in_check_rules`` raises.
    """
    cdef list result = []
    cdef Board c
    for m in generate_all_moves(b, rules):
        c = b.copy()
        _apply_move(c, m)
        if in_check_rules(c, 1 - b.turn, rules):
            result.append(m)
    return result


def generate_checking_moves(Board b, int rules):
    """The check-only generator (design section 9, Units 2a/2b; lives in
    this module per R4/D7). Contract (unchanged since 2a): the oracle's
    list, ``[m for m in generate_all_moves(b, rules) if
    in_check_rules(after(m), opp, rules)]`` (section 3), *opp* = the side NOT
    to move in *b*, in ``generate_all_moves``'s order. This body (KOM-1386,
    U11) is the reverse-probe implementation behind that signature: every
    pseudo-legal record is cheaply classified as a checking CANDIDATE or
    not, and only candidates pay for ``b.copy()`` + ``_apply_move`` +
    ``in_check_rules``.

    Soundness (KOM-1386 SCOPE 3): ``in_check_rules(child)`` holds iff some
    top of the mover's colour ``_ray_reaches_fast``'s opp's marshal in the
    child. A top P of the mover's colour that neither moved nor was covered
    reaches in the child iff it reaches in *b*, unless the move changed a
    square in P's readset (the set of squares whose top or height P's walk
    reads) -- so ``pre_check`` aside, no such P reaches in *b* at all (it
    would already be reaching opp's marshal pre-move). A board move changes
    only its origin (vacated or lowered) and its destination. Adding
    occupancy or height never turns a False walk True: wing, reverse and
    checkpoint squares only block when higher; forward squares only stop or
    are passed -- so route, tsuke and drop destinations need no readset
    test. Captures and betrayals at the destination remove or convert a
    blocker there, so they ARE tested against R (conservative). The moved
    piece itself, an uncovered piece revealed by vacating its cover, and
    betrayal conversions (the converted piece's own reach, at its own tier)
    are each covered by their own candidate test; converted pieces that stay
    below the top never attack.

    KOM-1389: the reverse-probe fast path above runs only on P0-valid
    play-phase input; the draft, and any P0-invalid input (buried marshal,
    duplicate top marshal, marshal in hand during play), takes
    ``_checking_moves_oracle`` instead, which is exact (and raises exactly
    where the oracle raises) on every input.
    """
    cdef bint is_draft = (b.draft_b != 0 or b.draft_w != 0)
    if rules < _RULES_LEGACY or rules > _RULES_LIGUNGI_PSEUDO:
        raise ValueError(f"unknown rules value: {rules!r} (expected 0, 1 or 2)")

    if is_draft or not _p0_holds(b):
        return _checking_moves_oracle(b, rules)

    cdef bint use_filter = (rules == _RULES_LIGUNGI and not is_draft)
    cdef _FilterCtx ctx
    if use_filter:
        _build_filter_context_fast(b, b.turn, rules, &ctx)
        if ctx.buried:
            raise ValueError("buried marshal: non-top marshal on the board")
        if ctx.dup_marshal:
            raise ValueError("multiple marshals: a colour has more than one top marshal")
        if ctx.marshal_in_hand:
            raise ValueError("marshal in hand during the play phase")

    cdef int opp = 1 - b.turn
    cdef int color = b.turn
    cdef int i, rank, file_, top_code
    cdef int kr = -1, kf = -1
    for i in range(81):
        rank = _SQUARES[i][0]
        file_ = _SQUARES[i][1]
        top_code = _board_top_code(b, rank, file_)
        if (top_code != 0 and _type_index(top_code) == MARSHAL
                and _color(top_code) == opp):
            kr = rank
            kf = file_
            break
    if kr == -1:
        return _checking_moves_oracle(b, rules)

    cdef bint pre_check = _in_check_fast(b, opp, rules)

    cdef unsigned long long rlo = 0, rhi = 0
    cdef unsigned long long plo, phi
    cdef bint uncovered[10][10]
    cdef int r, f, h, code_below, ti_below, sq

    if not is_draft:
        for r in range(10):
            for f in range(10):
                uncovered[r][f] = False
        for r in range(1, 10):
            for f in range(1, 10):
                top_code = _board_top_code(b, r, f)
                if top_code != 0 and _color(top_code) == color:
                    _ray_reaches_fast(b, r, f, kr, kf, rules, True, &plo, &phi)
                    sq = _sq_index(r, f)
                    if sq < 64:
                        plo &= ~((<unsigned long long>1) << sq)
                    else:
                        phi &= ~((<unsigned long long>1) << (sq - 64))
                    rlo |= plo
                    rhi |= phi

                h = _board_height(b, r, f)
                if h >= 2:
                    code_below = b.cells[r - 1, f - 1, h - 2]
                    if code_below != 0 and _color(code_below) == color:
                        ti_below = _type_index(code_below)
                        if _top_could_reach(ti_below, color, h - 1, r, f, kr, kf):
                            uncovered[r][f] = True

    cdef list result = []
    cdef dict m
    cdef Board c
    cdef list pseudo, captured
    cdef object cap
    cdef int to_r1, to_f1, from_r1, from_f1, mt, to_tier, piece_ti, cap_ti, cap_tier
    cdef bint is_candidate

    if not is_draft:
        for i in range(81):
            rank = _SQUARES[i][0]
            file_ = _SQUARES[i][1]
            pseudo = _generate_moves_for_square(b, rank, file_, rules)
            for m in pseudo:
                if use_filter and not _rule1_move_legal_from_record(b, &ctx, rules, m, NULL):
                    continue

                from_r1 = m["from_r"] + 1
                from_f1 = m["from_f"] + 1
                to_r1 = m["to_r"] + 1
                to_f1 = m["to_f"] + 1
                mt = m["move_type"]
                piece_ti = m["piece_type_index"]
                to_tier = m["to_tier"]

                is_candidate = pre_check
                if not is_candidate:
                    is_candidate = _top_could_reach(
                        piece_ti, color, to_tier, to_r1, to_f1, kr, kf)
                if not is_candidate and mt == MT_BETRAY:
                    captured = m["captured"]
                    for cap in captured:
                        cap_ti = cap[0]
                        cap_tier = cap[1]
                        if _top_could_reach(cap_ti, color, cap_tier, to_r1, to_f1, kr, kf):
                            is_candidate = True
                            break
                if not is_candidate:
                    sq = _sq_index(from_r1, from_f1)
                    is_candidate = _rs_get_sq(rlo, rhi, sq)
                if not is_candidate:
                    is_candidate = uncovered[from_r1][from_f1]
                if not is_candidate and (mt == MT_CAPTURE or mt == MT_BETRAY):
                    sq = _sq_index(to_r1, to_f1)
                    is_candidate = _rs_get_sq(rlo, rhi, sq)

                if is_candidate:
                    c = b.copy()
                    _apply_move(c, m)
                    if in_check_rules(c, opp, rules):
                        result.append(m)

    cdef int ti, col
    cdef list arata_pseudo
    for hp in b._hand_order:
        ti = hp[0]
        col = hp[1]
        if pre_check:
            arata_pseudo = _generate_arata_impl(b, ti, col, rules, 0, 0)
        else:
            arata_pseudo = _generate_arata_impl(b, ti, col, rules, kr, kf)
        if use_filter:
            pseudo = []
            for m in arata_pseudo:
                if _rule1_move_legal_from_record(b, &ctx, rules, m, NULL):
                    pseudo.append(m)
            arata_pseudo = pseudo

        for m in arata_pseudo:
            to_r1 = m["to_r"] + 1
            to_f1 = m["to_f"] + 1
            mt = m["move_type"]
            piece_ti = m["piece_type_index"]
            to_tier = m["to_tier"]

            is_candidate = pre_check
            if not is_candidate:
                is_candidate = _top_could_reach(
                    piece_ti, color, to_tier, to_r1, to_f1, kr, kf)
            if not is_candidate:
                captured = m["captured"]
                for cap in captured:
                    cap_ti = cap[0]
                    cap_tier = cap[1]
                    if _top_could_reach(cap_ti, color, cap_tier, to_r1, to_f1, kr, kf):
                        is_candidate = True
                        break

            if is_candidate:
                c = b.copy()
                _apply_move(c, m)
                if in_check_rules(c, opp, rules):
                    result.append(m)

    return result


cdef int _CTX_CHECKER_SLOTS = 16


cdef struct _FilterCtx:
    bint has_marshal
    bint buried
    bint dup_marshal
    bint marshal_in_hand
    bint overflow
    int kr
    int kf
    int n_to
    int to_pr[81]
    int to_pf[81]
    int to_ti[81]
    int to_tier[81]
    int n_pk
    int pk_pr[81]
    int pk_pf[81]
    int pk_ti[81]
    int pk_tier[81]
    int checker_count
    int n_checkers_stored
    int chk_pr[16]
    int chk_pf[16]
    unsigned long long chk_r_lo[16]
    unsigned long long chk_r_hi[16]
    unsigned long long R_lo
    unsigned long long R_hi


cdef struct _PathCounters:
    long fast_accept
    long l5_reject
    long exact_candidates_reveal
    long exact_capture_d_in_r
    long exact_candidates_other
    long exact_candidates_in_check
    long exact_full
    long drop_accepted_in_check
    long drop_rejected_in_check
    long double_check


cdef void _build_filter_context_fast(Board b, int color, int rules,
                                      _FilterCtx *ctx):
    """Section 4.2 steps 1-3: the per-position rule-(1) filter context for
    *color* (the side about to move) -- non-allocating twin of the old
    (U3a) ``_build_filter_context`` (review F5): every list/set/frozenset
    becomes a fixed C array plus a count, and every readset becomes a
    81-bit two-word mask via ``_ray_reaches_fast``.

    Fills *ctx* in place:
      - has_marshal: whether *color* has a marshal on top somewhere;
      - kr, kf: 1-based marshal square (0, 0 if none);
      - to_*[0:n_to]: every opposite-colour top (point 1's T_O);
      - pk_*[0:n_pk]: the T_O members whose geometric pattern admits
        (kr, kf) (point 2's prefilter) -- P_K;
      - chk_*[0:n_checkers_stored]: up to ``_CTX_CHECKER_SLOTS`` (16) P_K
        members that actually reach (kr, kf) -- the checkers (point 3).
        ``checker_count`` is the TRUE (uncapped) count; once it exceeds the
        cap (``_CHECKER_CAP``, overridable by ``_debug_set_checker_cap``,
        or the 16-slot storage itself), ``overflow`` is set and the caller
        must fall back to the exact path for every move (point 3's "on
        overflow every move takes the exact path");
      - R_lo/R_hi: the OR of the readset of EVERY P_K walk (design 4.2 step
        3, lemma L6), not only the checkers' -- L6's fast-accept needs it
        when NOT in check, where no checker exists but R must still certify
        the result;
      - buried: True on a P0 violation (non-top marshal, either colour);
        the caller raises before touching the rest.
      - dup_marshal: True when either colour has more than one top marshal
        (review F5: a FEN-only state where this context would otherwise keep
        the LAST one in row-major scan order while ``_in_check_fast`` and
        cyengine keep the FIRST in SQUARES order -- the two oracles would
        disagree about which square is "the" king). The caller raises
        rather than silently picking either marshal.
      - marshal_in_hand: True when either colour's marshal is in hand while
        the position is NOT in the draft (review F4: a FEN-only state --
        captured pieces never return to hand, so this cannot arise from
        play -- where ``ctx.has_marshal`` would otherwise be False for that
        colour and the filter would wrongly "apply no filter", point 1, to
        every move including one that drops into an attack on the square
        the absent marshal would have occupied). The caller raises.
    If *color* has no marshal on top (a marshal-captured position), leaves
    has_marshal False and every count at 0 -- "apply no filter" (point 1).
    """
    cdef int r, f, t, code, ti, h
    cdef int opposite = 1 - color
    cdef int marshal_count[2]
    cdef bint is_draft = (b.draft_b != 0 or b.draft_w != 0)

    ctx.has_marshal = False
    ctx.buried = False
    ctx.dup_marshal = False
    ctx.marshal_in_hand = False
    ctx.overflow = False
    ctx.kr = 0
    ctx.kf = 0
    ctx.n_to = 0
    ctx.n_pk = 0
    ctx.checker_count = 0
    ctx.n_checkers_stored = 0
    ctx.R_lo = 0
    ctx.R_hi = 0
    marshal_count[0] = 0
    marshal_count[1] = 0

    for r in range(9):
        for f in range(9):
            h = 0
            for t in range(3):
                if b.cells[r, f, t] != 0:
                    h = t + 1
            for t in range(3):
                code = b.cells[r, f, t]
                if code == 0:
                    continue
                if _type_index(code) == MARSHAL:
                    if (t + 1) != h:
                        ctx.buried = True
                    else:
                        marshal_count[_color(code)] += 1
                        if _color(code) == color:
                            # Row-major (r, f) scan, so with two top
                            # marshals of *color* this keeps the LAST one
                            # seen -- see dup_marshal above.
                            ctx.has_marshal = True
                            ctx.kr = r + 1
                            ctx.kf = f + 1
            if h > 0:
                code = b.cells[r, f, h - 1]
                if _color(code) == opposite:
                    ctx.to_pr[ctx.n_to] = r + 1
                    ctx.to_pf[ctx.n_to] = f + 1
                    ctx.to_ti[ctx.n_to] = _type_index(code)
                    ctx.to_tier[ctx.n_to] = h
                    ctx.n_to += 1

    if ctx.buried and rules != _RULES_LEGACY:
        return
    if rules != _RULES_LEGACY:
        if marshal_count[0] > 1 or marshal_count[1] > 1:
            ctx.dup_marshal = True
            return
        if not is_draft and (b.hand[MARSHAL, 0] > 0 or b.hand[MARSHAL, 1] > 0):
            ctx.marshal_in_hand = True
            return
    if not ctx.has_marshal:
        return

    cdef int i, pr, pf
    cdef bint reaches
    cdef unsigned long long rs_lo, rs_hi

    for i in range(ctx.n_to):
        ti = ctx.to_ti[i]
        h = ctx.to_tier[i]
        pr = ctx.to_pr[i]
        pf = ctx.to_pf[i]
        if _top_could_reach(ti, opposite, h, pr, pf, ctx.kr, ctx.kf):
            ctx.pk_pr[ctx.n_pk] = pr
            ctx.pk_pf[ctx.n_pk] = pf
            ctx.pk_ti[ctx.n_pk] = ti
            ctx.pk_tier[ctx.n_pk] = h
            ctx.n_pk += 1

    for i in range(ctx.n_pk):
        pr = ctx.pk_pr[i]
        pf = ctx.pk_pf[i]
        reaches = _ray_reaches_fast(b, pr, pf, ctx.kr, ctx.kf, rules, True,
                                     &rs_lo, &rs_hi)
        ctx.R_lo |= rs_lo
        ctx.R_hi |= rs_hi
        if reaches:
            ctx.checker_count += 1
            if (ctx.checker_count <= _CHECKER_CAP
                    and ctx.checker_count <= _CTX_CHECKER_SLOTS):
                ctx.chk_pr[ctx.n_checkers_stored] = pr
                ctx.chk_pf[ctx.n_checkers_stored] = pf
                ctx.chk_r_lo[ctx.n_checkers_stored] = rs_lo
                ctx.chk_r_hi[ctx.n_checkers_stored] = rs_hi
                ctx.n_checkers_stored += 1
            else:
                ctx.overflow = True


cdef bint _exact_recheck(Board b, int kr, int kf, int opposite,
                          bint has_origin, int o_r, int o_f,
                          int d_r, int d_f, int d_new_top_code,
                          int d_new_tier, int *cand_pr, int *cand_pf,
                          int n_cand, int rules):
    """Section 4.2 "EXACT(set)": apply *one* move to ``cells`` only (never
    hand/turn/draft/move_number), test whether any of the *n_cand* candidate
    squares (re-read live, skipped if no longer an *opposite*-colour top)
    now reaches (kr, kf), then restore. The origin is cleared BEFORE the
    destination mutation is tested (fixture m depends on this order: a
    marshal that was standing on an enemy piece reveals that piece when it
    steps off). *has_origin* is False for a hand drop.
    """
    cdef int save_o[3]
    cdef int save_d[3]
    cdef int t, i, pr, pf, top_code
    cdef bint attacked = False
    cdef bint reaches
    cdef unsigned long long dummy_lo, dummy_hi

    if has_origin:
        for t in range(3):
            save_o[t] = b.cells[o_r - 1, o_f - 1, t]
    for t in range(3):
        save_d[t] = b.cells[d_r - 1, d_f - 1, t]

    if has_origin:
        for t in range(2, -1, -1):
            if save_o[t] != 0:
                b.cells[o_r - 1, o_f - 1, t] = 0
                break

    for t in range(3):
        if t == d_new_tier - 1:
            b.cells[d_r - 1, d_f - 1, t] = d_new_top_code
        elif t > d_new_tier - 1:
            b.cells[d_r - 1, d_f - 1, t] = 0

    for i in range(n_cand):
        pr = cand_pr[i]
        pf = cand_pf[i]
        top_code = _board_top_code(b, pr, pf)
        if top_code == 0 or _color(top_code) != opposite:
            continue
        reaches = _ray_reaches_fast(b, pr, pf, kr, kf, rules, False,
                                     &dummy_lo, &dummy_hi)
        if reaches:
            attacked = True
            break

    if has_origin:
        for t in range(3):
            b.cells[o_r - 1, o_f - 1, t] = save_o[t]
    for t in range(3):
        b.cells[d_r - 1, d_f - 1, t] = save_d[t]

    return attacked


cdef bint _rule1_move_legal_from_record(Board b, _FilterCtx *ctx, int rules,
                                         dict m, _PathCounters *pc):
    """Section 4.2's per-move decision tree, given a pseudo-legal cymovegen
    move RECORD (from ``_generate_moves_for_square``/``_generate_arata``,
    rules already 1) and the position's *ctx*. Mutates *pc* (if not NULL)
    with the decision-path tally. Never called during the draft or when
    *rules* != RULES_LIGUNGI (both callers gate on that already).
    """
    cdef int mt = m["move_type"]
    cdef list captured = m["captured"]
    cdef bint captures_marshal = False
    cdef object cap
    for cap in (captured or ()):
        if cap[0] == MARSHAL:
            captures_marshal = True
            break
    if captures_marshal:
        if pc != NULL:
            pc.fast_accept += 1
        return True

    if not ctx.has_marshal:
        # Marshal-captured position (point 1): "apply no filter".
        return True

    cdef int color = m["color"]
    cdef int opposite = 1 - color
    cdef int to_r1 = m["to_r"] + 1
    cdef int to_f1 = m["to_f"] + 1
    cdef int new_tier = m["to_tier"]
    cdef bint is_arata = (mt == MT_ARATA)
    cdef int piece_ti = m["piece_type_index"]
    cdef bint is_marshal_move = (not is_arata) and piece_ti == MARSHAL
    cdef int mover_code = piece_ti * 2 + color + 1
    cdef int to_sq = _sq_index(to_r1, to_f1)
    cdef bint in_check = ctx.checker_count > 0

    cdef int from_r1 = 0
    cdef int from_f1 = 0
    if not is_arata:
        from_r1 = m["from_r"] + 1
        from_f1 = m["from_f"] + 1

    cdef int cand_pr[82]
    cdef int cand_pf[82]
    cdef int n_cand, i
    cdef bint attacked
    cdef int from_sq, old_tier, code_below, ti_below
    cdef bint is_capture, o_in_r, revealed, d_in_r

    if is_marshal_move:
        n_cand = 0
        for i in range(ctx.n_to):
            if _top_could_reach(ctx.to_ti[i], opposite, ctx.to_tier[i],
                                 ctx.to_pr[i], ctx.to_pf[i], to_r1, to_f1):
                cand_pr[n_cand] = ctx.to_pr[i]
                cand_pf[n_cand] = ctx.to_pf[i]
                n_cand += 1
        cand_pr[n_cand] = from_r1
        cand_pf[n_cand] = from_f1
        n_cand += 1
        attacked = _exact_recheck(b, to_r1, to_f1, opposite, True,
                                   from_r1, from_f1, to_r1, to_f1,
                                   mover_code, new_tier,
                                   cand_pr, cand_pf, n_cand, rules)
        if pc != NULL:
            pc.exact_full += 1
        return not attacked

    if is_arata:
        if not in_check:
            if pc != NULL:
                pc.fast_accept += 1
            return True
        if not ctx.overflow:
            for i in range(ctx.n_checkers_stored):
                if not _rs_get_sq(ctx.chk_r_lo[i], ctx.chk_r_hi[i], to_sq):
                    if pc != NULL:
                        pc.drop_rejected_in_check += 1
                    return False
            attacked = _exact_recheck(b, ctx.kr, ctx.kf, opposite, False,
                                       0, 0, to_r1, to_f1, mover_code,
                                       new_tier, ctx.chk_pr, ctx.chk_pf,
                                       ctx.n_checkers_stored, rules)
        else:
            n_cand = ctx.n_pk
            for i in range(n_cand):
                cand_pr[i] = ctx.pk_pr[i]
                cand_pf[i] = ctx.pk_pf[i]
            attacked = _exact_recheck(b, ctx.kr, ctx.kf, opposite, False,
                                       0, 0, to_r1, to_f1, mover_code,
                                       new_tier, cand_pr, cand_pf, n_cand,
                                       rules)
        if pc != NULL:
            if attacked:
                pc.drop_rejected_in_check += 1
            else:
                pc.drop_accepted_in_check += 1
        return not attacked

    # Board non-marshal move (route / tsuke / capture / betray).
    from_sq = _sq_index(from_r1, from_f1)
    is_capture = (mt == MT_CAPTURE)

    if not in_check:
        o_in_r = _rs_get_sq(ctx.R_lo, ctx.R_hi, from_sq)
        revealed = False
        old_tier = _board_height(b, from_r1, from_f1)
        if old_tier >= 2:
            code_below = b.cells[from_r1 - 1, from_f1 - 1, old_tier - 2]
            if code_below != 0 and _color(code_below) == opposite:
                ti_below = _type_index(code_below)
                if _top_could_reach(ti_below, opposite, old_tier - 1,
                                     from_r1, from_f1, ctx.kr, ctx.kf):
                    revealed = True
        d_in_r = _rs_get_sq(ctx.R_lo, ctx.R_hi, to_sq)
        if not o_in_r and not revealed and not (is_capture and d_in_r):
            if pc != NULL:
                pc.fast_accept += 1
            return True

        n_cand = ctx.n_pk
        for i in range(n_cand):
            cand_pr[i] = ctx.pk_pr[i]
            cand_pf[i] = ctx.pk_pf[i]
        cand_pr[n_cand] = from_r1
        cand_pf[n_cand] = from_f1
        n_cand += 1
        attacked = _exact_recheck(b, ctx.kr, ctx.kf, opposite, True,
                                   from_r1, from_f1, to_r1, to_f1,
                                   mover_code, new_tier,
                                   cand_pr, cand_pf, n_cand, rules)
        if pc != NULL:
            if revealed:
                pc.exact_candidates_reveal += 1
            elif is_capture and d_in_r:
                pc.exact_capture_d_in_r += 1
            else:
                pc.exact_candidates_other += 1
        return not attacked

    # In check.
    if not ctx.overflow:
        for i in range(ctx.n_checkers_stored):
            if not _rs_get_sq(ctx.chk_r_lo[i], ctx.chk_r_hi[i], to_sq):
                if pc != NULL:
                    pc.l5_reject += 1
                return False

    n_cand = ctx.n_pk
    for i in range(n_cand):
        cand_pr[i] = ctx.pk_pr[i]
        cand_pf[i] = ctx.pk_pf[i]
    cand_pr[n_cand] = from_r1
    cand_pf[n_cand] = from_f1
    n_cand += 1
    attacked = _exact_recheck(b, ctx.kr, ctx.kf, opposite, True,
                               from_r1, from_f1, to_r1, to_f1,
                               mover_code, new_tier,
                               cand_pr, cand_pf, n_cand, rules)
    if pc != NULL:
        pc.exact_candidates_in_check += 1
    return not attacked


cdef int _encode_move_record(dict m):
    """Local mirror of ``action_encoding.encode_cython_move`` (the file
    already duplicates the action-layout constants "by design" -- see the
    module docstring at the top -- so this follows the same precedent rather
    than importing action_encoding, which would add a dependency edge back
    onto this module).
    """
    cdef int mt = m["move_type"]
    cdef int to_sq, from_sq, sel, plane, piece_idx
    cdef list captured
    cdef object cap

    if mt == MT_ARATA:
        piece_idx = m["piece_type_index"]
        to_sq = _sq_index(m["to_r"] + 1, m["to_f"] + 1)
        captured = m["captured"]
        sel = 1 if captured else 0
        plane = piece_idx * 2 + sel
        if m["draft_finished"]:
            return _C_START + plane * 81 + to_sq
        return _B_START + plane * 81 + to_sq

    from_sq = _sq_index(m["from_r"] + 1, m["from_f"] + 1)
    to_sq = _sq_index(m["to_r"] + 1, m["to_f"] + 1)

    if mt == MT_ROUTE or mt == MT_CAPTURE:
        return _A0_START + from_sq * 81 + to_sq

    sel = 0
    if mt == MT_BETRAY:
        captured = m["captured"]
        for cap in captured:
            sel |= 1 << (cap[1] - 1)
    return _A1_START + (from_sq * 4 + sel) * 81 + to_sq


# ---------------------------------------------------------------------------
# Test hooks (section 4.2) — public, underscore-named, listed in the .pyi
# and in ci/stubtest_allowlist.txt where needed.
# ---------------------------------------------------------------------------

def _debug_reach_list(Board b, int r, int f, int rules):
    """The A1 reachable-squares list for the top at 1-based (r,f) — the
    existing move-generation walk, reused as the oracle the ``_ray_reaches``
    twin test checks membership against.
    """
    cdef int top_code = _board_top_code(b, r, f)
    if top_code == 0:
        return []

    cdef int ti = _type_index(top_code)
    cdef int color = _color(top_code)
    cdef int tier = _board_height(b, r, f)
    cdef list out = []
    cdef int i, pval, pcarry, dy, dx, sy, sx, length

    for i in range(8):
        pval = _PROBE_PVAL[ti][i]
        pcarry = _PROBE_PCARRY[ti][i]
        if pval < 1:
            continue
        dy = _DIRS[i][0]
        dx = _DIRS[i][1]
        if color == 1:
            dy = -dy
            dx = -dx
        if pval == 99:
            sy = r + dy
            sx = f + dx
            length = 99
        else:
            sy = r + pval * dy
            sx = f + dx
            length = tier + pcarry - 1
        out.extend(_get_available_squares(b, dy, dx, sy, sx, r, f,
                                           ti, color, tier, length, rules))
    return out


def _debug_ray_reaches(Board b, int pr, int pf, int tr, int tf, int rules):
    """``(reaches, readset)`` for the top at (pr,pf) against square (tr,tf).

    Review F5: calls the same non-allocating ``_ray_reaches_fast`` the hot
    path runs, converting the mask to a frozenset only at this debug-hook
    boundary — the twin this feeds tests what actually runs, not a separate
    allocating reimplementation.
    """
    cdef unsigned long long lo, hi
    cdef bint reaches = _ray_reaches_fast(b, pr, pf, tr, tf, rules, True,
                                           &lo, &hi)
    return (reaches, _mask_to_frozenset(lo, hi))


def _debug_context(Board b):
    """The rule-(1) filter context (section 4.2) for the side to move
    (``b.turn``), under RULES_LIGUNGI — the only rules value that ever runs
    the self-check filter (D1: LIGUNGI_PSEUDO never does).

    Returns ``(P_K, C, R, counters)``. Builds the context with the same
    ``_build_filter_context_fast`` the hot path uses, then (U3b, review F5:
    "rebuild the debug hooks on the hot-path code so the twins test what
    runs") replays every pseudo-legal move at this position (play phase
    only) through the same ``_rule1_move_legal_from_record`` the hot path
    runs, so *counters* reports the real per-move decision-path tally
    instead of a stub. Raises ``ValueError`` on a buried marshal (P0).
    """
    cdef _FilterCtx ctx
    _build_filter_context_fast(b, b.turn, _RULES_LIGUNGI, &ctx)
    if ctx.buried:
        raise ValueError("buried marshal: non-top marshal on the board")
    if ctx.dup_marshal:
        raise ValueError("multiple marshals: a colour has more than one top marshal")
    if ctx.marshal_in_hand:
        raise ValueError("marshal in hand during the play phase")

    cdef list P_K = []
    cdef list C = []
    cdef int i, rank, file_
    for i in range(ctx.n_pk):
        P_K.append((ctx.pk_pr[i], ctx.pk_pf[i], ctx.pk_ti[i], ctx.pk_tier[i]))
    for i in range(ctx.n_checkers_stored):
        C.append((
            ctx.chk_pr[i], ctx.chk_pf[i],
            _mask_to_frozenset(ctx.chk_r_lo[i], ctx.chk_r_hi[i]),
        ))
    cdef object R = _mask_to_frozenset(ctx.R_lo, ctx.R_hi)

    cdef _PathCounters pc
    pc.fast_accept = 0
    pc.l5_reject = 0
    pc.exact_candidates_reveal = 0
    pc.exact_capture_d_in_r = 0
    pc.exact_candidates_other = 0
    pc.exact_candidates_in_check = 0
    pc.exact_full = 0
    pc.drop_accepted_in_check = 0
    pc.drop_rejected_in_check = 0
    pc.double_check = 1 if ctx.checker_count >= 2 else 0

    cdef bint is_draft = (b.draft_b != 0 or b.draft_w != 0)
    cdef list pseudo
    cdef dict m
    if not is_draft and ctx.has_marshal:
        for i in range(81):
            rank = _SQUARES[i][0]
            file_ = _SQUARES[i][1]
            pseudo = _generate_moves_for_square(b, rank, file_, _RULES_LIGUNGI)
            for m in pseudo:
                _rule1_move_legal_from_record(b, &ctx, _RULES_LIGUNGI, m, &pc)
        for hp in b._hand_order:
            pseudo = _generate_arata(b, hp[0], hp[1], _RULES_LIGUNGI)
            for m in pseudo:
                _rule1_move_legal_from_record(b, &ctx, _RULES_LIGUNGI, m, &pc)

    counters = {
        "checker_overflow": bool(ctx.overflow),
        "fast_accept": pc.fast_accept,
        "l5_reject": pc.l5_reject,
        "exact_candidates_reveal": pc.exact_candidates_reveal,
        "exact_capture_d_in_r": pc.exact_capture_d_in_r,
        "exact_candidates_other": pc.exact_candidates_other,
        "exact_candidates_in_check": pc.exact_candidates_in_check,
        "exact_full": pc.exact_full,
        "drop_accepted_in_check": pc.drop_accepted_in_check,
        "drop_rejected_in_check": pc.drop_rejected_in_check,
        "double_check": pc.double_check,
    }
    return (P_K, C, R, counters)


def _debug_set_checker_cap(int n):
    """Test-only: override the fixed checker-array cap (default 16) to
    force the overflow fallback (section 4.2 point 3). The caller MUST reset
    this to 16 when done, since it is process-global state.
    """
    global _CHECKER_CAP
    _CHECKER_CAP = n


# ---------------------------------------------------------------------------
# KOM-1223 unit 2a-i: single-move validation (docs/design/
# kom1223-selfplay-perf.md section 5a)
#
# CONTRACT: validate_single_move(b, candidate, rules) is True iff candidate is
# in generate_all_moves(b, rules). Every check below is one the per-move-type
# generators (_generate_moves_for_square, _generate_arata,
# _get_betrayal_combos) or generate_all_moves itself applies; nothing else.
# ---------------------------------------------------------------------------

cdef bint _reaches_square(Board b, int py, int px, int pc_ti, int pc_color,
                          int pc_tier, int tr, int tf, int rules):
    """True iff (tr, tf) is in ``_generate_moves_for_square``'s ``reachable``
    list for the piece on (py, px): the same eight probes, same arguments."""
    cdef int i, pval, pcarry, dy, dx, sy, sx, length
    cdef tuple target = (tr, tf)
    for i in range(8):
        pval = _PROBE_PVAL[pc_ti][i]
        pcarry = _PROBE_PCARRY[pc_ti][i]
        if pval < 1:
            continue
        dy = _DIRS[i][0]
        dx = _DIRS[i][1]
        if pc_color == 1:
            dy = -dy
            dx = -dx
        if pval == 99:
            sy = py + dy
            sx = px + dx
            length = 99
        else:
            sy = py + pval * dy
            sx = px + dx
            length = pc_tier + pcarry - 1
        if target in _get_available_squares(b, dy, dx, sy, sx, py, px,
                                            pc_ti, pc_color, pc_tier,
                                            length, rules):
            return True
    return False


cdef bint _selector_qualifies(Board b, int sr, int sf, int color, int drop_ti,
                              int sel, int rules):
    """True iff the conversion tier-mask *sel* is one of the combos
    ``_get_betrayal_combos(b, sr, sf, color, drop_ti, rules)`` offers: a
    non-empty set of enemy tiers inside the qualifying mask (LEGACY: every
    non-empty subset; LIGUNGI/LIGUNGI_PSEUDO: all enemies or nothing)."""
    cdef int t, code
    cdef int enemy_mask = 0
    for t in range(3):
        code = b.cells[sr - 1, sf - 1, t]
        if code != 0 and _color(code) != color:
            enemy_mask |= 1 << t
    if sel == 0 or (sel & ~enemy_mask) != 0:
        return False
    if (sel & ~_qualifying_tier_mask(b, sr, sf, color, drop_ti)) != 0:
        return False
    if rules != _RULES_LEGACY and sel != enemy_mask:
        return False
    return True


cdef list _selected_enemies(Board b, int sr, int sf, int sel):
    """The (type_index, tier) list a combo with tier-mask *sel* carries, in
    ascending tier order (``_get_betrayal_combos``' order for every target a
    stacking move or drop can reach: at most two enemies)."""
    cdef list out = []
    cdef int t
    for t in range(3):
        if sel & (1 << t):
            out.append((_type_index(b.cells[sr - 1, sf - 1, t]), t + 1))
    return out


cdef bint _arata_rank_eligible(Board b, int color, int rank, bint is_draft):
    """True iff *rank* is in ``_generate_arata``'s ``ranks`` list."""
    if is_draft:
        if color == 0:
            return 7 <= rank <= 9
        return 1 <= rank <= 3
    cdef list ranks = []
    cdef list maybe = []
    cdef int r, file_, top_code, start, end, step
    cdef bint has_friendly
    if color == 1:
        start = 1; end = 9; step = 1
    else:
        start = 9; end = 1; step = -1
    r = start
    while True:
        if color == 1:
            if r > end:
                break
        else:
            if r < end:
                break
        has_friendly = False
        for file_ in range(1, 10):
            top_code = _board_top_code(b, r, file_)
            if top_code != 0 and _color(top_code) == color:
                has_friendly = True
                break
        if has_friendly:
            ranks.extend(maybe)
            ranks.append(r)
            maybe = []
        else:
            maybe.append(r)
        r += step
    return rank in ranks


cdef object _expected_record(Board b, dict c, int rules, bint is_draft):
    """The record the generators would emit for *c*'s move, or None when they
    emit none. The caller compares it to *c* field by field."""
    cdef object v
    try:
        fields = (c["move_type"], c["piece_type_index"], c["from_r"],
                  c["from_f"], c["to_r"], c["to_f"])
        cap_in = c["captured"]
        want_df = c["draft_finished"]
    except KeyError:
        return None
    for v in fields:
        if not isinstance(v, int) or not (-1 <= v <= 13):
            return None
    if not isinstance(cap_in, list):
        return None
    cdef int sel = 0
    for v in cap_in:
        if not isinstance(v, tuple) or len(v) != 2:
            return None
        if not isinstance(v[1], int) or not (1 <= v[1] <= 3):
            return None
        sel |= 1 << (<int>v[1] - 1)

    cdef int mt = fields[0]
    cdef int to_r = fields[4]
    cdef int to_f = fields[5]
    if not (0 <= to_r <= 8 and 0 <= to_f <= 8):
        return None
    cdef int sr = to_r + 1
    cdef int sf = to_f + 1
    cdef int max_tier = 3 if b.mode == 3 else 2
    cdef int target_code = _board_top_code(b, sr, sf)
    cdef int target_h = _board_height(b, sr, sf)
    cdef int py, px, pc_ti, pc_color, pc_tier, top_code, t, code2, new_tier
    cdef int piece_ti, color, target_tier, player_hand_count, ti2
    cdef list captured
    cdef bint drafting_this_color

    if mt == MT_ROUTE or mt == MT_TSUKE or mt == MT_CAPTURE or mt == MT_BETRAY:
        # Board moves exist only in the play phase (generate_all_moves).
        if is_draft:
            return None
        if not (0 <= fields[2] <= 8 and 0 <= fields[3] <= 8):
            return None
        py = <int>fields[2] + 1
        px = <int>fields[3] + 1
        top_code = _board_top_code(b, py, px)
        if top_code == 0:
            return None
        pc_ti = _type_index(top_code)
        pc_color = _color(top_code)
        if pc_color != b.turn:
            return None
        pc_tier = _board_height(b, py, px)
        if not _reaches_square(b, py, px, pc_ti, pc_color, pc_tier,
                               sr, sf, rules):
            return None

        if mt == MT_ROUTE:
            if target_code != 0:
                return None
            return _make_move_record(MT_ROUTE, pc_ti, pc_color,
                                     py, px, pc_tier, sr, sf, 1, [], False)
        if target_code == 0:
            return None

        if mt == MT_CAPTURE:
            if _color(target_code) == pc_color:
                return None
            new_tier = 0
            captured = []
            for t in range(target_h):
                code2 = b.cells[sr - 1, sf - 1, t]
                if code2 != 0 and _color(code2) == pc_color:
                    new_tier += 1
                elif code2 != 0:
                    captured.append((_type_index(code2), t + 1))
            return _make_move_record(MT_CAPTURE, pc_ti, pc_color,
                                     py, px, pc_tier, sr, sf, new_tier + 1,
                                     captured, False)

        # Tsuke / betray: below max_tier, never onto a marshal, and a marshal
        # stacks only from intermediate up.
        if target_h >= max_tier or _type_index(target_code) == MARSHAL:
            return None
        if pc_ti == MARSHAL and b.mode < 2:
            return None
        if mt == MT_TSUKE:
            return _make_move_record(MT_TSUKE, pc_ti, pc_color,
                                     py, px, pc_tier, sr, sf, target_h + 1,
                                     [], False)
        if pc_ti != TACTICIAN:
            return None
        # A board betrayal spends nothing from hand first: drop_ti = -1.
        if not _selector_qualifies(b, sr, sf, pc_color, -1, sel, rules):
            return None
        return _make_move_record(MT_BETRAY, pc_ti, pc_color,
                                 py, px, pc_tier, sr, sf, target_h + 1,
                                 _selected_enemies(b, sr, sf, sel), False)

    if mt != MT_ARATA:
        return None
    piece_ti = fields[1]
    if not (0 <= piece_ti <= 13):
        return None
    color = b.turn
    # generate_all_moves only calls _generate_arata for _hand_order entries.
    if (piece_ti, color) not in b._hand_order:
        return None
    if b.hand[piece_ti, color] <= 0:
        return None
    if b.hand[MARSHAL, color] > 0 and piece_ti != MARSHAL:
        return None
    if not _arata_rank_eligible(b, color, sr, is_draft):
        return None
    if target_code == 0:
        target_tier = 1
    elif (_color(target_code) == color and target_h < max_tier
            and _type_index(target_code) != MARSHAL):
        target_tier = target_h + 1
    else:
        return None
    if sel != 0:
        if piece_ti != TACTICIAN or target_h == 0:
            return None
        # The drop spends hand[piece_ti] first (KOM-170).
        if not _selector_qualifies(b, sr, sf, color, piece_ti, sel, rules):
            return None
        captured = _selected_enemies(b, sr, sf, sel)
    else:
        captured = []
    player_hand_count = 0
    for ti2 in range(14):
        player_hand_count += b.hand[ti2, color]
    if color == 0:
        drafting_this_color = (b.draft_w != 0)
    else:
        drafting_this_color = (b.draft_b != 0)
    if drafting_this_color:
        # The continue-draft variant is withheld for the last hand piece.
        if not want_df and player_hand_count == 1:
            return None
    elif want_df:
        return None
    return _make_move_record(MT_ARATA, piece_ti, color, 0, 0, 0,
                             sr, sf, target_tier, captured, bool(want_df))


cpdef bint validate_single_move(Board b, dict candidate, int rules) except *:
    """True iff *candidate* is in ``generate_all_moves(b, rules)``.

    Raises ValueError exactly where generate_all_moves does: an unknown
    *rules* value, and under RULES_LIGUNGI in the play phase a buried or
    duplicate marshal or a marshal in hand. The rule-(1) self-check filter is
    applied where and only where generate_all_moves applies it.
    """
    cdef bint is_draft = (b.draft_b != 0 or b.draft_w != 0)
    if rules < _RULES_LEGACY or rules > _RULES_LIGUNGI_PSEUDO:
        raise ValueError(f"unknown rules value: {rules!r} (expected 0, 1 or 2)")
    cdef bint use_filter = (rules == _RULES_LIGUNGI and not is_draft)
    cdef _FilterCtx ctx
    if use_filter:
        _build_filter_context_fast(b, b.turn, rules, &ctx)
        if ctx.buried:
            raise ValueError("buried marshal: non-top marshal on the board")
        if ctx.dup_marshal:
            raise ValueError("multiple marshals: a colour has more than one top marshal")
        if ctx.marshal_in_hand:
            raise ValueError("marshal in hand during the play phase")
    expected = _expected_record(b, candidate, rules, is_draft)
    if expected is None or expected != candidate:
        return False
    if use_filter:
        return _rule1_move_legal_from_record(b, &ctx, rules, <dict>expected, NULL)
    return True


def make_move_record(int move_type, int piece_ti, int piece_color,
                     int from_rank, int from_file, int from_tier,
                     int to_rank, int to_file, int to_tier,
                     list captured, bint draft_finished):
    """The generators' own record builder (1-based coordinates, 0 for an
    arata's origin), exposed so a direct decoder emits byte-identical records."""
    return _make_move_record(move_type, piece_ti, piece_color,
                             from_rank, from_file, from_tier,
                             to_rank, to_file, to_tier,
                             captured, draft_finished)
