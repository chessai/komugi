"""Stub for the compiled komugi.engine.cymovegen extension (see cymovegen.pyx).

The two python-visible entry points plus the action-layout constants the .pyx
duplicates from action_encoding (exported so a test can assert the duplication
has not drifted); every generator helper in the .pyx is ``cdef`` and has no
python-level name. See cyboard.pyi for why this file lives beside the .pyx
instead of under stubs/.
"""

from typing import Any

from komugi.engine.cyboard import Board

# Block starts and total width — must equal action_encoding's (KOM-128 T4).
A0_START: int
A1_START: int
B_START: int
C_START: int
ACTION_SIZE: int

# RulesProfile mirror (docs/design/training-rules-ligungi.md D1/D2).
RULES_LEGACY: int
RULES_LIGUNGI: int
RULES_LIGUNGI_PSEUDO: int

def generate_all_moves(b: Board, rules: int = ...) -> list[dict[str, Any]]: ...
def fill_legal_mask(b: Board, mask: Any, rules: int = ...) -> None: ...

# U3a (KOM-1127): fast in-check. D2: this is the fast path for every rules
# value (unlike cyengine.in_check, which stays the slow oracle).
def in_check_rules(b: Board, color: int, rules: int) -> bool: ...

# U3b (KOM-1128): early-exit legal-move existence check (design 4.2 "Entry
# points", D8). No default -- every caller must name the rules profile.
def has_legal_move(b: Board, rules: int) -> bool: ...

# KOM-1355 Units 2a/2b: the check-only generator (design section 9). Defined
# by generate-then-filter: equal, as a list and in order, to
# [m for m in generate_all_moves(b, rules) if in_check_rules(after(m),
# opp, rules)]. The body is 2b's reverse-probe implementation, behind the
# signature 2a introduced.
def generate_checking_moves(b: Board, rules: int) -> list[dict[str, Any]]: ...

# Test hooks (docs/design/training-rules-ligungi.md section 4.2) — public,
# underscore-named by design.
def _debug_reach_list(b: Board, r: int, f: int, rules: int) -> list[tuple[int, int]]: ...
def _debug_ray_reaches(
    b: Board, pr: int, pf: int, tr: int, tf: int, rules: int
) -> tuple[bool, frozenset[tuple[int, int]]]: ...
def _debug_context(
    b: Board,
) -> tuple[
    list[tuple[int, int, int, int]],
    list[tuple[int, int, frozenset[tuple[int, int]]]],
    frozenset[tuple[int, int]],
    dict[str, Any],
]: ...
def _debug_set_checker_cap(n: int) -> None: ...

# KOM-1223 unit 2a-i: direct action decode support (design 5a). True iff
# candidate is in generate_all_moves(b, rules); raises where it raises.
def validate_single_move(b: Board, candidate: dict[str, Any], rules: int) -> bool: ...
def make_move_record(
    move_type: int,
    piece_ti: int,
    piece_color: int,
    from_rank: int,
    from_file: int,
    from_tier: int,
    to_rank: int,
    to_file: int,
    to_tier: int,
    captured: list[tuple[int, int]],
    draft_finished: bool,
) -> dict[str, Any]: ...
