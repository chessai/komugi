"""Drop-mate defence (KOM-1355): the opponent-mate check and the own-mate witness.

The checks-only tsume search of :mod:`komugi.search.tsume`, Python-reference speed, over
``CyTsumeProblem`` with its ``rules`` profile threaded through (KOM-1355 design section 3): the
AND node at depth ``max_plies`` is evaluated without materialising children -- it counts as one
node and is PROVED iff the defender has no reply in D1's reply set. This module adds that leaf
(:class:`_LeafDfPn`, overriding :meth:`tsume_core._DfPn._mid` only; ``tsume_core.py`` itself is
never edited) and the two entry points the self-play tactical provider calls:
``verify_opponent_mate`` (S18) and ``own_mate_witness`` (S10).
"""

from __future__ import annotations

from komugi.engine import cyengine, cymovegen
from komugi.engine.action_encoding import encode_cython_move
from komugi.engine.cyboard import Board
from komugi.search import tsume_core as tc
from komugi.search.tsume import CyTsumeProblem, _marshal_missing
from komugi.search.tsume_core import TsumeResult, _BudgetExhausted

__all__ = ["own_mate_witness", "verify_opponent_mate"]


def _reply_exists(node: Board, rules: int) -> bool:
    """D1's reply set, as a plain existence test, per rules profile (section 3)."""
    if rules == cymovegen.RULES_LEGACY:
        return not bool(cyengine.is_checkmate(node))
    return bool(cymovegen.has_legal_move(node, rules))


class _LeafDfPn(tc._DfPn[Board]):
    """``tc._DfPn`` with the AND node at ``depth == max_plies`` evaluated as one node.

    Overrides :meth:`_mid` only (section 3); every other method -- ``best_line`` among them --
    is inherited unchanged.
    """

    def __init__(
        self,
        problem: CyTsumeProblem,
        max_plies: int,
        node_budget: int,
        rules: int,
    ) -> None:
        super().__init__(problem, max_plies, node_budget)
        self.rules = rules

    def _mid(
        self, node: Board, depth: int, th_pn: int, th_dn: int
    ) -> tuple[int, int, bool]:
        if not self._is_or(depth) and depth == self._max_plies:
            digest = self._problem.digest(node)
            key = self._key(digest, depth)
            resolved = self._pre_expansion_value(node, depth, digest)
            if resolved is not None:
                self._record(key, *resolved)
                return resolved
            stored = self._tt.get(key)
            if stored is not None and stored in ((0, tc.INF), (tc.INF, 0)):
                return (stored[0], stored[1], False)
            if self.nodes >= self._budget:
                raise _BudgetExhausted
            self.nodes += 1
            pn, dn = (tc.INF, 0) if _reply_exists(node, self.rules) else (0, tc.INF)
            self._record(key, pn, dn, False)
            return (pn, dn, False)
        return super()._mid(node, depth, th_pn, th_dn)


class _CheckingMovesProblem(CyTsumeProblem):
    """``CyTsumeProblem`` whose OR node expands ``generate_checking_moves``.

    Overrides :meth:`_attacker_moves` only (Unit 3a decision 1). The checking-move
    generator is 2b's fast implementation behind 2a's signature, and returns the
    same list in the same order as generate-then-filter (design section 9, V8).
    """

    def _attacker_moves(self, node: Board) -> list[tuple[str, Board]]:
        out: list[tuple[str, Board]] = []
        for move in cymovegen.generate_checking_moves(node, self.rules):
            child = node.copy()
            cyengine.apply_move(child, move)
            out.append((str(move["san"]), child))
        return out


def verify_opponent_mate(
    board: Board,
    rules: int,
    node_budget: int,
    *,
    max_plies: int = 3,
    with_line: bool = True,
) -> TsumeResult:
    """Checks-only tsume at ``board`` under ``rules``, via the leaf AND node above.

    Raises ``ValueError`` on the same three roots :func:`komugi.search.tsume.solve_tsume`
    refuses: a marshal off the board, the position still in the draft, or the defender already
    in check -- tested with the profile's own in-check (``cyengine.in_check(board, defender,
    rules)``, review-5 W6). ``with_line=False`` is a proof-only solve: MATE as soon as df-pn
    proves it, nodes are df-pn nodes only, and the line is ``()`` (review-5 W4/W5).
    """
    if _marshal_missing(board):
        raise ValueError("not a tsume position (a marshal is off the board)")
    if int(board.draft_w) or int(board.draft_b):
        raise ValueError("not a tsume position (the position is still in the draft)")
    defender = 1 - int(board.turn)
    if cyengine.in_check(board, defender, rules):
        raise ValueError("not a tsume position (the defender is already in check)")
    problem = _CheckingMovesProblem(board, rules=rules)
    search = _LeafDfPn(problem, max_plies, node_budget, rules)
    try:
        pn, dn = search.search_root(board)
        if pn == 0:
            if not with_line:
                return TsumeResult("MATE", (), search.nodes)
            line = search.best_line(board, 0)
            if line is None:
                raise RuntimeError(
                    "df-pn proved a mate the exact line search could not find; "
                    "the two disagree about the same problem, which is a bug"
                )
            return TsumeResult("MATE", line[1], search.nodes)
    except _BudgetExhausted:
        return TsumeResult("UNKNOWN", (), search.nodes)
    if dn == 0:
        return TsumeResult("NO_MATE", (), search.nodes)
    return TsumeResult("UNKNOWN", (), search.nodes)


def own_mate_witness(
    board: Board, rules: int, node_budget: int
) -> tuple[int | None, int]:
    """The S10 algorithm: our own checks-only forced mate at the root, with its node cost.

    Root-solves ``board`` (proof-only, since the line is never read -- review-5 W5). If MATE,
    walks the root's checking moves in ascending action id; a move passes iff every defender
    reply's child is MATE at ``max_plies=1`` within the remaining budget. A marshal-capturing
    reply (a game ender for the defender) fails the candidate. The first move that passes is the
    witness; returns ``(None, nodes spent)`` if none passes within budget or the root itself is
    not MATE.
    """
    root_result = verify_opponent_mate(board, rules, node_budget, with_line=False)
    used = root_result.nodes
    if root_result.verdict != "MATE":
        return None, used
    opponent = 1 - int(board.turn)
    checks: list[tuple[int, Board]] = []
    for move in cymovegen.generate_checking_moves(board, rules):
        child = board.copy()
        cyengine.apply_move(child, move)
        checks.append((int(encode_cython_move(move)), child))
    checks.sort(key=lambda candidate: candidate[0])
    for action_id, checking_child in checks:
        passes = True
        for reply in cymovegen.generate_all_moves(checking_child, rules):
            reply_child = checking_child.copy()
            cyengine.apply_move(reply_child, reply)
            if _marshal_missing(reply_child):
                passes = False
                break
            if rules == cymovegen.RULES_LEGACY and cyengine.in_check(
                reply_child, opponent
            ):
                continue  # not a reply in D1's reply set under rules 0
            if used >= node_budget:
                return None, used
            reply_result = verify_opponent_mate(
                reply_child, rules, node_budget - used, max_plies=1, with_line=False
            )
            used += reply_result.nodes
            if reply_result.verdict != "MATE":
                passes = False
                break
        if passes:
            return action_id, used
    return None, used
