"""Differential tests for the KOM-222 tactical provider (unit U2).

Five groups, each pinning one clause of the frozen contract in
``komugi.search.tactical``:

* **T1** the shipped provider really satisfies the protocol, and rejects a
  foreign state by ``TypeError`` before touching it;
* **T2** the real KOM-215 fixture -- the ply-47 position of the anchor game,
  whose black reply 弓(4-6-3)取(8-9-1) is the mate the policy prior dropped --
  is enumerated, and the capture really does end the game for black;
* **T3** a seeded differential against an **independent oracle**: on random
  legal playouts, "removes an enemy marshal" is recomputed from the board by
  clone-and-play, and compared with the provider's one-pass answer for
  completeness, soundness, immutability and shape. The provider is additionally
  handed a state whose ``clone``/``play`` raise, so "never clones, never plays"
  is enforced rather than asserted in prose;
* **T4** ``terminal_winner`` refuses a non-terminal state and every malformed
  outcome, and never repairs one into an answer;
* **T5** the mask is a boundary, not a hint: wrong shape/dtype raises, and an
  action the caller masked off cannot come back.

The fixture helpers and the KOM-215 constants live in test trees pytest does not
put on this directory's import path, so they are loaded by file path under
private module names (see :func:`_load_module`) rather than copied here -- a
restated FEN is a fixture that can rot away from the one it claims to be.
"""

from __future__ import annotations

# GUNGI_MODE is never set here (tests/test_import_time_environ.py forbids an
# import-time write); where a test needs the advanced start, the module's
# autouse fixture sets the class-level start mode and restores it after.
import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt
import pytest

from komugi.engine.action_encoding import ACTION_SIZE
from komugi.engine.cyboard import Board, board_from_fen, board_to_fen, make_code
from komugi.engine import fen as fen_module
from komugi.engine.fen import ADVANCED_POSITION
from komugi.engine.game import Game
from komugi.search.tactical import TacticalProvider
from komugi.selfplay.adapter import GameState
from komugi.selfplay.tactical import GameMarshalCaptureProvider


@pytest.fixture(autouse=True, scope="module")
def _advanced_start_mode() -> Iterator[None]:
    """Run this module's tests from the advanced start position, then restore the class-level mode."""
    previous = Game._START_MODE  # noqa: SLF001
    Game.set_start_mode("advanced")
    try:
        yield
    finally:
        Game.set_start_mode(previous)

# ---------------------------------------------------------------------------
# Borrowed fixtures
# ---------------------------------------------------------------------------

_TESTS_ROOT: Final[Path] = Path(__file__).resolve().parents[2]


def _load_module(name: str, relative: str) -> ModuleType:
    """Import ``tests/<relative>`` under the private module name *name*.

    The module's own directory goes on ``sys.path`` first, because the modules
    borrowed here import their siblings (``test_kom215_tactics`` imports the
    ``planted`` oracle package that way). The private name keeps the loaded copy
    out of the way of pytest's own collection of the same file.
    """
    path = _TESTS_ROOT / relative
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"cannot import {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_FIXTURES: Final[ModuleType] = _load_module(
    "kom222_rules_fixtures", "rules/fixtures.py"
)
_KOM215: Final[ModuleType] = _load_module(
    "kom222_kom215_tactics", "search/match/test_kom215_tactics.py"
)

#: ``tests/rules/fixtures.load_game`` -- a ``Game`` on a FEN, history seeded.
_load_game: Any = _FIXTURES.load_game
#: ``tests/rules/fixtures.board_of`` -- a ``Game``'s live ``Board``.
_board_of: Any = _FIXTURES.board_of

#: The anchor game's position before ply 47, white to move.
PLY47_FEN: Final[str] = _KOM215.PLY47_FEN
#: White's recorded ply-47 move, 砦(1-8-2)(1-7-1).
HISTORICAL_WHITE_MOVE: Final[int] = _KOM215.HISTORICAL_WHITE_MOVE
#: Black's ply-48 reply, 弓(4-6-3)取(8-9-1)# -- the marshal capture.
BLACK_MARSHAL_CAPTURE: Final[int] = _KOM215.BLACK_MARSHAL_CAPTURE

# ---------------------------------------------------------------------------
# Constants of this file's own oracle
# ---------------------------------------------------------------------------

#: Width of action block A0, the provider's whole range.
_A0_WIDTH: Final[int] = 6561
#: 帥 in ``cyboard.PIECE_TYPES``.
_MARSHAL: Final[int] = 0

_SEED: Final[int] = 20260917
_GAMES: Final[int] = 8
_MAX_PLIES: Final[int] = 160
#: Sample one position in four. The offset is the game index, because the mover
#: alternates every ply: a fixed ``ply % 4 == 0`` would sample white only.
_SAMPLE_EVERY: Final[int] = 4
#: How many sampled positions must actually offer a candidate. Without a floor,
#: a playout corpus that never reaches a marshal capture passes vacuously.
_MIN_NON_EMPTY: Final[int] = 10


def _state(fen: str) -> GameState:
    """A non-root :class:`GameState` on *fen*, draw score ``0``."""
    return GameState(_load_game(fen), 0.0)


def _marshal_count(state: GameState, color: int) -> int:
    """Number of board cells holding *color*'s 帥.

    Read straight off ``cells_arr`` rather than through anything the provider
    uses, so the oracle below shares no code with what it is checking.
    """
    cells: npt.NDArray[np.int64] = np.asarray(
        _board_of(state.game).cells_arr, dtype=np.int64
    )
    return int(np.count_nonzero(cells == make_code(_MARSHAL, color)))


def _oracle_marshal_removals(
    state: GameState, legal_mask: npt.NDArray[np.bool_]
) -> list[int]:
    """Every legal A0 action of *state* that removes an enemy marshal.

    The independent oracle: play each candidate on a clone and count the enemy
    marshal codes before and after. ``np.nonzero`` is ascending, so the loop can
    stop at the end of block A0.
    """
    enemy = 1 - state.to_play()
    before = _marshal_count(state, enemy)
    removals: list[int] = []
    for raw in np.nonzero(legal_mask)[0]:
        action = int(raw)
        if action >= _A0_WIDTH:
            break
        successor = state.clone()
        successor.play(action)
        if _marshal_count(successor, enemy) < before:
            removals.append(action)
    return removals


class _NoTransitionState(GameState):
    """A :class:`GameState` that fails loudly if it is cloned or played.

    Enumeration is a read of the position (protocol contract "purity"), so the
    provider handed one of these must still answer.
    """

    def clone(self) -> GameState:
        raise AssertionError("the provider cloned the state during enumeration")

    def play(self, action: int, *, keep_root: bool = False) -> None:
        raise AssertionError("the provider played a move during enumeration")


class _StubOutcomeState(GameState):
    """A terminal :class:`GameState` with a hand-written ``absolute_outcome``.

    The engine cannot be made to emit a malformed outcome, and that is exactly
    the input ``terminal_winner`` must refuse rather than repair -- so the
    malformed cases are constructed here.
    """

    def __init__(self, outcome: npt.NDArray[np.uint8]) -> None:
        super().__init__(Game(), 0.0)
        self._outcome = outcome

    def is_terminal(self) -> bool:
        return True

    def absolute_outcome(self) -> npt.NDArray[np.uint8]:
        return self._outcome


def _stub_outcome(values: list[float], dtype: npt.DTypeLike) -> _StubOutcomeState:
    """A :class:`_StubOutcomeState` answering ``np.array(values, dtype)``."""
    return _StubOutcomeState(
        cast("npt.NDArray[np.uint8]", np.array(values, dtype=dtype))
    )


# ---------------------------------------------------------------------------
# T1 -- the protocol
# ---------------------------------------------------------------------------


def test_provider_satisfies_the_frozen_protocol() -> None:
    """T1: identity, structure, and a ``TypeError`` on a foreign state."""
    provider = GameMarshalCaptureProvider()

    assert isinstance(provider, TacticalProvider)
    typed: TacticalProvider = provider
    assert typed.provider_id == "game-marshal-capture-v1"
    for name in ("validate_state", "candidate_actions", "terminal_winner"):
        assert callable(getattr(provider, name)), f"{name} is not callable"

    # A bare ``object()`` has no attribute the provider could reach for, so a
    # ``TypeError`` here is evidence the type check ran FIRST: anything else
    # would surface as an ``AttributeError``.
    with pytest.raises(TypeError):
        provider.validate_state(cast(Any, object()))


# ---------------------------------------------------------------------------
# T2 -- the real KOM-215 fixture
# ---------------------------------------------------------------------------


def test_the_kom215_marshal_capture_is_enumerated_and_wins() -> None:
    """T2: the dropped mate-in-1 of the anchor game is a candidate, and wins."""
    provider = GameMarshalCaptureProvider()
    state = _state(PLY47_FEN)
    state.play(HISTORICAL_WHITE_MOVE)
    assert state.to_play() == 1, "black is to move at ply 48"

    mask = state.legal_mask()
    candidates = provider.candidate_actions(state, mask)

    assert BLACK_MARSHAL_CAPTURE in candidates
    assert list(candidates) == sorted(set(candidates))
    for action in candidates:
        assert isinstance(action, int)
        assert 0 <= action < _A0_WIDTH, f"{action} is outside block A0"
        assert bool(mask[action]), f"{action} is not legal"

    played = state.clone()
    played.play(BLACK_MARSHAL_CAPTURE)
    assert played.is_terminal()
    assert provider.terminal_winner(played) == 1


# ---------------------------------------------------------------------------
# T3 -- the differential
# ---------------------------------------------------------------------------


def test_differential_against_an_independent_playout_oracle() -> None:
    """T3: completeness, soundness, purity and shape over seeded playouts."""
    provider = GameMarshalCaptureProvider()
    rng = np.random.default_rng(_SEED)
    sampled = 0
    non_empty = 0

    for game_index in range(_GAMES):
        state = GameState(Game(board_from_fen(ADVANCED_POSITION)), 0.0)
        for ply in range(_MAX_PLIES):
            if state.is_terminal():
                break
            mask = state.legal_mask()
            legal = np.nonzero(mask)[0]
            if legal.size == 0:
                break

            if (ply + game_index) % _SAMPLE_EVERY == 0:
                sampled += 1
                fen_before = board_to_fen(_board_of(state.game))
                mask_before = mask.tobytes()

                candidates = provider.candidate_actions(state, mask)

                # -- immutability --
                assert mask.tobytes() == mask_before, "the mask was mutated"
                assert board_to_fen(_board_of(state.game)) == fen_before, (
                    "the board was mutated"
                )

                # -- shape --
                assert list(candidates) == sorted(set(candidates)), (
                    f"candidates are not ascending and unique: {candidates!r}"
                )
                assert all(isinstance(action, int) for action in candidates)

                # -- purity: no clone, no play --
                frozen = _NoTransitionState(state.game, 0.0)
                assert provider.candidate_actions(frozen, mask) == candidates

                oracle = _oracle_marshal_removals(state, mask)

                # -- completeness --
                missed = sorted(set(oracle) - set(candidates))
                assert not missed, (
                    f"game {game_index} ply {ply}: marshal-removing actions "
                    f"{missed} are missing from the candidates"
                )

                # -- soundness --
                for action in candidates:
                    assert 0 <= action < _A0_WIDTH
                    assert bool(mask[action])
                    if action in oracle:
                        continue
                    successor = state.clone()
                    successor.play(action)
                    assert successor.is_terminal(), (
                        f"game {game_index} ply {ply}: candidate {action} "
                        "neither removes a marshal nor ends the game"
                    )

                if oracle:
                    non_empty += 1

            state.play(int(rng.choice(legal)))

    assert sampled > 0, "the playouts produced no sampled positions"
    assert non_empty >= _MIN_NON_EMPTY, (
        f"only {non_empty} of {sampled} sampled positions offered a candidate; "
        f"fewer than {_MIN_NON_EMPTY} makes the differential near-vacuous"
    )


# ---------------------------------------------------------------------------
# T4 -- terminal_winner
# ---------------------------------------------------------------------------


def test_terminal_winner_refuses_a_non_terminal_state() -> None:
    """T4: an unfinished game has no winner to read."""
    provider = GameMarshalCaptureProvider()
    with pytest.raises(ValueError):
        provider.terminal_winner(GameState(Game(), 0.0))


def test_terminal_winner_refuses_a_foreign_state() -> None:
    """T4: the type check comes before the terminality check."""
    provider = GameMarshalCaptureProvider()
    with pytest.raises(TypeError):
        provider.terminal_winner(cast(Any, object()))


@pytest.mark.parametrize(
    ("values", "dtype", "why"),
    [
        ([1, 1, 0], np.uint8, "two winners"),
        ([0, 0, 0], np.uint8, "no result at all"),
        ([1, 0], np.uint8, "wrong shape"),
        ([1, 0, 0], np.float64, "float dtype"),
        ([2, 0, 0], np.uint8, "not a one-hot entry"),
    ],
)
def test_terminal_winner_refuses_malformed_outcomes(
    values: list[float], dtype: npt.DTypeLike, why: str
) -> None:
    """T4: every malformed outcome raises -- none is repaired by ``argmax``."""
    provider = GameMarshalCaptureProvider()
    with pytest.raises(ValueError):
        provider.terminal_winner(_stub_outcome(values, dtype))


@pytest.mark.parametrize(
    ("values", "expected"),
    [([1, 0, 0], 0), ([0, 1, 0], 1), ([0, 0, 1], None)],
)
def test_terminal_winner_reads_categorical_outcomes(
    values: list[float], expected: int | None
) -> None:
    """T4: white, black, and a real draw -- the draw is ``None``, not a score."""
    provider = GameMarshalCaptureProvider()
    assert provider.terminal_winner(_stub_outcome(values, np.uint8)) is expected


# ---------------------------------------------------------------------------
# T5 -- the mask is a boundary
# ---------------------------------------------------------------------------


def test_mask_shape_and_dtype_are_enforced() -> None:
    """T5: a mask that is not ``(ACTION_SIZE,)`` bool is a ``ValueError``."""
    provider = GameMarshalCaptureProvider()
    state = _state(PLY47_FEN)
    state.play(HISTORICAL_WHITE_MOVE)

    with pytest.raises(ValueError):
        provider.candidate_actions(state, np.zeros(10, dtype=np.bool_))
    with pytest.raises(ValueError):
        provider.candidate_actions(
            state, cast(Any, np.zeros(ACTION_SIZE, dtype=np.uint8))
        )


def test_a_filtered_mask_is_never_widened() -> None:
    """T5: an action the caller masked off cannot come back through the seam."""
    provider = GameMarshalCaptureProvider()
    state = _state(PLY47_FEN)
    state.play(HISTORICAL_WHITE_MOVE)

    full = state.legal_mask()
    assert BLACK_MARSHAL_CAPTURE in provider.candidate_actions(state, full)

    filtered = full.copy()
    filtered[BLACK_MARSHAL_CAPTURE] = False
    assert BLACK_MARSHAL_CAPTURE not in provider.candidate_actions(state, filtered)


# -- review finding 1 (2026-09-17): the buried-marshal clause is unreachable from
# legal play (no tsuke, arata or capture landing may stack on a marshal), so it
# needs a FEN fixture; this one kills the top-piece-only mutant. validate_fen
# rejects it for that reason ("marshal under another piece"), so the test builds
# it with validation switched off (every re-parse in the test included).
BURIED_FEN: Final[str] = "9/9/9/9/4|m:s||F:M|3/9/9/9/9 -/- w 3 - 10"


def _buried_marshal_count(state: GameState, color: int) -> int:
    cells = np.asarray(state.game._board.cells_arr, dtype=np.int64)
    return int(np.count_nonzero(cells == make_code(0, color)))


def test_a_buried_enemy_marshal_is_a_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not fen_module.validate_fen(BURIED_FEN)["ok"]
    monkeypatch.setattr(fen_module, "validate_fen", lambda _fen: {"ok": True})
    provider = GameMarshalCaptureProvider()
    state = GameState(Game(_board_from_fen_unchecked(BURIED_FEN)), 0.0)
    assert state.to_play() == 0 and not state.is_terminal()
    board = state.game._board
    cells = np.asarray(board.cells_arr)
    # The destination tower really buries the black marshal: bottom is 帥, top is not.
    tower = [int(c) for c in cells[4, 4] if c != 0]
    assert tower[0] == make_code(0, 1) and tower[-1] != make_code(0, 1)

    mask = state.legal_mask()
    enemy = 1 - state.to_play()
    before = _buried_marshal_count(state, enemy)
    oracle = []
    for raw in np.nonzero(mask)[0]:
        action = int(raw)
        if action >= _A0_WIDTH:
            break
        successor = state.clone()
        successor.play(action)
        if _buried_marshal_count(successor, enemy) < before:
            oracle.append(action)
    assert oracle, "fixture rot: nothing removes the buried marshal"

    candidates = provider.candidate_actions(state, mask)
    assert set(oracle) <= set(candidates), f"buried-marshal captures {sorted(set(oracle) - set(candidates))} missing"
    for action in candidates:
        assert bool(mask[action]) and 0 <= action < _A0_WIDTH



# ---------------------------------------------------------------------------
# T6 -- the KOM-1137 short-circuit (design 6.11, ticket deviation R1)
# ---------------------------------------------------------------------------

import komugi.selfplay.tactical as _tactical_module  # noqa: E402
from komugi.engine.cyengine import in_check  # noqa: E402
from komugi.engine.cymovegen import generate_all_moves  # noqa: E402
from komugi.engine.action_encoding import encode_cython_move  # noqa: E402
from komugi.engine.rules import RulesProfile  # noqa: E402


from komugi.engine.cyboard import board_from_fen as _checked_board_from_fen


def _board_from_fen_unchecked(fen: str) -> Board:
    """Parse `fen` with the consistency half of ``validate_fen`` switched off.

    The public ``parse_fen`` refuses inconsistent states (two Marshals, a
    Marshal under another piece, a Marshal in hand after the draft). These
    tests build such positions on purpose, to pin the engine's own refusals
    and legality, so the check is bypassed for this parse only and restored
    afterwards. The syntax checks still run.
    """
    original = getattr(fen_module, "_inconsistent_state")
    setattr(fen_module, "_inconsistent_state", lambda *args, **kwargs: {"ok": True})
    try:
        return _checked_board_from_fen(fen)
    finally:
        setattr(fen_module, "_inconsistent_state", original)

_T6_SEED: Final[int] = 20261115
_T6_GAMES: Final[int] = 6
_T6_MAX_PLIES: Final[int] = 220


def _unshortened(
    state: GameState, legal_mask: npt.NDArray[np.bool_]
) -> tuple[int, ...]:
    """The provider body before KOM-1137: one full movegen pass, no pre-check."""
    candidates: set[int] = set()
    for record in generate_all_moves(state.game._board):
        if int(record["move_type"]) != 2:
            continue
        if not any(int(ti) == _MARSHAL for ti, _tier in record["captured"]):
            continue
        action_id = int(encode_cython_move(record))
        if 0 <= action_id < _A0_WIDTH and bool(legal_mask[action_id]):
            candidates.add(action_id)
    return tuple(sorted(candidates))


def _raising_movegen(*_args: object, **_kwargs: object) -> list[Any]:
    raise AssertionError("generate_all_moves was called on a short-circuit position")


def _is_drafting(state: GameState) -> bool:
    board = state.game._board
    return bool(board.draft_w or board.draft_b)


def test_unattacked_marshal_short_circuits_without_movegen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC1: O's top marshal unattacked -> () and generate_all_moves never runs."""
    provider = GameMarshalCaptureProvider()
    # Ply 47 of the KOM-215 anchor game: white to move, black's 帥 a tower top.
    state = _state(PLY47_FEN)
    board = state.game._board
    assert _marshal_count(state, 1 - board.turn) == 1
    assert not in_check(board, 1 - board.turn), "fixture rot: O is attacked"
    mask = state.legal_mask()
    assert _unshortened(state, mask) == ()
    monkeypatch.setattr(_tactical_module, "generate_all_moves", _raising_movegen)
    assert provider.candidate_actions(state, mask) == ()


def test_existing_fixtures_take_the_full_path_and_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC2: the KOM-215 and buried-marshal fixtures equal the unshortened provider.

    The ply-48 position attacks a top marshal; the buried fixture hides one
    (R1). Neither may short-circuit, so the raising movegen must NOT be needed
    for them to be checked -- we count real calls instead.
    """
    provider = GameMarshalCaptureProvider()
    kom215 = _state(PLY47_FEN)
    kom215.play(HISTORICAL_WHITE_MOVE)
    buried = GameState(Game(_board_from_fen_unchecked(BURIED_FEN)), 0.0)
    for state in (kom215, buried):
        mask = state.legal_mask()
        expected = _unshortened(state, mask)
        assert expected, "fixture rot: no marshal capture"
        calls: list[int] = []
        real = generate_all_moves

        def counting(board: Any, *a: Any, _calls: list[int] = calls) -> Any:
            _calls.append(1)
            return real(board, *a)

        monkeypatch.setattr(_tactical_module, "generate_all_moves", counting)
        assert provider.candidate_actions(state, mask) == expected
        assert calls, "the full path was skipped on a capturable position"
        monkeypatch.setattr(_tactical_module, "generate_all_moves", real)


@pytest.mark.parametrize("rules", [RulesProfile.LEGACY, RulesProfile.LIGUNGI])
def test_first_play_phase_ply_matches_unshortened(rules: RulesProfile) -> None:
    """AC2 fixture l: the first play-phase ply after a random draft."""
    provider = GameMarshalCaptureProvider()
    rng = np.random.default_rng(_T6_SEED)
    reached = 0
    for _game in range(_T6_GAMES):
        state = GameState(Game(rules=rules), 0.0)
        for _ply in range(_T6_MAX_PLIES):
            if state.is_terminal():
                break
            mask = state.legal_mask()
            if not _is_drafting(state):
                assert provider.candidate_actions(state, mask) == _unshortened(
                    state, mask
                )
                reached += 1
                break
            state.play(int(rng.choice(np.nonzero(mask)[0])))
    assert reached > 0, "no playout left the draft"


@pytest.mark.parametrize(
    ("rules", "start_fen"),
    [
        (RulesProfile.LEGACY, ADVANCED_POSITION),
        (RulesProfile.LIGUNGI, ADVANCED_POSITION),
        (RulesProfile.LEGACY, None),
        (RulesProfile.LIGUNGI, None),
    ],
)
def test_corpus_output_equals_unshortened(
    rules: RulesProfile, start_fen: str | None
) -> None:
    """AC3: over seeded playouts every answer is byte-identical to the old body.

    Floors on both branches keep it non-vacuous: positions that short-circuit
    and positions that take the full path (attacked marshal) must both occur
    under LEGACY, where marshal captures are reachable.
    """
    provider = GameMarshalCaptureProvider()
    rng = np.random.default_rng(_T6_SEED)
    short = 0
    full = 0
    non_empty = 0
    for _game in range(_T6_GAMES):
        board = board_from_fen(start_fen) if start_fen is not None else None
        game = Game(board, rules=rules) if board is not None else Game(rules=rules)
        state = GameState(game, 0.0)
        for _ply in range(_T6_MAX_PLIES):
            if state.is_terminal():
                break
            mask = state.legal_mask()
            legal = np.nonzero(mask)[0]
            if legal.size == 0:
                break
            got = provider.candidate_actions(state, mask)
            expected = _unshortened(state, mask)
            assert got == expected
            assert np.asarray(got, dtype=np.int64).tobytes() == np.asarray(
                expected, dtype=np.int64
            ).tobytes()
            if _tactical_module._enemy_marshal_unattacked_top(state.game._board):
                short += 1
            else:
                full += 1
            non_empty += bool(expected)
            state.play(int(rng.choice(legal)))
    assert short > 0, "no position short-circuited"
    if rules is RulesProfile.LEGACY:
        assert full > 0 and non_empty > 0, (
            f"vacuous corpus: full={full} non_empty={non_empty}"
        )


def test_multiple_enemy_marshals_take_the_full_path() -> None:
    """R1 extension: two O marshals (FEN-only) -> never short-circuit.

    ``in_check`` reads only the first marshal it meets, so the pre-check must
    refuse rather than certify the second one unattacked.
    """
    fen = "9/9/9/9/4|m:s||F:M|3/9/9/9/9 -/- w 3 - 10"
    board = _board_from_fen_unchecked(fen)
    cells = np.asarray(board.cells_arr)
    # Put a second black marshal on an empty top square, far from everything.
    cells[0, 0, 0] = make_code(0, 1)
    assert not _tactical_module._enemy_marshal_unattacked_top(board)


# Review finding F1 (docs/reviews/2026-11-15-kom1137-review.md, gungi-io-bot):
# white to move; a LEGACY-reach archer attack on the black marshal that LIGUNGI
# reach (rule 2, archer blocking) does not see. The pre-check must use LEGACY
# reach: a LIGUNGI-reach pre-check would answer () here under the LEGACY profile
# while the unshortened body returns the archer capture.
LEGACY_ONLY_ARCHER_ATTACK_FEN: Final[str] = (
    "2A3a1S/2G6/s3FW1S1/J8/1|G:W|3Am1t/1ak1S1|a:c:k|2/5a2A/3|C:A||g:A|4/5A1iW "
    "M1G1I1J2W2N3R2S2F2D4C1A2K1T1/m1g1i1j2w2n3r2s2f2d4c1a2k1t1 w 3 - 1"
)


def test_pre_check_uses_legacy_reach() -> None:
    """F1: a capture only LEGACY archer reach sees still reaches the caller."""
    board = _board_from_fen_unchecked(LEGACY_ONLY_ARCHER_ATTACK_FEN)
    assert in_check(board, 1) and not in_check(board, 1, 1), "fixture rot: reach split"
    state = GameState(Game(_board_from_fen_unchecked(LEGACY_ONLY_ARCHER_ATTACK_FEN)), 0.0)
    # A fuzz board (the white marshal is still in hand), so Game's legal mask is
    # empty: the pre-check is exercised against an all-True mask, as in review.
    mask = np.ones(ACTION_SIZE, dtype=np.bool_)
    expected = _unshortened(state, mask)
    assert expected, "fixture rot: no LEGACY marshal capture"
    assert GameMarshalCaptureProvider().candidate_actions(state, mask) == expected


# ---------------------------------------------------------------------------
# U10 -- KOM-1355 Unit 3a: drop_mate_verdict / own_mate (decision 2), and the
# import boundary (decision 2 preface: tsume_check is never a module-level import
# of this file).
# ---------------------------------------------------------------------------

import subprocess  # noqa: E402

#: Unit 3a FEN list.
R_MOTIF_FEN: Final[str] = "7|G:D|M/7|G:D|1/8W/6|d:g|2/9/3F5/9/9/m8 -/d1 w 3 - 40"
F_MOTIF_FEN: Final[str] = "7|G:D|M/7|G:D|1/8W/6|d:g|2/9/9/9/9/m8 -/d1 b 3 - 40"
CAP_FEN: Final[str] = "9/9/9/9/4m4/4G4/9/9/8M -/- w 3 - 40"
#: KOM-1388 F1 fixture: the fourfold-repetition line of docs/reviews/kom1370-impl-review.md.
F9: Final[str] = "8M/9/9/9/4|d:a|4/9/2|D:D:D|6/3m1I3/1d7 J1/- w 3 - 40"


def _root_state(fen: str, rules: RulesProfile) -> GameState:
    """Unit 3a's shared state helper: a root :class:`GameState` on *fen*."""
    return GameState(
        Game(board_from_fen(fen), rules=rules), 0.0, min_placements=10, is_root=True
    )


def test_import_does_not_load_tsume_check() -> None:
    """Decision 2 preface (U10): importing this module never pulls in the tsume solver."""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import komugi.selfplay.tactical; "
            "print('komugi.search.tsume_check' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.strip() == "False", completed.stdout + completed.stderr


def test_drop_mate_verdict_guards() -> None:
    """Decision 2's guard order: self-exposure, a decisive capture, and the draft."""
    provider = GameMarshalCaptureProvider()

    assert provider.drop_mate_verdict(
        _root_state(R_MOTIF_FEN, RulesProfile.LEGACY), 665, 500
    ) == ("MATE", 0)
    assert provider.drop_mate_verdict(
        _root_state(CAP_FEN, RulesProfile.LIGUNGI), 4009, 500
    ) == ("NO_MATE", 0)
    with pytest.raises(ValueError):
        provider.drop_mate_verdict(_root_state(CAP_FEN, RulesProfile.LIGUNGI), 0, 500)

    draft_state = GameState(
        Game(board_from_fen(ADVANCED_POSITION), rules=RulesProfile.LIGUNGI),
        0.0,
        min_placements=10,
        is_root=True,
    )
    assert provider.drop_mate_verdict(draft_state, 0, 500) == ("NO_MATE", 0)


def test_own_mate_witness_and_guards() -> None:
    """Decision 2's ``own_mate``: the witness pair, and its three no-op guards."""
    provider = GameMarshalCaptureProvider()

    assert provider.own_mate(_root_state(F_MOTIF_FEN, RulesProfile.LIGUNGI), 500) == (
        34280,
        13,
    )
    assert provider.own_mate(_root_state(F_MOTIF_FEN, RulesProfile.LEGACY), 500) == (
        34280,
        13,
    )
    assert provider.own_mate(_root_state(CAP_FEN, RulesProfile.LIGUNGI), 500) == (
        None,
        0,
    )

    draft_state = GameState(
        Game(board_from_fen(ADVANCED_POSITION), rules=RulesProfile.LIGUNGI),
        0.0,
        min_placements=10,
        is_root=True,
    )
    assert provider.own_mate(draft_state, 500) == (None, 0)


# ---------------------------------------------------------------------------
# KOM-1388: review follow-ups on KOM-1370 -- terminal-child guards (F1/F1b)
# and the guard fixtures the mutants of docs/reviews/kom1370-impl-review.md
# found unpinned (F2).
# ---------------------------------------------------------------------------


def test_drop_mate_verdict_terminal_child_is_no_mate() -> None:
    """F1: a move that ends the game (fourfold repetition) is never MATE."""
    provider = GameMarshalCaptureProvider()
    g = Game(board_from_fen(F9), rules=RulesProfile.LIGUNGI)
    for action in [655, 5421, 575, 6141, 655, 5421, 575, 6141, 655, 5421, 575]:
        g.play_action(action)
    s = GameState(g, 0.0, min_placements=10, is_root=True)

    assert g.terminal_after(6141) is True
    fen_before = board_to_fen(g._board)  # noqa: SLF001
    assert provider.drop_mate_verdict(s, 6141, 500) == ("NO_MATE", 0)
    assert board_to_fen(g._board) == fen_before  # noqa: SLF001


def test_own_mate_terminal_witness_does_not_fire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1b: a D4 witness that would end the game is withheld, not returned."""
    provider = GameMarshalCaptureProvider()
    state = _root_state(F_MOTIF_FEN, RulesProfile.LIGUNGI)

    assert provider.own_mate(state, 500) == (34280, 13)

    def fake_terminal_after(action: int) -> bool:
        return action == 34280

    monkeypatch.setattr(state.game, "terminal_after", fake_terminal_after)
    assert provider.own_mate(state, 500) == (None, 13)


def test_drop_mate_verdict_guard_fixtures() -> None:
    """F2: M3 (G3/G4 order) and M6 (G4's in_check must use the profile)."""
    provider = GameMarshalCaptureProvider()

    m3_fen = "9/9/9/9/4m4/4G4/9/9/g7M -/- w 3 - 40"
    assert provider.drop_mate_verdict(
        _root_state(m3_fen, RulesProfile.LIGUNGI), 4009, 500
    ) == ("NO_MATE", 0)

    m6_fen = "2m6/9/2|d:d:d|6/9/4|D:A|4/9/9/9/8M -/- b 3 - 39"
    assert provider.drop_mate_verdict(
        _root_state(m6_fen, RulesProfile.LIGUNGI), 173, 500
    ) == ("NO_MATE", 1)


def test_own_mate_guard_fixtures() -> None:
    """F2: M1 (marshal-missing guard), M2 (draft guard), M7 (in_check profile)."""
    provider = GameMarshalCaptureProvider()

    m1_fen = "9/9/9/9/4G4/9/9/9/8M -/- b 3 - 41"
    assert provider.own_mate(_root_state(m1_fen, RulesProfile.LIGUNGI), 500) == (
        None,
        0,
    )

    m2_fen = (
        "m8/9/9/9/9/9/M8/9/9 "
        "G1I1J2W2N3R2S2F2D4C1A2K1T1/g1i1j2w2n3r2s2f2d4c1a2k1t1 w 3 wb 2"
    )
    assert provider.own_mate(_root_state(m2_fen, RulesProfile.LIGUNGI), 500) == (
        None,
        0,
    )

    w6_fen = "9/2m6/2|d:d:d|6/9/4|D:A|4/9/9/9/8M -/- w 3 - 40"
    assert provider.own_mate(_root_state(w6_fen, RulesProfile.LIGUNGI), 500) == (
        None,
        1,
    )
    assert provider.own_mate(_root_state(w6_fen, RulesProfile.LEGACY), 500) == (
        None,
        0,
    )
