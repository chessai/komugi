"""KOM-1293: the mirror-augmentation core (``komugi.train.mirror``).

The bet of the unit is that the vectorised plane remap equals the engine's own
``_mirror_action`` on every id, and that mirroring a training row equals
building the engine's mirrored game (``Game.symmetries``) and reading the row
off it. Both are checked exhaustively / on real advanced-ligungi positions
rather than spot-checked.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.engine import action_encoding
from komugi.engine.game import (
    Game,
    RulesProfile,
    _mirror_action,
    _mirror_pi,
    _mirror_sq,
    draft_placements,
)
from komugi.train import mirror
from komugi.train.mirror import (
    MIRROR_AUGMENT_DOMAIN,
    action_mirror_perm,
    mirror_flags,
    mirror_rng,
    mirror_rows,
    square_mirror_perm,
)

_N_ACTIONS: Final[int] = action_encoding.ACTION_SIZE
_A1_START: Final[int] = action_encoding.A1_START
_B_START: Final[int] = action_encoding.B_START
_C_START: Final[int] = action_encoding.C_START

_MIN_PLACEMENTS: Final[int] = 8
_MIN_BOARD_MOVES: Final[int] = 20
_MIN_CHECKS: Final[int] = 12


class _AdvancedGame(Game):
    """Advanced start without ``Game.set_start_mode`` (no class-wide mutation)."""

    _START_MODE: str = "advanced"


# ---------------------------------------------------------------------------
# permutations
# ---------------------------------------------------------------------------


def test_perm_matches_mirror_action_and_is_involution() -> None:
    perm = action_mirror_perm()
    assert perm.shape == (_N_ACTIONS,)
    assert perm.dtype == np.int64
    expected = np.array([_mirror_action(a) for a in range(_N_ACTIONS)], dtype=np.int64)
    np.testing.assert_array_equal(perm, expected)
    np.testing.assert_array_equal(perm[perm], np.arange(_N_ACTIONS))
    assert action_mirror_perm() is perm  # cached


def test_perms_are_read_only() -> None:
    for perm in (action_mirror_perm(), square_mirror_perm()):
        assert not perm.flags.writeable
        with pytest.raises(ValueError):
            perm[0] = 1


def test_square_perm_matches_mirror_sq() -> None:
    sq = square_mirror_perm()
    assert sq.shape == (81,)
    np.testing.assert_array_equal(sq, np.array([_mirror_sq(s) for s in range(81)]))
    assert not np.array_equal(sq, np.arange(81)[::-1])
    assert square_mirror_perm() is sq


# ---------------------------------------------------------------------------
# against Game.symmetries on real positions
# ---------------------------------------------------------------------------


def _pick(rng: np.random.Generator, game: Game) -> int | None:
    """Seeded move: block-B placements until the mover has 8, then any legal."""
    legal = np.flatnonzero(game.valid_moves())
    if legal.size == 0:
        return None
    mover = int(game._board.turn)
    if game.in_draft(mover) and draft_placements(game._board, mover) < _MIN_PLACEMENTS:
        legal = legal[(legal >= _B_START) & (legal < _C_START)]
        assert legal.size > 0, "no draft-continuing placement is legal"
    return int(rng.choice(legal))


def _check_position(
    rng: np.random.Generator, game: Game, action: int
) -> tuple[bool, bool, bool]:
    """Compare mirror_rows against the engine's mirrored game at *game*.

    Returns (mapped a legal block-A1 action, plane 118 nonzero, plane 119
    nonzero). Plane 118 is the last move's from-square, written only when the
    last move was a board move (from_sq >= 0); plane 119 is its to-square.
    """
    legal_mask = game.valid_moves().astype(bool)
    legal = np.flatnonzero(legal_mask)
    pi = np.zeros(_N_ACTIONS, dtype=np.float32)
    pi[legal] = rng.random(legal.size).astype(np.float32) + np.float32(0.01)
    pi /= pi.sum()
    (_, _), (mgame, mpi) = game.symmetries(pi)

    a1 = legal[(legal >= _A1_START) & (legal < _B_START)]
    second = int(a1[0]) if a1.size else action
    obs = game.observation()
    fc = game.final_control()
    batch = {
        "observation": torch.from_numpy(np.stack([obs, obs])),
        "policy_target": torch.from_numpy(np.stack([pi, pi])),
        "final_control": torch.from_numpy(np.stack([fc, fc])),
        "action": torch.tensor([action, second], dtype=torch.int64),
    }
    out = mirror_rows(batch, torch.tensor([True, True]))

    mobs = mgame.observation()
    assert torch.equal(out["observation"][0], torch.from_numpy(mobs))
    np.testing.assert_array_equal(out["policy_target"][0].numpy(), _mirror_pi(pi))
    np.testing.assert_array_equal(out["policy_target"][0].numpy(), mpi)
    mlegal = mgame.valid_moves().astype(bool)
    np.testing.assert_array_equal(out["policy_target"][0].numpy() > 0, mlegal)
    np.testing.assert_array_equal(
        out["final_control"][0].numpy(), np.asarray(mgame.final_control())
    )
    np.testing.assert_array_equal(
        out["final_control"][0].numpy(), np.asarray(fc)[square_mirror_perm()]
    )

    # The played action maps to the mirrored game's corresponding legal move:
    # playing both leaves mirror-image positions.
    for row, original in ((0, action), (1, second)):
        mapped = int(out["action"][row])
        assert mapped == _mirror_action(original)
        assert mlegal[mapped]
        g1 = game.clone()
        g1.play_action(original)
        g2 = mgame.clone()
        g2.play_action(mapped)
        np.testing.assert_array_equal(g2.observation(), g1.observation()[..., ::-1])

    return bool(a1.size), bool(np.any(obs[118] != 0)), bool(np.any(obs[119] != 0))


def test_mirror_rows_matches_game_symmetries_on_real_positions() -> None:
    for seed in range(20):
        rng = np.random.default_rng(np.random.SeedSequence(1293, spawn_key=(seed,)))
        game = _AdvancedGame(rules=RulesProfile("ligungi"))
        checks = draft_checks = post_checks = board_moves = 0
        saw_a1 = saw_118 = saw_119 = False
        while board_moves < _MIN_BOARD_MOVES + 4:
            if game.win_state().any():
                break
            action = _pick(rng, game)
            if action is None:
                break
            mover = int(game._board.turn)
            drafting = game.in_draft(mover)
            a1, p118, p119 = _check_position(rng, game, action)
            checks += 1
            draft_checks += drafting
            post_checks += not drafting
            saw_a1 |= a1
            saw_118 |= p118
            saw_119 |= p119
            game.play_action(action)
            board_moves += not drafting
        if board_moves >= _MIN_BOARD_MOVES:
            break
    else:
        pytest.fail("no seed reached the board-move quota")
    assert checks >= _MIN_CHECKS
    assert draft_checks > 0 and post_checks > 0
    assert saw_a1, "no checked position had a legal block-A1 (stack) action"
    assert saw_118, "no checked position followed a board move (plane 118 all zero)"
    assert saw_119, "no checked position had a nonzero plane 119"


# ---------------------------------------------------------------------------
# mirror_rows on synthetic batches
# ---------------------------------------------------------------------------


def _batch(n: int, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    action = torch.randint(0, _N_ACTIONS, (n,), generator=g)
    action[0] = -1
    action[1] = _N_ACTIONS
    return {
        "observation": torch.rand((n, 5, 9, 9), generator=g),
        "policy_target": torch.rand((n, _N_ACTIONS), generator=g),
        "final_control": torch.randint(0, 3, (n, 81), generator=g).to(torch.int8),
        "action": action,
        "value": torch.rand((n, 3), generator=g),
        "policy_kl": torch.rand((n,), generator=g),
    }


_FLIP: Final[list[bool]] = [True, True, False, True, False, False, True, False]


def test_unflagged_rows_and_other_keys_untouched() -> None:
    batch = _batch(len(_FLIP))
    flip = torch.tensor(_FLIP)
    out = mirror_rows(batch, flip)
    assert set(out) == set(batch)
    assert out["value"] is batch["value"]
    assert out["policy_kl"] is batch["policy_kl"]
    perm = torch.from_numpy(action_mirror_perm().copy())
    sq = torch.from_numpy(square_mirror_perm().copy())
    for i, flagged in enumerate(_FLIP):
        if not flagged:
            for key in ("observation", "policy_target", "final_control", "action"):
                assert torch.equal(out[key][i], batch[key][i]), key
            continue
        assert torch.equal(out["observation"][i], batch["observation"][i].flip(-1))
        assert torch.equal(out["policy_target"][i], batch["policy_target"][i][perm])
        assert torch.equal(out["final_control"][i], batch["final_control"][i][sq])
        a = int(batch["action"][i])
        want = a if not 0 <= a < _N_ACTIONS else _mirror_action(a)
        assert int(out["action"][i]) == want
    # rows 0 and 1 are flagged and carry out-of-range actions: unchanged
    assert int(out["action"][0]) == -1
    assert int(out["action"][1]) == _N_ACTIONS


def test_inputs_not_modified_in_place() -> None:
    batch = _batch(len(_FLIP))
    before = {k: v.clone() for k, v in batch.items()}
    out = mirror_rows(batch, torch.tensor(_FLIP))
    for key, value in batch.items():
        assert torch.equal(value, before[key]), key
    for key in ("observation", "policy_target", "final_control", "action"):
        assert out[key] is not batch[key]
        assert not torch.equal(out[key], batch[key]), key


def test_mirror_twice_is_identity() -> None:
    """One all-flagged pass changes observation; two passes restore every key."""
    batch = _batch(len(_FLIP), seed=3)
    once = mirror_rows(batch, torch.ones(len(_FLIP), dtype=torch.bool))
    assert not torch.equal(once["observation"], batch["observation"])
    flip = torch.tensor(_FLIP)
    twice = mirror_rows(mirror_rows(batch, flip), flip)
    for key, value in batch.items():
        assert torch.equal(twice[key], value), key


def test_no_flag_returns_same_objects() -> None:
    batch = _batch(4)
    out = mirror_rows(batch, torch.zeros(4, dtype=torch.bool))
    assert out is not batch
    assert set(out) == set(batch)
    for key, value in batch.items():
        assert out[key] is value, key


def test_shape_errors_raise() -> None:
    n = 4
    ok = torch.ones(n, dtype=torch.bool)

    def swapped(key: str, value: torch.Tensor) -> dict[str, torch.Tensor]:
        b = _batch(n)
        b[key] = value
        return b

    with pytest.raises(ValueError, match=r"flip.*\(4,\).*torch\.int64"):
        mirror_rows(_batch(n), torch.ones(n, dtype=torch.int64))
    with pytest.raises(ValueError, match=r"flip.*\(4, 1\)"):
        mirror_rows(_batch(n), torch.ones((n, 1), dtype=torch.bool))
    with pytest.raises(ValueError, match=r"observation.*\(4, 5, 9, 8\)"):
        mirror_rows(swapped("observation", torch.zeros((n, 5, 9, 8))), ok)
    with pytest.raises(ValueError, match=r"policy_target.*\(4, 100\)"):
        mirror_rows(swapped("policy_target", torch.zeros((n, 100))), ok)
    with pytest.raises(ValueError, match=r"final_control.*\(4, 80\)"):
        mirror_rows(swapped("final_control", torch.zeros((n, 80))), ok)
    cases: dict[str, torch.Tensor] = {
        "observation": torch.zeros((n + 1, 5, 9, 9)),
        "policy_target": torch.zeros((n + 1, _N_ACTIONS)),
        "final_control": torch.zeros((n + 1, 81), dtype=torch.int8),
        "action": torch.zeros((n + 1,), dtype=torch.int64),
    }
    for key, value in cases.items():
        with pytest.raises(ValueError, match=rf"{key}.*\({n + 1}"):
            mirror_rows(swapped(key, value), ok)


# ---------------------------------------------------------------------------
# the flag stream
# ---------------------------------------------------------------------------


def test_mirror_flags_deterministic_and_rate() -> None:
    a = mirror_flags(mirror_rng(7), 1000, 0.5)
    b = mirror_flags(mirror_rng(7), 1000, 0.5)
    assert a.dtype == np.bool_
    np.testing.assert_array_equal(a, b)
    assert not mirror_flags(mirror_rng(7), 1000, 0.0).any()
    assert mirror_flags(mirror_rng(7), 1000, 1.0).all()
    rate = float(mirror_flags(mirror_rng(11), 20_000, 0.5).mean())
    assert 0.49 <= rate <= 0.51
    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mirror_flags(mirror_rng(0), 10, bad)
    with pytest.raises(ValueError):
        mirror_flags(mirror_rng(0), -1, 0.5)


def test_mirror_rng_is_disjoint_from_index_stream() -> None:
    assert 0 <= MIRROR_AUGMENT_DOMAIN < 2**32
    for seed in (0, 1, 42, 1293, 2**31 + 5):
        ours: npt.NDArray[np.float64] = mirror_rng(seed).random(8)
        index: npt.NDArray[np.float64] = np.random.default_rng(
            np.random.SeedSequence(seed)
        ).random(8)
        assert not np.any(ours == index)


def test_module_imports_only_allowed() -> None:
    assert mirror.__file__ is not None
    tree = ast.parse(Path(mirror.__file__).read_text(encoding="utf-8"))
    allowed_third_party = {"numpy", "torch"}
    seen = 0
    for node in ast.walk(tree):
        names: list[str]
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            assert node.module is not None
            names = [node.module]
        else:
            continue
        for name in names:
            seen += 1
            top = name.split(".")[0]
            ok = (
                top in sys.stdlib_module_names
                or top in allowed_third_party
                or name == "komugi.engine"
                or name.startswith("komugi.engine.")
            )
            assert ok, f"disallowed import {name!r}"
    assert seen > 0
