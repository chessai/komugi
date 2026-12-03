#!/usr/bin/env python3
"""make-onnx-fixture.py -- write the KOM_ONNX_FIXTURE that the engine
package's real-model suites (test/ort.test.ts, test/batch_evaluator_ort.test.ts)
check a model against.

Usage: make-onnx-fixture.py CARD ONNX OUT [--count N] [--seed S]

Plays one seeded random game from the Advanced start with the Python rules
engine and records COUNT of the positions it visits (half from the draft,
half from the play phase, spread over the game). Each position carries its
SAN history from the start, so the TypeScript side rebuilds it by replaying
that history; its observation, encoded by komugi's Python encoder (which the
TypeScript encoder must match bit for bit); and the model's outputs for that
observation, computed with the ``onnx`` package's reference evaluator (plain
numpy, independent of ONNX Runtime). The suites then compare onnxruntime-web's
outputs against these.

The game is walked with ``komugi.engine.api.Gungi`` (which spells the SANs)
and ``komugi.engine.game.Game`` (which encodes the observation) in step. A move
is only chosen if its SAN is unique in the position and ``Game`` also calls it
legal, so the replay cannot depend on how an ambiguous SAN is resolved; the
draft is held open for the first DRAFT_MIN_PLACEMENTS placements per side.

Needs komugi importable with its Cython extension built (``ensure_ext`` in
ci/release/lib.sh), plus numpy and onnx: the ``.#ci`` shell.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import sys
from pathlib import Path
from typing import Any, Final

import numpy as np
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

from komugi.engine import action_encoding
from komugi.engine.api import Gungi
from komugi.engine.cyboard import board_from_fen
from komugi.engine.fen import ADVANCED_POSITION
from komugi.engine.game import Game, RepetitionRule
from komugi.engine.observation import PLANE_MAP_VERSION

#: Plies the walk plays at most; it also stops when the game ends.
MAX_PLIES: Final[int] = 160
#: Placements each side makes before the walk may end its draft (a uniformly
#: random mover would otherwise end it within a ply or two, as often as not).
DRAFT_MIN_PLACEMENTS: Final[int] = 6
DEFAULT_COUNT: Final[int] = 12
DEFAULT_SEED: Final[int] = 20261201


class Softplus(OpRun):
    """log(1 + exp(x)) computed without overflow. The reference evaluator's
    own Softplus takes exp(x) first, which is inf in float32 above about 88."""

    def _run(self, X: np.ndarray) -> tuple[np.ndarray]:  # noqa: N803 (ONNX input name)
        return (np.logaddexp(X.dtype.type(0), X).astype(X.dtype),)


def encode_array(array: np.ndarray) -> str:
    """base64 of the array's float32 little-endian C-order bytes."""
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f4").tobytes()).decode("ascii")


def walk(seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (draft, play) position records from one seeded random game.

    Each record has ``fen``, ``history`` and ``obs`` (a float32 array)."""
    rng = random.Random(seed)
    gungi = Gungi(ADVANCED_POSITION)
    # PLACEMENT: the repetition rule the TypeScript replay uses for the
    # default rules profile (root.ts's replayEntries).
    game = Game(board=board_from_fen(ADVANCED_POSITION), repetition_rule=RepetitionRule.PLACEMENT)
    history: list[str] = []
    draft: list[dict[str, Any]] = []
    play: list[dict[str, Any]] = []
    for _ in range(MAX_PLIES):
        record = {
            "fen": str(gungi.fen()),
            "history": list(history),
            "obs": np.ascontiguousarray(game.observation(), dtype=np.float32),
        }
        (draft if gungi.in_draft() else play).append(record)
        if gungi.is_game_over():
            break
        legal = game.valid_moves()
        moves = gungi.moves({"verbose": True})
        sans = [str(move["san"]) for move in moves]
        candidates = [
            move
            for move in moves
            if sans.count(str(move["san"])) == 1 and legal[action_encoding.encode_move(dict(move))]
        ]
        if len(history) < 2 * DRAFT_MIN_PLACEMENTS:
            candidates = [move for move in candidates if not move.get("draftFinished")] or candidates
        if not candidates:
            break
        choice = candidates[rng.randrange(len(candidates))]
        played = gungi.move(str(choice["san"]))
        game.play_action(int(action_encoding.encode_move(dict(played))))
        history.append(str(choice["san"]))
    return draft, play


def spread(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """`count` records evenly spaced over `records` (all of them if fewer)."""
    if len(records) <= count:
        return list(records)
    step = len(records) / count
    return [records[int(i * step)] for i in range(count)]


def build_fixture(card: dict[str, Any], onnx_path: Path, count: int, seed: int) -> dict[str, Any]:
    plane_map_version = card["compatibilityKey"]["planeMapVersion"]
    if plane_map_version != PLANE_MAP_VERSION:
        raise ValueError(
            f"card planeMapVersion {plane_map_version} differs from the Python encoder's {PLANE_MAP_VERSION}"
        )
    draft, play = walk(seed)
    chosen = spread(draft, count // 2) + spread(play, count - count // 2)
    if len(chosen) < count:
        raise ValueError(f"the walk gave {len(draft)} draft and {len(play)} play positions, need {count}")

    evaluator = ReferenceEvaluator(str(onnx_path), new_ops=[Softplus])
    positions = []
    policy_size = 0
    for record in chosen:
        outputs = evaluator.run(None, {"obs": record["obs"][np.newaxis]})
        policy, wdl, moves_left = (np.asarray(out, dtype=np.float32) for out in outputs)
        if policy.shape[0] != 1 or wdl.shape != (1, 3) or moves_left.size != 1:
            raise ValueError(f"unexpected output shapes {policy.shape}, {wdl.shape}, {moves_left.shape}")
        policy_size = policy.shape[1]
        positions.append({
            "fen": record["fen"],
            "history": record["history"],
            "obs": encode_array(record["obs"]),
            "policy": encode_array(policy[0]),
            "wdl": encode_array(wdl[0]),
            "moves_left": encode_array(moves_left.reshape(1)),
        })
    return {
        "shapes": {
            "obs": list(chosen[0]["obs"].shape),
            "policy": [policy_size],
            "wdl": [3],
            "moves_left": [1],
        },
        "plane_map_version": plane_map_version,
        "positions": positions,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("card", type=Path)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.count < 8:
        parser.error("--count must be at least 8 (batch_evaluator_ort.test.ts uses 8 positions)")

    card = json.loads(args.card.read_text(encoding="utf-8"))
    fixture = build_fixture(card, args.onnx, args.count, args.seed)
    args.out.write_text(json.dumps(fixture) + "\n", encoding="utf-8")
    print(f"make-onnx-fixture: wrote {len(fixture['positions'])} positions to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
