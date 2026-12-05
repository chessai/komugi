"""KOM-1223 step 1: self-play search micro-benchmark (no GPU, no campaign).

Plays self-play-shaped games: the real engine Game + GameState adapter, the real
make_evaluator (so observation encoding runs), and the real GumbelSearch with the
campaign's budgets (fast m=8/n=32 with p=0.75, full m=32/n=256). Only the
network is replaced by a stub BatchEvaluator returning uniform logits and a
fixed WDL, so the timings are the CPU-side cost a self-play worker pays per move
EXCLUDING the GPU round trip.

usage (from a komugi worktree root):
  nix develop .#test -c bash -c 'export PYTHONPATH=$PWD/src; python <this> --moves 60 --games 2 [--profile out.prof]'
"""
from __future__ import annotations

import argparse
import cProfile
import pstats
import random
import sys
import time

import numpy as np

from komugi.engine.game import Game
from komugi.search.gumbel import GumbelConfig, GumbelSearch
from komugi.selfplay.adapter import GameState, make_evaluator
from komugi.selfplay.inference import NetEval


class StubNet:
    """Uniform policy logits, a fixed mildly-uncertain WDL, zero moves-left."""

    def __init__(self, num_actions: int) -> None:
        self.num_actions = num_actions
        self.calls = 0
        self.rows = 0

    def evaluate(self, obs, legal):  # noqa: ANN001
        n = obs.shape[0]
        self.calls += 1
        self.rows += n
        policy = np.zeros((n, self.num_actions), dtype=np.float32)
        wdl = np.tile(np.array([0.4, 0.2, 0.4], dtype=np.float32), (n, 1))
        mlh = np.zeros((n,), dtype=np.float32)
        return NetEval(policy, wdl, mlh)


def run(moves: int, games: int, seed: int, num_actions: int, campaign: bool = False, rules: str | None = None) -> dict:
    provider = None
    if campaign:
        from komugi.selfplay.tactical import GameMarshalCaptureProvider
        provider = GameMarshalCaptureProvider()
    rng = random.Random(seed)
    net = StubNet(num_actions)
    evaluator = make_evaluator(net, 0.0)
    searches = {"fast": [0, 0.0], "full": [0, 0.0]}
    plies = 0
    t_all = time.perf_counter()
    for g in range(games):
        if rules is None:
            game = Game()
        else:
            from komugi.engine.rules import RulesProfile
            game = Game(rules=RulesProfile(rules))
        state = GameState(game, 0.0, min_placements=(10, 10), is_root=True)
        for ply in range(moves):
            if state.is_terminal():
                break
            fast = rng.random() < 0.75
            m, n = (8, 32) if fast else (32, 256)
            extra = dict(proof_mode='interval_v1', discovery_mode='root_win_v1') if campaign else {}
            cfg = GumbelConfig(num_actions=num_actions, m=m, n=n, seed=seed * 100003 + g * 1009 + ply, **extra)
            t0 = time.perf_counter()
            if provider is None:
                result = GumbelSearch(evaluator, cfg).search(state)
            else:
                result = GumbelSearch(evaluator, cfg, tactical_provider=provider).search(state)
            dt = time.perf_counter() - t0
            key = "fast" if fast else "full"
            searches[key][0] += 1
            searches[key][1] += dt
            state.play(result.action)
            plies += 1
    wall = time.perf_counter() - t_all
    return {"plies": plies, "wall_s": wall, "net_calls": net.calls, "net_rows": net.rows,
            "fast": searches["fast"], "full": searches["full"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", type=int, default=60)
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--rules", default=None, help="engine rules profile, e.g. ligungi (main only)")
    ap.add_argument("--campaign", action="store_true", help="proof interval_v1 + discovery root_win_v1 + tactical provider, as campaign6")
    args = ap.parse_args()
    from komugi.engine.action_encoding import ACTION_SIZE
    if args.profile:
        prof = cProfile.Profile()
        prof.enable()
        res = run(args.moves, args.games, args.seed, ACTION_SIZE, args.campaign, args.rules)
        prof.disable()
        prof.dump_stats(args.profile)
        st = pstats.Stats(prof).sort_stats("tottime")
        st.print_stats(25)
    else:
        res = run(args.moves, args.games, args.seed, ACTION_SIZE, args.campaign, args.rules)
    f_n, f_t = res["fast"]
    u_n, u_t = res["full"]
    sims = f_n * 32 + u_n * 256
    print(f"plies {res['plies']}  wall {res['wall_s']:.2f}s  net_calls {res['net_calls']} rows {res['net_rows']}")
    print(f"fast searches {f_n}: {1000 * f_t / max(f_n, 1):.1f} ms each; full searches {u_n}: {1000 * u_t / max(u_n, 1):.1f} ms each")
    print(f"per simulation (search time / budgeted sims): {1e6 * (f_t + u_t) / max(sims, 1):.0f} us")
    print(f"mean per move: {1000 * (f_t + u_t) / max(f_n + u_n, 1):.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
