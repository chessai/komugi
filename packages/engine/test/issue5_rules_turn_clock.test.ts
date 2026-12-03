// Issue #5 (Rules module): the turn-clock (115) and progress-clock (120)
// planes past ply 512, where the ligungi profile (plyCap: null) keeps playing.
// They are min(turns, 512) / 512 and min(progressPlies, 512) / 512, exactly
// as the Python training encoder (src/komugi/engine/observation.py) computes
// them, so they never leave [0, 1]: past ply 512 the turn clock stays at 1,
// while the progress clock still follows the plies since the last capture,
// betrayal or arata (1 only after 512 of them). The network
// was trained under the 512-ply cap (plies 0..511 only, values up to
// 511/512), so 1.0 is just past its trained range. These tests pin that
// behaviour; observation.ts and the README describe what it means for play.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ADVANCED_POSITION, NUM_SQUARES } from '../src/constants.ts';
import { boardFromFen } from '../src/fen.ts';
import { Game, MaxTurns } from '../src/game.ts';
import { observation } from '../src/observation.ts';
import { RepetitionRule } from '../src/repetition.ts';

const TURN_CLOCK = 115;
const PROGRESS_CLOCK = 120;

function plane(obs: Float32Array, index: number): number {
  const base = index * NUM_SQUARES;
  const value = obs[base]!;
  for (let i = 1; i < NUM_SQUARES; i++) assert.equal(obs[base + i], value, `plane ${index} is not constant`);
  return value;
}

// Exact float32 values: bit-identical to today's encoder up to ply 512,
// held at 1 above it.
const EXPECTED: Array<[number, number]> = [
  [0, 0],
  [1, 1 / 512],
  [256, 0.5],
  [511, 0.998046875],
  [512, 1],
  [513, 1],
  [1024, 1],
  [1_000_000, 1],
];

test('MaxTurns is still 512, the cap the network was trained under', () => {
  assert.equal(MaxTurns, 512);
});

test('turn and progress clocks: exact values up to ply 512, held at 1 past it, never above', () => {
  const game = new Game(boardFromFen('4m4/9/9/9/4g4/9/9/4J4/4M4 -/- w 3 - 1'), RepetitionRule.FULL, 1, 'ligungi');
  for (const [plies, want] of EXPECTED) {
    game.turns = plies;
    game.progressPlies = plies;
    const obs = observation(game);
    assert.equal(plane(obs, TURN_CLOCK), Math.fround(want), `turn clock at ${plies}`);
    assert.equal(plane(obs, PROGRESS_CLOCK), Math.fround(want), `progress clock at ${plies}`);
  }
});

test('a ligungi game played past ply 512 is not terminal, its turn clock stays at 1, its progress clock in range', () => {
  // Deterministic random play from the Advanced start; this seed's game runs
  // past ply 600 under ligungi (no ply cap).
  let seed = 1;
  const next = (): number => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x80000000;
  };
  const game = new Game(boardFromFen(ADVANCED_POSITION), RepetitionRule.FULL, 1, 'ligungi');
  while (game.turns < 600) {
    const w = game.winState();
    assert.ok(!w[0] && !w[1] && !w[2], `the game ended at ply ${game.turns}; pick another seed`);
    const mask = game.validMoves();
    const ids: number[] = [];
    for (let i = 0; i < mask.length; i++) if (mask[i]) ids.push(i);
    game.play(ids[Math.floor(next() * ids.length)]!);
    if (game.turns > MaxTurns) {
      const obs = observation(game);
      assert.equal(plane(obs, TURN_CLOCK), 1);
      assert.equal(plane(obs, PROGRESS_CLOCK), Math.fround(Math.min(game.progressPlies, MaxTurns) / MaxTurns));
      assert.ok(plane(obs, PROGRESS_CLOCK) <= 1);
    }
  }
  assert.equal(game.turns, 600);
});
