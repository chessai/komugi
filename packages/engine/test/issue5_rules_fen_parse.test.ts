// Issue #5 (Rules module): validateFen agrees with parseFen. A tower's pieces
// must each be exactly one piece letter (the check was a substring test, so
// `|fd:D|` and `|:|` passed validateFen and then made parseFen throw). And the
// engine answers every FEN it is sent with a reply, never a throw, including
// one validateFen accepts that has no legal move or whose search reaches a
// position with none. validateFen checks each FEN's own consistency, not that
// a game can reach it.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ACTION_SIZE, ADVANCED_POSITION, BEGINNER_POSITION } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardFromFen, parseFen, validateFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { RepetitionRule } from '../src/repetition.ts';
import type { MatchState } from '../src/search/state.ts';
import type { WorkerReply } from '../src/protocol.ts';
import { loadOracleFixture, positionRecords } from './oracle_helpers.ts';

const E = '9/9/9/9/9/9/9/9';

const BAD_TOWERS: string[] = [
  `${E}/|fd:D|8 -/- w 3 - 1`,
  `${E}/|:|8 -/- w 3 - 1`,
  `${E}/|M::d|8 -/- w 3 - 1`,
  `${E}/|M:|8 -/- w 3 - 1`,
  `${E}/|:M|8 -/- w 3 - 1`,
  `${E}/|Dd:M|8 -/- w 3 - 1`,
];

test('a tower piece that is not exactly one piece letter is invalid, as parseFen says', () => {
  for (const fen of BAD_TOWERS) {
    const result = validateFen(fen);
    assert.deepEqual(result, { ok: false, error: '1st field (piece positions) is invalid [invalid piece] @(9-1)' }, fen);
    assert.throws(() => parseFen(fen), { message: `Invalid FEN: ${result.ok ? '' : result.error}` }, fen);
  }
  assert.equal(validateFen(`${E}/|d:G:M|8 -/- w 3 - 1`).ok, true);
});

// Deterministic PRNG (mulberry32).
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const ALPHABET = 'mgijwnrsfdcaktMGIJWNRSFDCAKTxX0123456789|:/- wb+_';

function mutate(fen: string, r: () => number): string {
  let s = fen;
  const edits = 1 + Math.floor(r() * 3);
  for (let k = 0; k < edits; k++) {
    const at = Math.floor(r() * (s.length + 1));
    const ch = ALPHABET[Math.floor(r() * ALPHABET.length)]!;
    const op = r();
    if (op < 0.4) s = s.slice(0, at) + ch + s.slice(at + 1);
    else if (op < 0.7) s = s.slice(0, at) + ch + s.slice(at);
    else s = s.slice(0, at) + s.slice(at + 1);
  }
  return s;
}

test('fuzz: validateFen accepts exactly the strings parseFen and boardFromFen accept', () => {
  const seeds = positionRecords(loadOracleFixture())
    .filter((_, i) => i % 10 === 0)
    .map((rec) => rec.komugiFen);
  seeds.push(ADVANCED_POSITION, BEGINNER_POSITION, `${E}/|d:G:M|8 D1/d1 w 3 - 1`);
  const r = rng(5);
  let accepted = 0;
  let rejected = 0;
  for (let i = 0; i < 30000; i++) {
    const fen = mutate(seeds[i % seeds.length]!, r);
    const ok = validateFen(fen).ok;
    let parses = true;
    try {
      parseFen(fen);
      boardFromFen(fen);
    } catch {
      parses = false;
    }
    assert.equal(parses, ok, `validateFen says ${ok} but parseFen/boardFromFen ${parses ? 'accept' : 'throw'}: ${JSON.stringify(fen)}`);
    if (ok) accepted += 1;
    else rejected += 1;
  }
  assert.ok(accepted > 1000 && rejected > 1000, `accepted=${accepted} rejected=${rejected}`);
});

// White to move in the draft with a piece in hand, but every square of its
// home ranks is topped by a Black piece: not terminal (the draft is on) and
// no legal move. validateFen accepts it (a well-formed string with nothing
// it checks for); the engine must still answer with an error.
const NO_MOVE_FEN = '9/9/9/9/9/9/sssssssss/sssssssss/sssssssss D1/s1 w 3 wb 1';

function isErr(reply: WorkerReply): reply is { id: string | number; err: string } {
  return 'err' in reply;
}

test('the engine replies with an error, never a throw, for a validateFen-accepted FEN with no legal move', async () => {
  assert.equal(validateFen(NO_MOVE_FEN).ok, true);
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const batch = (states: MatchState[]) => states.map((s) => leaf(s));
  const engine = new WorkerEngine();
  const replies: WorkerReply[] = [
    engine.handle({ id: 1, fen: NO_MOVE_FEN, sims: 8 }),
    await engine.handleAsync({ id: 2, fen: NO_MOVE_FEN, sims: 8 }),
    await engine.handleFast({ id: 3, fen: NO_MOVE_FEN, sims: 8, batch: 4 }, batch),
    await engine.handleFast({ id: 4, fen: NO_MOVE_FEN, sims: 8, batch: 4, rules: 'ligungi' }, batch),
  ];
  for (const reply of replies) {
    assert.ok(isErr(reply), JSON.stringify(reply));
    assert.match(reply.err, /no legal actions/);
  }
  // The engine is still usable afterwards.
  const ok = engine.handle({ id: 5, fen: '4m4/9/9/9/4g4/9/9/4J4/4M4 -/- w 3 - 1', sims: 8 });
  assert.ok(!isErr(ok), JSON.stringify(ok));
});

// A position validateFen accepts (each field consistent) that no game reaches:
// Black's piece sits under White's General in White's home ranks during the
// draft. White's tactician drop onto that tower converts it and pays with the
// soldier from hand, leaving White drafting with an empty hand: a child that
// is not terminal and has no legal move. A small budget never visits it and
// returns a move; a larger one does, and the engine must answer with an error
// reply, never a throw.
const STUCK_FEN = '4m4/9/9/9/9/9/9/9/|d:G|3M4 T1D1/- w 3 w 1';

test('a search that reaches a stuck child of an accepted FEN replies with an error, never a throw', async () => {
  assert.equal(validateFen(STUCK_FEN).ok, true);
  // The stuck child exists: not terminal, no legal move.
  const game = new Game(boardFromFen(STUCK_FEN), RepetitionRule.PLACEMENT);
  const mask = game.validMoves();
  let stuck = 0;
  for (let id = 0; id < mask.length; id++) {
    if (!mask[id]) continue;
    game.play(id);
    const w = game.winState();
    if (!w[0] && !w[1] && !w[2] && !game.validMoves().some((x) => x !== 0)) stuck += 1;
    game.undo();
  }
  assert.ok(stuck > 0, 'expected a stuck child');

  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const batch = (states: MatchState[]) => states.map((s) => leaf(s));
  // 8 simulations stop before the stuck child: a move.
  const small = new WorkerEngine().handle({ id: 0, fen: STUCK_FEN, sims: 8 });
  assert.ok(!isErr(small), JSON.stringify(small));
  // 200 simulations reach it on every entry point: an error reply.
  const replies: WorkerReply[] = [
    new WorkerEngine().handle({ id: 1, fen: STUCK_FEN, sims: 200 }),
    await new WorkerEngine().handleAsync({ id: 2, fen: STUCK_FEN, sims: 200 }),
    await new WorkerEngine().handleFast({ id: 3, fen: STUCK_FEN, sims: 200, batch: 4 }, batch),
  ];
  for (const reply of replies) {
    assert.ok(isErr(reply), JSON.stringify(reply).slice(0, 300));
    assert.match(reply.err, /no legal action/);
  }
});
