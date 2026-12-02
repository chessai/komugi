// Issue #5 (Rules module, review follow-up): validateFen's two Marshal rules.
// A side has at most one Marshal, counting the board and its hand (captured
// pieces never go to hand and a Marshal is never converted). A position
// without one of the Marshals is fine: it is reached by capturing it. And a
// Marshal is in hand only while its side is drafting (each side places its
// Marshal first). Under ligungi both used to reach the engine and come back
// as the move filter's internal errors.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ACTION_SIZE } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardFromFen, canonicalFen, parseFen, validateFen } from '../src/fen.ts';
import type { WorkerReply } from '../src/protocol.ts';
import type { MatchState } from '../src/search/state.ts';
import { loadOracleFixture } from './oracle_helpers.ts';

const E = '9/9/9/9/9/9/9/9/9';

const REJECTED: Array<[string, string]> = [
  ['9/9/9/9/9/9/9/9/3M1M3 -/- w 3 - 1', '1st field (piece positions) is invalid [2 White Marshals]'],
  ['3m1m3/9/9/9/9/9/9/9/4M4 -/- w 3 - 1', '1st field (piece positions) is invalid [2 Black Marshals]'],
  ['4m4/9/9/9/9/9/9/9/|D:M|M7 -/- w 3 - 1', '1st field (piece positions) is invalid [2 White Marshals]'],
  ['4m4/9/9/9/9/9/9/9/4M4 M1/- w 3 wb 1', '2nd field (hand pieces) is invalid [2 White Marshals, counting the hand]'],
  [`${E} M2/m1 w 3 wb 1`, '2nd field (hand pieces) is invalid [2 White Marshals, counting the hand]'],
  ['4m4/9/9/9/9/9/9/9/4M4 -/m1 b 3 b 1', '2nd field (hand pieces) is invalid [2 Black Marshals, counting the hand]'],
  ['4m4/9/9/9/9/9/9/9/9 M1/- w 3 - 1', '2nd field (hand pieces) is invalid [White Marshal in hand, but White is not drafting]'],
  ['9/9/9/9/9/9/9/9/4M4 D1/m1 w 3 w 1', '2nd field (hand pieces) is invalid [Black Marshal in hand, but Black is not drafting]'],
];

test('more than one Marshal a side, or a Marshal in hand outside its draft, is rejected', () => {
  for (const [fen, error] of REJECTED) {
    assert.deepEqual(validateFen(fen), { ok: false, error }, fen);
    for (const f of [parseFen, boardFromFen, canonicalFen]) {
      assert.throws(() => f(fen), { message: `Invalid FEN: ${error}` }, fen);
    }
  }
});

test('missing Marshals (after a capture) and Marshals in a drafting hand stay valid', () => {
  for (const fen of [
    '4m4/9/9/9/9/9/9/9/9 -/- w 3 - 1', // White's Marshal captured
    '9/9/9/9/9/9/9/9/4M4 -/- b 3 - 1', // Black's Marshal captured
    `${E} -/- w 3 - 1`,
    `${E} M1/m1 w 3 wb 1`,
    '9/9/9/9/9/9/9/9/4M4 -/m1 b 3 b 1', // White done drafting, Black still to place its Marshal
    `${E} G2/- w 3 w 1`, // a committed rules fixture case: no Marshal at all
  ]) {
    assert.deepEqual(validateFen(fen), { ok: true }, fen);
  }
  for (const rec of loadOracleFixture().records) assert.deepEqual(validateFen(rec.komugiFen), { ok: true }, rec.id);
});

function isErr(reply: WorkerReply): reply is { id: string | number; err: string } {
  return 'err' in reply;
}

test('under ligungi the engine answers both with Invalid FEN, not an internal error', async () => {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const batch = (states: MatchState[]) => states.map((s) => leaf(s));
  for (const [fen, error] of [
    ['9/9/9/9/9/9/9/9/3M1M3 -/- w 3 - 1', '1st field (piece positions) is invalid [2 White Marshals]'],
    ['4m4/9/9/9/9/9/9/9/9 M1/- w 3 - 1', '2nd field (hand pieces) is invalid [White Marshal in hand, but White is not drafting]'],
  ] as const) {
    const engine = new WorkerEngine();
    const replies: WorkerReply[] = [
      engine.handle({ id: 1, fen, sims: 8, rules: 'ligungi' }),
      await engine.handleAsync({ id: 2, fen, sims: 8, rules: 'ligungi' }),
      await engine.handleFast({ id: 3, fen, sims: 8, batch: 4, rules: 'ligungi' }, batch),
    ];
    for (const reply of replies) {
      assert.ok(isErr(reply), JSON.stringify(reply));
      assert.equal(reply.err, `Invalid FEN: ${error}`, fen);
    }
  }
});
