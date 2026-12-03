// Issue #5 (Rules module): validateFen rejects well-formed FENs that
// contradict themselves, which reached the engine as positions with no legal
// move or that the move generator assumes away: a move number below 1, an
// empty drafting field, a tower taller than the mode allows, a marshal under
// another piece, a marshal on a tower in modes 0-1, the side to move not
// drafting while the other side is, and a drafting side with an empty hand
// (the Marshal-count rules: issue5_rules_fen_marshals.test.ts). The Python
// reference's validate_fen accepts all of them. This checks each FEN on its
// own, not that a game can reach it (issue5_rules_fen_parse.test.ts pins the
// engine's error reply for an accepted position it cannot search).

import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  ACTION_SIZE,
  ADVANCED_POSITION,
  BEGINNER_POSITION,
  INTERMEDIATE_POSITION,
  INTRO_POSITION,
} from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardFromFen, canonicalFen, parseFen, validateFen } from '../src/fen.ts';
import type { WorkerReply } from '../src/protocol.ts';
import type { MatchState } from '../src/search/state.ts';
import { loadOracleFixture } from './oracle_helpers.ts';

const E = '9/9/9/9/9/9/9/9/9';
const K = '4m4/9/9/9/9/9/9/9'; // ranks 1-8 with Black's Marshal

const REJECTED: Array<[string, string]> = [
  [`${K}/4M4 -/- w 3 - -5`, '6th field (full move number) is invalid [expected an integer >= 1, received -5]'],
  [`${K}/4M4 -/- w 3 - 0`, '6th field (full move number) is invalid [expected an integer >= 1, received 0]'],
  [`${K}/4M4 -/- w 3 - 2147483648`, '6th field (full move number) is invalid [expected an integer <= 2147483647, received 2147483648]'],
  [`${K}/4M4 -/- w 3 - 99999999999999999999`, '6th field (full move number) is invalid [expected an integer <= 2147483647, received 99999999999999999999]'],
  [`${E} M1/m1 w 3  1`, "5th field (drafting availability) is invalid [expected '-', 'w', 'b', or 'wb', received ]"],
  [`4m4/9/9/9/9/9/9/4M4/|D:F:J|8 -/- w 0 - 1`, '1st field (piece positions) is invalid [tower of 3 in mode 0] @(9-1)'],
  [`4m4/9/9/9/9/9/9/4M4/|D:F:J|8 -/- w 1 - 1`, '1st field (piece positions) is invalid [tower of 3 in mode 1] @(9-1)'],
  [`4m4/9/9/9/9/9/9/4M4/1|D:F:J|7 -/- w 2 - 1`, '1st field (piece positions) is invalid [tower of 3 in mode 2] @(9-2)'],
  [`${K}/|M:D|8 -/- w 3 - 1`, '1st field (piece positions) is invalid [marshal under another piece] @(9-1)'],
  [`${K}/8|M:D:F| -/- w 3 - 1`, '1st field (piece positions) is invalid [marshal under another piece] @(9-9)'],
  [`${K}/|D:M|8 -/- w 0 - 1`, '1st field (piece positions) is invalid [marshal on a tower in mode 0] @(9-1)'],
  [`${K}/|D:M|8 -/- w 1 - 1`, '1st field (piece positions) is invalid [marshal on a tower in mode 1] @(9-1)'],
  // The issue's example: Black to move while only White drafts (no move, not terminal).
  [`${E} -/- b 3 w 1`, '5th field (drafting availability) is invalid [only White is drafting, but Black is to move]'],
  [`${K}/4M4 -/- b 3 w 1`, '5th field (drafting availability) is invalid [only White is drafting, but Black is to move]'],
  [`${E} M1/m1 w 3 b 1`, '5th field (drafting availability) is invalid [only Black is drafting, but White is to move]'],
  [`${K}/4M4 -/d1 w 3 wb 1`, '2nd field (hand pieces) is invalid [White is drafting with an empty hand]'],
  [`${K}/4M4 D1/- b 3 b 1`, '2nd field (hand pieces) is invalid [Black is drafting with an empty hand]'],
  [`${K}/4M4 D1/d0 b 3 wb 1`, '2nd field (hand pieces) is invalid [Black is drafting with an empty hand]'],
];

test('inconsistent states are rejected by validateFen, parseFen, boardFromFen and canonicalFen', () => {
  for (const [fen, error] of REJECTED) {
    assert.deepEqual(validateFen(fen), { ok: false, error }, fen);
    for (const f of [parseFen, boardFromFen, canonicalFen]) {
      assert.throws(() => f(fen), { message: `Invalid FEN: ${error}` }, fen);
    }
  }
});

test('the consistent neighbours of those states stay valid', () => {
  for (const fen of [
    INTRO_POSITION,
    BEGINNER_POSITION,
    INTERMEDIATE_POSITION,
    ADVANCED_POSITION,
    `${K}/4M4 -/- w 3 - 1`,
    `${K}/4M4 -/- w 3 - +01`,
    `${K}/4M4 -/- w 3 - 1_0`,
    `${K}/4M4 -/- w 3 - 2147483647`, // the largest move number (the Python board stores it as a C int)
    `4m4/9/9/9/9/9/9/4M4/|D:F:J|8 -/- w 3 - 1`, // tower of 3 in mode 3
    `${K}/|D:M|8 -/- w 2 - 1`, // marshal on a tower from mode 2
    `${K}/|D:F:M|8 -/- w 3 - 1`,
    `${E} G2/- w 3 w 1`, // only White drafting, White to move (a committed rules fixture case)
    `${E} -/m1 b 3 b 1`,
    `${K}/4M4 D1/d1 b 3 wb 1`,
    `${K}/4M4 -/- b 3 - 1`, // nobody drafting: empty hands are fine
  ]) {
    assert.deepEqual(validateFen(fen), { ok: true }, fen);
  }
});

test('every FEN in the ligungi oracle fixture is still valid', () => {
  const fixture = loadOracleFixture();
  for (const rec of fixture.records) assert.deepEqual(validateFen(rec.komugiFen), { ok: true }, rec.id);
});

function isErr(reply: WorkerReply): reply is { id: string | number; err: string } {
  return 'err' in reply;
}

test('the engine rejects the issue example as an invalid FEN instead of searching it', async () => {
  const fen = `${E} -/- b 3 w 1`;
  const want = 'Invalid FEN: 5th field (drafting availability) is invalid [only White is drafting, but Black is to move]';
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const batch = (states: MatchState[]) => states.map((s) => leaf(s));
  const engine = new WorkerEngine();
  const replies: WorkerReply[] = [
    engine.handle({ id: 1, fen, sims: 8 }),
    await engine.handleAsync({ id: 2, fen, sims: 8 }),
    await engine.handleFast({ id: 3, fen, sims: 8, batch: 4 }, batch),
    await engine.handleFast({ id: 4, fen, sims: 8, batch: 4, rules: 'ligungi' }, batch),
  ];
  for (const reply of replies) {
    assert.ok(isErr(reply), JSON.stringify(reply));
    assert.equal(reply.err, want);
  }
});
