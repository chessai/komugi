// Issue #5 (Rules module): a hand that lists the same piece twice (`D1D1/-`)
// cannot occur. validateFen used to accept it; boardFromFen then kept only the
// last count but put the piece in the hand order twice, so every drop of it
// was generated twice. It is now rejected. (The Python reference has the same
// gap: fen.py's validate_fen accepts it and cyboard.pyx's board_from_fen
// appends the entry twice.)

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { B_START } from '../src/constants.ts';
import { boardFromFen, canonicalFen, parseFen, validateFen } from '../src/fen.ts';
import { generateRecords } from '../src/movegen.ts';
import { loadOracleFixture, positionRecords } from './oracle_helpers.ts';

const PLAY = '4m4/9/9/9/4g4/9/9/4J4/4M4';
const REPEATED = '2nd field (hand pieces) is invalid [repeated piece]';

test('a hand listing the same piece twice is rejected by validateFen, parseFen, boardFromFen and canonicalFen', () => {
  for (const fen of [
    `${PLAY} D1D1/- w 3 - 1`,
    `${PLAY} D2N1D1/- w 3 - 1`,
    `${PLAY} -/d1d3 b 3 - 1`,
    `9/9/9/9/9/9/9/9/9 M1M2/m0 w 3 wb 1`,
  ]) {
    assert.deepEqual(validateFen(fen), { ok: false, error: REPEATED }, fen);
    for (const f of [parseFen, boardFromFen, canonicalFen]) {
      assert.throws(() => f(fen), { message: `Invalid FEN: ${REPEATED}` }, fen);
    }
  }
});

test('the same piece in both hands is two different hand entries, still valid', () => {
  assert.equal(validateFen(`${PLAY} D1/d1 w 3 - 1`).ok, true);
  assert.equal(validateFen(`${PLAY} D1N2/n1d4 w 3 - 1`).ok, true);
});

test('every move is generated once, on the issue example and on every oracle position', () => {
  // The issue example, as far as validateFen lets it get.
  const issue = `${PLAY} D1D1/- w 3 - 1`;
  if (validateFen(issue).ok) {
    const drops = generateRecords(boardFromFen(issue)).filter((r) => r.id >= B_START).map((r) => r.id);
    assert.equal(drops.length, new Set(drops).size, `${drops.length} drops but ${new Set(drops).size} distinct ids`);
  }
  for (const rec of positionRecords(loadOracleFixture())) {
    const ids = generateRecords(boardFromFen(rec.komugiFen)).map((r) => r.id);
    assert.equal(ids.length, new Set(ids).size, rec.id);
  }
});
