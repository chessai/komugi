// KOM-1471 U5b: the position examples/vite plays from with ?mate=on and
// ?mate=off. The example carries it as a literal, because a host page does not
// have the generator; this test keeps it equal to B1's root 5.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { MATE_ROOT } from '../examples/vite/src/mate_root.ts';
import { rootGame } from '../src/root.ts';
import { b1Root } from './support/kom1471_roots.ts';

test("the example's MATE_ROOT is B1 root 5, under the ligungi rules", () => {
  const { fen, history, profile } = b1Root(5);
  assert.equal(profile, 'ligungi');
  assert.deepEqual(MATE_ROOT, { fen, history, rules: 'ligungi' });
});

test("the example's history replays to its position after the draft", () => {
  const { game, stamp } = rootGame(MATE_ROOT.fen, MATE_ROOT.history, undefined, MATE_ROOT.rules);
  assert.equal(stamp, 'present');
  assert.equal(game.board.draftW || game.board.draftB, 0);
});
