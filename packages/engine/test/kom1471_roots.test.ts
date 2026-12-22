// KOM-1471 U1: G1 and battery B1's roots (test/support/kom1471_roots.ts).

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ADVANCED_POSITION } from '../src/constants.ts';
import { boardFromFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { RepetitionRule } from '../src/repetition.ts';
import { rootGame } from '../src/root.ts';
import { resolveSan } from '../src/san.ts';
import { actionIds, B1_ROOT_COUNT, B1_SEED_STEPS, b1Params, b1Root, G1, isUndecided } from './support/kom1471_roots.ts';
import type { G1Root } from './support/kom1471_roots.ts';

// One plain and one rep root of each profile.
const DEFAULT_ROOTS = [0, 1, 8, 9];
// The battery-wide checks run on those four, and on all 32 roots with
// KOM_FULL_REGRESSION=1 (about 30 s). They never skip:
// no_python_regression.test.ts pins the default suite's skips.
const BATTERY_ROOTS =
  process.env.KOM_FULL_REGRESSION === '1' ? Array.from({ length: B1_ROOT_COUNT }, (_, i) => i) : DEFAULT_ROOTS;

// The root's Game as a request carrying its history (and no start) rebuilds
// it. The replay's own SANs equal the history's, so each was written from the
// position before its move.
function replayed(root: G1Root): Game {
  const { game, stamp, sanHistory } = rootGame(root.fen, root.history, undefined, root.profile);
  assert.equal(stamp, 'present');
  assert.deepEqual(sanHistory, root.history);
  return game;
}

// How many of the root's plies were played after the draft closed.
function postDraftPlies(root: G1Root): number {
  const rule = root.profile === 'ligungi' ? RepetitionRule.FULL : RepetitionRule.PLACEMENT;
  const game = new Game(boardFromFen(ADVANCED_POSITION), rule, 1, root.profile);
  let count = 0;
  for (const san of root.history) {
    if (!game.board.draftW && !game.board.draftB) count += 1;
    game.play(resolveSan(game.board, san));
  }
  return count;
}

function hasNonTerminalMove(game: Game): boolean {
  return actionIds(game.validMoves()).some((action) => {
    game.play(action);
    const open = game.winState().every((v) => v === 0);
    game.undo();
    return open;
  });
}

for (const i of DEFAULT_ROOTS) {
  test(`B1 root ${i}: its history replays to its FEN, and it is undecided`, () => {
    const game = replayed(b1Root(i));
    assert.ok(isUndecided(game));
  });

  test(`B1 root ${i}: G1 gives the same root twice`, () => {
    const { seed, profile, post, mode } = b1Params(i);
    const root = G1(seed, profile, post, mode);
    assert.deepEqual(Object.keys(root).sort(), ['fen', 'history', 'profile']);
    assert.deepEqual(G1(seed, profile, post, mode), root);
  });

  test(`B1 root ${i}: G1 plays the asked number of post-draft plies unless every move would end the game`, () => {
    const root = b1Root(i);
    const plies = postDraftPlies(root);
    if (plies !== root.post) {
      assert.ok(plies < root.post);
      assert.ok(!hasNonTerminalMove(replayed(root)));
    }
  });
}

test('B1 roots: each literal seed step is the smallest that gives an undecided root', () => {
  const smallest = BATTERY_ROOTS.map((i) => {
    let t = 0;
    while (t < 64 && !isUndecided(replayed(b1Root(i, t)))) t += 1;
    return [i, t];
  });
  assert.deepEqual(smallest, BATTERY_ROOTS.map((i) => [i, B1_SEED_STEPS[i] ?? 0]));
});

test("B1 roots: every stamp is 'present' and the FENs are pairwise distinct", () => {
  const fens = new Set<string>();
  for (const i of BATTERY_ROOTS) {
    const root = b1Root(i);
    replayed(root);
    fens.add(root.fen);
  }
  assert.equal(fens.size, BATTERY_ROOTS.length);
});
