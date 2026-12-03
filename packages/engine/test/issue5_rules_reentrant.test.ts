// Issue #5 (Rules module): the board and drop emitters are reentrant. A
// callback of forEachBoardMove/forEachArataMove may itself generate moves or
// ask a terminal question (isStalemate, isCheckmate, isGameOver,
// Game.validMoves, decodeAction, generateRecords, a nested emitter call) on
// any board, and the outer call still emits exactly what it emits alone,
// with the struct it handed the callback left untouched.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { decodeAction } from '../src/actions.ts';
import type { Board } from '../src/board.ts';
import { ADVANCED_POSITION } from '../src/constants.ts';
import { boardFromFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { generateRecords } from '../src/movegen.ts';
import { forEachArataMove } from '../src/movegen_arata.ts';
import { forEachBoardMove } from '../src/movegen_board.ts';
import { RepetitionRule } from '../src/repetition.ts';
import type { RulesProfile } from '../src/repetition.ts';
import { isCheckmate, isGameOver, isStalemate } from '../src/terminal.ts';
import { loadOracleFixture, positionRecords } from './oracle_helpers.ts';

type Emitter = typeof forEachBoardMove;
type Emitted = Array<[number, number[]]>;

const PROFILES: readonly RulesProfile[] = ['komugi', 'ligungi'];

function run(emitter: Emitter, board: Board, rules: RulesProfile, inner?: (id: number) => void): Emitted {
  const out: Emitted = [];
  emitter(
    board,
    (id, struct) => {
      const before = Array.from(struct);
      inner?.(id);
      assert.deepEqual(Array.from(struct), before, `struct of id ${id} changed during the callback`);
      out.push([id, before]);
    },
    rules,
  );
  return out;
}

// Everything the issue lists, on the same board and on another one.
function nestedWork(board: Board, other: Board, rules: RulesProfile): (id: number) => void {
  return (id) => {
    isStalemate(board, rules);
    isCheckmate(board, rules);
    isGameOver(board, 1, rules);
    new Game(board.copy(), RepetitionRule.FULL, 1, rules).validMoves();
    generateRecords(other, rules);
    forEachBoardMove(other, () => {}, rules);
    forEachArataMove(other, () => {}, rules);
    decodeAction(board, id, rules);
    // A nested call that throws out of its own callback (decodeAction's stop
    // signal, an illegal id) must restore the state too.
    assert.throws(() => decodeAction(board, 0, rules), /No legal move for action 0/);
    isStalemate(other, rules);
  };
}

function boards(): Board[] {
  const fixture = loadOracleFixture();
  const fens = positionRecords(fixture)
    .filter((_, i) => i % 23 === 0)
    .map((r) => r.komugiFen);
  fens.push('4m4/9/9/9/4g4/9/9/4J4/4M4 -/- w 3 - 1');
  fens.push(ADVANCED_POSITION);
  return fens.map(boardFromFen);
}

test('the issue repro: an outer forEachBoardMove whose callback calls isStalemate emits every move', () => {
  const board = boardFromFen('4m4/9/9/9/4g4/9/9/4J4/4M4 -/- w 3 - 1');
  const alone: number[] = [];
  forEachBoardMove(board, (id) => alone.push(id));
  const nested: number[] = [];
  let thrown: unknown = null;
  try {
    forEachBoardMove(board, (id) => {
      nested.push(id);
      isStalemate(board);
    });
  } catch (e) {
    thrown = e;
  }
  assert.equal(thrown, null, `the outer call threw ${String(thrown)} after ${nested.length} of ${alone.length} moves`);
  assert.deepEqual(nested, alone);
});

for (const [name, emitter] of [
  ['forEachBoardMove', forEachBoardMove],
  ['forEachArataMove', forEachArataMove],
] as const) {
  test(`${name}: nested move generation and terminal checks inside the callback change nothing`, () => {
    const all = boards();
    const other = boardFromFen('4m4/9/9/9/4g4/9/9/4J4/4M4 D1/d1 b 3 - 9');
    let positions = 0;
    let moves = 0;
    for (const rules of PROFILES) {
      for (const board of all) {
        const alone = run(emitter, board, rules);
        const nested = run(emitter, board, rules, nestedWork(board, other, rules));
        assert.deepEqual(nested, alone, `${name} under ${rules}`);
        positions += 1;
        moves += alone.length;
      }
    }
    assert.ok(positions > 100 && moves > 1000, `too little coverage: ${positions} positions, ${moves} moves`);
  });

  test(`${name}: a callback that re-enters at depth 3 still sees the right moves at every depth`, () => {
    const board = boardFromFen('4m4/9/9/9/4g4/9/9/4J4/4M4 D1/d1 w 3 - 9');
    const alone = run(emitter, board, 'ligungi');
    let depth = 0;
    const seen: Emitted[] = [];
    const nest = (): Emitted => {
      depth += 1;
      const mine = run(emitter, board, 'ligungi', () => {
        if (depth < 3) seen.push(nest());
      });
      depth -= 1;
      return mine;
    };
    assert.deepEqual(nest(), alone);
    assert.ok(seen.length > 0);
    for (const inner of seen) assert.deepEqual(inner, alone);
  });
}

// The inner call's own callback throws a host error part-way through, on
// another board and under other rules; the outer callback catches it and the
// outer call carries on. The inner call must leave the outer call's state as
// it found it on that exit path too (each call re-initialises the state on
// entry, so a later top-level call would not notice).
test('an inner call whose callback throws restores the outer call, which then emits every move', () => {
  const outerBoard = boardFromFen('4m4/9/9/9/4g4/9/9/4J4/4M4 D1/d1 w 3 - 9');
  const innerBoard = boardFromFen('3m5/9/9/2g6/9/9/9/3R5/3M5 N1/r1 b 3 - 12');
  const stop = new Error('stop');
  for (const emitter of [forEachBoardMove, forEachArataMove]) {
    const alone = run(emitter, outerBoard, 'ligungi');
    let caught = 0;
    const nested = run(emitter, outerBoard, 'ligungi', () => {
      let n = 0;
      try {
        emitter(innerBoard, () => {
          n += 1;
          if (n === 2) throw stop;
        }, 'komugi');
      } catch (e) {
        if (e !== stop) throw e;
        caught += 1;
      }
    });
    assert.deepEqual(nested, alone, `the outer call emitted ${nested.length} of ${alone.length} moves`);
    assert.equal(caught, alone.length, 'every inner call should have thrown');
  }
});
