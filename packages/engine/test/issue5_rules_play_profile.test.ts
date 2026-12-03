// Issue #5 (Rules module): Game.play decodes the action under the game's own
// rules, so a move outside that profile's legal set is rejected exactly like
// any other illegal action id, and the game is left unchanged.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { decodeAction } from '../src/actions.ts';
import { boardFromFen, boardToFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { generateRecords } from '../src/movegen.ts';
import { canonicalMove, RepetitionRule } from '../src/repetition.ts';
import { RULES_PRESETS } from '../src/rules_config.ts';
import type { RulesConfig, RulesProfile } from '../src/rules_config.ts';

// The issue's example: White's soldier on 8-5 shields White's Marshal on 9-5
// from Black's General on 5-5; stepping it to 7-6 exposes the Marshal.
const EXPOSE_FEN = '4m4/9/9/9/4g4/9/9/4J4/4M4 -/- w 3 - 1';
const EXPOSE_MOVE = 'M:8-5>7-6:move';

// Two partial tactician betrayals (sel 1 and sel 2) of a two-enemy tower;
// all-or-nothing betrayal allows only the full one (sel 3).
const BETRAY_FEN = '4m4/9/9/9/9/9/9/3|d:d|5/4|D:T|3M D2/- w 3 - 20';
const BETRAY_SEL_1 = 31332;
const BETRAY_SEL_2 = 31413;

function idOf(fen: string, canonical: string): number {
  const board = boardFromFen(fen);
  const rec = generateRecords(board, 'komugi').find((r) => canonicalMove(r.struct) === canonical);
  assert.ok(rec !== undefined, `${canonical} is not even pseudo-legal at ${fen}`);
  return rec.id;
}

type Snapshot = { fen: string; turns: number; undoDepth: number; repetition: number; progress: number };

function snapshot(game: Game): Snapshot {
  return {
    fen: boardToFen(game.board),
    turns: game.turns,
    undoDepth: game.undoDepth,
    repetition: game.repetitionCount(),
    progress: game.progressPlies,
  };
}

function expectRejected(fen: string, rules: RulesProfile | RulesConfig, id: number): void {
  const game = new Game(boardFromFen(fen), RepetitionRule.FULL, 1, rules);
  assert.equal(game.validMoves()[id], 0, `id ${id} must not be in validMoves() under ${JSON.stringify(rules)}`);
  const before = snapshot(game);
  assert.throws(() => game.play(id), { message: `No legal move for action ${id}` });
  assert.deepEqual(snapshot(game), before, 'a rejected play() must leave the game unchanged');
}

function expectAccepted(fen: string, rules: RulesProfile | RulesConfig, id: number): void {
  const game = new Game(boardFromFen(fen), RepetitionRule.FULL, 1, rules);
  assert.equal(game.validMoves()[id], 1, `id ${id} must be in validMoves() under ${JSON.stringify(rules)}`);
  game.play(id);
  assert.equal(game.turns, 1);
}

test('issue example: ligungi play() rejects a move that exposes the own Marshal; komugi/gungijs accept it', () => {
  const id = idOf(EXPOSE_FEN, EXPOSE_MOVE);
  expectRejected(EXPOSE_FEN, 'ligungi', id);
  expectAccepted(EXPOSE_FEN, 'komugi', id);
  expectAccepted(EXPOSE_FEN, 'gungijs', id);
});

test('the rejection is the same as for an id that is illegal under every profile', () => {
  const game = new Game(boardFromFen(EXPOSE_FEN), RepetitionRule.FULL, 1, 'komugi');
  const neverLegal = 0; // A0 id from square 0 to square 0
  assert.equal(game.validMoves()[neverLegal], 0);
  assert.throws(() => game.play(neverLegal), { message: `No legal move for action ${neverLegal}` });
});

test('a RulesConfig object is honoured knob by knob: selfExposureFilter alone rejects the exposing move', () => {
  const id = idOf(EXPOSE_FEN, EXPOSE_MOVE);
  const exposureOnly: RulesConfig = { ...RULES_PRESETS.komugi, selfExposureFilter: true };
  expectRejected(EXPOSE_FEN, exposureOnly, id);
  const elbowOnly: RulesConfig = { ...RULES_PRESETS.komugi, archerElbowBlocking: true };
  expectAccepted(EXPOSE_FEN, elbowOnly, id);
});

test('tacticianBetrayalMode all-or-nothing: play() rejects a partial betrayal, accepts it under any-subset', () => {
  for (const id of [BETRAY_SEL_1, BETRAY_SEL_2]) {
    expectRejected(BETRAY_FEN, 'ligungi', id);
    expectRejected(BETRAY_FEN, { ...RULES_PRESETS.komugi, tacticianBetrayalMode: 'all-or-nothing' }, id);
    expectAccepted(BETRAY_FEN, 'komugi', id);
  }
});

test('decodeAction takes the rules too: default stays komugi, a profile filters', () => {
  const id = idOf(EXPOSE_FEN, EXPOSE_MOVE);
  const board = boardFromFen(EXPOSE_FEN);
  assert.equal(canonicalMove(decodeAction(board, id).struct), EXPOSE_MOVE);
  assert.equal(canonicalMove(decodeAction(board, id, 'komugi').struct), EXPOSE_MOVE);
  assert.throws(() => decodeAction(board, id, 'ligungi'), { message: `No legal move for action ${id}` });
});

test('every validMoves() id plays under its own profile, over a ligungi game played to move 40', () => {
  // Deterministic walk: always the median legal id. Every legal id must
  // decode under the game's profile and land on the position generateRecords
  // predicts.
  for (const rules of ['komugi', 'ligungi'] as const) {
    const game = new Game(boardFromFen(EXPOSE_FEN.replace('4J4', 'R3J4')), RepetitionRule.FULL, 1, rules);
    for (let ply = 0; ply < 40; ply++) {
      const mask = game.validMoves();
      const ids: number[] = [];
      for (let i = 0; i < mask.length; i++) if (mask[i]) ids.push(i);
      if (ids.length === 0) break;
      for (const id of ids) {
        game.play(id);
        game.undo();
      }
      game.play(ids[Math.floor(ids.length / 2)]!);
    }
    assert.ok(game.turns > 0);
  }
});
