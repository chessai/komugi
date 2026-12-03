// Issue #5 (Rules module, performance only): under rule (1) filtering
// (ligungi, or any RulesConfig with selfExposureFilter) a non-empty legal mask
// already proves an escape, so validMoves() skips the checkmate/stalemate
// search and hasEscapingMove takes the first generated move without
// re-checking it. These tests show the results are unchanged: validMoves,
// isCheckmate, isStalemate and isGameOver against a naive reference that
// applies every generated move and asks inCheck, over the ligungi oracle
// positions, the seeded ligungi games and random-play positions.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { applyMove } from '../src/apply.ts';
import { typeIndex, type Board } from '../src/board.ts';
import { ACTION_SIZE, ADVANCED_POSITION, MARSHAL } from '../src/constants.ts';
import { boardFromFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { fillLegalMask, generateRecords } from '../src/movegen.ts';
import { RepetitionRule } from '../src/repetition.ts';
import { RULES_PRESETS, toRulesConfig } from '../src/rules_config.ts';
import type { RulesConfig } from '../src/rules_config.ts';
import { inCheck, isCheckmate, isGameOver, isInsufficientMaterial, isStalemate } from '../src/terminal.ts';
import { loadOracleFixture, positionRecords, sanForCanonical, sequenceRecords } from './oracle_helpers.ts';

function marshals(board: Board): number {
  let n = 0;
  for (const code of board.cells) if (code !== 0 && typeIndex(code) === MARSHAL) n++;
  return n;
}

const drafting = (board: Board): boolean => board.draftW !== 0 || board.draftB !== 0;

// The pre-change hasEscapingMove, spelled out: some generated move that
// leaves the mover not in check, or captures a marshal.
function naiveEscape(board: Board, config: RulesConfig): boolean {
  const mover = board.turn;
  for (const { struct } of generateRecords(board, config)) {
    const after = board.copy();
    applyMove(after, struct);
    if (!inCheck(after, mover, config)) return true;
    if (config.marshalCaptureIsEscape && marshals(after) !== 2) return true;
  }
  return false;
}

type Reference = { checkmate: boolean; stalemate: boolean; gameOver: boolean; mask: Uint8Array; check: boolean };

function reference(board: Board, config: RulesConfig): Reference {
  const live = !drafting(board) && marshals(board) === 2;
  const check = live && inCheck(board, board.turn, config);
  const escape = live ? naiveEscape(board, config) : true;
  const checkmate = live && check && !escape;
  const stalemate = live && !check && !escape;
  const gameOver = !drafting(board) && (marshals(board) !== 2 || isInsufficientMaterial(board) || !escape);
  const mask = new Uint8Array(ACTION_SIZE);
  // Fresh positions: one occurrence, so the only non-mate terminal reasons
  // are a missing marshal and insufficient material.
  const nonmate = !drafting(board) && (marshals(board) !== 2 || isInsufficientMaterial(board));
  if (!nonmate) {
    fillLegalMask(board, mask, config);
    if (checkmate || stalemate) mask.fill(0);
  }
  return { checkmate, stalemate, gameOver, mask, check };
}

function positions(): Board[] {
  const fixture = loadOracleFixture();
  const out: Board[] = positionRecords(fixture).map((r) => boardFromFen(r.komugiFen));

  // Every position along the oracle's move sequences (most end in a mate,
  // a false mate or a stalemate).
  for (const record of sequenceRecords(fixture)) {
    const game = new Game(boardFromFen(record.komugiFen), RepetitionRule.FULL, 1, 'komugi');
    out.push(game.board.copy());
    for (const move of record.moves) {
      game.play(sanForCanonical(game.board, move).id);
      out.push(game.board.copy());
    }
  }

  // Every position along the seeded ligungi games.
  const seededPath = fileURLToPath(new URL('./fixtures/ligungi_seeded_games.json', import.meta.url));
  const seeded = JSON.parse(readFileSync(seededPath, 'utf8')) as { games: Record<string, { plies: string[] }> };
  for (const g of Object.values(seeded.games)) {
    const game = new Game(boardFromFen(ADVANCED_POSITION), RepetitionRule.FULL, 1, 'ligungi');
    for (const move of g.plies) {
      game.play(sanForCanonical(game.board, move).id);
      out.push(game.board.copy());
    }
  }

  // Random play under ligungi, to the end of each game.
  let seed = 11;
  const next = (): number => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed / 0x80000000;
  };
  for (let g = 0; g < 6; g++) {
    const game = new Game(boardFromFen(ADVANCED_POSITION), RepetitionRule.FULL, 1, 'ligungi');
    for (let ply = 0; ply < 400; ply++) {
      const mask = game.validMoves();
      const ids: number[] = [];
      for (let i = 0; i < mask.length; i++) if (mask[i]) ids.push(i);
      if (ids.length === 0) break;
      game.play(ids[Math.floor(next() * ids.length)]!);
      if (ply % 3 === 0) out.push(game.board.copy());
    }
  }

  // Positions in check: every child of every fourth position so far that
  // leaves the side to move in check.
  const parents = out.filter((b, i) => i % 4 === 0 && !drafting(b) && marshals(b) === 2);
  for (const parent of parents) {
    for (const { struct } of generateRecords(parent, 'komugi')) {
      const child = parent.copy();
      applyMove(child, struct);
      if (marshals(child) === 2 && inCheck(child, child.turn, 'komugi')) out.push(child);
    }
  }
  return out;
}

const CONFIGS: Array<[string, RulesConfig]> = [
  ['ligungi', RULES_PRESETS.ligungi],
  ['selfExposureFilter only', toRulesConfig({ ...RULES_PRESETS.komugi, selfExposureFilter: true })],
  ['komugi (unchanged path)', RULES_PRESETS.komugi],
];

test('validMoves, isCheckmate, isStalemate and isGameOver equal the naive reference', () => {
  const boards = positions();
  for (const [label, config] of CONFIGS) {
    let checked = 0;
    let inCheckCount = 0;
    let mates = 0;
    let stalemates = 0;
    for (const board of boards) {
      const ref = reference(board, config);
      const where = `${label}, position ${checked}`;
      assert.equal(isCheckmate(board, config), ref.checkmate, `isCheckmate: ${where}`);
      assert.equal(isStalemate(board, config), ref.stalemate, `isStalemate: ${where}`);
      assert.equal(isGameOver(board, 1, config), ref.gameOver, `isGameOver: ${where}`);
      const game = new Game(board.copy(), RepetitionRule.FULL, 1, config);
      assert.deepEqual(game.validMoves(), ref.mask, `validMoves: ${where}`);
      checked += 1;
      if (ref.check) inCheckCount += 1;
      if (ref.checkmate) mates += 1;
      if (ref.stalemate) stalemates += 1;
    }
    console.log(`${label}: positions=${checked} inCheck=${inCheckCount} checkmates=${mates} stalemates=${stalemates}`);
    assert.ok(checked > 5000, `${label}: too few positions`);
    assert.ok(inCheckCount > 1000 && mates > 20 && stalemates > 10, `${label}: coverage too thin`);
  }
});
