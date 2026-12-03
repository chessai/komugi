// Game.play rejects any move once the game is over, for every reason
// (checkmate, stalemate, fourfold repetition, insufficient material, a
// captured Marshal, the ply cap) and every profile, exactly as it rejects an
// illegal id, and leaves the game unchanged. It used to apply any move the
// move generator still produced there, so a host using play() as its legality
// gate could play on in a finished game. A history that goes on after the
// game ended gets an error reply from the engine. The search's playLegal does
// not check (it only plays ids from validMoves()).

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ACTION_SIZE } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardFromFen, boardToFen } from '../src/fen.ts';
import { Game, playLegal } from '../src/game.ts';
import { generateRecords } from '../src/movegen.ts';
import { canonicalMove, RepetitionRule } from '../src/repetition.ts';
import type { RulesProfile } from '../src/repetition.ts';
import type { WorkerReply } from '../src/protocol.ts';
import { gameFromHistory } from '../src/root.ts';
import { buildSan } from '../src/san.ts';
import type { MatchState } from '../src/search/state.ts';
import { isCheckmate, isStalemate } from '../src/terminal.ts';
import { loadOracleFixture, positionRecords } from './oracle_helpers.ts';

const PROFILES: readonly RulesProfile[] = ['komugi', 'gungijs', 'ligungi'];

// Both Marshals on their back rank with a soldier each: not insufficient
// material, and the Marshals can step sideways and back to repeat.
const SHUFFLE_START = '4m4/9/3d5/9/9/9/5D3/9/4M4 -/- w 3 - 1';
const SHUFFLE = ['M:9-5>9-6:move', 'M:1-5>1-6:move', 'M:9-6>9-5:move', 'M:1-6>1-5:move'];

function idOf(game: Game, canonical: string): number {
  const rec = generateRecords(game.board, game.config).find((r) => canonicalMove(r.struct) === canonical);
  assert.ok(rec !== undefined, `${canonical} is not generated here`);
  return rec.id;
}

function isOver(game: Game): boolean {
  return game.winState().some((x) => x !== 0);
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

// Every id the move generator still produces in this finished game is
// rejected, the game unchanged; returns how many were tried.
function expectAllRejected(game: Game, label: string): number {
  assert.ok(isOver(game), `${label}: the game should be over`);
  assert.ok(!game.validMoves().some((x) => x !== 0), `${label}: validMoves() should be empty`);
  const before = snapshot(game);
  const ids = generateRecords(game.board, game.config).map((r) => r.id);
  for (const id of ids) {
    assert.throws(() => game.play(id), { message: `No legal move for action ${id}` }, `${label}: id ${id}`);
    assert.deepEqual(snapshot(game), before, `${label}: a rejected play() must leave the game unchanged`);
  }
  return ids.length;
}

function shuffledToFourfold(rules: RulesProfile): Game {
  const rule = rules === 'ligungi' ? RepetitionRule.FULL : RepetitionRule.PLACEMENT;
  const game = new Game(boardFromFen(SHUFFLE_START), rule, 1, rules);
  for (let ply = 0; ply < 12; ply++) {
    assert.ok(!isOver(game), `over too early, at ply ${ply}`);
    game.play(idOf(game, SHUFFLE[ply % 4]!));
  }
  assert.equal(game.repetitionCount(), 4);
  return game;
}

test('fourfold repetition reached by play: no further move, every profile', () => {
  for (const rules of PROFILES) {
    const tried = expectAllRejected(shuffledToFourfold(rules), `fourfold ${rules}`);
    assert.ok(tried > 0, `${rules}: the generator offers no move to try`);
  }
});

test('insufficient material and a captured Marshal: no further move, every profile', () => {
  for (const rules of PROFILES) {
    const bare = new Game(boardFromFen('4m4/9/9/9/9/9/9/9/4M4 -/- w 3 - 1'), RepetitionRule.FULL, 1, rules);
    assert.ok(expectAllRejected(bare, `insufficient ${rules}`) > 0);
    const captured = new Game(boardFromFen('9/9/3d5/9/9/9/9/9/4M4 -/- b 3 - 1'), RepetitionRule.FULL, 1, rules);
    assert.ok(expectAllRejected(captured, `marshal captured ${rules}`) > 0);
  }
});

test('the ply cap: no further move under komugi and gungijs; ligungi has no cap and plays on', () => {
  for (const rules of PROFILES) {
    const game = new Game(boardFromFen(SHUFFLE_START), RepetitionRule.FULL, 1, rules);
    game.turns = 512;
    if (rules === 'ligungi') {
      game.play(idOf(game, SHUFFLE[0]!));
      assert.equal(game.turns, 513);
    } else {
      const id = idOf(game, SHUFFLE[0]!);
      const before = snapshot(game);
      assert.deepEqual(game.winState(), [0, 0, 1]);
      assert.throws(() => game.play(id), { message: `No legal move for action ${id}` }, rules);
      assert.deepEqual(snapshot(game), before);
    }
  }
});

test('checkmate and stalemate positions from the oracle fixture: no further move, every profile', () => {
  let mates = 0;
  let stalemates = 0;
  let tried = 0;
  for (const record of positionRecords(loadOracleFixture())) {
    for (const rules of PROFILES) {
      const game = new Game(boardFromFen(record.komugiFen), RepetitionRule.FULL, 1, rules);
      const mate = isCheckmate(game.board, rules);
      const stale = isStalemate(game.board, rules);
      if (!mate && !stale) continue;
      tried += expectAllRejected(game, `${record.id} ${rules}`);
      if (mate) mates += 1;
      else stalemates += 1;
    }
  }
  assert.ok(mates > 0 && stalemates > 0, `mates=${mates} stalemates=${stalemates}`);
  assert.ok(tried > 0, 'no pseudo-legal move in any of them');
});

test('playLegal, the search-only path, does not add the check', () => {
  const game = new Game(boardFromFen('4m4/9/9/9/9/9/9/9/4M4 -/- w 3 - 1'), RepetitionRule.FULL);
  const id = idOf(game, 'M:9-5>9-6:move');
  playLegal(game, id);
  assert.equal(game.turns, 1);
});

// ---- the engine: a history that goes on after the game ended ----------------

function historyPastFourfold(rules: RulesProfile): { history: string[]; fen: string } {
  // The SANs of the 12 shuffle plies, then a soldier move after the end
  // (played with playLegal, which does not stop at the end of the game). The
  // soldier move reaches a new position: on its own, not a finished game.
  const rule = rules === 'ligungi' ? RepetitionRule.FULL : RepetitionRule.PLACEMENT;
  const replay = new Game(boardFromFen(SHUFFLE_START), rule, 1, rules);
  const history: string[] = [];
  for (let ply = 0; ply < 13; ply++) {
    const id = idOf(replay, ply < 12 ? SHUFFLE[ply % 4]! : 'M:7-4>6-4:move');
    const rec = generateRecords(replay.board, replay.config).find((r) => r.id === id)!;
    history.push(buildSan(replay.board, rec.struct));
    playLegal(replay, id);
  }
  assert.ok(!replay.winState().some((x) => x !== 0), 'the final position alone should not be over');
  return { history, fen: boardToFen(replay.board) };
}

function isErr(reply: WorkerReply): reply is { id: string | number; err: string } {
  return 'err' in reply;
}

test('a history that goes on after a fourfold repetition gets an error reply on every entry point', async () => {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const batch = (states: MatchState[]) => states.map((s) => leaf(s));
  for (const rules of ['komugi', 'ligungi'] as const) {
    const { history, fen } = historyPastFourfold(rules);
    const base = { fen, history, start: SHUFFLE_START, sims: 8, rules };
    const engine = new WorkerEngine();
    const replies: WorkerReply[] = [
      engine.handle({ id: 1, ...base }),
      await engine.handleAsync({ id: 2, ...base }),
      await engine.handleFast({ id: 3, ...base, batch: 4 }, batch),
    ];
    for (const reply of replies) {
      assert.ok(isErr(reply), `${rules}: ${JSON.stringify(reply).slice(0, 200)}`);
      assert.match(reply.err, /history continues after the game ended at ply 12/);
    }
    assert.throws(() => gameFromHistory(history, SHUFFLE_START, rules), /after the game ended at ply 12/);
    // The history up to the end, at the final position: terminal root, as before.
    const atEnd = engine.handle({ id: 4, fen: boardToFen(shuffledToFourfold(rules).board), history: history.slice(0, 12), start: SHUFFLE_START, sims: 8, rules });
    assert.ok(isErr(atEnd), JSON.stringify(atEnd).slice(0, 200));
    assert.match(atEnd.err, /root position is terminal/);
  }
});
