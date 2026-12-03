// Game.play rejects any move once the game is over by the rules (checkmate,
// stalemate, fourfold repetition, insufficient material, a captured Marshal),
// under every profile, exactly as it rejects an illegal id, and leaves the
// game unchanged: it accepts exactly the ids validMoves() returns. It used to
// apply any move the move generator still produced there, so a host using
// play() as its legality gate could play on in a finished game. The ply cap
// is not part of that: like validMoves(), play() ignores it, and winState()
// and the engine's turn_cap apply it. The search's playLegal does not check
// (it only plays ids from validMoves()).
//
// A request whose history goes on after the game ended is a history the
// engine cannot replay, handled like any other (as the Python reference
// server does): the engine falls back to the FEN, with stamp 'mismatch'. A
// history past the ply cap still gets turn_cap.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ACTION_SIZE, ADVANCED_POSITION, MARSHAL, MT_ROUTE } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardFromFen, boardToFen } from '../src/fen.ts';
import { Game, playLegal } from '../src/game.ts';
import { generateRecords } from '../src/movegen.ts';
import { describeMove } from '../src/move_io.ts';
import { canonicalMove, RepetitionRule } from '../src/repetition.ts';
import type { RulesProfile } from '../src/repetition.ts';
import type { WorkerReply } from '../src/protocol.ts';
import { gameFromHistory } from '../src/root.ts';
import { buildSan } from '../src/san.ts';
import type { MatchState } from '../src/search/state.ts';
import { isCheckmate, isStalemate } from '../src/terminal.ts';
import { loadOracleFixture, positionRecords } from './oracle_helpers.ts';
import { historyToPly512 } from './support/history_to_cap.ts';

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

function maskIds(mask: Uint8Array): number[] {
  const out: number[] = [];
  for (let i = 0; i < mask.length; i++) if (mask[i]) out.push(i);
  return out;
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

// play() accepts an id exactly when validMoves() lists it.
function expectPlayMatchesValidMoves(game: Game, label: string): number {
  const legal = new Set(maskIds(game.validMoves()));
  const before = snapshot(game);
  let checked = 0;
  for (const { id } of generateRecords(game.board, 'komugi')) {
    if (legal.has(id)) {
      game.play(id);
      game.undo();
    } else {
      assert.throws(() => game.play(id), { message: `No legal move for action ${id}` }, `${label}: id ${id}`);
    }
    assert.deepEqual(snapshot(game), before, `${label}: id ${id}`);
    checked += 1;
  }
  return checked;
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

test('the ply cap ends the game in winState() only: play() still accepts exactly the validMoves() ids', () => {
  for (const rules of PROFILES) {
    const game = new Game(boardFromFen(SHUFFLE_START), RepetitionRule.FULL, 1, rules);
    game.turns = 512;
    assert.deepEqual(game.winState(), rules === 'ligungi' ? [0, 0, 0] : [0, 0, 1], rules);
    assert.ok(maskIds(game.validMoves()).length > 0, `${rules}: validMoves() ignores the cap`);
    assert.ok(expectPlayMatchesValidMoves(game, `cap ${rules}`) > 0);
  }
});

test('play() accepts exactly the validMoves() ids on oracle positions, every profile', () => {
  let checked = 0;
  for (const record of positionRecords(loadOracleFixture()).filter((_, i) => i % 10 === 0)) {
    for (const rules of PROFILES) {
      const game = new Game(boardFromFen(record.komugiFen), RepetitionRule.FULL, 1, rules);
      checked += expectPlayMatchesValidMoves(game, `${record.id} ${rules}`);
    }
  }
  assert.ok(checked > 1000, `only ${checked} ids checked`);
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

// Plays `id` on `game` with playLegal, which does not stop at
// the end of the game, and returns its SAN.
function playSan(game: Game, id: number): string {
  const rec = generateRecords(game.board, game.config).find((r) => r.id === id)!;
  const san = buildSan(game.board, rec.struct);
  playLegal(game, id);
  return san;
}

function historyPastFourfold(rules: RulesProfile): { history: string[]; fen: string } {
  // The 12 shuffle plies, then a soldier move after the end, reaching a new
  // position that on its own is not a finished game.
  const rule = rules === 'ligungi' ? RepetitionRule.FULL : RepetitionRule.PLACEMENT;
  const replay = new Game(boardFromFen(SHUFFLE_START), rule, 1, rules);
  const history: string[] = [];
  for (let ply = 0; ply < 13; ply++) {
    history.push(playSan(replay, idOf(replay, ply < 12 ? SHUFFLE[ply % 4]! : 'M:7-4>6-4:move')));
  }
  assert.ok(!isOver(replay), 'the final position alone should not be over');
  return { history, fen: boardToFen(replay.board) };
}

// White's Marshal takes Black's last piece: two bare Marshals, insufficient
// material. Then Black's Marshal steps anyway.
const BARE_START = '4m4/9/9/9/9/9/9/4d4/4M4 -/- w 3 - 1';

function historyPastBareMarshals(): { history: string[]; endedFen: string } {
  const game = new Game(boardFromFen(BARE_START), RepetitionRule.PLACEMENT);
  const history = [playSan(game, idOf(game, 'M:9-5>8-5:capture'))];
  assert.ok(isOver(game), 'two bare Marshals should end the game');
  const endedFen = boardToFen(game.board);
  history.push(playSan(game, idOf(game, 'M:1-5>1-6:move')));
  return { history, endedFen };
}

function isErr(reply: WorkerReply): reply is { id: string | number; err: string } {
  return 'err' in reply;
}

async function replies(base: Record<string, unknown>): Promise<WorkerReply[]> {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const batch = (states: MatchState[]) => states.map((s) => leaf(s));
  const engine = new WorkerEngine();
  return [
    engine.handle({ id: 1, ...base } as never),
    await engine.handleAsync({ id: 2, ...base } as never),
    await engine.handleFast({ id: 3, ...base, batch: 4 } as never, batch),
  ];
}

const UNRELATED_FEN = '4m4/9/9/9/4g4/9/9/4J4/4M4 -/- w 3 - 1';

test('a history past the end of the game is not replayed: an unrelated FEN is searched, stamp mismatch', async () => {
  for (const rules of ['komugi', 'ligungi'] as const) {
    const { history, fen } = historyPastFourfold(rules);
    assert.throws(() => gameFromHistory(history, SHUFFLE_START, rules), /after the game ended at ply 12/);
    for (const target of [UNRELATED_FEN, fen]) {
      for (const reply of await replies({ fen: target, history, start: SHUFFLE_START, sims: 8, rules })) {
        assert.ok(!isErr(reply), `${rules}: ${JSON.stringify(reply).slice(0, 200)}`);
        assert.equal((reply as { stamp: string }).stamp, 'mismatch', rules);
      }
    }
  }
});

test('a history past the end of the game whose FEN is the ended position gets the terminal-root error', async () => {
  const { history, endedFen } = historyPastBareMarshals();
  for (const reply of await replies({ fen: endedFen, history, start: BARE_START, sims: 8 })) {
    assert.ok(isErr(reply), JSON.stringify(reply).slice(0, 200));
    assert.match(reply.err, /root position is terminal/);
  }
});

// Steps the side to move's Marshal to an empty neighbour (not `avoid`).
function marshalStep(game: Game, avoid: number): { id: number; from: number; to: number } {
  for (const { id, struct } of generateRecords(game.board, game.config)) {
    if (struct[0] !== MT_ROUTE || struct[1] !== MARSHAL) continue;
    const from = struct[3]! * 9 + struct[4]!;
    const to = struct[6]! * 9 + struct[7]!;
    if (to !== avoid) return { id, from, to };
  }
  throw new Error('no Marshal step');
}

function marshalStepBack(game: Game, from: number, to: number): number {
  const rec = generateRecords(game.board, game.config).find(
    ({ struct }) => struct[0] === MT_ROUTE && struct[3]! * 9 + struct[4]! === from && struct[6]! * 9 + struct[7]! === to,
  );
  assert.ok(rec !== undefined, 'the Marshal cannot step back');
  return rec.id;
}

test('a history longer than the ply cap gets turn_cap, even if it reaches a rules end past the cap and goes on', async () => {
  const game = new Game(boardFromFen(ADVANCED_POSITION), RepetitionRule.PLACEMENT);
  const history = historyToPly512(game);
  // Past the cap, both Marshals step out and back until the position has
  // occurred four times (a rules end), then one more step.
  let endedPastCap = false;
  while (!endedPastCap) {
    const a = marshalStep(game, -1);
    history.push(playSan(game, a.id));
    const b = marshalStep(game, a.from);
    history.push(playSan(game, b.id));
    history.push(playSan(game, marshalStepBack(game, a.to, a.from)));
    history.push(playSan(game, marshalStepBack(game, b.to, b.from)));
    endedPastCap = game.repetitionCount() >= 4;
  }
  history.push(playSan(game, marshalStep(game, -1).id));
  assert.ok(game.turns > 512);
  for (const reply of await replies({ fen: boardToFen(game.board), history, sims: 4 })) {
    assert.ok(isErr(reply), JSON.stringify(reply).slice(0, 200));
    assert.equal(reply.err, 'turn_cap');
  }
});

test('replay errors name a descriptor entry readably, not as [object Object]', () => {
  // Past the end of the game.
  const game = shuffledToFourfold('komugi');
  const descriptor = describeMove(game.board, idOf(game, 'M:7-4>6-4:move'));
  const shuffleSans = historyPastFourfold('komugi').history.slice(0, 12);
  assert.throws(
    () => gameFromHistory([...shuffleSans, descriptor], SHUFFLE_START, 'komugi'),
    (e: Error) => /after the game ended at ply 12: \{/.test(e.message) && !e.message.includes('[object Object]'),
  );
  // Outside the ligungi legal set: the move exposes White's Marshal.
  const expose = '4m4/9/9/9/4g4/9/9/4J4/4M4 -/- w 3 - 1';
  const board = boardFromFen(expose);
  const exposing = describeMove(board, idOf(new Game(board, RepetitionRule.FULL), 'M:8-5>7-6:move'));
  assert.throws(
    () => gameFromHistory([exposing], expose, 'ligungi'),
    (e: Error) => /outside ligungi legal set: \{/.test(e.message) && !e.message.includes('[object Object]'),
  );
});
