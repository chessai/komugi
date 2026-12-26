// The memory of the network's answers (src/answer_memory.ts). No real model:
// the evaluator here answers from every byte of the encoded input, so a key
// that leaves a part of the input out hands a search another position's answer.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { AnswerMemory, ANSWER_MEMORY_BYTES, questionKey } from '../src/answer_memory.ts';
import type { BackendKind, ProbeSession } from '../src/backend.ts';
import { BackendError } from '../src/batch_evaluator.ts';
import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import { KomugiClient } from '../src/client.ts';
import { ACTION_SIZE, ADVANCED_POSITION, HAND_SIZE, NUM_CELLS } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { boardFromFen, boardToFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { encodeState } from '../src/host_encode.ts';
import type { WorkerReplyOk, WorkerRequest } from '../src/protocol.ts';
import { RepetitionRule } from '../src/repetition.ts';
import { gameFromHistory } from '../src/root.ts';
import type { PlaneMapVersion } from '../src/rule_features.ts';
import type { BiasEntry } from '../src/search/bias.ts';
import type { MlhLeafEval } from '../src/search/mlh.ts';
import { MatchGameState } from '../src/search/state.ts';
import type { MatchState } from '../src/search/state.ts';
import { actionIds, G1 } from './support/kom1471_roots.ts';
import type { G1Root } from './support/kom1471_roots.ts';
import { nodeWorkerFactory } from './support/node_worker_adapter.ts';

// ---- The evaluator and the questions ----------------------------------------

// FNV-1a over the encoded input's words.
function inputHash(state: MatchState): number {
  const input = encodeState(state);
  const words = new Uint32Array(input.buffer, input.byteOffset, input.length);
  let h = 0x811c9dc5;
  for (let i = 0; i < words.length; i++) h = Math.imul(h ^ words[i]!, 0x01000193) >>> 0;
  return (h ^ (h >>> 15)) >>> 0;
}

// It likes the same few moves everywhere and calls most positions about even, so
// that a search tries those moves in every order and comes to the same
// positions. One position in sixteen it calls decided, which is where the
// moves-left term counts.
function answerTo(state: MatchState): MlhLeafEval {
  const h = inputHash(state);
  const policyLogits = new Float32Array(ACTION_SIZE);
  for (const id of legalOf(state)) {
    const liked = Math.imul(id, 0x9e3779b1) >>> 26 === 0;
    policyLogits[id] = (liked ? 8 : 0) + ((Math.imul(id, 40503) ^ h) & 15) / 16;
  }
  const [win, loss] = h % 16 === 0 ? [240, 4] : [64 + ((h >>> 4) & 31), 64 + ((h >>> 9) & 31)];
  return { policyLogits, wdl: Float64Array.of(win / 256, (256 - win - loss) / 256, loss / 256), movesLeft: ((h >>> 14) & 255) / 256 };
}

// An evaluator that counts the rows it is asked.
function recorder(): { evaluate: MlhBatchEvaluator; rows: () => number } {
  let rows = 0;
  return {
    rows: () => rows,
    evaluate: async (states) => {
      rows += states.length;
      return states.map(answerTo);
    },
  };
}

function bytesOf(state: MatchState): string {
  const input = encodeState(state);
  return Buffer.from(input.buffer, input.byteOffset, input.byteLength).toString('latin1');
}

const legalOf = (state: MatchState): Int32Array => Int32Array.from(actionIds(state.legalMask()));

// A question to the network, whole. The legal moves belong to it: at a root the
// end of the draft can be withheld, which the same position inside a tree
// allows.
const questionOf = (state: MatchState): string => `${bytesOf(state)}|${legalOf(state).join()}`;

// Two games of legal moves drawn from a seed, the draft included; the second
// one repeats positions.
const GAMES: readonly G1Root[] = [G1(12170001, 'ligungi', 14, 'plain'), G1(12170002, 'komugi', 14, 'rep')];

function requestAt(game: G1Root, plies: number, fields: Partial<WorkerRequest> = {}): WorkerRequest {
  return request(game.history.slice(0, plies), { rules: game.profile, ...fields });
}

function request(history: string[], fields: Partial<WorkerRequest> = {}): WorkerRequest {
  const { rules = 'ligungi' } = fields;
  const fen = boardToFen(gameFromHistory(history, undefined, rules).board);
  return { id: history.length, fen, history, rules, sims: 40, batch: 4, ...fields };
}

// The position after the engine's move and the reply it expects.
function nextRequest(asked: WorkerRequest, reply: WorkerReplyOk): WorkerRequest {
  const { sims, batch, rules } = asked;
  return request([...(asked.history as string[]), reply.san, reply.predictedReply!.san], { sims, batch: batch!, rules: rules! });
}

function quiet(options: ConstructorParameters<typeof WorkerEngine>[0] = {}): WorkerEngine {
  const engine = new WorkerEngine(options);
  engine.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });
  return engine;
}

async function ask(engine: WorkerEngine, request: WorkerRequest, evaluate: MlhBatchEvaluator): Promise<WorkerReplyOk> {
  const reply = await engine.handleFast(request, evaluate);
  assert.ok(!('err' in reply), 'err' in reply ? reply.err : '');
  return reply;
}

// The corrections without the table's own bookkeeping of who wrote them.
function corrections(engine: WorkerEngine): unknown {
  const plain = ({ errSum, weightSum, gen }: BiasEntry): unknown => [Array.from(errSum), weightSum, gen];
  return Array.from(engine.tree!.bias.entries, ([key, entry]) => [key, plain(entry)]);
}

function without(reply: WorkerReplyOk): unknown {
  const { ms: _ms, remembered: _remembered, ...stats } = reply.stats;
  return { ...reply, stats };
}

// ---- The key ------------------------------------------------------------------

function stateOf(game: Game, planeMapVersion: PlaneMapVersion = 3): MatchGameState {
  return new MatchGameState(game, { planeMapVersion });
}

// A position after the draft whose last move was a board move.
const MIDDLEGAME = ((): Game => {
  const { history } = GAMES[1]!;
  for (let plies = history.length; plies > 0; plies--) {
    const game = gameFromHistory(history.slice(0, plies), undefined, 'komugi');
    if (game.lastMove !== null && game.lastMove.fromSq >= 0) return game;
  }
  throw new Error('no board move in the game');
})();

function middlegame(seen = 1): Game {
  const { board, turns, progressPlies, lastMove } = MIDDLEGAME;
  return Object.assign(new Game(board.copy(), RepetitionRule.PLACEMENT, seen), { turns, progressPlies, lastMove });
}

test('the key changes with every part of the input, and with nothing else', () => {
  const legal = [3, 5, 40_000 % ACTION_SIZE];
  const base = stateOf(middlegame());
  const [key, bytes] = [questionKey(base, legal), bytesOf(base)];
  const compare = (what: string, changed: MatchState, differs: boolean): void => {
    assert.equal(bytesOf(changed) !== bytes, differs, `${what}: the input`);
    assert.equal(questionKey(changed, legal) !== key, differs, `${what}: the key`);
  };
  const edited = (edit: (game: Game) => void, seen = 1): MatchGameState => {
    const game = middlegame(seen);
    edit(game);
    return stateOf(game);
  };

  for (let cell = 0; cell < NUM_CELLS; cell++) {
    compare(`cell ${cell}`, edited(({ board }) => (board.cells[cell] = board.cells[cell] === 28 ? 27 : 28)), true);
  }
  for (let entry = 0; entry < HAND_SIZE; entry++) {
    compare(`hand ${entry}`, edited(({ board }) => (board.hand[entry]! += 1)), true);
  }
  compare('white drafting', edited(({ board }) => (board.draftW = 1)), true);
  compare('black drafting', edited(({ board }) => (board.draftB = 1)), true);
  compare('side to move', edited(({ board }) => (board.turn = 1 - board.turn)), true);
  compare('plies', edited((game) => (game.turns += 1)), true);
  compare('plies without progress', edited((game) => (game.progressPlies += 1)), true);
  compare('second occurrence', edited(() => {}, 2), true);
  compare('third occurrence', edited(() => {}, 3), true);
  for (const part of ['fromSq', 'toSq'] as const) {
    compare(part, edited((game) => (game.lastMove = { ...game.lastMove!, [part]: (game.lastMove![part] + 1) % 81 })), true);
  }
  for (const part of ['fromTier', 'toTier'] as const) {
    compare(part, edited((game) => (game.lastMove = { ...game.lastMove!, [part]: (game.lastMove![part] % 3) + 1 })), true);
  }
  compare('a drop', edited((game) => (game.lastMove = { ...game.lastMove!, fromSq: -1, fromTier: 0 })), true);
  compare('no last move', edited((game) => (game.lastMove = null)), true);

  // Not in the input, so not in the key.
  compare('move number', edited(({ board }) => (board.moveNumber += 7)), false);
  compare('order of the hand', edited(({ board }) => board.handOrder.reverse()), false);
  compare('mode at plane map 3', edited(({ board }) => (board.mode = 1)), false);
  compare('Advanced at plane map 4', stateOf(middlegame(), 4), false);

  const differ = (what: string, a: MatchState, b: MatchState, differs: boolean): void => {
    assert.equal(bytesOf(a) !== bytesOf(b), differs, `${what}: the input`);
    assert.equal(questionKey(a, legal) !== questionKey(b, legal), differs, `${what}: the key`);
  };
  differ('third and fourth occurrence', edited(() => {}, 3), edited(() => {}, 4), false);
  differ('second and third occurrence', edited(() => {}, 2), edited(() => {}, 3), true);
  differ('ply 512 and later', edited((game) => (game.turns = 512)), edited((game) => (game.turns = 700)), false);
  differ('ply 511 and 512', edited((game) => (game.turns = 511)), edited((game) => (game.turns = 512)), true);
  differ('512 plies without progress and more', edited((game) => (game.progressPlies = 512)), edited((game) => (game.progressPlies = 700)), false);
  differ('511 and 512 plies without progress', edited((game) => (game.progressPlies = 511)), edited((game) => (game.progressPlies = 512)), true);
  // Modes 0 to 3 at plane map 4: the first two share their planes.
  const modes = [0, 1, 2, 3].map((mode) => {
    const game = middlegame();
    game.board.mode = mode;
    return stateOf(game, 4);
  });
  differ('modes 0 and 1 at plane map 4', modes[0]!, modes[1]!, false);
  differ('modes 1 and 2 at plane map 4', modes[1]!, modes[2]!, true);
  differ('modes 2 and 3 at plane map 4', modes[2]!, modes[3]!, true);

  assert.notEqual(questionKey(base, [3, 5]), key, 'one legal move less');
  assert.notEqual(questionKey(base, [3, 6, legal[2]!]), key, 'another legal move');
});

test('over the questions of whole searches: the same key exactly when the same input and legal moves', async (t) => {
  const keyOf = new Map<string, string>(); // input and legal moves -> key
  const asWhat = new Map<string, string>(); // and back
  let asked = 0;
  // Between the search and the memory, so that every question passes here, with
  // the legal moves the memory will read.
  const forSearch = AnswerMemory.prototype.forSearch;
  t.mock.method(AnswerMemory.prototype, 'forSearch', function (this: AnswerMemory, ...args: Parameters<typeof forSearch>) {
    const behind = forSearch.apply(this, args);
    return (states: MatchState[], legal: Int32Array[]) => {
      states.forEach((state, i) => {
        asked += 1;
        assert.deepEqual(legal[i], legalOf(state), 'the search hands over the legal moves');
        const question = questionOf(state);
        const key = questionKey(state, legal[i]!);
        assert.equal(keyOf.get(question) ?? key, key, 'one question, two keys');
        assert.equal(asWhat.get(key) ?? question, question, 'one key, two questions');
        keyOf.set(question, key);
        asWhat.set(key, question);
      });
      return behind(states, legal);
    };
  });
  const { evaluate } = recorder();
  for (const game of GAMES) {
    const engine = quiet();
    for (let plies = game.history.length % 2; plies <= game.history.length; plies += 6) {
      const first = requestAt(game, plies);
      const reply = await ask(engine, first, evaluate);
      if (reply.predictedReply !== undefined) await ask(engine, nextRequest(first, reply), evaluate);
    }
  }
  assert.ok(asked >= 500, `${asked} questions`);
  assert.ok(keyOf.size < asked - 50, `${keyOf.size} different questions of ${asked}: too few repeats to compare`);
});

test('an installed evaluator is called with the states alone, with and without the memory', async () => {
  const game = GAMES[0]!;
  for (const answerMemory of [true, false]) {
    const handed: unknown[][] = [];
    const evaluate = async (...args: unknown[]): Promise<MlhLeafEval[]> => {
      handed.push(args);
      return (args[0] as MatchState[]).map(answerTo);
    };
    const leafEvaluator = (...args: unknown[]): MlhLeafEval => {
      handed.push(args);
      return answerTo(args[0] as MatchState);
    };
    const engine = new WorkerEngine({ leafEvaluator });
    for (const batch of [1, 4]) {
      await ask(engine, requestAt(game, 10, { answerMemory, batch, timing: true, sims: 12 }), evaluate as MlhBatchEvaluator);
      await engine.ponderingPromise();
    }
    const batches = handed.length;
    const exact = requestAt(game, 12, { answerMemory, sims: 12 });
    assert.ok(!('err' in engine.handle(exact)) && !('err' in (await engine.handleAsync(exact))));
    assert.ok(batches > 20 && handed.length > batches + 10, `${batches} and ${handed.length} calls`);
    for (const args of handed) assert.equal(args.length, 1);
    engine.handlePonderAbandon({ id: 'x', type: 'ponderAbandon' });
    await engine.ponderingPromise();
  }
});

// ---- The same searches ----------------------------------------------------------

test('replies are the same with and without the memory, at every batch size', async () => {
  for (const batch of [1, 2, 4, 8]) {
    let known = 0;
    for (const game of GAMES) {
      const [on, off] = [quiet(), quiet()];
      const [asked, askedOff] = [recorder(), recorder()];
      // Three stretches of the game, each of which the engine plays on. The last
      // question is asked twice: the second search, with other corrections, asks
      // the network some of what the first one did.
      for (const plies of [2, 20, game.history.length]) {
        let question = requestAt(game, plies, { batch });
        for (const next of [true, false, false]) {
          const label = `${game.profile} ply ${question.id} batch ${batch}`;
          const before = asked.rows();
          const reply = await ask(on, { ...question, topN: 5 }, asked.evaluate);
          const plain = await ask(off, { ...question, topN: 5, answerMemory: false }, askedOff.evaluate);
          assert.deepEqual(without(reply), without(plain), label);
          assert.deepEqual(corrections(on), corrections(off), `${label}: corrections`);
          // `evaluations` keeps its meaning; what the network was not asked is `remembered`.
          assert.ok(!('remembered' in plain.stats));
          assert.equal(reply.stats.evaluations, asked.rows() - before + reply.stats.remembered!, label);
          known += reply.stats.remembered!;
          if (reply.predictedReply === undefined) break;
          if (next) question = nextRequest(question, reply);
        }
      }
    }
    assert.ok(known >= 100, `batch ${batch}: only ${known} answers from memory`);
  }
});

test('handle() and handleAsync() remember like handleFast() at batch 1', async () => {
  const game = GAMES[0]!;
  let asked = 0;
  const leafEvaluator = (state: MatchState): MlhLeafEval => {
    asked += 1;
    return answerTo(state);
  };
  const [sync, async_, fast] = [quiet({ leafEvaluator }), quiet({ leafEvaluator: async (state) => answerTo(state) }), quiet()];
  const { evaluate } = recorder();
  let known = 0;
  let question = requestAt(game, 8, { batch: 1 });
  for (let move = 0; move < 3; move++) {
    const before = asked;
    const reply = sync.handle(question);
    assert.ok(!('err' in reply));
    assert.equal(asked - before, reply.stats.evaluations - reply.stats.remembered!);
    known += reply.stats.remembered!;
    const untimed = { ...reply, stats: { ...reply.stats, ms: 0 } };
    const fastReply = await ask(fast, question, evaluate);
    for (const other of [await async_.handleAsync(question), fastReply]) {
      assert.ok(!('err' in other));
      const { predictedReply: _onlyFast, ...rest } = other;
      assert.deepEqual({ ...rest, stats: { ...rest.stats, ms: 0 } }, untimed);
    }
    question = nextRequest(question, fastReply);
  }
  assert.ok(known > 0);
  const off = sync.handle(requestAt(game, 12, { answerMemory: false }));
  assert.ok(!('err' in off) && !('remembered' in off.stats));
});

// ---- When it is emptied ------------------------------------------------------------

// An engine started on `backend`, on `threads`, whose every backend evaluates
// with `evaluate`: nothing tells the memory of a change but what init says.
async function start(engine: WorkerEngine, evaluate: MlhBatchEvaluator, backend: BackendKind, threads = 1, modelSha256 = 'aa'): Promise<void> {
  let clock = 0;
  const session = (ms: number): ProbeSession => ({ warmup: async () => {}, run: async (batch) => void (clock += ms * batch) });
  const reply = await engine.queueInit(
    { id: 'i', type: 'init', modelUrl: 'm', modelSha256, backend, threads },
    {
      sessionFactory: { setNumThreads: () => {}, createWebgpu: async () => session(1), createWasm: async () => session(14) },
      createBatchBackend: async () => evaluate,
      gpu: { requestAdapter: async () => ({ isFallbackAdapter: false }) },
      isolated: true,
      hardwareConcurrency: 8,
      now: () => clock,
    },
  );
  assert.ok(!('err' in reply), 'err' in reply ? reply.err : '');
  assert.deepEqual([reply.backend, reply.threads], [backend, threads]);
}

// An analysis of the same position, of its root alone.
async function analyse(engine: WorkerEngine, asked: WorkerRequest, evaluate: MlhBatchEvaluator, nodeCeiling = 1): Promise<WorkerReplyOk> {
  const { sims: _sims, level: _level, analyze: _analyze, nodeCeiling: _ceiling, inTreeMate: _mate, ...position } = asked;
  const reply = await engine.handleFast({ ...position, analyze: true, nodeCeiling }, evaluate);
  assert.ok(!('err' in reply), 'err' in reply ? reply.err : '');
  return reply;
}

test('the memory lasts from move to move, and an analysis has one of its own', async () => {
  const engine = quiet();
  const { evaluate } = recorder();
  const question = requestAt(GAMES[0]!, 10);
  const reply = await ask(engine, question, evaluate);
  assert.equal(engine.answerMemoryUse.analysis, null, 'made only when an analysis needs it');
  await analyse(engine, { ...question, answerMemory: false }, evaluate);
  assert.equal(engine.answerMemoryUse.analysis, null);
  const { analysis: _none, ...before } = engine.answerMemoryUse;

  // It does not see what play asked, nor play what it asked.
  const elsewhere = requestAt(GAMES[0]!, 14);
  assert.equal((await analyse(engine, question, evaluate)).stats.remembered, 0);
  assert.equal((await analyse(engine, question, evaluate)).stats.remembered, 1);
  assert.equal((await analyse(engine, elsewhere, evaluate)).stats.remembered, 0);
  const { analysis, ...after } = engine.answerMemoryUse;
  assert.deepEqual(after, before);
  assert.equal(analysis!.answers, 2);

  const next = await ask(engine, nextRequest(question, reply), evaluate);
  assert.ok(next.stats.remembered! > 0, 'the search before was found');
});

test('a play after an analysis is the play without it, also when an answer depends on its batch', async () => {
  const game = GAMES[0]!;
  // The last digits of an answer depend on how many rows its batch has.
  const asked = { play: new Set<string>(), analysis: new Set<string>() };
  let kind: keyof typeof asked = 'play';
  const evaluate: MlhBatchEvaluator = async (states) =>
    states.map((state) => {
      asked[kind].add(questionOf(state));
      const row = answerTo(state);
      const shift = states.length / 4096;
      return { ...row, wdl: Float64Array.of(row.wdl[0]! - shift, row.wdl[1]! + shift, row.wdl[2]!) };
    });
  const analyses: Record<string, Partial<WorkerRequest>> = {
    'the same position': {},
    'under other rules': { history: null, rules: 'gungijs' },
    'under another plane map': { planeMapVersion: 4 },
  };
  for (const [what, fields] of Object.entries(analyses)) {
    const [engine, plain] = [quiet(), quiet()];
    const first = requestAt(game, 10);
    const reply = await ask(engine, first, evaluate);
    await ask(plain, first, evaluate);
    const next = nextRequest(first, reply);
    kind = 'analysis';
    const analysis = await analyse(engine, { ...next, batch: 1, ...fields }, evaluate, 60);
    assert.ok(analysis.stats.evaluations > 30);
    kind = 'play';
    // `remembered` too: the analysis neither adds to the memory of play nor
    // empties it.
    const { ms: _ms, ...stats } = (await ask(engine, next, evaluate)).stats;
    const { ms: _plainMs, ...plainStats } = (await ask(plain, next, evaluate)).stats;
    assert.ok(plainStats.remembered! > 0);
    assert.deepEqual(stats, plainStats, what);
    assert.deepEqual(corrections(engine), corrections(plain), `${what}: corrections`);
  }
  const shared = [...asked.play].filter((question) => asked.analysis.has(question)).length;
  assert.ok(shared >= 10, `play and analysis asked only ${shared} questions both`);
});

test('a change of what answers, or of the game, empties the memory', async () => {
  const game = GAMES[0]!;
  const first = requestAt(game, 10);
  const { evaluate } = recorder();
  type Asking = (engine: WorkerEngine, request: WorkerRequest, evaluate: MlhBatchEvaluator) => Promise<WorkerReplyOk>;

  // Each case searches ply 10, changes one thing and asks for ply 10 again.
  const cases: Record<string, (engine: WorkerEngine, search: Asking) => Promise<unknown>> = {
    'a new model': (engine) => start(engine, evaluate, 'wasm', 1, 'bb'),
    'another backend': (engine) => start(engine, evaluate, 'webgpu'),
    'another number of threads': (engine) => start(engine, evaluate, 'wasm', 4),
    'a verified model sha': async (engine) => engine.setVerifiedModelSha256('cc'),
    'a new game': (engine) => ask(engine, { ...requestAt(GAMES[1]!, 10), rules: 'ligungi', start: ADVANCED_POSITION }, evaluate),
    'an abandoned game': async (engine) => engine.handlePonderAbandon({ id: 'x', type: 'ponderAbandon' }),
    'other rules': (engine, search) => search(engine, { ...first, history: null, rules: 'gungijs' }, evaluate),
    'another plane map': (engine, search) => search(engine, { ...first, history: null, planeMapVersion: 4 }, evaluate),
  };
  for (const [name, search] of [['play', ask], ['an analysis', analyse]] as const) {
    for (const [what, change] of Object.entries({ nothing: async () => {}, ...cases })) {
      const engine = quiet();
      await start(engine, evaluate, 'wasm');
      if (search !== ask) await ask(engine, first, evaluate); // so that there is a game to leave
      await search(engine, first, evaluate);
      await change(engine, search);
      // The same evaluator, so that only the named change can empty the memory.
      const again = await search(engine, { ...first, sims: 0 }, evaluate);
      assert.equal(again.stats.remembered, what === 'nothing' ? 1 : 0, `${name}: ${what}`);
    }

    const engine = quiet();
    await search(engine, first, evaluate);
    const other = await search(engine, { ...first, sims: 0 }, recorder().evaluate);
    assert.equal(other.stats.remembered, 0, `${name}: another evaluator`);
  }
});

test('a search that fails on one backend takes no answer from it on the next', async () => {
  const engine = quiet();
  let calls = 0;
  const rows = { webgpu: 0, wasm: 0 };
  const [webgpuQuestions, wasmQuestions]: [string[], string[]] = [[], []];
  let backend: BackendKind = 'webgpu';
  const evaluate: MlhBatchEvaluator = async (states) => {
    if (backend === 'webgpu' && ++calls === 4) {
      backend = 'wasm';
      throw new BackendError('lost');
    }
    rows[backend] += states.length;
    (backend === 'webgpu' ? webgpuQuestions : wasmQuestions).push(...states.map(questionOf));
    return states.map(answerTo);
  };
  await start(engine, evaluate, 'webgpu');
  const reply = await ask(engine, requestAt(GAMES[0]!, 10), evaluate);
  assert.equal(reply.stats.backend, 'wasm');
  assert.ok(rows.webgpu > 0);
  assert.equal(new Set(wasmQuestions).size, rows.wasm);
  assert.equal(rows.wasm, reply.stats.evaluations - reply.stats.remembered!);
  assert.ok(wasmQuestions.includes(webgpuQuestions[0]!), 'the root was not asked again');
});

// ---- Pondering ----------------------------------------------------------------------

test('pondering and the next search share the memory, and an interrupted ponder search is not asked again', async () => {
  const game = GAMES[0]!;
  const engine = new WorkerEngine();
  let release: () => void = () => {};
  let pondered = 0;
  const seen = new Set<string>();
  let hold = false;
  const evaluate: MlhBatchEvaluator = async (states) => {
    if (hold && (pondered += states.length) > 12) await new Promise<void>((resolve) => (release = resolve));
    const questions = states.map(questionOf);
    assert.ok(!questions.some((question) => seen.has(question)), 'the network was asked something again');
    for (const question of questions) seen.add(question);
    return states.map(answerTo);
  };
  const question = requestAt(game, 10);
  const first = await ask(engine, question, evaluate);
  hold = true;
  for (let turn = 0; pondered <= 12; turn++) {
    assert.ok(turn < 5000, `the ponder search stopped after ${pondered} questions`);
    await new Promise((resolve) => setTimeout(resolve, 1));
  }
  // The predicted reply comes while the ponder search is on its way.
  const expected = nextRequest(question, first);
  hold = false;
  const next = ask(engine, expected, evaluate);
  release();
  const reply = await next;
  assert.ok(!('pondered' in reply.stats));
  assert.ok(reply.stats.remembered! >= 12, `${reply.stats.remembered} answers of the interrupted search found`);

  // The same search on a fresh engine that never pondered.
  const [plain, plainly] = [quiet(), recorder().evaluate];
  await ask(plain, { ...question, answerMemory: false }, plainly);
  assert.deepEqual(without(reply), without(await ask(plain, { ...expected, answerMemory: false }, plainly)));
  engine.handlePonderAbandon({ id: 'x', type: 'ponderAbandon' });
  await engine.ponderingPromise();
});

test('a pondered reply says what its ponder search remembered, and never answers a request with the memory off', async () => {
  const game = GAMES[0]!;
  for (const answerMemory of [true, false]) {
    for (const nextMemory of [true, false]) {
      const engine = new WorkerEngine();
      const asked = recorder();
      const question = requestAt(game, 10, { answerMemory });
      const first = await ask(engine, question, asked.evaluate);
      const before = asked.rows();
      await engine.ponderingPromise();
      const rows = asked.rows() - before;
      const reply = await ask(engine, { ...nextRequest(question, first), answerMemory: nextMemory }, asked.evaluate);
      assert.equal(reply.stats.pondered === true, answerMemory === nextMemory);
      if (answerMemory && nextMemory) assert.equal(reply.stats.remembered, reply.stats.evaluations - rows);
      if (!nextMemory) assert.ok(!('remembered' in reply.stats));
      engine.handlePonderAbandon({ id: 'x', type: 'ponderAbandon' });
      await engine.ponderingPromise();
    }
  }
});

// ---- The memory itself ------------------------------------------------------------------

// States that differ in their ply alone, and one legal move each.
const plyState = (turns: number): MatchState => stateOf(Object.assign(new Game(boardFromFen(ADVANCED_POSITION), RepetitionRule.FULL), { turns }));
const LEGAL = Int32Array.of(7, 11);

function table(limit?: number): { ask: (...plies: number[]) => Promise<number[]>; asked: number[][]; memory: AnswerMemory; tally: { remembered: number } } {
  const memory = new AnswerMemory(limit);
  const asked: number[][] = [];
  const tally = { remembered: 0 };
  const evaluate: MlhBatchEvaluator = async (states) => {
    asked.push(states.map((state) => state.game.turns));
    return states.map((state) => ({ policyLogits: new Float32Array(ACTION_SIZE).fill(state.game.turns), wdl: Float64Array.of(1, 0, 0), movesLeft: state.game.turns / 512 }));
  };
  const behind = memory.forSearch(evaluate, [evaluate], tally);
  return {
    memory,
    asked,
    tally,
    ask: async (...plies) => {
      const known = tally.remembered;
      const rows = await behind(plies.map(plyState), plies.map(() => LEGAL));
      // A known answer has no number for a move that was not asked about.
      assert.equal(rows.filter((row) => Number.isNaN(row.policyLogits[8])).length, tally.remembered - known);
      for (const [i, row] of rows.entries()) {
        assert.deepEqual([row.policyLogits.length, row.policyLogits[7], row.policyLogits[11]], [ACTION_SIZE, plies[i], plies[i]]);
        assert.deepEqual([Array.from(row.wdl), row.movesLeft], [[1, 0, 0], plies[i]! / 512]);
      }
      return rows.map((row) => row.policyLogits[7]!);
    },
  };
}

test('known rows keep their places, and the others go out together in their order', async () => {
  const { ask, asked, tally, memory } = table();
  await ask(1, 2, 3);
  assert.deepEqual(await ask(9, 2, 8, 1), [9, 2, 8, 1]);
  assert.deepEqual(await ask(1, 9, 8), [1, 9, 8]);
  assert.deepEqual(await ask(5, 5), [5, 5]);
  assert.deepEqual(asked, [[1, 2, 3], [9, 8], [5, 5]]);
  assert.equal(tally.remembered, 5);
  assert.deepEqual([memory.size, memory.bytes], [6, 6 * (750 + 6 * LEGAL.length)], 'two equal rows are kept once');
});

test('past its limit the memory drops the answer that was used longest ago', async () => {
  const { ask, asked, memory } = table(3 * (750 + 6 * LEGAL.length));
  await ask(1, 2, 3);
  await ask(1); // 2 is now the oldest use
  await ask(4);
  assert.equal(memory.size, 3);
  await ask(1, 3, 4);
  assert.deepEqual(asked, [[1, 2, 3], [4]]);
  await ask(2); // drops 1
  await ask(3, 4, 2);
  await ask(1);
  assert.deepEqual(asked, [[1, 2, 3], [4], [2], [1]]);
  assert.equal(memory.bytes, 3 * (750 + 6 * LEGAL.length));
  assert.equal(ANSWER_MEMORY_BYTES, 6_000_000);
});

test('an emptied memory frees its answers, and drops one that is still on its way', async () => {
  const memory = new AnswerMemory();
  let answer: () => void = () => {};
  const late: MlhBatchEvaluator = (states) =>
    states[0]!.game.turns === 1 ? states.map(answerTo) : new Promise((resolve) => (answer = () => resolve(states.map(answerTo))));
  const tally = { remembered: 0 };
  const old = memory.forSearch(late, ['old'], tally);
  await old([plyState(1)], [LEGAL]);
  const pending = old([plyState(2)], [LEGAL]);
  // What the old search holds on to.
  const held = (memory as unknown as { table: { answers: Map<string, unknown>; bytes: number } }).table;
  assert.equal(held.answers.size, 1);
  const fresh = memory.forSearch(async (states) => states.map(answerTo), ['new'], tally);
  assert.deepEqual([held.answers.size, held.bytes], [0, 0], 'the old answers are freed at once');
  answer();
  assert.deepEqual(await pending, [answerTo(plyState(2))], 'the search still gets its answer');
  assert.deepEqual([held.answers.size, held.bytes, memory.size], [0, 0, 0]);
  await fresh([plyState(2)], [LEGAL]);
  assert.deepEqual([memory.size, tally.remembered], [1, 0]);
});

// The bytes of every buffer that can be reached from `root`.
function bufferBytes(root: unknown): number {
  const [seen, buffers] = [new Set<unknown>(), new Set<ArrayBufferLike>()];
  const visit = (value: unknown): void => {
    if (typeof value !== 'object' || value === null || seen.has(value)) return;
    seen.add(value);
    if (ArrayBuffer.isView(value)) buffers.add(value.buffer);
    else if (value instanceof Map) for (const entry of value.values()) visit(entry);
    else for (const entry of Object.values(value)) visit(entry);
  };
  visit(root);
  return [...buffers].reduce((sum, { byteLength }) => sum + byteLength, 0);
}

test('an answer holds on to the logits of the legal moves and three numbers, not to the policy it came from', async () => {
  const { ask, memory } = table();
  await ask(1, 2, 3);
  assert.equal(bufferBytes(memory), 3 * (LEGAL.length * 4 + 3 * 8));
});

test('an answer that is not a number, or has a wrong length, is never kept', async () => {
  const good = answerTo(plyState(1));
  const bad: MlhLeafEval[] = [
    { ...good, movesLeft: NaN },
    { ...good, wdl: Float64Array.of(NaN, 0, 1) },
    { ...good, policyLogits: Float32Array.from(good.policyLogits).fill(Infinity, 7, 8) },
    { ...good, policyLogits: good.policyLogits.subarray(1) },
  ];
  for (const row of [...bad, good]) {
    const memory = new AnswerMemory();
    await memory.forSearch(() => [row], [], { remembered: 0 })([plyState(1)], [LEGAL]);
    assert.equal(memory.size, row === good ? 1 : 0);
  }
  const short = new AnswerMemory().forSearch(() => [good], [], { remembered: 0 });
  assert.throws(() => short([plyState(1), plyState(2)], [LEGAL, LEGAL]), /returned 1 rows for 2 states/);
});

test('KomugiClient passes answerMemory on, and the reply says what was remembered', async () => {
  const { factory } = nodeWorkerFactory(['ok']);
  const client = new KomugiClient({
    createWorker: factory,
    model: { url: 'model.onnx', sha256: 'sha-a' },
    ortAssets: { wasm: { mjs: 'ort.mjs', wasm: 'ort.wasm' } },
    ponder: { enabled: false },
  });
  const remembered = async (pending: ReturnType<typeof client.play>): Promise<number | undefined> => {
    const result = await pending;
    assert.equal(result.status, 'move', JSON.stringify(result));
    return result.status === 'move' ? result.reply.stats.remembered : undefined;
  };
  try {
    const { fen, history } = requestAt(GAMES[0]!, 10) as { fen: string; history: string[] };
    const position = { fen, history, rules: 'ligungi' as const };
    assert.equal(await remembered(client.play({ ...position, sims: 1 })), 0);
    assert.equal(await remembered(client.play({ ...position, sims: 1, answerMemory: false })), undefined);
    assert.ok((await remembered(client.play({ ...position, sims: 1 })))! >= 1);
    assert.equal(await remembered(client.analyze({ ...position, nodeCeiling: 1 })), 0);
    assert.equal(await remembered(client.analyze({ ...position, nodeCeiling: 1 })), 1);
    assert.equal(await remembered(client.analyze({ ...position, nodeCeiling: 1, answerMemory: false })), undefined);
  } finally {
    client.dispose();
  }
});
