// Issue #5 (Search): the bias table is cleared when a new game starts, so the
// first search of game 2 on a long-lived engine answers exactly like a fresh
// engine. A new game is a real (non-analysis) request whose `history` is
// empty, or whose effective start differs from, or whose SAN history does not
// extend, the previous history-carrying real request on the same engine.
// Requests without a `history` array and analyses never reset and are not
// recorded. Fake evaluator throughout.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { isDeepStrictEqual } from 'node:util';

import { decodeAction } from '../src/actions.ts';
import type { GpuLike, ProbeSession, SessionFactory } from '../src/backend.ts';
import { BackendError } from '../src/batch_evaluator.ts';
import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import { ACTION_SIZE, INTERMEDIATE_POSITION } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import type { WorkerInitEnv } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardToFen } from '../src/fen.ts';
import { describeMove } from '../src/move_io.ts';
import type { MoveHistoryEntry } from '../src/move_io.ts';
import type { WorkerAnalyzeRequest, WorkerInitRequest, WorkerReply, WorkerRequest } from '../src/protocol.ts';
import { gameFromHistory } from '../src/root.ts';
import { buildSan, resolveSan } from '../src/san.ts';
import type { BiasEntry } from '../src/search/bias.ts';
import type { MatchState } from '../src/search/state.ts';

const SIMS = 24;
const BATCH = 4;

type OkReply = WorkerReply & { action: number; san: string; stats: Record<string, unknown> };

function isOk(reply: WorkerReply): reply is OkReply {
  return !('err' in reply);
}

function expectOk(reply: WorkerReply): OkReply {
  assert.ok(isOk(reply), JSON.stringify(reply));
  return reply as OkReply;
}

// The whole reply with the wall-clock field zeroed, comparable with deepEqual.
function comparable(reply: WorkerReply): unknown {
  const ok = expectOk(reply);
  return { ...ok, stats: { ...ok.stats, ms: 0 } };
}

type BiasPlain = Array<[number, number[], number, number]>;

function biasPlain(engine: WorkerEngine): BiasPlain {
  const entries: Map<number, BiasEntry> = engine.tree?.bias.entries ?? new Map();
  return [...entries.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([key, e]) => [key, Array.from(e.errSum), e.weightSum, e.gen]);
}

// A fake batch evaluator that, once armed, records the engine's bias table at
// its next call: the root evaluation of the next search, before any playout
// has written to the table (so "the table this search starts from").
interface Probe {
  evaluator: MlhBatchEvaluator;
  arm: () => void;
  seen: () => BiasPlain;
}

function probe(engine: () => WorkerEngine): Probe {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  let armed = false;
  let seen: BiasPlain | null = null;
  return {
    evaluator: (states) => {
      if (armed) {
        armed = false;
        seen = biasPlain(engine());
      }
      return states.map((state) => leaf(state));
    },
    arm: () => {
      armed = true;
      seen = null;
    },
    seen: () => {
      assert.ok(seen !== null, 'the armed probe never saw an evaluator call');
      return seen!;
    },
  };
}

// A request that asks the evaluator for its root, so that a probe sees it: in
// a game that goes on, the engine may remember the answer.
function asking<T>(req: T): T & { answerMemory: false } {
  return { ...req, answerMemory: false };
}

function fakeBatchEvaluator(): MlhBatchEvaluator {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  return (states) => states.map((state) => leaf(state));
}

function quietEngine(): WorkerEngine {
  const engine = new WorkerEngine();
  engine.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });
  return engine;
}

function fenOf(history: string[], start?: string): string {
  return boardToFen(gameFromHistory(history, start).board);
}

// The opponent's reply: the highest-id legal action (deterministic, and not
// what the search's own prediction would usually pick).
function opponentSan(history: string[], start?: string): string {
  const game = gameFromHistory(history, start);
  const mask = game.validMoves();
  for (let id = mask.length - 1; id >= 0; id--) {
    if (mask[id]) return buildSan(game.board, decodeAction(game.board, id).struct);
  }
  throw new Error(`no legal move after ${history.length} plies`);
}

function request(id: string, history: string[], start?: string): WorkerRequest {
  const req: WorkerRequest = { id, fen: fenOf(history, start), history: [...history], sims: SIMS, batch: BATCH };
  if (start !== undefined) req.start = start;
  return req;
}

// Plays `moves` engine moves of one game on `engine` (the engine moves first
// from `history`), each followed by the opponent's reply; returns the history
// after the last opponent reply.
async function playGame(
  engine: WorkerEngine,
  evaluator: MlhBatchEvaluator,
  moves: number,
  history: string[] = [],
  start?: string,
): Promise<string[]> {
  const h = [...history];
  for (let i = 0; i < moves; i++) {
    const reply = expectOk(await engine.handleFast(request(`g${h.length}`, h, start), evaluator));
    h.push(reply.san);
    await engine.ponderingPromise();
    h.push(opponentSan(h, start));
  }
  return h;
}

// Answers `req` on a fresh engine; returns the reply and the table after it.
async function freshAnswer(req: WorkerRequest, ponder = false): Promise<{ reply: WorkerReply; bias: BiasPlain }> {
  const engine = ponder ? new WorkerEngine() : quietEngine();
  const reply = await engine.handleFast(req, fakeBatchEvaluator());
  return { reply, bias: biasPlain(engine) };
}

test('game 2 (empty history) on a reused engine replies exactly like a fresh engine (move and stats)', async () => {
  const engine = quietEngine();
  await playGame(engine, fakeBatchEvaluator(), 4);
  assert.ok(biasPlain(engine).length > 0, 'precondition: game 1 filled the bias table');

  const game2 = request('game2', []);
  const reply = await engine.handleFast(game2, fakeBatchEvaluator());
  const fresh = await freshAnswer(game2);
  assert.deepEqual(comparable(reply), comparable(fresh.reply), 'game 2 reply vs a fresh engine');
});

test('game 2 (empty history) on a reused engine starts from an empty bias table', async () => {
  const engine = quietEngine();
  const p = probe(() => engine);
  await playGame(engine, p.evaluator, 4);
  assert.ok(biasPlain(engine).length > 0, 'precondition: game 1 filled the bias table');

  const game2 = request('game2', []);
  p.arm();
  expectOk(await engine.handleFast(game2, p.evaluator));
  assert.equal(p.seen().length, 0, 'bias table size at the start of game 2');
  const fresh = await freshAnswer(game2);
  assert.deepEqual(biasPlain(engine), fresh.bias, 'bias table after game 2 move 1 vs a fresh engine');
});

test('game 2 where the opponent moves first (a one-ply history that does not extend game 1) also resets', async () => {
  const engine = quietEngine();
  const p = probe(() => engine);
  await playGame(engine, p.evaluator, 3);

  const game2 = request('game2', [opponentSan([])]);
  p.arm();
  const reply = await engine.handleFast(game2, p.evaluator);
  assert.equal(p.seen().length, 0, 'bias table size at the start of game 2');
  const fresh = await freshAnswer(game2);
  assert.deepEqual(comparable(reply), comparable(fresh.reply));
  assert.deepEqual(biasPlain(engine), fresh.bias);
});

test('a history of fewer than two moves always starts a new game ([] then [x]; [a] then [a])', async () => {
  // Each is the engine's first move of a game, even when it extends the
  // previous request's history: the engine moved first and the game was
  // abandoned, or it moved second and the player reopened with the same move.
  const x = opponentSan([]);
  const cases: Array<[string, string[], string[]]> = [
    ['[] then [x]', [], [x]],
    ['[a] then [a]', [x], [x]],
  ];
  const inherited: string[] = [];
  for (const [name, first, second] of cases) {
    const engine = quietEngine();
    const p = probe(() => engine);
    expectOk(await engine.handleFast(request('g1', first), p.evaluator));
    assert.ok(biasPlain(engine).length > 0, `${name}: precondition: game 1 filled the table`);
    p.arm();
    const reply = await engine.handleFast(request('g2', second), p.evaluator);
    const fresh = await freshAnswer(request('g2', second));
    if (p.seen().length !== 0 || !isDeepStrictEqual(comparable(reply), comparable(fresh.reply))) {
      inherited.push(`${name}: started from ${p.seen().length} entries`);
    }
  }
  assert.deepEqual(inherited, [], 'new games that inherited the previous table');
});

test('the prefix check compares canonical SAN, whatever spelling each request uses', async () => {
  // resolveSan accepts a trailing `=`; descriptors replay to canonical SAN.
  const descriptors = (h: string[]): MoveHistoryEntry[] =>
    h.map((san, i) => {
      const board = gameFromHistory(h.slice(0, i)).board;
      return describeMove(board, resolveSan(board, san));
    });
  const trailingEq = (h: string[]): MoveHistoryEntry[] => h.map((san) => `${san}=`);
  const plain = (h: string[]): MoveHistoryEntry[] => [...h];
  const pairs: Array<[string, (h: string[]) => MoveHistoryEntry[], (h: string[]) => MoveHistoryEntry[]]> = [
    ['descriptors, then SAN with a trailing =', descriptors, trailingEq],
    ['SAN with a trailing =, then plain SAN', trailingEq, plain],
  ];
  const reset: string[] = [];
  for (const [name, first, second] of pairs) {
    const engine = quietEngine();
    const p = probe(() => engine);
    const h = await playGame(engine, p.evaluator, 2);
    const mid = expectOk(await engine.handleFast({ ...request('mid', h), history: first(h) }, p.evaluator));
    assert.equal(mid.stamp, 'present', `${name}: precondition: the first spelling replays`);
    const before = biasPlain(engine);
    const next = [...h, opponentSan(h)];
    next.push(opponentSan(next));
    p.arm();
    const reply = expectOk(await engine.handleFast(asking({ ...request('next', next), history: second(next) }), p.evaluator));
    assert.equal(reply.stamp, 'present', `${name}: precondition: the second spelling replays`);
    if (!isDeepStrictEqual(p.seen(), before)) reset.push(`${name}: started from ${p.seen().length} of ${before.length}`);
  }
  assert.deepEqual(reset, [], 'continuing requests that were taken for a new game');
});

test('a continuing game (history extends the previous request) keeps its table', async () => {
  const engine = quietEngine();
  const p = probe(() => engine);
  const h = await playGame(engine, p.evaluator, 3);
  const before = biasPlain(engine);
  assert.ok(before.length > 0);

  p.arm();
  expectOk(await engine.handleFast(asking(request('next', h)), p.evaluator));
  assert.deepEqual(p.seen(), before, 'the continuing request searched from the same table');

  // A repeat of the same request (equal history) continues too.
  const after = biasPlain(engine);
  p.arm();
  expectOk(await engine.handleFast(asking(request('again', h)), p.evaluator));
  assert.deepEqual(p.seen(), after, 'an equal history is a continuation');
});

test('a takeback (a history shorter than the previous one) starts a new game', async () => {
  const engine = quietEngine();
  const p = probe(() => engine);
  const h = await playGame(engine, p.evaluator, 3);
  const back = h.slice(0, 2);
  p.arm();
  const reply = await engine.handleFast(request('back', back), p.evaluator);
  assert.equal(p.seen().length, 0);
  const fresh = await freshAnswer(request('back', back));
  assert.deepEqual(comparable(reply), comparable(fresh.reply));
});

test('a different start with a history that otherwise extends the previous one starts a new game', async () => {
  const engine = quietEngine();
  const p = probe(() => engine);
  const h = await playGame(engine, p.evaluator, 2);
  // The same SANs replayed from the Intermediate start (same empty board and
  // hands, mode digit 2), plus two more plies: a prefix match, other start.
  const longer = [...h, opponentSan(h, INTERMEDIATE_POSITION)];
  longer.push(opponentSan(longer, INTERMEDIATE_POSITION));
  const req = request('other-start', longer, INTERMEDIATE_POSITION);
  p.arm();
  const reply = await engine.handleFast(req, p.evaluator);
  assert.equal(p.seen().length, 0);
  const fresh = await freshAnswer(req);
  assert.deepEqual(comparable(reply), comparable(fresh.reply));
});

test('requests with no history array keep the table (0.1.2 behaviour) and do not break a continuing game', async () => {
  const engine = quietEngine();
  const p = probe(() => engine);
  const h = await playGame(engine, p.evaluator, 2);
  const before = biasPlain(engine);

  p.arm();
  expectOk(await engine.handleFast(asking({ id: 'fen-only', fen: fenOf([]), sims: SIMS, batch: BATCH }), p.evaluator));
  assert.deepEqual(p.seen(), before, 'a FEN-only request searched from the carried table');

  const afterFenOnly = biasPlain(engine);
  p.arm();
  expectOk(await engine.handleFast(asking(request('next', h)), p.evaluator));
  assert.deepEqual(p.seen(), afterFenOnly, 'the game continued after a FEN-only request');
});

test('a request that fails validation is not recorded as the history the next request must extend', async () => {
  // Each variant extends the game (so it resets nothing itself) but fails
  // validation: an unparseable fen (root build, with and without the
  // forced-move check before it) or an invalid batch (checked after it).
  const variants: Array<[string, (req: WorkerRequest) => WorkerRequest]> = [
    ['bad fen', (req) => ({ ...req, fen: 'not a fen' })],
    ['bad fen with topN', (req) => ({ ...req, fen: 'not a fen', topN: 2 })],
    ['bad batch', (req) => ({ ...req, batch: 0 })],
  ];
  const reset: string[] = [];
  for (const [name, spoil] of variants) {
    const engine = quietEngine();
    const p = probe(() => engine);
    const h = await playGame(engine, p.evaluator, 2);
    const before = biasPlain(engine);
    const ahead = [...h, opponentSan(h)];
    ahead.push(opponentSan(ahead));
    const bad = await engine.handleFast(spoil(request('bad', ahead)), p.evaluator);
    assert.ok('err' in bad, `${name}: precondition: the request fails (${JSON.stringify(bad)})`);
    p.arm();
    expectOk(await engine.handleFast(asking(request('next', h)), p.evaluator));
    if (!isDeepStrictEqual(p.seen(), before)) reset.push(name);
  }
  assert.deepEqual(reset, [], 'variants after which the game did not continue');
});

test('a failing request shaped like a new game changes nothing: table, ponder cache, standing snapshot', async () => {
  // Each variant would start a new game (empty history or a takeback) but is
  // rejected before any search: an unparseable fen, a position with no move
  // to search, or an invalid batch.
  const variants: Array<[string, (h: string[]) => WorkerRequest]> = [
    ['empty history, bad fen', () => ({ ...request('bad', []), fen: 'not a fen' })],
    ['empty history, terminal fen', () => ({ ...request('bad', []), fen: '9/9/9/9/9/9/9/9/4M4 -/- w 1 - 1' })],
    ['takeback, batch 0', (h) => ({ ...request('bad', h.slice(0, 2)), batch: 0 })],
  ];
  const changed: string[] = [];
  for (const [name, bad] of variants) {
    const engine = new WorkerEngine();
    const h = await playGame(engine, fakeBatchEvaluator(), 3);
    const bias = biasPlain(engine);
    const cache = engine.ponderCacheSize;
    assert.ok(bias.length > 0 && cache > 0, `${name}: precondition: a table and a ponder entry`);
    const reply = await engine.handleFast(bad(h), fakeBatchEvaluator());
    assert.ok('err' in reply, `${name}: precondition: the request fails (${JSON.stringify(reply)})`);
    if (!isDeepStrictEqual(biasPlain(engine), bias)) changed.push(`${name}: bias ${bias.length} -> ${biasPlain(engine).length}`);
    if (engine.ponderCacheSize !== cache) changed.push(`${name}: ponder cache ${cache} -> ${engine.ponderCacheSize}`);
    // The standing snapshot is the position after the engine's last move.
    const standing = h.slice(0, -1);
    const now = engine.handlePonderNow({ id: 'pn', type: 'ponderNow', fen: fenOf(standing), history: standing });
    if (now.reason === 'no_prior_reply') changed.push(`${name}: standing snapshot dropped`);
    await engine.ponderingPromise();
  }
  assert.deepEqual(changed, [], 'state a failing request changed');
});

test('a ponder hit survives a failing request in between (0.1.2 behaviour)', async () => {
  const engine = new WorkerEngine();
  const h = await playGame(engine, fakeBatchEvaluator(), 2);
  const reply = expectOk(await engine.handleFast(request('pre', h), fakeBatchEvaluator()));
  await engine.ponderingPromise();
  assert.ok(engine.ponderCacheSize >= 1, 'precondition: an entry cached');
  const predicted = (reply as { predictedReply?: { san: string } }).predictedReply?.san;
  assert.ok(predicted !== undefined);
  const next = [...h, reply.san, predicted!];
  // The host's next request has a bad batch; it retries with a good one.
  const bad = await engine.handleFast({ ...request('bad', next), batch: 0 }, fakeBatchEvaluator());
  assert.ok('err' in bad, 'precondition: the request fails');
  const hit = expectOk(await engine.handleFast(request('hit', next), fakeBatchEvaluator()));
  assert.equal(hit.stats.pondered, true, 'the retried request should still take the ponder hit');
});

test('an analysis neither triggers a reset nor becomes the history a later request must extend', async () => {
  const engine = quietEngine();
  const p = probe(() => engine);
  const h = await playGame(engine, p.evaluator, 2);
  const before = biasPlain(engine);

  // An analysis of another line (does not extend h's last real request).
  const line = [...h.slice(0, 1), opponentSan(h.slice(0, 1))];
  const analysis: WorkerAnalyzeRequest = {
    id: 'an',
    fen: fenOf(line),
    history: line,
    analyze: true,
    nodeCeiling: 64,
    batch: BATCH,
  };
  p.arm();
  expectOk(await engine.handleFast(asking(analysis), p.evaluator));
  assert.deepEqual(p.seen(), before, 'the analysis searched from the carried table');
  assert.deepEqual(biasPlain(engine), before, 'the analysis restored the table');

  // And an analysis deep in the current line, then a real request that
  // extends h but not that analysis' history: still a continuation.
  const deep = [...h, opponentSan(h)];
  deep.push(opponentSan(deep));
  deep.push(opponentSan(deep));
  expectOk(
    await engine.handleFast(
      { id: 'an2', fen: fenOf(deep), history: deep, analyze: true, nodeCeiling: 64, batch: BATCH },
      p.evaluator,
    ),
  );
  p.arm();
  expectOk(await engine.handleFast(asking(request('next', h)), p.evaluator));
  assert.deepEqual(p.seen(), before, 'the real request after the analyses continued the game');
});

test('an analysis does not suppress the reset of the next new-game request', async () => {
  const engine = quietEngine();
  const p = probe(() => engine);
  const h = await playGame(engine, p.evaluator, 2);
  expectOk(
    await engine.handleFast(
      { id: 'an', fen: fenOf(h), history: h, analyze: true, nodeCeiling: 64, batch: BATCH },
      p.evaluator,
    ),
  );
  p.arm();
  const reply = await engine.handleFast(request('game2', []), p.evaluator);
  assert.equal(p.seen().length, 0);
  const fresh = await freshAnswer(request('game2', []));
  assert.deepEqual(comparable(reply), comparable(fresh.reply));
});

test('with pondering on, game 1 ponder entries are dropped and game 2 still replies like a fresh engine', async () => {
  const engine = new WorkerEngine();
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  let armed = false;
  let cacheAtStart = -1;
  let biasAtStart = -1;
  const evaluator: MlhBatchEvaluator = (states) => {
    if (armed) {
      armed = false;
      cacheAtStart = engine.ponderCacheSize;
      biasAtStart = engine.tree?.bias.size ?? 0;
    }
    return states.map((state) => leaf(state));
  };
  await playGame(engine, evaluator, 3);
  assert.ok(engine.ponderCacheSize > 0, 'precondition: game 1 left ponder entries');

  armed = true;
  const reply = await engine.handleFast(request('game2', []), evaluator);
  assert.equal(cacheAtStart, 0, 'ponder cache size at the start of game 2');
  assert.equal(biasAtStart, 0, 'bias table size at the start of game 2');
  const fresh = await freshAnswer(request('game2', []), true);
  assert.deepEqual(comparable(reply), comparable(fresh.reply));
  await engine.ponderingPromise();
});

test('the exact paths (handle, handleAsync) reset at a new game too', async () => {
  for (const mode of ['sync', 'async'] as const) {
    let engineRef: WorkerEngine | null = null;
    const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
    let armed = false;
    let seen = -1;
    const engine = new WorkerEngine({
      leafEvaluator: (state: MatchState) => {
        if (armed) {
          armed = false;
          seen = engineRef!.tree?.bias.size ?? 0;
        }
        return leaf(state);
      },
    });
    engineRef = engine;
    const run = (req: WorkerRequest): Promise<WorkerReply> =>
      mode === 'sync' ? Promise.resolve(engine.handle(req)) : engine.handleAsync(req);
    const h: string[] = [];
    for (let i = 0; i < 3; i++) {
      const reply = expectOk(await run({ id: i, fen: fenOf(h), history: [...h], sims: SIMS }));
      h.push(reply.san);
      h.push(opponentSan(h));
    }
    assert.ok((engine.tree?.bias.size ?? 0) > 0);
    armed = true;
    const game2: WorkerRequest = { id: 'game2', fen: fenOf([]), history: [], sims: SIMS };
    const reply = await run(game2);
    assert.equal(seen, 0, `${mode}: bias table size at the start of game 2`);
    const fresh = new WorkerEngine();
    const freshReply = mode === 'sync' ? fresh.handle(game2) : await fresh.handleAsync(game2);
    assert.deepEqual(comparable(reply), comparable(freshReply), `${mode}: game 2 reply vs a fresh engine`);
  }
});

// The init harness kom1195_analysis_mode.test.ts uses.
function realAdapterGpu(): GpuLike {
  return { requestAdapter: async () => ({ isFallbackAdapter: false }) };
}

function fakeProbeFactory(): { factory: SessionFactory; now: () => number } {
  let clock = 0;
  const session = (cost: number): ProbeSession => ({
    async warmup(): Promise<void> {},
    async run(batch: number): Promise<void> {
      clock += cost * batch;
    },
  });
  const factory: SessionFactory = {
    setNumThreads(): void {},
    async createWebgpu(): Promise<ProbeSession> {
      return session(1);
    },
    async createWasm(): Promise<ProbeSession> {
      return session(14);
    },
  };
  return { factory, now: () => clock };
}

test('a new-game request whose first attempt falls back (BackendError) still ends with only game 2 state', async () => {
  const makeEngine = async (): Promise<{ engine: WorkerEngine; failNext: { on: boolean } }> => {
    const engine = quietEngine();
    const { factory, now } = fakeProbeFactory();
    const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
    const failNext = { on: false };
    let calls = 0;
    const createBatchBackend: WorkerInitEnv['createBatchBackend'] = async (backend) => {
      if (backend === 'webgpu') {
        return (states) => {
          if (failNext.on) {
            calls += 1;
            if (calls === 3) throw new BackendError('fake device lost');
          }
          return states.map((state) => leaf(state));
        };
      }
      return (states) => states.map((state) => leaf(state));
    };
    const init = await engine.init(
      { id: 'i', type: 'init', modelUrl: 'm.onnx', modelSha256: 'sha' },
      { sessionFactory: factory, gpu: realAdapterGpu(), isolated: true, hardwareConcurrency: 8, now, createBatchBackend },
    );
    assert.ok(!('err' in init) && init.backend === 'webgpu', JSON.stringify(init));
    return { engine, failNext };
  };
  const req = (id: string, history: string[]): WorkerRequest => ({
    id,
    fen: fenOf(history),
    history: [...history],
    sims: 32,
    batch: 1,
  });

  const { engine, failNext } = await makeEngine();
  const h: string[] = [];
  for (let i = 0; i < 2; i++) {
    const reply = expectOk(await engine.handleFast(req(`g${i}`, h), engine.currentBatchEvaluator!));
    h.push(reply.san);
    h.push(opponentSan(h));
  }
  assert.ok(biasPlain(engine).length > 0);
  // A two-move history that does not extend game 1 (shorter histories always
  // reset): the retry sees the same history again, so only a reset taken
  // before the bias snapshot survives the restore.
  const game2 = [opponentSan([])];
  game2.push(opponentSan(game2));
  assert.notEqual(game2[0], h[0], 'precondition: game 2 does not extend game 1');
  failNext.on = true;
  const reply = expectOk(await engine.handleFast(req('game2', game2), engine.currentBatchEvaluator!));
  assert.equal(typeof reply.stats.fallback, 'string', 'precondition: the first attempt fell back');

  const fresh = await makeEngine();
  const freshReply = expectOk(await fresh.engine.handleFast(req('game2', game2), fresh.engine.currentBatchEvaluator!));
  assert.equal(reply.action, freshReply.action);
  assert.deepEqual(biasPlain(engine), biasPlain(fresh.engine), 'no game 1 entries survived the fallback retry');
});

test('a re-init to another model or backend drops the bias table; the same model and backend keep it', async () => {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const cases: Array<[string, Partial<WorkerInitRequest>, 'webgpu' | 'wasm', boolean]> = [
    ['same model and backend', {}, 'webgpu', true],
    ['another model', { modelSha256: 'sha-b' }, 'webgpu', false],
    ['another backend', { backend: 'wasm' }, 'wasm', false],
  ];
  const wrong: string[] = [];
  for (const [name, change, backend, keeps] of cases) {
    const { factory, now } = fakeProbeFactory();
    const env: WorkerInitEnv = {
      sessionFactory: factory,
      gpu: realAdapterGpu(),
      isolated: true,
      hardwareConcurrency: 8,
      now,
      createBatchBackend: async () => (states) => states.map((state) => leaf(state)),
    };
    const engine = quietEngine();
    const first = await engine.queueInit({ id: 'i1', type: 'init', modelUrl: 'm.onnx', modelSha256: 'sha-a' }, env);
    assert.ok(!('err' in first) && first.backend === 'webgpu', JSON.stringify(first));
    const h = await playGame(engine, engine.currentBatchEvaluator!, 2);
    const before = biasPlain(engine);
    assert.ok(before.length > 0, `${name}: precondition: a table`);
    const again = await engine.queueInit(
      { id: 'i2', type: 'init', modelUrl: 'm.onnx', modelSha256: 'sha-a', ...change },
      env,
    );
    assert.ok(!('err' in again) && again.backend === backend, `${name}: ${JSON.stringify(again)}`);
    const after = biasPlain(engine);
    if (keeps ? !isDeepStrictEqual(after, before) : after.length !== 0) {
      wrong.push(`${name}: ${before.length} -> ${after.length} entries`);
    }
    // The game goes on either way.
    expectOk(await engine.handleFast(request('next', h), engine.currentBatchEvaluator!));
  }
  assert.deepEqual(wrong, [], 're-inits that kept or dropped the table wrongly');
});
