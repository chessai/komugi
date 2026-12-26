// Issue #5 (Search), with the ponderAbandon message: `KomugiClient.stop()`
// with nothing pending sends `ponderAbandon`, which means the host abandoned
// the game. Besides the ponder state it now drops the bias table and the
// recorded game, as a new game does, so the next game starts exactly as on a
// fresh worker whatever its first history. A search already queued or
// running when the abandon arrives keeps its table: the clear waits for it.
// Fake evaluator throughout; no wall-clock timing.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { decodeAction } from '../src/actions.ts';
import type { ProbeSession, SessionFactory } from '../src/backend.ts';
import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import { KomugiClient } from '../src/client.ts';
import type { KomugiWorkerFactory, KomugiWorkerLike, PlayResult } from '../src/client.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import type { WorkerInitEnv } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardToFen } from '../src/fen.ts';
import type { WorkerReply, WorkerRequest } from '../src/protocol.ts';
import { gameFromHistory } from '../src/root.ts';
import { buildSan } from '../src/san.ts';
import { installWorkerHost } from '../src/worker_host.ts';

const SIMS = 24;
const BATCH = 4;

type OkReply = WorkerReply & { action: number; san: string; stats: Record<string, unknown> };

function expectOk(reply: WorkerReply): OkReply {
  assert.ok(!('err' in reply), JSON.stringify(reply));
  return reply as OkReply;
}

function zeroMs(reply: unknown): unknown {
  const r = reply as { stats: Record<string, unknown> };
  return { ...r, stats: { ...r.stats, ms: 0 } };
}

function fenOf(history: string[]): string {
  return boardToFen(gameFromHistory(history).board);
}

function request(id: string, history: string[]): WorkerRequest {
  return { id, fen: fenOf(history), history: [...history], sims: SIMS, batch: BATCH };
}

// The opponent's reply: the highest-id legal action (not the predicted one).
function opponentSan(history: string[]): string {
  const game = gameFromHistory(history);
  const mask = game.validMoves();
  for (let id = mask.length - 1; id >= 0; id--) {
    if (mask[id]) return buildSan(game.board, decodeAction(game.board, id).struct);
  }
  throw new Error('no legal move');
}

function fake(): MlhBatchEvaluator {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  return (states) => states.map((state) => leaf(state));
}

function macrotask(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

// ---- the engine ----------------------------------------------------------------

// Records the table size at the next evaluator call once armed: the root
// evaluation, before the search writes anything.
function probe(engine: () => WorkerEngine): { evaluator: MlhBatchEvaluator; arm: () => void; seen: () => number } {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  let armed = false;
  let seen = -1;
  return {
    evaluator: (states) => {
      if (armed) {
        armed = false;
        seen = engine().tree?.bias.size ?? 0;
      }
      return states.map((state) => leaf(state));
    },
    arm: () => {
      armed = true;
      seen = -1;
    },
    seen: () => seen,
  };
}

// Game 1's requests, then the request after the abandon, for each case. The
// last two are not new games by their history alone.
function cases(): Array<[string, string[][], string[]]> {
  const x = opponentSan([]);
  return [
    ['[] then [x]', [[]], [x]],
    ['[a] then [a]', [[x]], [x]],
    ['[a, b] then [a, b]', [[x, opponentSan([x])]], [x, opponentSan([x])]],
  ];
}

test('engine: after ponderAbandon the next request starts from an empty table and replies as a fresh engine', async () => {
  const wrong: string[] = [];
  for (const [name, game1, next] of cases()) {
    const engine = new WorkerEngine();
    const p = probe(() => engine);
    for (const h of game1) expectOk(await engine.handleFast(request('g1', h), p.evaluator));
    await engine.ponderingPromise();
    assert.ok(engine.tree!.bias.size > 0, `${name}: precondition: a table`);
    engine.handlePonderAbandon({ id: 'a', type: 'ponderAbandon' });
    p.arm();
    const reply = expectOk(await engine.handleFast(request('g2', next), p.evaluator));
    const fresh = expectOk(await new WorkerEngine().handleFast(request('g2', next), fake()));
    if (p.seen() !== 0) wrong.push(`${name}: started from ${p.seen()} entries`);
    if (JSON.stringify(zeroMs(reply)) !== JSON.stringify(zeroMs(fresh))) wrong.push(`${name}: reply differs from a fresh engine`);
  }
  assert.deepEqual(wrong, [], 'requests after an abandon that did not start as on a fresh engine');
});

test('engine: an abandon between the moves of a game it continues also clears the table; the next move still answers', async () => {
  const engine = new WorkerEngine();
  const p = probe(() => engine);
  const r0 = expectOk(await engine.handleFast(request('m0', []), p.evaluator));
  const h = [r0.san, opponentSan([r0.san])];
  const r1 = expectOk(await engine.handleFast(request('m1', h), p.evaluator));
  await engine.ponderingPromise();
  h.push(r1.san, opponentSan([...h, r1.san]));
  engine.handlePonderAbandon({ id: 'a', type: 'ponderAbandon' });
  p.arm();
  const reply = expectOk(await engine.handleFast(request('m2', h), p.evaluator));
  assert.equal(p.seen(), 0, 'table size at the start of the next move');
  const fresh = expectOk(await new WorkerEngine().handleFast(request('m2', h), fake()));
  assert.deepEqual(zeroMs(reply), zeroMs(fresh));
});

// An evaluator whose next call can be held until released, and which can
// record the engine's table size at its next call.
interface Gated {
  evaluator: MlhBatchEvaluator;
  hold: () => void;
  release: () => void;
  held: () => boolean;
  probeNext: () => void;
  probed: () => number;
}

function gated(engine: () => WorkerEngine): Gated {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  let holding = false;
  let waiting: (() => void) | null = null;
  let probing = false;
  let probed = -1;
  return {
    evaluator: async (states) => {
      if (probing) {
        probing = false;
        probed = engine().tree!.bias.size;
      }
      if (holding) {
        holding = false;
        await new Promise<void>((resolve) => {
          waiting = resolve;
        });
      }
      return states.map((state) => leaf(state));
    },
    hold: () => {
      holding = true;
    },
    release: () => {
      const w = waiting;
      waiting = null;
      w?.();
    },
    held: () => waiting !== null,
    probeNext: () => {
      probing = true;
      probed = -1;
    },
    probed: () => probed,
  };
}

async function until(condition: () => boolean): Promise<void> {
  for (let i = 0; i < 10_000 && !condition(); i++) await macrotask();
  assert.ok(condition(), 'condition never held');
}

// Game 1 up to a request at `h` (two plies), whose table the next request
// repeats: the same position again, a continuation, so the table shows in
// its reply.
async function setUp(engine: WorkerEngine, g: Gated): Promise<string[]> {
  const r0 = expectOk(await engine.handleFast(request('m0', []), g.evaluator));
  await engine.ponderingPromise();
  const h = [r0.san, opponentSan([r0.san])];
  expectOk(await engine.handleFast(request('m1', h), g.evaluator));
  return h;
}

test('engine: a search running when the abandon arrives keeps its table; the clear comes after its reply', async () => {
  const run = async (abandon: boolean): Promise<{ reply: unknown; before: number; seen: number; after: number; cache: number }> => {
    const engine = new WorkerEngine();
    const g = gated(() => engine);
    const h = await setUp(engine, g);
    await engine.ponderingPromise();
    const before = engine.tree!.bias.size;
    // Held on its root evaluation, before any playout. The engine must not
    // remember the root's answer, or it would not ask.
    g.hold();
    const pending = engine.handleFast({ ...request('m2', h), answerMemory: false }, g.evaluator);
    await until(g.held);
    if (abandon) engine.handlePonderAbandon({ id: 'a', type: 'ponderAbandon' });
    // The first playout's evaluation comes before any write of this search.
    g.probeNext();
    g.release();
    const reply = expectOk(await pending);
    await macrotask();
    await engine.ponderingPromise();
    return { reply: zeroMs(reply), before, seen: g.probed(), after: engine.tree!.bias.size, cache: engine.ponderCacheSize };
  };
  const control = await run(false);
  const abandoned = await run(true);
  assert.equal(abandoned.seen, abandoned.before, 'the running search kept the table it started from');
  assert.deepEqual(abandoned.reply, control.reply);
  assert.ok(control.after > 0);
  assert.equal(abandoned.after, 0, 'the table was cleared once the search had replied');
  assert.equal(abandoned.cache, 0, 'and the pondering its reply started was dropped');
});

test('engine: a search waiting in runFast for a ponder batch keeps the table it is about to search from', async () => {
  const run = async (abandon: boolean): Promise<{ reply: unknown; before: number; seen: number }> => {
    const engine = new WorkerEngine();
    const g = gated(() => engine);
    const h = await setUp(engine, g);
    const before = engine.tree!.bias.size;
    // Hold the last reply's ponder session on its next batch.
    g.hold();
    await until(g.held);
    // Queued behind that batch: runFast waits for the ponder task first.
    const pending = engine.handleFast(request('m2', h), g.evaluator);
    await macrotask();
    if (abandon) engine.handlePonderAbandon({ id: 'a', type: 'ponderAbandon' });
    // The aborted session stops after the held batch, so the next call is
    // the search's root evaluation.
    g.probeNext();
    g.release();
    const reply = expectOk(await pending);
    return { reply: zeroMs(reply), before, seen: g.probed() };
  };
  const control = await run(false);
  const abandoned = await run(true);
  assert.equal(abandoned.seen, abandoned.before, 'the search started from the table it had when the abandon arrived');
  assert.deepEqual(abandoned.reply, control.reply);
});

// ---- through KomugiClient and the worker host, in process ----------------------

function fakeInitEnv(evaluator: MlhBatchEvaluator): WorkerInitEnv {
  const session = (): ProbeSession => ({ warmup: async () => undefined, run: async () => undefined });
  const factory: SessionFactory = {
    setNumThreads: () => undefined,
    createWebgpu: async () => session(),
    createWasm: async () => session(),
  };
  return { sessionFactory: factory, createBatchBackend: async () => evaluator };
}

// `installWorkerHost` behind a `KomugiWorkerLike`, each message delivered one
// macrotask later, as a real worker's are.
function inProcess(): KomugiWorkerFactory {
  return (): KomugiWorkerLike => {
    const toClient: Array<(event: { data: unknown }) => void> = [];
    const toHost: Array<(event: { data: unknown }) => void> = [];
    let alive = true;
    installWorkerHost(
      {
        addEventListener: (_type, listener) => {
          toHost.push(listener);
        },
        postMessage: (data) => {
          setImmediate(() => {
            if (alive) for (const listener of toClient) listener({ data });
          });
        },
      },
      { makeInitEnv: async () => fakeInitEnv(fake()) },
    );
    return {
      postMessage(message: unknown): void {
        setImmediate(() => {
          if (alive) for (const listener of toHost) listener({ data: message });
        });
      },
      terminate(): void {
        alive = false;
      },
      addEventListener(type: string, listener: (event: { data: unknown }) => void): void {
        if (type === 'message') toClient.push(listener);
      },
    } as KomugiWorkerLike;
  };
}

function client(): InstanceType<typeof KomugiClient> {
  return new KomugiClient({
    createWorker: inProcess(),
    model: { url: 'model.onnx', sha256: 'aa' },
    ortAssets: { wasm: { mjs: 'ort.mjs', wasm: 'ort.wasm' } },
  });
}

async function play(
  c: InstanceType<typeof KomugiClient>,
  history: string[],
  sims = SIMS,
): Promise<{ san: string; predicted: string | undefined; reply: unknown }> {
  const result: PlayResult = await c.play({ fen: fenOf(history), history: [...history], sims, batch: BATCH });
  assert.equal(result.status, 'move', JSON.stringify(result));
  if (result.status !== 'move') throw new Error('unreachable');
  const predicted = (result.reply as { predictedReply?: { san: string } }).predictedReply?.san;
  // The client numbers its messages, so the id differs between clients.
  return { san: result.reply.san, predicted, reply: { ...(zeroMs(result.reply) as object), id: null } };
}

async function freshWorkerReply(history: string[], sims = SIMS): Promise<unknown> {
  const c = client();
  try {
    return (await play(c, history, sims)).reply;
  } finally {
    c.dispose();
  }
}

test('client: after a reply, stop(), then a new game replies exactly as a fresh worker', async () => {
  const wrong: string[] = [];
  for (const [name, game1, next] of cases()) {
    const c = client();
    try {
      for (const h of game1) await play(c, h);
      c.stop();
      const after = (await play(c, next)).reply;
      if (JSON.stringify(after) !== JSON.stringify(await freshWorkerReply(next))) wrong.push(name);
    } finally {
      c.dispose();
    }
  }
  assert.deepEqual(wrong, [], 'new games after stop() that did not reply as a fresh worker');
});

test('client: stop() between the moves of a game it continues clears the table too; the next move still answers', async () => {
  const c = client();
  try {
    const h: string[] = [];
    for (let i = 0; i < 4; i++) {
      const m = await play(c, h);
      // The predicted reply: the next search lands where the last one looked
      // deepest, so a carried table shows in the reply. stop() drops the
      // pondered result, so the move after it is not a ponder hit.
      assert.ok(m.predicted !== undefined);
      h.push(m.san, i === 3 ? m.predicted! : opponentSan([...h, m.san]));
    }
    c.stop();
    const next = await play(c, h);
    assert.deepEqual(next.reply, await freshWorkerReply(h));
  } finally {
    c.dispose();
  }
});
