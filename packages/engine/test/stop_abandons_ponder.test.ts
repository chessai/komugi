// `KomugiClient.stop()` with no play pending abandons the worker's pondering:
// after a reply the worker ponders, and a host that abandons the game calls
// `stop()`, which used to return at once and leave the session running until
// the next request or its time cap. The worker now gets a `ponderAbandon`
// message: it aborts the session, which ends within about one batch, and
// drops the ponder cache and the standing position. The worker, its model
// and the ponder settings are kept. Counted in evaluator calls, never wall
// time; the evaluator resolves through microtasks only, as single-threaded
// wasm does, so the session advances one batch per macrotask.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import type { ProbeSession, SessionFactory } from '../src/backend.ts';
import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import type { KomugiWorkerFactory, KomugiWorkerLike, PlayRequest } from '../src/client.ts';
import { KomugiClient } from '../src/client.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import type { WorkerInitEnv } from '../src/engine.ts';
import { WorkerEngine } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardToFen } from '../src/fen.ts';
import type { WorkerReply, WorkerRequest } from '../src/protocol.ts';
import { gameFromHistory } from '../src/root.ts';
import { sanRecords } from '../src/san.ts';
import { installWorkerHost } from '../src/worker_host.ts';

function isOk(reply: WorkerReply): reply is WorkerReply & { action: number; san: string; stats: Record<string, unknown> } {
  return !('err' in reply);
}

// Microtask-only, like wasm1t: rows computed synchronously, promise already
// resolved.
function countingEvaluator(): { evaluator: MlhBatchEvaluator; calls: () => number } {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  let calls = 0;
  return {
    evaluator: (states) => {
      calls += 1;
      return Promise.resolve(states.map((state) => leaf(state)));
    },
    calls: () => calls,
  };
}

function buildHistory(n: number): { history: string[]; fen: string } {
  const history: string[] = [];
  let board = gameFromHistory(history).board;
  for (let i = 0; i < n; i++) {
    const records = sanRecords(board);
    assert.ok(records.length > 0, `no legal move at ply ${i}`);
    history.push(records[0].san);
    board = gameFromHistory(history).board;
  }
  return { history, fen: boardToFen(board) };
}

const BASE = buildHistory(2);
// batch 1, as on single-threaded wasm; enough playouts that the reply's
// ponder session is many batches long.
const REQ1: WorkerRequest = { id: 1, fen: BASE.fen, history: BASE.history, sims: 96, batch: 1 };
const PLAY1: PlayRequest = { fen: BASE.fen, history: BASE.history, sims: 96, batch: 1 };
// A play of another game: no history, so it starts no ponder session.
const PLAY2: PlayRequest = { fen: BASE.fen, sims: 8, batch: 1 };

function standingAfter(engineSan: string): { fen: string; history: string[] } {
  const history = [...BASE.history, engineSan];
  return { fen: boardToFen(gameFromHistory(history).board), history };
}

function fakeInitEnv(evaluator: MlhBatchEvaluator): WorkerInitEnv {
  const probe = (): ProbeSession => ({ warmup: async () => undefined, run: async () => undefined });
  const factory: SessionFactory = {
    setNumThreads: () => undefined,
    createWebgpu: async () => probe(),
    createWasm: async () => probe(),
  };
  return { sessionFactory: factory, createBatchBackend: async () => evaluator };
}

// One macrotask, as a worker message is delivered: `setImmediate` when the
// test leaves it in place, else a fresh MessageChannel (the two yield paths
// of the ponder driver's own `nextMacrotask`).
function macrotask(fn: () => void): void {
  const immediate = (globalThis as { setImmediate?: (cb: () => void) => void }).setImmediate;
  if (immediate !== undefined) {
    immediate(fn);
    return;
  }
  const channel = new MessageChannel();
  channel.port1.onmessage = () => {
    channel.port1.close();
    channel.port2.close();
    fn();
  };
  channel.port2.postMessage(null);
}

function nextTurn(): Promise<void> {
  return new Promise((resolve) => macrotask(resolve));
}

async function withYieldPath(path: 'setImmediate' | 'MessageChannel', body: () => Promise<void>): Promise<void> {
  const g = globalThis as { setImmediate?: unknown };
  const saved = g.setImmediate;
  if (path === 'MessageChannel') g.setImmediate = undefined;
  try {
    await body();
  } finally {
    g.setImmediate = saved;
  }
}

// Evaluator calls REQ1's own search makes, and those of the full ponder
// session after it.
async function calibrate(): Promise<{ own: number; fullPonder: number }> {
  const plain = new WorkerEngine();
  plain.handlePonderSettings({ id: 's', type: 'ponderSettings', enabled: false });
  const a = countingEvaluator();
  assert.ok(isOk(await plain.handleFast(REQ1, a.evaluator)));
  const pondering = new WorkerEngine();
  const b = countingEvaluator();
  assert.ok(isOk(await pondering.handleFast(REQ1, b.evaluator)));
  await pondering.ponderingPromise();
  assert.equal(pondering.ponderCacheSize, 1, 'calibration: the ponder session runs to its end');
  const fullPonder = b.calls() - a.calls();
  assert.ok(fullPonder >= 20, `calibration: a full ponder session should be many batches long, got ${fullPonder}`);
  return { own: a.calls(), fullPonder };
}

// ---- the engine's handler ----------------------------------------------------

for (const path of ['setImmediate', 'MessageChannel'] as const) {
  test(`engine ponderAbandon (${path}): the running session ends within one batch; cache and standing position dropped`, async () => {
    await withYieldPath(path, async () => {
      const { fullPonder } = await calibrate();
      const engine = new WorkerEngine();
      engine.handlePonderSettings({ id: 's', type: 'ponderSettings', k: 2 });
      const counted = countingEvaluator();
      const reply1 = await engine.handleFast(REQ1, counted.evaluator);
      assert.ok(isOk(reply1), JSON.stringify(reply1));
      if (!isOk(reply1)) return;
      const atReply = counted.calls();

      // Delivered from a macrotask, as a worker message is.
      const abandoned = await new Promise<unknown>((resolve) => {
        macrotask(() => resolve({ at: counted.calls(), reply: engine.handlePonderAbandon({ id: 'a', type: 'ponderAbandon' }) }));
      });
      const { at, reply } = abandoned as { at: number; reply: unknown };
      assert.deepEqual(reply, { id: 'a', wasPondering: true });
      await engine.ponderingPromise();
      const after = counted.calls() - at;
      assert.ok(after <= 1, `${after} ponder batches ran after the abandon`);
      assert.ok(counted.calls() - atReply < fullPonder, 'setup: the abandon landed before the session ended');
      assert.equal(engine.ponderCacheSize, 0);

      // Nothing to resume, and a second abandon finds nothing running.
      const now = engine.handlePonderNow({ id: 'pn', type: 'ponderNow', ...standingAfter(reply1.san) });
      assert.deepEqual(now, { id: 'pn', started: false, reason: 'no_prior_reply' });
      assert.deepEqual(engine.handlePonderAbandon({ id: 'b', type: 'ponderAbandon' }), { id: 'b', wasPondering: false });
      // The settings are kept, and the engine still searches.
      assert.deepEqual(engine.handlePonderSettings({ id: 's2', type: 'ponderSettings' }), {
        id: 's2',
        enabled: true,
        k: 2,
        hidden: false,
        discharging: false,
      });
      const reply2 = await engine.handleFast({ id: 2, fen: BASE.fen, sims: 8, batch: 1 }, counted.evaluator);
      assert.ok(isOk(reply2), JSON.stringify(reply2));
    });
  });
}

test('engine ponderAbandon: after a session finished, its cached result is dropped (no ponder hit)', async () => {
  const engine = new WorkerEngine();
  const counted = countingEvaluator();
  const reply1 = await engine.handleFast(REQ1, counted.evaluator);
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 1, 'setup: the predicted reply is cached');
  const predicted = (reply1 as { predictedReply?: { san: string } }).predictedReply;
  assert.ok(predicted !== undefined);

  assert.deepEqual(engine.handlePonderAbandon({ id: 'a', type: 'ponderAbandon' }), { id: 'a', wasPondering: false });
  assert.equal(engine.ponderCacheSize, 0);
  const history = [...BASE.history, reply1.san, predicted!.san];
  const reply2 = await engine.handleFast(
    { id: 2, fen: boardToFen(gameFromHistory(history).board), history, sims: 96, batch: 1 },
    counted.evaluator,
  );
  assert.ok(isOk(reply2), JSON.stringify(reply2));
  assert.notEqual(reply2.stats.pondered, true, 'a result pondered for the abandoned game was played');
});

test('worker host: ponderAbandon goes to the engine; without an id it gets the unreadable-message reply', () => {
  const posted: unknown[] = [];
  const listeners: Array<(event: { data: unknown }) => void> = [];
  installWorkerHost(
    {
      addEventListener: (_type, listener) => {
        listeners.push(listener);
      },
      postMessage: (message) => {
        posted.push(message);
      },
    },
    { makeInitEnv: async () => fakeInitEnv(countingEvaluator().evaluator) },
  );
  for (const data of [{ id: 'a', type: 'ponderAbandon' }, { type: 'ponderAbandon' }]) {
    for (const listener of listeners) listener({ data });
  }
  assert.deepEqual(posted, [
    { id: 'a', wasPondering: false },
    { id: null, err: 'ponderAbandon message has no string or number id' },
  ]);
});

// ---- through KomugiClient and the real worker host, in process ---------------

interface InProcessWorkers {
  factory: KomugiWorkerFactory;
  spawned: () => number;
  terminated: () => number;
  // Every message the client posted, in order, across workers.
  posted: unknown[];
  // Posts a message to the newest worker as a custom host would, and
  // resolves with its reply.
  send: (message: { id: string }) => Promise<unknown>;
}

// `installWorkerHost` behind a `KomugiWorkerLike`, every message delivered
// one macrotask later in each direction, as a real worker's are. `intercept`
// lets a test answer a message type itself (an older worker).
function inProcessWorkers(
  evaluator: MlhBatchEvaluator,
  intercept?: (message: { id?: unknown; type?: unknown }, reply: (data: unknown) => void) => boolean,
): InProcessWorkers {
  let spawned = 0;
  let terminated = 0;
  const posted: unknown[] = [];
  let newest: { deliver: (message: unknown) => void; waiters: Map<unknown, (data: unknown) => void> } | null = null;
  const factory: KomugiWorkerFactory = (): KomugiWorkerLike => {
    spawned += 1;
    const clientListeners: Array<(event: { data: unknown }) => void> = [];
    const hostListeners: Array<(event: { data: unknown }) => void> = [];
    const waiters = new Map<unknown, (data: unknown) => void>();
    let alive = true;
    const toClient = (data: unknown): void => {
      macrotask(() => {
        if (!alive) return;
        const waiter = waiters.get((data as { id?: unknown }).id);
        if (waiter !== undefined) {
          waiters.delete((data as { id?: unknown }).id);
          waiter(data);
          return;
        }
        for (const listener of clientListeners) listener({ data });
      });
    };
    installWorkerHost(
      {
        addEventListener: (_type, listener) => {
          hostListeners.push(listener);
        },
        postMessage: toClient,
      },
      { makeInitEnv: async () => fakeInitEnv(evaluator) },
    );
    const deliver = (message: unknown): void => {
      macrotask(() => {
        if (!alive) return;
        if (intercept !== undefined && intercept(message as { id?: unknown; type?: unknown }, toClient)) return;
        for (const listener of hostListeners) listener({ data: message });
      });
    };
    newest = { deliver, waiters };
    return {
      postMessage(message: unknown): void {
        posted.push(message);
        deliver(message);
      },
      terminate(): void {
        alive = false;
        terminated += 1;
      },
      addEventListener(type: 'message' | 'error' | 'messageerror', listener: (event: { data: unknown } | unknown) => void): void {
        if (type === 'message') clientListeners.push(listener as (event: { data: unknown }) => void);
      },
    };
  };
  return {
    factory,
    spawned: () => spawned,
    terminated: () => terminated,
    posted,
    send: (message) =>
      new Promise((resolve) => {
        assert.ok(newest !== null, 'no worker spawned');
        newest.waiters.set(message.id, resolve);
        newest.deliver(message);
      }),
  };
}

function makeClient(workers: InProcessWorkers): InstanceType<typeof KomugiClient> {
  return new KomugiClient({
    createWorker: workers.factory,
    model: { url: 'model.onnx', sha256: 'aa' },
    ortAssets: { wasm: { mjs: 'ort.mjs', wasm: 'ort.wasm' } },
  });
}

function typesPosted(workers: InProcessWorkers): unknown[] {
  return workers.posted.map((message) => (message as { type?: unknown }).type ?? 'search');
}

for (const path of ['setImmediate', 'MessageChannel'] as const) {
  test(`client stop() with nothing pending (${path}): the reply's ponder session ends within about one batch; the worker is kept`, async () => {
    await withYieldPath(path, async () => {
      const { own, fullPonder } = await calibrate();
      const counted = countingEvaluator();
      const workers = inProcessWorkers(counted.evaluator);
      const client = makeClient(workers);
      try {
        const result1 = await client.play(PLAY1);
        assert.equal(result1.status, 'move', JSON.stringify(result1));
        if (result1.status !== 'move') return;
        assert.equal(client.state, 'ready');

        const atStop = counted.calls();
        client.stop();
        assert.equal(client.state, 'ready', 'stop() with nothing pending keeps the worker');
        // Let the session run out whatever it still would.
        for (let i = 0; i < 4 * fullPonder; i++) await nextTurn();
        const after = counted.calls() - atStop;
        assert.ok(after <= 2, `${after} ponder batches ran after stop() (the full session is ${fullPonder})`);
        assert.ok(atStop - own < fullPonder, 'setup: stop() came before the session ended');
        assert.equal(workers.terminated(), 0);

        // The abandoned position cannot be resumed.
        const now = await workers.send({ id: 'pn', type: 'ponderNow', ...standingAfter(result1.reply.san) } as { id: string });
        assert.deepEqual(now, { id: 'pn', started: false, reason: 'no_prior_reply' });

        // The next play gets a reply from the same worker, with no new init.
        const result2 = await client.play(PLAY2);
        assert.equal(result2.status, 'move', JSON.stringify(result2));
        assert.equal(workers.spawned(), 1);
        assert.deepEqual(
          typesPosted(workers).filter((type) => type === 'init' || type === 'ponderAbandon'),
          ['init', 'ponderAbandon'],
        );
      } finally {
        client.dispose();
      }
    });
  });
}

test('client stop(): while init is pending it posts nothing and the init carries on', async () => {
  const workers = inProcessWorkers(countingEvaluator().evaluator);
  const client = makeClient(workers);
  try {
    const init = client.init();
    assert.equal(client.state, 'starting');
    client.stop();
    const result = await init;
    assert.equal(result.status, 'ready', JSON.stringify(result));
    assert.deepEqual(typesPosted(workers), ['init']);
    assert.equal(workers.terminated(), 0);
  } finally {
    client.dispose();
  }
});

test('client stop(): during a sent search it still terminates the worker', async () => {
  const workers = inProcessWorkers(countingEvaluator().evaluator);
  const client = makeClient(workers);
  try {
    assert.equal((await client.init()).status, 'ready');
    const play = client.play(PLAY1);
    for (let i = 0; i < 1000 && client.state !== 'searching'; i++) await nextTurn();
    assert.equal(client.state, 'searching');
    client.stop();
    assert.deepEqual(await play, { status: 'stopped' });
    assert.equal(workers.terminated(), 1);
    assert.ok(!typesPosted(workers).includes('ponderAbandon'));
  } finally {
    client.dispose();
  }
});

test('client stop(): a worker that does not know ponderAbandon (0.1.2) answers an error the client ignores', async () => {
  let answered = 0;
  const workers = inProcessWorkers(countingEvaluator().evaluator, (message, reply) => {
    if (message.type !== 'ponderAbandon') return false;
    answered += 1;
    reply({ id: message.id, err: `unknown message type: ${String(message.type)}` });
    return true;
  });
  const client = makeClient(workers);
  try {
    assert.equal((await client.play(PLAY1)).status, 'move');
    client.stop();
    for (let i = 0; i < 20; i++) await nextTurn();
    assert.equal(answered, 1, 'the worker should have answered one ponderAbandon with its unknown-type error');
    assert.ok(typesPosted(workers).includes('ponderAbandon'));
    assert.equal(client.state, 'ready');
    assert.equal(client.lastFailure, null);
    assert.equal((await client.play(PLAY2)).status, 'move');
    assert.equal(workers.spawned(), 1);
  } finally {
    client.dispose();
  }
});

test('client stop(): a play stopped before it was sent, on a ready worker, also abandons the pondering', async () => {
  const counted = countingEvaluator();
  const workers = inProcessWorkers(counted.evaluator);
  const client = makeClient(workers);
  try {
    assert.equal((await client.play(PLAY1)).status, 'move');
    const next = client.play(PLAY2); // posted only once init() resolves, a microtask away
    client.stop();
    assert.deepEqual(await next, { status: 'stopped' });
    const atStop = counted.calls();
    for (let i = 0; i < 400; i++) await nextTurn();
    const after = counted.calls() - atStop;
    assert.ok(after <= 2, `${after} ponder batches ran after stop()`);
    assert.deepEqual(typesPosted(workers), ['init', 'search', 'ponderAbandon']);
    // The next play's search reaches the worker after the abandon.
    assert.equal((await client.play(PLAY2)).status, 'move');
    assert.deepEqual(typesPosted(workers), ['init', 'search', 'ponderAbandon', 'search']);
    assert.equal(workers.terminated(), 0);
  } finally {
    client.dispose();
  }
});

// stop() with nothing pending drops the pondered result too: a game that
// continues after it gets no ponder hit on its next move.
for (const withStop of [false, true]) {
  test(`client stop(): ${withStop ? 'between' : 'without stop() between'} two moves of one game, the predicted reply is ${withStop ? 'not ' : ''}a ponder hit`, async () => {
    const counted = countingEvaluator();
    const workers = inProcessWorkers(counted.evaluator);
    const client = makeClient(workers);
    try {
      const result1 = await client.play(PLAY1);
      assert.equal(result1.status, 'move', JSON.stringify(result1));
      if (result1.status !== 'move') return;
      for (let i = 0; i < 400; i++) await nextTurn(); // the session runs to its end
      if (withStop) client.stop();
      const predicted = (result1.reply as { predictedReply?: { san: string } }).predictedReply;
      assert.ok(predicted !== undefined);
      const history = [...BASE.history, result1.reply.san, predicted!.san];
      const result2 = await client.play({ fen: boardToFen(gameFromHistory(history).board), history, sims: 96, batch: 1 });
      assert.equal(result2.status, 'move', JSON.stringify(result2));
      if (result2.status !== 'move') return;
      assert.equal(result2.reply.stats.pondered === true, !withStop);
    } finally {
      client.dispose();
    }
  });
}

test('client stop(): a setPonder() reply still pending resolves as usual', async () => {
  const workers = inProcessWorkers(countingEvaluator().evaluator);
  const client = makeClient(workers);
  try {
    assert.equal((await client.play(PLAY1)).status, 'move');
    const settings = client.setPonder({ k: 2 });
    client.stop();
    assert.deepEqual(await settings, { enabled: true, k: 2, hidden: false, discharging: false });
    assert.equal(client.state, 'ready');
    assert.deepEqual(typesPosted(workers), ['init', 'search', 'ponderSettings', 'ponderAbandon']);
  } finally {
    client.dispose();
  }
});
