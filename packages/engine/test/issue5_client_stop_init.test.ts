// Issue #5 (client and loader): `stop()` before a play's search has been
// posted settles only that play as stopped. A pending init (play() waiting
// on it, or a host's warm-up init()) keeps running on its worker, and the
// next play reuses that worker. stop() during a posted search still
// terminates the worker. A hand-driven fake worker: no real thread.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ADVANCED_POSITION } from '../src/constants.ts';
import type { KomugiClientOptions, KomugiWorkerFactory, PlayRequest } from '../src/client.ts';

const { KomugiClient } = await import('../src/client.ts');

const REQUEST: PlayRequest = { fen: ADVANCED_POSITION, sims: 4, batch: 1 };

interface DrivenWorkers {
  factory: KomugiWorkerFactory;
  posted: () => Record<string, unknown>[];
  deliver: (data: unknown) => void;
  spawned: () => number;
  terminated: () => number;
}

// Every spawn shares one posted log; deliver() goes to the latest spawn.
function drivenWorkers(): DrivenWorkers {
  let messageListener: ((event: { data: unknown }) => void) | null = null;
  const postedMessages: Record<string, unknown>[] = [];
  let spawnCount = 0;
  let terminateCount = 0;
  const factory: KomugiWorkerFactory = () => {
    spawnCount += 1;
    return {
      postMessage(message: unknown): void {
        postedMessages.push(message as Record<string, unknown>);
      },
      terminate(): void {
        terminateCount += 1;
      },
      addEventListener(type: 'message' | 'error' | 'messageerror', listener: (event: { data: unknown } | unknown) => void): void {
        if (type === 'message') messageListener = listener as (event: { data: unknown }) => void;
      },
    };
  };
  return {
    factory,
    posted: () => postedMessages,
    deliver: (data: unknown) => messageListener?.({ data }),
    spawned: () => spawnCount,
    terminated: () => terminateCount,
  };
}

function makeClient(factory: KomugiWorkerFactory, extra: Partial<KomugiClientOptions> = {}): InstanceType<typeof KomugiClient> {
  return new KomugiClient({
    createWorker: factory,
    model: { url: 'model.onnx', sha256: 'sha-a' },
    ortAssets: { wasm: { mjs: 'ort.mjs', wasm: 'ort.wasm' } },
    ...extra,
  });
}

function inits(posted: Record<string, unknown>[]): Record<string, unknown>[] {
  return posted.filter((m) => m.type === 'init');
}

function searches(posted: Record<string, unknown>[]): Record<string, unknown>[] {
  return posted.filter((m) => 'fen' in m);
}

function initReply(posted: Record<string, unknown>[]): Record<string, unknown> {
  const all = inits(posted);
  const init = all[all.length - 1];
  if (init === undefined) throw new Error('no init message posted yet');
  return { id: init.id, backend: 'wasm', threads: 1, batch: 1, probeRecord: {} };
}

function moveReply(id: unknown): Record<string, unknown> {
  return { id, san: 'P-5e', action: 0, stamp: 'match', stats: {}, descriptor: {} };
}

// settleInit's resolve() runs play()'s `.then()` (postSearch) as a microtask.
async function tick(): Promise<void> {
  for (let i = 0; i < 4; i += 1) await new Promise((resolve) => queueMicrotask(resolve));
}

// Finishes the pending init, then plays one move on the same worker.
async function initThenPlayOneMove(client: InstanceType<typeof KomugiClient>, w: DrivenWorkers): Promise<void> {
  w.deliver(initReply(w.posted()));
  await tick();
  assert.equal(client.state, 'ready');
  const next = client.play(REQUEST);
  await tick();
  const posted = searches(w.posted());
  assert.equal(posted.length, 1, 'only the following play posts a search');
  w.deliver(moveReply(posted[0].id));
  const result = await next;
  assert.equal(result.status, 'move', `expected a move, got ${JSON.stringify(result)}`);
}

test('stop() while play() waits for init: play stopped, init and worker kept, next play reuses them', async () => {
  const w = drivenWorkers();
  const client = makeClient(w.factory);
  try {
    const first = client.play(REQUEST);
    const init = client.init(); // the same pending init the play waits on
    assert.equal(w.spawned(), 1);
    assert.equal(client.state, 'starting');

    client.stop();
    assert.deepEqual(await first, { status: 'stopped' });
    assert.equal(w.terminated(), 0, 'stop() before the search is posted must not terminate the worker');
    assert.equal(client.state, 'starting', 'the init is still running');
    assert.equal(client.lastFailure, null);

    await initThenPlayOneMove(client, w);
    const initResult = await init;
    assert.equal(initResult.status, 'ready', `init must not be failed by stop(), got ${JSON.stringify(initResult)}`);
    assert.equal(w.spawned(), 1, 'no second worker');
    assert.equal(inits(w.posted()).length, 1, 'no second init');
    assert.equal(w.terminated(), 0);
  } finally {
    client.dispose();
  }
});

test('stop() during a warm-up init() with no play: init keeps running', async () => {
  const w = drivenWorkers();
  const client = makeClient(w.factory);
  try {
    const init = client.init();
    client.stop();
    assert.equal(w.terminated(), 0, 'stop() with no play must not terminate a warming-up worker');
    assert.equal(client.state, 'starting');

    await initThenPlayOneMove(client, w);
    const initResult = await init;
    assert.equal(initResult.status, 'ready', `init must not be failed by stop(), got ${JSON.stringify(initResult)}`);
    assert.equal(w.spawned(), 1, 'no second worker');
    assert.equal(inits(w.posted()).length, 1, 'no second init');
  } finally {
    client.dispose();
  }
});

test('stop() after init succeeded but before the search was posted keeps the ready worker', async () => {
  const w = drivenWorkers();
  const client = makeClient(w.factory);
  try {
    const first = client.play(REQUEST);
    w.deliver(initReply(w.posted())); // init settles; postSearch is still a queued microtask
    client.stop();
    assert.deepEqual(await first, { status: 'stopped' });
    await tick();
    assert.equal(searches(w.posted()).length, 0, 'the stopped play never posts its search');
    assert.equal(w.terminated(), 0);
    assert.equal(client.state, 'ready');

    const next = client.play(REQUEST);
    await tick();
    const posted = searches(w.posted());
    assert.equal(posted.length, 1);
    w.deliver(moveReply(posted[0].id));
    assert.equal((await next).status, 'move');
    assert.equal(w.spawned(), 1);
  } finally {
    client.dispose();
  }
});

test('stop() while analyze() waits for init: stopped, init and worker kept', async () => {
  const w = drivenWorkers();
  const client = makeClient(w.factory);
  try {
    const analysis = client.analyze({ fen: ADVANCED_POSITION });
    client.stop();
    assert.deepEqual(await analysis, { status: 'stopped' });
    assert.equal(w.terminated(), 0);

    await initThenPlayOneMove(client, w);
    assert.equal(w.spawned(), 1);
    assert.equal(inits(w.posted()).length, 1);
  } finally {
    client.dispose();
  }
});

test('stop() during a posted search still terminates the worker; the next play restarts it', async () => {
  const w = drivenWorkers();
  const client = makeClient(w.factory);
  try {
    const first = client.play(REQUEST);
    w.deliver(initReply(w.posted()));
    await tick();
    assert.equal(client.state, 'searching');
    client.stop();
    assert.deepEqual(await first, { status: 'stopped' });
    assert.equal(w.terminated(), 1);
    assert.equal(client.state, 'idle');

    const next = client.play(REQUEST);
    assert.equal(w.spawned(), 2, 'the next play starts a fresh worker');
    w.deliver(initReply(w.posted()));
    await tick();
    const posted = searches(w.posted());
    assert.equal(posted.length, 2);
    w.deliver(moveReply(posted[1].id));
    assert.equal((await next).status, 'move');
  } finally {
    client.dispose();
  }
});
