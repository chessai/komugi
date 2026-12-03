// Issue #5 (client and loader): the README promises that a request to the
// worker never vanishes, yet the worker host silently dropped an engine
// message without a string or number `id`, and had no `messageerror`
// listener, so an init whose `modelBytes` could not be deserialized was
// lost and KomugiClient waited out its whole init timeout. The worker now
// answers a `messageerror` with `{ id: null, err, reason: 'messageerror' }`
// and a message with an engine `type` but no usable id with an untagged
// `{ id: null, err }` (protocol.ts's WorkerUnreadableReply). Any other
// message, including a host's own `{ fen }` or `{ id }` objects, goes only
// to a host's own listeners. The client acts only on the tagged reply, and
// only while an init is pending (the one message it sends with a transfer
// that can fail to deserialize); it ignores every other `{ id: null }`.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ACTION_SIZE, ADVANCED_POSITION } from '../src/constants.ts';
import type { KomugiClientOptions, KomugiWorkerFactory, KomugiWorkerLike, InitResult, PlayResult } from '../src/client.ts';
import type { ProbeSession, SessionFactory } from '../src/backend.ts';
import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import type { WorkerInitEnv } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import type { WorkerHostOptions } from '../src/worker_host.ts';

const { KomugiClient } = await import('../src/client.ts');
const { installWorkerHost } = await import('../src/worker_host.ts');

// ---------------------------------------------------------------------------
// Worker side.

type Listener = (event: { data: unknown; type?: string }) => void;

// A worker scope that routes by event type, as a real worker global does.
function routingScope(): { scope: Parameters<typeof installWorkerHost>[0]; posted: unknown[]; send: (data: unknown) => void; messageError: () => void; listenerTypes: string[] } {
  const listeners = new Map<string, Listener[]>();
  const posted: unknown[] = [];
  const listenerTypes: string[] = [];
  const scope = {
    addEventListener(type: string, listener: Listener): void {
      listenerTypes.push(type);
      const list = listeners.get(type) ?? [];
      list.push(listener);
      listeners.set(type, list);
    },
    postMessage(reply: unknown): void {
      posted.push(reply);
    },
  } as Parameters<typeof installWorkerHost>[0];
  const dispatch = (type: string, data: unknown): void => {
    for (const listener of listeners.get(type) ?? []) listener({ type, data });
  };
  return { scope, posted, send: (data) => dispatch('message', data), messageError: () => dispatch('messageerror', null), listenerTypes };
}

// The shape most test scopes use: every listener gets every message, with
// no `type` on the event.
function typeBlindScope(): { scope: Parameters<typeof installWorkerHost>[0]; posted: unknown[]; send: (data: unknown) => void } {
  const listeners: Listener[] = [];
  const posted: unknown[] = [];
  const scope = {
    addEventListener(_type: string, listener: Listener): void {
      listeners.push(listener);
    },
    postMessage(reply: unknown): void {
      posted.push(reply);
    },
  } as Parameters<typeof installWorkerHost>[0];
  return { scope, posted, send: (data) => listeners.forEach((listener) => listener({ data })) };
}

function fakeProbeSession(): ProbeSession {
  return { warmup: async () => undefined, run: async () => undefined };
}

function fakeSessionFactory(): SessionFactory {
  return { setNumThreads: () => undefined, createWebgpu: async () => fakeProbeSession(), createWasm: async () => fakeProbeSession() };
}

function fakeEvaluator(): MlhBatchEvaluator {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  return (states) => states.map((state) => leaf(state));
}

const HOST_OPTIONS: WorkerHostOptions = {
  makeInitEnv: async (): Promise<WorkerInitEnv> => ({ sessionFactory: fakeSessionFactory(), createBatchBackend: async () => fakeEvaluator() }),
};

async function flushUntil(predicate: () => boolean, maxTicks = 10_000): Promise<void> {
  for (let i = 0; i < maxTicks; i += 1) {
    if (predicate()) return;
    await Promise.resolve();
  }
}

function isUnreadableReply(value: unknown): value is { id: null; err: string } {
  return typeof value === 'object' && value !== null && (value as { id?: unknown }).id === null && typeof (value as { err?: unknown }).err === 'string';
}

test('worker: a message with an engine type but no string or number id gets an untagged { id: null, err } reply', () => {
  const messages: unknown[] = [
    { type: 'init', modelUrl: 'model.onnx', modelSha256: 'sha-a' },
    { id: { nested: 1 }, type: 'stop', target: 's1' },
    { id: undefined, type: 'ponderSettings', enabled: false },
    { type: 'ponderNow', fen: ADVANCED_POSITION },
  ];
  for (const message of messages) {
    const { scope, posted, send } = routingScope();
    installWorkerHost(scope, HOST_OPTIONS);
    send(message);
    assert.equal(posted.length, 1, `${JSON.stringify(message)}: expected one reply, got ${JSON.stringify(posted)}`);
    assert.ok(isUnreadableReply(posted[0]), `${JSON.stringify(message)}: expected { id: null, err }, got ${JSON.stringify(posted[0])}`);
    assert.match((posted[0] as { err: string }).err, /no string or number id/);
    assert.ok(!('reason' in (posted[0] as object)), `${JSON.stringify(message)}: only a messageerror reply is tagged`);
  }
});

test('worker: a messageerror gets an { id: null, err, reason: "messageerror" } reply', () => {
  const { scope, posted, messageError, listenerTypes } = routingScope();
  installWorkerHost(scope, HOST_OPTIONS);
  assert.deepEqual(listenerTypes, ['message', 'messageerror']);
  messageError();
  assert.equal(posted.length, 1, `expected one reply, got ${JSON.stringify(posted)}`);
  assert.ok(isUnreadableReply(posted[0]), `expected { id: null, err }, got ${JSON.stringify(posted[0])}`);
  assert.match((posted[0] as { err: string }).err, /could not be deserialized/);
  assert.equal((posted[0] as { reason?: unknown }).reason, 'messageerror');
});

test("worker: a message without an engine type and without a usable id is left to the host's own listeners", () => {
  const { scope, posted, send } = routingScope();
  installWorkerHost(scope, HOST_OPTIONS);
  const hostMessages: unknown[] = [
    'ping',
    null,
    42,
    [1, 2],
    { kind: 'host-own' },
    { type: 'host-own', payload: 1 },
    { kind: 'legal', fen: ADVANCED_POSITION },
    { fen: ADVANCED_POSITION, sims: 4 },
    { id: { nested: 1 }, kind: 'host-own' },
    { id: true, fen: ADVANCED_POSITION, sims: 4 },
  ];
  for (const message of hostMessages) send(message);
  assert.deepEqual(posted, []);
});

test('worker: a scope that hands every listener every message gets no spurious error reply', async () => {
  const { scope, posted, send } = typeBlindScope();
  installWorkerHost(scope, HOST_OPTIONS);
  send({ id: 'i1', type: 'init', modelUrl: 'model.onnx', modelSha256: 'sha-a' });
  send({ id: 's1', fen: ADVANCED_POSITION, sims: 4, batch: 1 });
  await flushUntil(() => posted.length >= 2);
  await flushUntil(() => posted.length > 2, 200);
  assert.deepEqual(
    posted.map((reply) => (reply as { id: unknown }).id),
    ['i1', 's1'],
    `expected only the init and search replies, got ${JSON.stringify(posted)}`,
  );
  assert.ok(!('err' in (posted[1] as object)), `search should succeed, got ${JSON.stringify(posted[1])}`);
});

// ---------------------------------------------------------------------------
// Client side: a hand-driven fake worker.

interface DrivenWorkers {
  factory: KomugiWorkerFactory;
  posted: Record<string, unknown>[];
  deliver: (data: unknown) => void;
  spawned: () => number;
  terminated: () => number;
}

function drivenWorkers(): DrivenWorkers {
  let messageListener: ((event: { data: unknown }) => void) | null = null;
  const posted: Record<string, unknown>[] = [];
  let spawned = 0;
  let terminated = 0;
  const factory: KomugiWorkerFactory = () => {
    spawned += 1;
    return {
      postMessage(message: unknown): void {
        posted.push(message as Record<string, unknown>);
      },
      terminate(): void {
        terminated += 1;
      },
      addEventListener(type: 'message' | 'error' | 'messageerror', listener: (event: { data: unknown } | unknown) => void): void {
        if (type === 'message') messageListener = listener as (event: { data: unknown }) => void;
      },
    };
  };
  return { factory, posted, deliver: (data) => messageListener?.({ data }), spawned: () => spawned, terminated: () => terminated };
}

function makeClient(factory: KomugiWorkerFactory, extra: Partial<KomugiClientOptions> = {}): InstanceType<typeof KomugiClient> {
  return new KomugiClient({ createWorker: factory, model: { url: 'model.onnx', sha256: 'sha-a' }, ortAssets: { wasm: { mjs: 'ort.mjs', wasm: 'ort.wasm' } }, ...extra });
}

function lastInitReply(posted: Record<string, unknown>[]): Record<string, unknown> {
  const init = posted.filter((m) => m.type === 'init').at(-1);
  if (init === undefined) throw new Error('no init posted');
  return { id: init.id, backend: 'wasm', threads: 1, batch: 1, probeRecord: {} };
}

async function tick(): Promise<void> {
  for (let i = 0; i < 8; i += 1) await new Promise((resolve) => queueMicrotask(resolve));
}

// Records a promise's result as soon as it settles, so a test can check
// that it settled within a few microtasks instead of waiting on a timer.
function track<T>(promise: Promise<T>): { result: () => T | undefined } {
  let result: T | undefined;
  void promise.then((value) => {
    result = value;
  });
  return { result: () => result };
}

const UNREADABLE = { id: null, err: 'a message to the worker could not be deserialized (messageerror)', reason: 'messageerror' };
const UNTAGGED = { id: null, err: 'init message has no string or number id' };

function moveReply(id: unknown): Record<string, unknown> {
  return { id, san: 'P-5e', action: 0, stamp: 'match', stats: {}, descriptor: {} };
}

test('client: a messageerror reply fails a pending init at once, not at the init timeout', async () => {
  const w = drivenWorkers();
  const client = makeClient(w.factory);
  try {
    const init = track<InitResult>(client.init());
    w.deliver(UNREADABLE);
    await tick();
    const result = init.result();
    assert.ok(result !== undefined, 'init still pending: the client is waiting for its timer');
    assert.equal(result.status, 'failed');
    assert.ok(result.status === 'failed');
    assert.equal(result.failure.code, 'worker-crash');
    assert.equal(result.failure.stage, 'init');
    assert.match(result.failure.message, /messageerror/);
    assert.equal(w.terminated(), 1, 'the worker is terminated');
    assert.equal(client.state, 'failed');
  } finally {
    client.dispose();
  }
});

test('client: a play waiting on init fails at once when the init is lost', async () => {
  const w = drivenWorkers();
  const client = makeClient(w.factory);
  try {
    const play = track<PlayResult>(client.play({ fen: ADVANCED_POSITION, sims: 4 }));
    w.deliver(UNREADABLE);
    await tick();
    const result = play.result();
    assert.ok(result !== undefined, 'play still pending: the client is waiting for its init timer');
    assert.equal(result.status, 'failed');
    assert.ok(result.status === 'failed');
    assert.equal(result.failure.code, 'worker-crash');
    assert.equal(result.failure.stage, 'init');
  } finally {
    client.dispose();
  }
});

test('client: an untagged { id: null } reply during a pending init is ignored', async () => {
  const w = drivenWorkers();
  const client = makeClient(w.factory);
  try {
    const init = track<InitResult>(client.init());
    w.deliver(UNTAGGED);
    await tick();
    assert.equal(init.result(), undefined, 'the init must still be pending');
    assert.equal(client.state, 'starting');
    w.deliver(lastInitReply(w.posted));
    await tick();
    assert.equal(init.result()?.status, 'ready');
    assert.equal(w.terminated(), 0);
  } finally {
    client.dispose();
  }
});

test('client: { id: null } replies during a search (tagged or not, before or after moveNow) are ignored', async () => {
  const w = drivenWorkers();
  const client = makeClient(w.factory);
  try {
    const play = track<PlayResult>(client.play({ fen: ADVANCED_POSITION, sims: 4, stoppable: true }));
    w.deliver(lastInitReply(w.posted));
    await tick();
    assert.equal(client.state, 'searching');
    w.deliver(UNREADABLE);
    w.deliver(UNTAGGED);
    await tick();
    assert.equal(client.moveNow(), true);
    w.deliver(UNREADABLE);
    await tick();
    assert.equal(play.result(), undefined, 'the search must still be pending');
    assert.equal(client.state, 'searching');
    const search = w.posted.filter((m) => 'fen' in m).at(-1);
    w.deliver(moveReply(search?.id));
    await tick();
    assert.equal(play.result()?.status, 'move');
    assert.equal(w.terminated(), 0, 'the worker is kept');
    assert.equal(w.spawned(), 1);
  } finally {
    client.dispose();
  }
});

test('client: an { id: null } reply with nothing outstanding changes nothing', async () => {
  const w = drivenWorkers();
  const client = makeClient(w.factory);
  try {
    const init = client.init();
    w.deliver(lastInitReply(w.posted));
    assert.equal((await init).status, 'ready');
    w.deliver(UNREADABLE);
    await tick();
    assert.equal(client.state, 'ready');
    assert.equal(w.terminated(), 0);
  } finally {
    client.dispose();
  }
});

// ---------------------------------------------------------------------------
// Both ends: KomugiClient against the real worker host, joined in-process.
// `unreadable(message)` decides which posted messages arrive as a
// messageerror instead (a structured clone the worker could not
// deserialize); deliveries are queued as microtasks, like postMessage.

function bridgedWorkers(unreadable: (message: Record<string, unknown>) => boolean): { factory: KomugiWorkerFactory; spawned: () => number } {
  let spawned = 0;
  const factory: KomugiWorkerFactory = (): KomugiWorkerLike => {
    spawned += 1;
    const { scope, send, messageError } = routingScope();
    const clientListeners: Array<(event: { data: unknown }) => void> = [];
    let terminated = false;
    scope.postMessage = (reply: unknown): void => {
      queueMicrotask(() => {
        if (!terminated) for (const listener of clientListeners) listener({ data: structuredClone(reply) });
      });
    };
    installWorkerHost(scope, HOST_OPTIONS);
    return {
      postMessage(message: unknown): void {
        const record = message as Record<string, unknown>;
        queueMicrotask(() => {
          if (terminated) return;
          if (unreadable(record)) messageError();
          else send(structuredClone(record));
        });
      },
      terminate(): void {
        terminated = true;
      },
      addEventListener(type: 'message' | 'error' | 'messageerror', listener: (event: { data: unknown } | unknown) => void): void {
        if (type === 'message') clientListeners.push(listener as (event: { data: unknown }) => void);
      },
    };
  };
  return { factory, spawned: () => spawned };
}

test('both ends: an init the worker cannot deserialize fails init at once; retry() then starts cleanly', async () => {
  let initUnreadable = true;
  const bridge = bridgedWorkers((message) => message.type === 'init' && initUnreadable);
  const client = makeClient(bridge.factory);
  try {
    const init = track<InitResult>(client.init());
    await tick();
    const result = init.result();
    assert.ok(result !== undefined, 'init still pending: the lost init was not reported');
    assert.ok(result.status === 'failed', `expected a failed init, got ${JSON.stringify(result)}`);
    assert.equal(result.failure.code, 'worker-crash');
    assert.match(result.failure.message, /could not be deserialized/);

    initUnreadable = false;
    client.retry();
    const second = await client.init();
    assert.equal(second.status, 'ready', JSON.stringify(second));
    const play = await client.play({ fen: ADVANCED_POSITION, sims: 4, batch: 1 });
    assert.equal(play.status, 'move', JSON.stringify(play));
    assert.equal(bridge.spawned(), 2);
  } finally {
    client.dispose();
  }
});
