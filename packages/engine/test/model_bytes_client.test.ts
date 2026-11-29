// KomugiClient posts a fresh, transferred copy of model.bytes in every
// init, never model.bytes' own buffer. Driven over an in-memory fake
// KomugiWorkerLike (no real worker thread, no real worker host): the fake
// records every postMessage call's arguments per spawn, and delivers the
// init message through a real structuredClone with the transfer list --
// exactly what a real postMessage does, including detaching the sender's
// side of any transferred buffer.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ADVANCED_POSITION } from '../src/rules.ts';
import type { KomugiClientOptions, KomugiModel, KomugiWorkerFactory, KomugiWorkerLike } from '../src/client.ts';
import { KomugiClient } from '../src/client.ts';

const ORT_ASSETS = { wasm: { mjs: 'ort.mjs', wasm: 'ort.wasm' } };

function makeClient(factory: KomugiWorkerFactory, model: KomugiModel, extra: Partial<KomugiClientOptions> = {}): InstanceType<typeof KomugiClient> {
  return new KomugiClient({
    createWorker: factory,
    model,
    ortAssets: ORT_ASSETS,
    ...extra,
  });
}

interface SpawnScript {
  // This spawn's init reply is a threads-timeout error instead of ok.
  threadsTimeout?: boolean;
  // P1a/P2: postMessage throws whenever it is called with a transfer list
  // (the two-argument form), as a real worker does on an already-detached
  // buffer.
  throwOnTransfer?: boolean;
}

// A fake KomugiWorkerLike factory: records every postMessage call's args
// per spawn (and every init call's args in spawn order, for the common
// case of exactly one init post per spawn), delivers the init message to
// a scripted async responder, and holds every search message (no `type`
// field) forever, so a play() stays pending until stop() terminates the
// worker directly (KomugiClient.stop() never posts a `stop` message of its
// own -- it just terminates).
function makeFakeWorkerFactory(scripts: SpawnScript[] = []): {
  factory: KomugiWorkerFactory;
  spawned: () => number;
  initCalls: unknown[][];
  // The cloned message structuredClone delivered for each init call, captured
  // at delivery time -- a re-clone afterward would hit the just-detached
  // modelBytes buffer and throw DataCloneError.
  initDelivered: unknown[];
  held: unknown[][];
  crash: () => void;
  terminated: () => number;
} {
  let spawnCount = 0;
  let terminateCount = 0;
  const initCalls: unknown[][] = [];
  const initDelivered: unknown[] = [];
  const held: unknown[][] = [];
  let crashCurrent: () => void = () => undefined;

  function factory(): KomugiWorkerLike {
    const index = spawnCount;
    const script = scripts[index] ?? {};
    spawnCount += 1;

    const messageListeners: Array<(event: { data: unknown }) => void> = [];
    const errorListeners: Array<(event: unknown) => void> = [];

    function emit(data: unknown): void {
      for (const listener of messageListeners) listener({ data });
    }

    crashCurrent = () => {
      for (const listener of errorListeners) listener(new Error('idle crash'));
    };

    return {
      postMessage(...args: unknown[]): void {
        if (script.throwOnTransfer === true && args.length > 1) {
          throw new Error('DataCloneError: already detached');
        }
        const transfer = args.length > 1 ? (args[1] as ArrayBuffer[]) : undefined;
        const message = structuredClone(args[0], transfer !== undefined ? { transfer } : undefined);
        const m = message as { id: string; type?: string };
        if (m.type === 'init') {
          initCalls.push(args);
          initDelivered.push(message);
          globalThis.setTimeout(() => {
            if (script.threadsTimeout === true) {
              emit({ id: m.id, err: 'threads timed out', code: 'threads-timeout', probeRecord: {} });
            } else {
              emit({ id: m.id, backend: 'wasm', threads: 1, batch: 1, probeRecord: {} });
            }
          }, 0);
          return;
        }
        if (m.type === undefined) held.push(args); // a bare search message: held forever
        // 'stop'/anything else: no reply needed by these tests.
      },
      terminate(): void {
        terminateCount += 1;
      },
      addEventListener(type: 'message' | 'error' | 'messageerror', listener: (event: { data: unknown } | unknown) => void): void {
        if (type === 'message') messageListeners.push(listener as (event: { data: unknown }) => void);
        else errorListeners.push(listener as (event: unknown) => void);
      },
    };
  }

  return { factory, spawned: () => spawnCount, initCalls, initDelivered, held, crash: () => crashCurrent(), terminated: () => terminateCount };
}

async function waitFor(predicate: () => boolean, label: string): Promise<void> {
  for (let i = 0; i < 400; i += 1) {
    if (predicate()) return;
    await new Promise((resolve) => globalThis.setTimeout(resolve, 5));
  }
  throw new Error(`timed out waiting for ${label}`);
}

// ---------------------------------------------------------------------------
// AC5: every spawn's init carries a fresh, transferred copy of model.bytes.

const AC5_FIXTURES: Array<[string, Uint8Array]> = [
  ['plain Uint8Array', new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])],
  ['subarray with a nonzero byteOffset', new Uint8Array(32).map((_, i) => i).subarray(5, 21)],
  ['Node Buffer', Buffer.from([10, 20, 30, 40])],
];

for (const [label, bytes] of AC5_FIXTURES) {
  test(`AC5 every spawn posts a fresh transferred copy of model.bytes (${label})`, async () => {
    const original = new Uint8Array(bytes); // a true copy -- Buffer#slice would share memory instead
    const model: KomugiModel = { url: 'm.onnx', sha256: 'sha-a', bytes };
    const { factory, spawned, initCalls, initDelivered, held, crash } = makeFakeWorkerFactory([{ threadsTimeout: true }]);
    const client = makeClient(factory, model);
    try {
      // 1. init() ready: spawn 1 answers threads-timeout, spawn 2 answers ok.
      const ready = await client.init();
      assert.equal(ready.status, 'ready', `init failed: ${JSON.stringify(ready)}`);
      assert.equal(spawned(), 2);

      // 2. idle crash.
      crash();
      assert.equal(client.state, 'idle');

      // 3. play(): spawn 3 inits ok, search held.
      const play1 = client.play({ fen: ADVANCED_POSITION, sims: 1 });
      await waitFor(() => held.length >= 1, 'first held search');
      assert.equal(spawned(), 3);
      client.stop();
      assert.deepEqual(await play1, { status: 'stopped' });

      // 4. play() again: spawn 4 inits ok, search held.
      const play2 = client.play({ fen: ADVANCED_POSITION, sims: 1 });
      await waitFor(() => held.length >= 2, 'second held search');
      assert.equal(spawned(), 4);
      client.stop();
      assert.deepEqual(await play2, { status: 'stopped' });

      // 5. retry(); init() ready: spawn 5 answers ok.
      client.retry();
      const readyAgain = await client.init();
      assert.equal(readyAgain.status, 'ready', `init failed: ${JSON.stringify(readyAgain)}`);
      assert.equal(spawned(), 5);

      assert.equal(initCalls.length, 5, `expected five init posts, got ${initCalls.length}`);
      assert.equal(initDelivered.length, 5);
      const sentBuffers: ArrayBuffer[] = [];
      for (let i = 0; i < initCalls.length; i++) {
        const args = initCalls[i] as unknown[];
        assert.equal(args.length, 2, 'every init post must carry a transfer list');
        const message = args[0] as { modelBytes?: ArrayBuffer };
        const transfer = args[1] as ArrayBuffer[];
        assert.equal(transfer.length, 1);
        assert.equal(transfer[0], message.modelBytes, "the transfer list must carry exactly the message's modelBytes");
        assert.ok(transfer[0] instanceof ArrayBuffer);
        assert.notEqual(transfer[0], bytes.buffer, "the sent buffer must never be model.bytes' own buffer");
        sentBuffers.push(transfer[0]);

        const delivered = initDelivered[i] as { modelBytes?: ArrayBuffer; modelUrl?: unknown; modelSha256?: unknown };
        assert.ok(delivered.modelBytes !== undefined);
        assert.equal(delivered.modelBytes.byteLength, original.byteLength);
        assert.deepEqual(new Uint8Array(delivered.modelBytes), original);
        assert.equal(delivered.modelUrl, model.url);
        assert.equal(delivered.modelSha256, model.sha256);
      }
      assert.equal(new Set(sentBuffers).size, 5, 'every sent buffer must be a distinct object');

      assert.equal(bytes.byteLength, original.byteLength);
      assert.deepEqual(new Uint8Array(bytes), original);
    } finally {
      client.dispose();
    }
  });
}

// ---------------------------------------------------------------------------
// AC7: no bytes, or empty bytes -- the init post carries no modelBytes key.

test('AC7 a model with no bytes posts init with no modelBytes', async () => {
  const model: KomugiModel = { url: 'm.onnx', sha256: 'sha-a' };
  const { factory, initCalls } = makeFakeWorkerFactory();
  const client = makeClient(factory, model);
  try {
    const result = await client.init();
    assert.equal(result.status, 'ready', `init failed: ${JSON.stringify(result)}`);
    assert.equal(initCalls.length, 1);
    assert.equal(initCalls[0]?.length, 1);
    assert.ok(!('modelBytes' in (initCalls[0]?.[0] as object)));
  } finally {
    client.dispose();
  }
});

test('AC7 a model with empty bytes posts init with no modelBytes', async () => {
  const model: KomugiModel = { url: 'm.onnx', sha256: 'sha-a', bytes: new Uint8Array(0) };
  const { factory, initCalls } = makeFakeWorkerFactory();
  const client = makeClient(factory, model);
  try {
    const result = await client.init();
    assert.equal(result.status, 'ready', `init failed: ${JSON.stringify(result)}`);
    assert.equal(initCalls.length, 1);
    assert.equal(initCalls[0]?.length, 1);
    assert.ok(!('modelBytes' in (initCalls[0]?.[0] as object)));
  } finally {
    client.dispose();
  }
});

// ---------------------------------------------------------------------------
// AC8: an invalid model.bytes, or a postMessage that rejects a transfer,
// both fail init typed -- fast, with no worker ever spawned for the first.

test('AC8 invalid model.bytes fails init fast with no worker spawned', async () => {
  const model: KomugiModel = { url: 'm.onnx', sha256: 'sha-a', bytes: { byteLength: 5 } as unknown as Uint8Array };
  const { factory, spawned } = makeFakeWorkerFactory();
  const client = makeClient(factory, model);
  try {
    const start = Date.now();
    const result = await client.init();
    assert.ok(Date.now() - start < 1000, 'init must fail long before the 60s init timeout');
    assert.equal(result.status, 'failed');
    assert.ok(result.status === 'failed' && result.failure.code === 'init-failed');
    assert.equal(spawned(), 0, 'createWorker must never be called');

    const play = client.play({ fen: ADVANCED_POSITION, sims: 1 });
    assert.ok(play instanceof Promise, 'play() must not throw synchronously');
    const playResult = await play;
    assert.equal(playResult.status, 'failed');
  } finally {
    client.dispose();
  }
});

test('AC8 a postMessage that rejects a two-argument call fails init fast', async () => {
  const model: KomugiModel = { url: 'm.onnx', sha256: 'sha-a', bytes: new Uint8Array([1, 2, 3]) };
  let spawnCount = 0;
  const factory: KomugiWorkerFactory = () => {
    spawnCount += 1;
    return {
      postMessage(...args: unknown[]): void {
        if (args.length > 1) throw new Error('DataCloneError: already detached');
      },
      terminate(): void {},
      addEventListener(): void {},
    };
  };
  const client = makeClient(factory, model);
  try {
    const start = Date.now();
    const result = await client.init();
    assert.ok(Date.now() - start < 1000, 'init must fail long before the 60s init timeout');
    assert.equal(result.status, 'failed');
    assert.ok(result.status === 'failed' && result.failure.code === 'init-failed');
    assert.equal(spawnCount, 1, 'createWorker is called once before the failing postMessage');

    const play = client.play({ fen: ADVANCED_POSITION, sims: 1 });
    assert.ok(play instanceof Promise, 'play() must not throw synchronously');
    const playResult = await play;
    assert.equal(playResult.status, 'failed');
  } finally {
    client.dispose();
  }
});

// ---------------------------------------------------------------------------
// AC10 (client half): a model whose bytes were already released posts init
// with no modelBytes, exactly like a model built with none at all.

test('AC10 a released model posts init with no modelBytes', async () => {
  const bytes = new Uint8Array([1, 2, 3]);
  const model: KomugiModel = {
    url: 'm.onnx',
    sha256: 'sha-a',
    bytes,
    release: () => {
      if (bytes.buffer.byteLength === 0) return; // idempotent, like loadModel's own release
      structuredClone(bytes.buffer, { transfer: [bytes.buffer] });
    },
  };
  model.release?.();
  assert.equal(bytes.byteLength, 0);

  const { factory, initCalls } = makeFakeWorkerFactory();
  const client = makeClient(factory, model);
  try {
    const result = await client.init();
    assert.equal(result.status, 'ready', `init failed: ${JSON.stringify(result)}`);
    assert.equal(initCalls.length, 1);
    assert.equal(initCalls[0]?.length, 1);
    assert.ok(!('modelBytes' in (initCalls[0]?.[0] as object)));
  } finally {
    client.dispose();
  }
});

// ---------------------------------------------------------------------------
// P1a/P1b: a contained init failure leaves the client's own state (not just
// the resolved InitResult) consistent, and never leaks the worker.

test('P1a a postMessage that rejects a two-argument call terminates the worker exactly once', async () => {
  const model: KomugiModel = { url: 'm.onnx', sha256: 'sha-a', bytes: new Uint8Array([1, 2, 3]) };
  const { factory, terminated } = makeFakeWorkerFactory([{ throwOnTransfer: true }]);
  const client = makeClient(factory, model);
  try {
    const result = await client.init();
    assert.equal(result.status, 'failed');
    assert.ok(result.status === 'failed' && result.failure.code === 'init-failed');
    assert.equal(client.state, 'failed');
    assert.equal(client.lastFailure?.code, 'init-failed');
    assert.equal(terminated(), 1, 'the worker must be terminated exactly once');
  } finally {
    client.dispose();
  }
});

test('P1b an invalid model.bytes value latches failed state and lastFailure', async () => {
  const model: KomugiModel = { url: 'm.onnx', sha256: 'sha-a', bytes: { byteLength: 5 } as unknown as Uint8Array };
  const { factory, spawned } = makeFakeWorkerFactory();
  const client = makeClient(factory, model);
  try {
    const result = await client.init();
    assert.equal(result.status, 'failed');
    assert.ok(result.status === 'failed' && result.failure.code === 'init-failed');
    assert.equal(client.state, 'failed');
    assert.equal(client.lastFailure?.code, 'init-failed');
    assert.equal(spawned(), 0, 'createWorker must never be called');
  } finally {
    client.dispose();
  }
});

// ---------------------------------------------------------------------------
// P2: a failed post must not leave its init timeout timer armed.

test('P2 the init timeout timer must not outlive a failed post', async () => {
  const pending = new Set<unknown>();
  const originalSetTimeout = globalThis.setTimeout;
  const originalClearTimeout = globalThis.clearTimeout;
  globalThis.setTimeout = ((handler: TimerHandler, delay?: number, ...args: unknown[]) => {
    const handle = originalSetTimeout(handler as (...a: unknown[]) => void, delay, ...args);
    if (delay === 123456) pending.add(handle);
    return handle;
  }) as typeof globalThis.setTimeout;
  globalThis.clearTimeout = ((handle: Parameters<typeof globalThis.clearTimeout>[0]) => {
    pending.delete(handle);
    return originalClearTimeout(handle);
  }) as typeof globalThis.clearTimeout;
  try {
    const model: KomugiModel = { url: 'm.onnx', sha256: 'sha-a', bytes: new Uint8Array([1, 2, 3]) };
    const { factory } = makeFakeWorkerFactory([{ throwOnTransfer: true }]);
    const client = makeClient(factory, model, { initTimeoutMs: 123456 });
    try {
      await client.init();
    } finally {
      client.dispose();
    }
  } finally {
    globalThis.setTimeout = originalSetTimeout;
    globalThis.clearTimeout = originalClearTimeout;
  }
  assert.equal(pending.size, 0, 'the init timeout timer must not outlive a failed post');
});

// ---------------------------------------------------------------------------
// P3: the delivered init message keeps modelUrl/modelSha256 alongside the
// transferred modelBytes -- a bytes init is not a replacement for them.

test('P3 the delivered init message carries modelUrl, modelSha256, and modelBytes as an ArrayBuffer', async () => {
  const model: KomugiModel = { url: 'https://cdn.invalid/m.onnx', sha256: 'abc', bytes: new Uint8Array([1, 2]) };
  const { factory, initDelivered } = makeFakeWorkerFactory();
  const client = makeClient(factory, model);
  try {
    const result = await client.init();
    assert.equal(result.status, 'ready', `init failed: ${JSON.stringify(result)}`);
    assert.equal(initDelivered.length, 1);
    const delivered = initDelivered[0] as { modelBytes?: unknown; modelUrl?: unknown; modelSha256?: unknown };
    assert.ok(delivered.modelBytes instanceof ArrayBuffer);
    assert.equal(delivered.modelUrl, model.url);
    assert.equal(delivered.modelSha256, model.sha256);
  } finally {
    client.dispose();
  }
});
