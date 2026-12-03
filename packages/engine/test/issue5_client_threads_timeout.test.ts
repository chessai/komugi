// Issue #5 (client and loader): the README's "Threads-timeout recovery"
// pointed hosts at `threadsTimeoutMs`, but only the raw WorkerInitRequest
// had it; KomugiClientOptions did not. The client now takes it, checks it
// like its other timer options (1 to 2^31 - 1 ms), and sends it with every
// init, including the one-thread restart after a threads-timeout. Absent,
// the init message is unchanged and the worker keeps its 10 s default.
// A hand-driven fake worker: no real thread.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import type { KomugiClientOptions, KomugiWorkerFactory } from '../src/client.ts';

const { KomugiClient } = await import('../src/client.ts');

const MAX_TIMER_MS = 2_147_483_647;

function drivenWorkers(): { factory: KomugiWorkerFactory; posted: Record<string, unknown>[]; deliver: (data: unknown) => void; spawned: () => number } {
  let messageListener: ((event: { data: unknown }) => void) | null = null;
  const posted: Record<string, unknown>[] = [];
  let spawned = 0;
  const factory: KomugiWorkerFactory = () => {
    spawned += 1;
    return {
      postMessage(message: unknown): void {
        posted.push(message as Record<string, unknown>);
      },
      terminate(): void {},
      addEventListener(type: 'message' | 'error' | 'messageerror', listener: (event: { data: unknown } | unknown) => void): void {
        if (type === 'message') messageListener = listener as (event: { data: unknown }) => void;
      },
    };
  };
  return { factory, posted, deliver: (data) => messageListener?.({ data }), spawned: () => spawned };
}

function makeClient(factory: KomugiWorkerFactory, extra: Partial<KomugiClientOptions> = {}): InstanceType<typeof KomugiClient> {
  return new KomugiClient({ createWorker: factory, model: { url: 'model.onnx', sha256: 'sha-a' }, ortAssets: { wasm: { mjs: 'ort.mjs', wasm: 'ort.wasm' } }, ...extra });
}

function inits(posted: Record<string, unknown>[]): Record<string, unknown>[] {
  return posted.filter((m) => m.type === 'init');
}

test('threadsTimeoutMs is sent with the init, and again with the one-thread restart after a threads-timeout', async () => {
  const w = drivenWorkers();
  const client = makeClient(w.factory, { threadsTimeoutMs: 2500 } as Partial<KomugiClientOptions>);
  try {
    const init = client.init();
    const first = inits(w.posted)[0];
    assert.equal(first?.threadsTimeoutMs, 2500, `first init: ${JSON.stringify(first)}`);

    w.deliver({ id: first?.id, err: 'threads start timed out', code: 'threads-timeout', probeRecord: { backend: 'wasm', threads: 1, msPerPosition: {}, chosenBatch: 1, probedAt: 1 } });
    assert.equal(w.spawned(), 2, 'one fresh worker after the threads-timeout');
    const second = inits(w.posted)[1];
    assert.equal(second?.maxThreads, 1);
    assert.equal(second?.threadsTimeoutMs, 2500, `restart init: ${JSON.stringify(second)}`);

    w.deliver({ id: second?.id, backend: 'wasm', threads: 1, batch: 1, probeRecord: {} });
    assert.equal((await init).status, 'ready');
  } finally {
    client.dispose();
  }
});

test('without threadsTimeoutMs the init message carries no such field', () => {
  const w = drivenWorkers();
  const client = makeClient(w.factory);
  try {
    void client.init();
    const first = inits(w.posted)[0];
    assert.ok(first !== undefined);
    assert.ok(!('threadsTimeoutMs' in first), `init: ${JSON.stringify(first)}`);
  } finally {
    client.dispose();
  }
});

test('the constructor rejects a threadsTimeoutMs outside 1 to 2^31 - 1', () => {
  const w = drivenWorkers();
  for (const bad of [0, -1, NaN, Infinity, MAX_TIMER_MS + 1, 0.5, '100']) {
    assert.throws(
      () => makeClient(w.factory, { threadsTimeoutMs: bad } as unknown as Partial<KomugiClientOptions>),
      (error: unknown) => error instanceof RangeError && /threadsTimeoutMs/.test(error.message),
      `threadsTimeoutMs ${String(bad)}`,
    );
  }
  for (const good of [1, 10_000]) {
    makeClient(w.factory, { threadsTimeoutMs: good } as Partial<KomugiClientOptions>).dispose();
  }
  makeClient(w.factory, { initTimeoutMs: MAX_TIMER_MS, threadsTimeoutMs: MAX_TIMER_MS - 1 } as Partial<KomugiClientOptions>).dispose();
  assert.equal(w.spawned(), 0, 'nothing is spawned by the constructor');
});

// The init timer runs from the init message, the threads timer only from
// the threaded session start after it, so with threadsTimeoutMs >=
// initTimeoutMs the init always times out first and the one-thread restart
// never runs.
test('the constructor rejects a threadsTimeoutMs not below initTimeoutMs (given or the 60 s default)', () => {
  const w = drivenWorkers();
  const bad: Array<Partial<KomugiClientOptions>> = [
    { initTimeoutMs: 5_000, threadsTimeoutMs: 5_000 },
    { initTimeoutMs: 5_000, threadsTimeoutMs: 20_000 },
    { threadsTimeoutMs: 60_000 },
    { threadsTimeoutMs: 90_000 },
  ];
  for (const options of bad) {
    assert.throws(
      () => makeClient(w.factory, options),
      (error: unknown) => error instanceof RangeError && /threadsTimeoutMs/.test(error.message) && /initTimeoutMs/.test(error.message),
      JSON.stringify(options),
    );
  }
  for (const options of [{ initTimeoutMs: 5_000, threadsTimeoutMs: 4_999 }, { threadsTimeoutMs: 59_999 }, { initTimeoutMs: 120_000, threadsTimeoutMs: 90_000 }]) {
    makeClient(w.factory, options as Partial<KomugiClientOptions>).dispose();
  }
  assert.equal(w.spawned(), 0);
});
