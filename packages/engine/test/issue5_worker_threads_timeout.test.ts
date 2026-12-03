// Issue #5 (review of the PR): the client checks `threadsTimeoutMs`, but
// the worker passed the `init` message's value to the threads timer
// unchecked. A host that posts `init` itself could send 0, a negative
// number, NaN or Infinity, and setTimeout would fire at once: the threaded
// start failed `threads-timeout` and left a failure mark that keeps the
// device on one thread. A string or `null` was coerced or ignored instead.
// The worker now answers any value outside 1 to 2147483647 ms, or not a
// number, with a plain `{ id, err }`, before probing anything; a valid value
// behaves as before. Fake SessionFactory and storage, as in
// backend_threads_timeout.test.ts: no real ORT, so this file never skips.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import type { ProbeSession, SessionFactory, StorageLike } from '../src/backend.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import { WorkerEngine } from '../src/engine.ts';
import type { WorkerInitEnv } from '../src/engine.ts';
import type { WorkerInitRequest } from '../src/protocol.ts';

const MAX_TIMER_MS = 2_147_483_647;

function memoryStorage(): StorageLike & { keys: () => string[] } {
  const map = new Map<string, string>();
  return {
    getItem: (key: string): string | null => map.get(key) ?? null,
    setItem: (key: string, value: string): void => {
      map.set(key, value);
    },
    keys: () => [...map.keys()],
  };
}

// A threaded wasm create that succeeds after a real 30 ms: long enough for
// a timer that fires at once to win the race, short for any valid timeout.
function slowThreadedFactory(): { factory: SessionFactory; calls: { setNumThreads: number[]; wasmCreate: number } } {
  const calls = { setNumThreads: [] as number[], wasmCreate: 0 };
  let threads = 1;
  const session: ProbeSession = {
    async warmup(): Promise<void> {},
    async run(): Promise<void> {},
  };
  const factory: SessionFactory = {
    setNumThreads(t: number): void {
      calls.setNumThreads.push(t);
      threads = t;
    },
    async createWebgpu(): Promise<ProbeSession> {
      throw new Error('fake: no webgpu adapter in this file');
    },
    async createWasm(): Promise<ProbeSession> {
      calls.wasmCreate += 1;
      if (threads > 1) await new Promise((resolve) => setTimeout(resolve, 30));
      return session;
    },
  };
  return { factory, calls };
}

function env(factory: SessionFactory, storage: StorageLike): WorkerInitEnv {
  const evaluator: MlhBatchEvaluator = (states) => states.map((state) => makeFakeMlhEvaluator(ACTION_SIZE)(state));
  return { sessionFactory: factory, isolated: true, hardwareConcurrency: 8, storage, createBatchBackend: async () => evaluator };
}

const INVALID: Array<[string, unknown]> = [
  ['0', 0],
  ['-1', -1],
  ['NaN', Number.NaN],
  ['Infinity', Number.POSITIVE_INFINITY],
  ['2^31', MAX_TIMER_MS + 1],
  ["the string '5000'", '5000'],
  ['null', null],
];

for (const [label, value] of INVALID) {
  test(`init with threadsTimeoutMs ${label} is answered with an error before any probing`, async () => {
    const engine = new WorkerEngine();
    const { factory, calls } = slowThreadedFactory();
    const storage = memoryStorage();
    const request = { id: 7, modelUrl: 'model.onnx', modelSha256: 'sha-worker-timer', threadsTimeoutMs: value } as unknown as WorkerInitRequest;

    const reply = await engine.init(request, env(factory, storage));

    assert.deepEqual(
      reply,
      { id: 7, err: `threadsTimeoutMs must be a number from 1 to ${MAX_TIMER_MS} (ms), got ${String(value)}` },
      `reply: ${JSON.stringify(reply)}`,
    );
    assert.deepEqual(calls.setNumThreads, [], 'no thread count was set');
    assert.equal(calls.wasmCreate, 0, 'no session was created');
    assert.deepEqual(storage.keys(), [], 'no probe record or failure mark was stored');
  });
}

for (const value of [5000, MAX_TIMER_MS]) {
  test(`init with threadsTimeoutMs ${value} starts threaded as before`, async () => {
    const engine = new WorkerEngine();
    const { factory } = slowThreadedFactory();
    const reply = await engine.init(
      { id: 8, modelUrl: 'model.onnx', modelSha256: 'sha-worker-timer-ok', threadsTimeoutMs: value },
      env(factory, memoryStorage()),
    );
    assert.ok(!('err' in reply), `reply: ${JSON.stringify(reply)}`);
    assert.equal(reply.backend, 'wasm');
    assert.equal(reply.threads, 4, 'min(8, floor(8 / 2)) threads, not the one-thread fallback');
  });
}

test('init without threadsTimeoutMs keeps the 10 s default', async () => {
  const engine = new WorkerEngine();
  const { factory } = slowThreadedFactory();
  const reply = await engine.init({ id: 9, modelUrl: 'model.onnx', modelSha256: 'sha-worker-timer-default' }, env(factory, memoryStorage()));
  assert.ok(!('err' in reply), `reply: ${JSON.stringify(reply)}`);
  assert.equal(reply.threads, 4);
});
