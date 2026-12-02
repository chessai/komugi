// Issue #4: the WebGPU steps of the backend probe (requestAdapter(), WebGPU
// session creation, warm-up and timing runs, fresh or from a cached record)
// must be bounded and fall back to wasm, a rejecting requestAdapter() means
// "no adapter", and a worker given no `ortAssets.webgpu` never asks for an
// adapter at all. All fakes (no real navigator.gpu, ORT or model). Every
// timeout is driven by an injected timer or node:test's mock timers, fired
// only once the fake has signalled that the stalled call is in progress, and
// every wait is on a promise or such a signal, never on a number of turns.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { backendCacheKey, probeBackend } from '../src/backend.ts';
import type { BackendKind, BackendRecord, GpuAdapterLike, GpuLike, ProbeSession, SessionFactory, StorageLike } from '../src/backend.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import type { WorkerInitEnv } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { makeOrtBackend } from '../src/ort_core.ts';
import type { OrtModule, OrtSession } from '../src/ort_core.ts';
import type { WorkerInitReply, WorkerInitReplyOk } from '../src/protocol.ts';
import { installWorkerHost } from '../src/worker_host.ts';

const DEFAULT_WEBGPU_TIMEOUT_MS = 10000;
const ADAPTER: GpuAdapterLike = { isFallbackAdapter: false, info: { vendor: 'fakevendor', architecture: 'fakearch' } };

// Failure-only guard: a regression that waits forever fails the test instead
// of hanging the run. A passing run never comes near it.
const GUARD = { timeout: 60_000 };

function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void } {
  let resolve: (value: T) => void = () => undefined;
  const promise = new Promise<T>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}

// An event a fake raises. `next()` resolves at the next `fire()`, so arm it
// before starting whatever fires it.
interface Signal {
  fire: () => void;
  next: () => Promise<void>;
}

function signal(): Signal {
  let waiters: Array<() => void> = [];
  return {
    fire: () => {
      const toWake = waiters;
      waiters = [];
      for (const wake of toWake) wake();
    },
    next: () => new Promise<void>((resolve) => waiters.push(resolve)),
  };
}

// Resolves with `promise`'s value, or fails the test if `unwanted` happens
// first (for "this start must not ask for X again").
async function before<T>(promise: Promise<T>, unwanted: Promise<void>, message: string): Promise<T> {
  const winner = await Promise.race([promise.then((value) => ({ value })), unwanted.then(() => null)]);
  if (winner === null) assert.fail(message);
  return winner.value;
}

// Same shape as backend_threads_timeout.test.ts's fake timer: `fire()` runs
// every still-pending callback at once.
function makeFakeTimer(): {
  setTimer: (callback: () => void, ms: number) => () => void;
  requestedMs: number[];
  active: () => number;
  fire: () => void;
} {
  const requestedMs: number[] = [];
  let pending: Array<{ callback: () => void; cancelled: boolean }> = [];
  return {
    requestedMs,
    setTimer: (callback, ms) => {
      requestedMs.push(ms);
      const entry = { callback, cancelled: false };
      pending.push(entry);
      return () => {
        entry.cancelled = true;
      };
    },
    active: () => pending.filter((entry) => !entry.cancelled).length,
    fire: () => {
      const toFire = pending;
      pending = [];
      for (const entry of toFire) if (!entry.cancelled) entry.callback();
    },
  };
}

function makeMemoryStorage(): StorageLike {
  const map = new Map<string, string>();
  return {
    getItem: (key) => (map.has(key) ? (map.get(key) as string) : null),
    setItem: (key, value) => {
      map.set(key, value);
    },
  };
}

interface FakeSessionLog {
  warmups: number;
  releases: number;
  released: Promise<void>;
  markReleased: () => void;
}

function sessionLog(): FakeSessionLog {
  const released = deferred<void>();
  return { warmups: 0, releases: 0, released: released.promise, markReleased: () => released.resolve() };
}

function fakeSession(log: FakeSessionLog, warmup?: () => Promise<void>): ProbeSession {
  return {
    async warmup(): Promise<void> {
      log.warmups++;
      if (warmup) await warmup();
    },
    async run(): Promise<void> {},
    release(): void {
      log.releases++;
      log.markReleased();
    },
  };
}

function makeFactory(createWebgpu: () => Promise<ProbeSession>): {
  factory: SessionFactory;
  calls: { webgpuCreate: number; wasmCreate: number };
  webgpuCreated: Signal;
} {
  const calls = { webgpuCreate: 0, wasmCreate: 0 };
  const webgpuCreated = signal();
  return {
    calls,
    webgpuCreated,
    factory: {
      setNumThreads: () => undefined,
      createWebgpu: () => {
        calls.webgpuCreate++;
        webgpuCreated.fire();
        return createWebgpu();
      },
      createWasm: async () => {
        calls.wasmCreate++;
        return fakeSession(sessionLog());
      },
    },
  };
}

function never<T>(): Promise<T> {
  return new Promise<T>(() => undefined);
}

function countingGpu(requestAdapter: () => Promise<GpuAdapterLike | null>): { gpu: GpuLike; calls: () => number; asked: Signal } {
  let calls = 0;
  const asked = signal();
  return {
    gpu: {
      requestAdapter: () => {
        calls++;
        asked.fire();
        return requestAdapter();
      },
    },
    calls: () => calls,
    asked,
  };
}

const SHAPE = { isolated: false, hardwareConcurrency: 8 } as const;

function fakeBackendBuilder(): WorkerInitEnv['createBatchBackend'] {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  return async () => (states) => states.map((state) => leaf(state));
}

function isInitOk(reply: WorkerInitReply | undefined): reply is WorkerInitReplyOk {
  return reply !== undefined && !('err' in reply);
}

// ---- Claim 1: untimed WebGPU steps ----

test('#4 claim 1: a requestAdapter() that never settles falls back to wasm after the timeout, and its record stops the next start asking again', GUARD, async () => {
  const adapterGpu = countingGpu(() => never());
  const { factory, calls } = makeFactory(async () => fakeSession(sessionLog()));
  const storage = makeMemoryStorage();
  const timer = makeFakeTimer();

  const asked = adapterGpu.asked.next();
  const probe = probeBackend({ ...SHAPE, factory, gpu: adapterGpu.gpu, modelSha256: 'sha-adapter-hang', storage, setTimer: timer.setTimer });
  await asked;
  timer.fire();
  const result = await probe;

  assert.equal(result.backend, 'wasm');
  assert.equal(calls.webgpuCreate, 0, 'no adapter -> no WebGPU session');
  assert.ok(timer.requestedMs.includes(DEFAULT_WEBGPU_TIMEOUT_MS), `expected a ${DEFAULT_WEBGPU_TIMEOUT_MS} ms WebGPU timer, got ${JSON.stringify(timer.requestedMs)}`);
  assert.equal(result.record.key, result.cacheKey);
  assert.notEqual(
    result.cacheKey,
    backendCacheKey({ ...SHAPE, modelSha256: 'sha-adapter-hang', adapter: null }),
    'a stalled adapter is keyed apart from "no adapter", so the next start can find the mark without asking',
  );
  assert.ok(storage.getItem(result.cacheKey) !== null, 'the record must be persisted');

  // Next page load (storage) and a client retry (relayed record): neither
  // asks for an adapter again, so neither waits for the timeout again.
  const askedAgain = adapterGpu.asked.next();
  const fromStorage = await before(
    probeBackend({ ...SHAPE, factory, gpu: adapterGpu.gpu, modelSha256: 'sha-adapter-hang', storage, setTimer: timer.setTimer }),
    askedAgain,
    'a start after a stalled requestAdapter() must not ask for the adapter again',
  );
  assert.equal(fromStorage.fromCache, true);
  assert.equal(fromStorage.backend, 'wasm');

  const relayed = JSON.parse(JSON.stringify(result.record)) as BackendRecord;
  const fromRelay = await before(
    probeBackend({ ...SHAPE, factory, gpu: adapterGpu.gpu, modelSha256: 'sha-adapter-hang', cachedRecord: relayed, setTimer: timer.setTimer }),
    askedAgain,
    'a relayed record from a stalled requestAdapter() must not ask for the adapter again',
  );
  assert.equal(fromRelay.fromCache, true);
  assert.equal(adapterGpu.calls(), 1);
});

test('#4 claim 1: a createWebgpu() that never settles falls back to wasm; a session created after the timeout is released, never warmed', GUARD, async () => {
  const late = deferred<ProbeSession>();
  const { factory, calls, webgpuCreated } = makeFactory(() => late.promise);
  const storage = makeMemoryStorage();
  const timer = makeFakeTimer();
  const gpu: GpuLike = { requestAdapter: async () => ADAPTER };

  const created = webgpuCreated.next();
  const probe = probeBackend({ ...SHAPE, factory, gpu, modelSha256: 'sha-create-hang', storage, setTimer: timer.setTimer });
  await created;
  timer.fire();
  const result = await probe;

  assert.equal(result.backend, 'wasm');
  assert.equal(result.cacheKey, backendCacheKey({ ...SHAPE, modelSha256: 'sha-create-hang', adapter: ADAPTER }));
  assert.equal(result.record.timings?.webgpu, undefined, 'a stalled WebGPU start has no timing');
  assert.equal((JSON.parse(storage.getItem(result.cacheKey)!) as BackendRecord).backend, 'wasm', 'the wasm record must be persisted');

  const lateLog = sessionLog();
  late.resolve(fakeSession(lateLog));
  await lateLog.released;
  assert.equal(lateLog.releases, 1, 'a WebGPU session that starts after the timeout must be released');
  assert.equal(lateLog.warmups, 0, 'and never warmed');

  const next = await before(
    probeBackend({ ...SHAPE, factory, gpu, modelSha256: 'sha-create-hang', storage, setTimer: timer.setTimer }),
    webgpuCreated.next(),
    'the next start must not try the stalled WebGPU again',
  );
  assert.equal(next.fromCache, true);
  assert.equal(next.backend, 'wasm');
  assert.equal(calls.webgpuCreate, 1);
});

test('#4 claim 1: a WebGPU warm-up that never settles falls back to wasm; the session is released once the warm-up settles', GUARD, async () => {
  const stuck = deferred<void>();
  const warming = signal();
  const log = sessionLog();
  const { factory } = makeFactory(async () =>
    fakeSession(log, () => {
      warming.fire();
      return stuck.promise;
    }),
  );
  const timer = makeFakeTimer();
  const gpu: GpuLike = { requestAdapter: async () => ADAPTER };

  const warmStarted = warming.next();
  const probe = probeBackend({ ...SHAPE, factory, gpu, modelSha256: 'sha-warmup-hang', setTimer: timer.setTimer });
  await warmStarted;
  timer.fire();
  const result = await probe;

  assert.equal(result.backend, 'wasm');
  assert.equal(log.releases, 0, 'not released while its warm-up is still running');

  stuck.resolve();
  await log.released;
  assert.equal(log.warmups, 1, 'no further buckets are warmed after the timeout');
  assert.equal(log.releases, 1, 'released once the stalled warm-up settles');
});

test('#4 claim 1: a cached WebGPU record whose session never starts falls back to wasm without trying WebGPU twice', GUARD, async () => {
  const { factory, calls, webgpuCreated } = makeFactory(() => never());
  const timer = makeFakeTimer();
  const gpu: GpuLike = { requestAdapter: async () => ADAPTER };
  const key = backendCacheKey({ ...SHAPE, modelSha256: 'sha-cached-hang', adapter: ADAPTER });
  const cachedRecord: BackendRecord = { backend: 'webgpu', threads: 1, msPerPosition: { 8: 1 }, chosenBatch: 8, probedAt: Date.now(), key };

  const created = webgpuCreated.next();
  const probe = probeBackend({ ...SHAPE, factory, gpu, modelSha256: 'sha-cached-hang', cachedRecord, setTimer: timer.setTimer });
  await created;
  timer.fire();
  const result = await probe;

  assert.equal(result.backend, 'wasm');
  assert.equal(result.fromCache, false);
  assert.equal(result.record.backend, 'wasm', 'the record handed back replaces the stale webgpu one');
  assert.equal(result.cacheKey, key);
  assert.equal(calls.webgpuCreate, 1, 'the re-probe after a stalled cached WebGPU start must skip WebGPU');
});

test('#4 claim 1: WorkerEngine.init answers on wasm when requestAdapter() stalls, and an init relaying its probeRecord does not stall again', GUARD, async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const adapterGpu = countingGpu(() => never());
  const { factory } = makeFactory(async () => fakeSession(sessionLog()));
  const env: WorkerInitEnv = { sessionFactory: factory, gpu: adapterGpu.gpu, ...SHAPE, createBatchBackend: fakeBackendBuilder() };
  const engine = new WorkerEngine();

  const asked = adapterGpu.asked.next();
  const first = engine.init({ id: 1, modelUrl: 'model.onnx', modelSha256: 'sha-engine-hang' }, env);
  await asked;
  t.mock.timers.tick(DEFAULT_WEBGPU_TIMEOUT_MS);
  const reply = await first;
  assert.ok(isInitOk(reply), `expected an ok init reply, got ${JSON.stringify(reply)}`);
  assert.equal(reply.backend, 'wasm');

  const askedAgain = adapterGpu.asked.next();
  const second = await before(
    engine.init({ id: 2, modelUrl: 'model.onnx', modelSha256: 'sha-engine-hang', cachedRecord: reply.probeRecord }, env),
    askedAgain,
    'an init relaying that probeRecord must not ask for the adapter again',
  );
  assert.ok(isInitOk(second), `expected an ok init reply, got ${JSON.stringify(second)}`);
  assert.equal(adapterGpu.calls(), 1);
});

test('#4 claim 1: makeOrtBackend: a WebGPU session that ORT creates only after the probe timeout is released through ORT', GUARD, async () => {
  const webgpuCreate = deferred<OrtSession>();
  const webgpuReleased = deferred<void>();
  const createCalled = signal();
  const released: BackendKind[] = [];
  const creates: string[] = [];
  const loadOrt = async (kind: BackendKind): Promise<OrtModule> =>
    makeFakeOrt((ep) => {
      creates.push(ep);
      if (ep !== 'webgpu') return Promise.resolve(fakeOrtSession(() => released.push('wasm')));
      createCalled.fire();
      return webgpuCreate.promise;
    }, kind);
  const { sessionFactory } = makeOrtBackend({
    loadOrt,
    ortAssets: { wasm: { mjs: 'w.mjs', wasm: 'w.wasm' }, webgpu: { mjs: 'g.mjs', wasm: 'g.wasm' } },
    modelBytes: new Uint8Array([1, 2, 3]),
    obsShape: [2],
  });
  const timer = makeFakeTimer();

  const created = createCalled.next();
  const probe = probeBackend({ ...SHAPE, factory: sessionFactory, gpu: { requestAdapter: async () => ADAPTER }, modelSha256: 'sha-ort', setTimer: timer.setTimer });
  await created;
  timer.fire();
  assert.equal((await probe).backend, 'wasm');

  webgpuCreate.resolve(
    fakeOrtSession(() => {
      released.push('webgpu');
      webgpuReleased.resolve();
    }),
  );
  await webgpuReleased.promise;
  assert.deepEqual(released, ['webgpu'], 'the late WebGPU InferenceSession must be released, the wasm one kept');

  // Released means forgotten: asking for WebGPU again builds a new session.
  await sessionFactory.createWebgpu();
  assert.deepEqual(creates.filter((ep) => ep === 'webgpu').length, 2);
});

// ---- Claim 2: a rejecting requestAdapter() ----

test('#4 claim 2: a rejecting requestAdapter() means "no adapter": the probe picks wasm instead of rejecting', GUARD, async () => {
  const { factory, calls } = makeFactory(async () => fakeSession(sessionLog()));
  const gpu: GpuLike = { requestAdapter: async () => { throw new Error('fake: requestAdapter rejected'); } };

  const result = await probeBackend({ ...SHAPE, factory, gpu, modelSha256: 'sha-reject' });

  assert.equal(result.backend, 'wasm');
  assert.equal(calls.webgpuCreate, 0);
  assert.equal(result.cacheKey, backendCacheKey({ ...SHAPE, modelSha256: 'sha-reject', adapter: null }));
});

test('#4 claim 2: WorkerEngine.init answers ok on wasm when requestAdapter() rejects', GUARD, async () => {
  const { factory } = makeFactory(async () => fakeSession(sessionLog()));
  const gpu: GpuLike = { requestAdapter: async () => { throw new Error('fake: requestAdapter rejected'); } };
  const reply = await new WorkerEngine().init(
    { id: 1, modelUrl: 'model.onnx', modelSha256: 'sha-reject-init' },
    { sessionFactory: factory, gpu, ...SHAPE, createBatchBackend: fakeBackendBuilder() },
  );
  assert.ok(isInitOk(reply), `expected an ok init reply (wasm), got ${JSON.stringify(reply)}`);
  assert.equal(reply.backend, 'wasm');
});

// ---- Claim 3: adapter probed without WebGPU assets ----

function fakeOrtSession(onRelease: () => void): OrtSession & { release(): Promise<void> } {
  return {
    run: async () => ({}),
    release: async () => {
      onRelease();
    },
  };
}

function makeFakeOrt(create: (executionProvider: string) => Promise<OrtSession>, _kind: BackendKind): OrtModule {
  return {
    env: { wasm: { numThreads: 1 } },
    InferenceSession: { create: (_bytes, opts) => create(opts.executionProviders[0]!) },
    Tensor: class {
      readonly dims: readonly number[];
      constructor(_kind: string, _data: Float32Array, dims: readonly number[]) {
        this.dims = dims;
      }
    },
  };
}

const MODEL_BYTES = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

// Sends one init through the real worker host (real crypto.subtle digest)
// and resolves with the first message it posts back.
async function hostInit(ortAssets: object, gpu: GpuLike): Promise<WorkerInitReply> {
  const reply = deferred<WorkerInitReply>();
  const listeners: Array<(event: { data: unknown }) => void> = [];
  installWorkerHost(
    { addEventListener: (_type, listener) => listeners.push(listener), postMessage: (message) => reply.resolve(message as WorkerInitReply) },
    {
      gpu,
      loadOrt: async (kind) => makeFakeOrt(async () => fakeOrtSession(() => undefined), kind),
      fetch: async () => ({ ok: true, status: 200, arrayBuffer: async () => MODEL_BYTES.slice().buffer }),
    },
  );
  const sha = await sha256Hex(MODEL_BYTES);
  for (const listener of listeners) listener({ data: { id: 'i1', type: 'init', modelUrl: 'model.onnx', modelSha256: sha, ortAssets } });
  return reply.promise;
}

test('#4 claim 3: without ortAssets.webgpu the worker never calls requestAdapter(), and the probe key is the no-adapter key', GUARD, async () => {
  const adapterGpu = countingGpu(async () => ADAPTER);
  const reply = await hostInit({ wasm: { mjs: 'w.mjs', wasm: 'w.wasm' } }, adapterGpu.gpu);

  assert.ok(isInitOk(reply), `expected an ok init reply, got ${JSON.stringify(reply)}`);
  assert.equal(reply.backend, 'wasm');
  assert.equal(adapterGpu.calls(), 0, 'requestAdapter() must not run when there is no WebGPU build to use');
  const nav = (globalThis as { navigator?: { hardwareConcurrency?: number } }).navigator;
  const isolated = (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === true;
  assert.equal(
    reply.probeRecord.key,
    backendCacheKey({ modelSha256: await sha256Hex(MODEL_BYTES), adapter: null, hardwareConcurrency: nav?.hardwareConcurrency ?? 1, isolated }),
  );
});

test('#4 claim 3 (control): with ortAssets.webgpu the adapter is still probed', GUARD, async () => {
  const adapterGpu = countingGpu(async () => ADAPTER);
  const reply = await hostInit(
    { wasm: { mjs: 'w.mjs', wasm: 'w.wasm' }, webgpu: { mjs: 'g.mjs', wasm: 'g.wasm' } },
    adapterGpu.gpu,
  );
  assert.ok(isInitOk(reply), `expected an ok init reply, got ${JSON.stringify(reply)}`);
  assert.equal(adapterGpu.calls(), 1);
});

// ---- Review of the first fix: downloads, record lifetime, timing runs ----

const HOUR_MS = 60 * 60 * 1000;

function manualClock(): { now: () => number; advance: (ms: number) => void } {
  let t = 1_000_000;
  return { now: () => t, advance: (ms) => (t += ms) };
}

// A fake ORT session whose run() costs `msPerRow` per batch row on `clock`.
function timedOrtSession(clock: { advance: (ms: number) => void }, msPerRow: number): OrtSession {
  return {
    run: async (feeds) => {
      const rows = (feeds.obs as { dims?: readonly number[] } | undefined)?.dims?.[0] ?? 1;
      clock.advance(msPerRow * rows);
      return {};
    },
  };
}

test('#4 review: the WebGPU timeout starts only after the WebGPU build is loaded (a slow download is not a stall)', GUARD, async () => {
  const clock = manualClock();
  const webgpuLoad = deferred<void>();
  const loading = signal();
  const loadOrt = async (kind: BackendKind): Promise<OrtModule> => {
    if (kind === 'webgpu') {
      loading.fire();
      await webgpuLoad.promise;
    }
    return makeFakeOrt(async (ep) => timedOrtSession(clock, ep === 'webgpu' ? 1 : 14), kind);
  };
  const { sessionFactory } = makeOrtBackend({
    loadOrt,
    ortAssets: { wasm: { mjs: 'w.mjs', wasm: 'w.wasm' }, webgpu: { mjs: 'g.mjs', wasm: 'g.wasm' } },
    modelBytes: new Uint8Array([1, 2, 3]),
    obsShape: [2],
  });
  const timer = makeFakeTimer();

  const loadStarted = loading.next();
  const probe = probeBackend({ ...SHAPE, factory: sessionFactory, gpu: { requestAdapter: async () => ADAPTER }, modelSha256: 'sha-slow-load', setTimer: timer.setTimer, now: clock.now });
  await loadStarted;
  assert.equal(timer.active(), 0, 'no WebGPU timeout may run while the build is loading');
  timer.fire(); // the download outlasts the WebGPU timeout
  webgpuLoad.resolve();
  const result = await probe;

  assert.equal(result.backend, 'webgpu', 'time spent loading the WebGPU build must not count as a WebGPU stall');
  assert.equal(result.record.webgpuTimedOut, undefined);
});

test('#4 review: a record written after a WebGPU start timed out is flagged and lasts one day, then WebGPU is tried again', GUARD, async () => {
  const clock = manualClock();
  let hang = true;
  const { factory, calls, webgpuCreated } = makeFactory(async () => (hang ? never<ProbeSession>() : fakeSession(sessionLog())));
  const storage = makeMemoryStorage();
  const timer = makeFakeTimer();
  const gpu: GpuLike = { requestAdapter: async () => ADAPTER };
  const common = { ...SHAPE, factory, gpu, modelSha256: 'sha-day', storage, setTimer: timer.setTimer, now: clock.now };

  const created = webgpuCreated.next();
  const probe = probeBackend(common);
  await created;
  timer.fire();
  const first = await probe;
  assert.equal(first.backend, 'wasm');
  assert.equal(first.record.webgpuTimedOut, true, 'a record written because WebGPU timed out must carry the flag');

  clock.advance(23 * HOUR_MS);
  const sameDay = await before(probeBackend(common), webgpuCreated.next(), 'within a day WebGPU must not be tried again');
  assert.equal(sameDay.fromCache, true, 'within a day the flagged record is still used');
  assert.equal(calls.webgpuCreate, 1);

  hang = false;
  clock.advance(2 * HOUR_MS);
  const nextDay = await probeBackend(common);
  assert.equal(nextDay.fromCache, false, 'after a day the flagged record has expired');
  assert.equal(calls.webgpuCreate, 2, 'WebGPU is tried again');
  assert.equal(nextDay.record.webgpuTimedOut, undefined);
});

test('#4 review (control): an unflagged record keeps the 30-day lifetime', GUARD, async () => {
  const clock = manualClock();
  const { factory } = makeFactory(async () => fakeSession(sessionLog()));
  const storage = makeMemoryStorage();
  const common = { ...SHAPE, factory, modelSha256: 'sha-30d', storage, now: clock.now };
  await probeBackend(common);
  clock.advance(25 * HOUR_MS);
  assert.equal((await probeBackend(common)).fromCache, true);
});

test('#4 review: a stalled requestAdapter() is asked again after a day', GUARD, async () => {
  const clock = manualClock();
  let stall = true;
  const adapterGpu = countingGpu(async () => (stall ? never<GpuAdapterLike | null>() : ADAPTER));
  const { factory } = makeFactory(async () => fakeSession(sessionLog()));
  const storage = makeMemoryStorage();
  const timer = makeFakeTimer();
  const common = { ...SHAPE, factory, gpu: adapterGpu.gpu, modelSha256: 'sha-adapter-day', storage, setTimer: timer.setTimer, now: clock.now };

  const asked = adapterGpu.asked.next();
  const probe = probeBackend(common);
  await asked;
  timer.fire();
  assert.equal((await probe).record.webgpuTimedOut, true, 'the stalled-adapter record must carry the flag');

  stall = false;
  clock.advance(25 * HOUR_MS);
  const later = await probeBackend(common);
  assert.equal(adapterGpu.calls(), 2, 'after a day the adapter is asked again');
  assert.equal(later.cacheKey, backendCacheKey({ ...SHAPE, modelSha256: 'sha-adapter-day', adapter: ADAPTER }));
});

test('#4 review: a threads-timeout mark written after a stalled requestAdapter() carries the flag', GUARD, async () => {
  const timer = makeFakeTimer();
  const adapterAsked = signal();
  const wasmStarted = signal();
  const factory: SessionFactory = {
    setNumThreads: () => undefined,
    createWebgpu: async () => fakeSession(sessionLog()),
    createWasm: () => {
      wasmStarted.fire();
      return never<ProbeSession>(); // threaded start never settles
    },
  };
  const gpu: GpuLike = {
    requestAdapter: () => {
      adapterAsked.fire();
      return never();
    },
  };

  const asked = adapterAsked.next();
  const started = wasmStarted.next();
  const probe = probeBackend({ isolated: true, hardwareConcurrency: 8, factory, gpu, modelSha256: 'sha-both', setTimer: timer.setTimer });
  const outcome = probe.then(
    () => null,
    (error: unknown) => error,
  );
  await asked;
  timer.fire(); // adapter timeout
  await started;
  timer.fire(); // threads timeout
  const error = await outcome;
  const record = (error as { record?: BackendRecord } | null)?.record;
  assert.equal(record?.threads, 1, `expected a threads-timeout mark, got ${String(error)}`);
  assert.equal(record?.webgpuTimedOut, true);
});

test("#4 review: WorkerEngine.init's fallback mark keeps the flag of the probe it falls back from", GUARD, async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { factory } = makeFactory(async () => fakeSession(sessionLog()));
  const adapterGpu = countingGpu(() => never());
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const env: WorkerInitEnv = {
    sessionFactory: factory,
    gpu: adapterGpu.gpu,
    isolated: true,
    hardwareConcurrency: 8,
    createBatchBackend: async (_backend, threads) => {
      if (threads > 1) throw new Error('fake: threaded wasm build failed');
      return (states) => states.map((state) => leaf(state));
    },
  };

  const asked = adapterGpu.asked.next();
  const init = new WorkerEngine().init({ id: 1, modelUrl: 'model.onnx', modelSha256: 'sha-ladder' }, env);
  await asked;
  t.mock.timers.tick(DEFAULT_WEBGPU_TIMEOUT_MS);
  const reply = await init;
  assert.ok(isInitOk(reply), `expected an ok init reply, got ${JSON.stringify(reply)}`);
  assert.ok(reply.fallback, 'expected the init-time ladder to run');
  assert.equal(reply.threads, 1);
  assert.equal(reply.probeRecord.webgpuTimedOut, true, 'the ladder record must keep the WebGPU-timeout flag');
});

test('#4 review: a WebGPU timing run that never settles falls back to wasm within the same timeout', GUARD, async () => {
  const stuck = deferred<void>();
  const running = signal();
  const log = sessionLog();
  let runs = 0;
  const session: ProbeSession = {
    warmup: async () => {
      log.warmups++;
    },
    run: async () => {
      runs++;
      running.fire();
      await stuck.promise; // device lost after warm-up
    },
    release: () => {
      log.releases++;
      log.markReleased();
    },
  };
  const { factory } = makeFactory(async () => session);
  const timer = makeFakeTimer();

  const runStarted = running.next();
  const probe = probeBackend({ ...SHAPE, factory, gpu: { requestAdapter: async () => ADAPTER }, modelSha256: 'sha-run-hang', setTimer: timer.setTimer });
  await runStarted;
  timer.fire();
  const result = await probe;

  assert.equal(result.backend, 'wasm');
  assert.equal(result.record.timings?.webgpu, undefined);
  assert.equal(result.record.webgpuTimedOut, true);

  stuck.resolve();
  await log.released;
  assert.equal(runs, 1, 'no further timing run starts after the timeout');
  assert.equal(log.releases, 1, 'the session is released once the stalled run settles');
});
