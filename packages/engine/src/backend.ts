// Backend selection, session factory and device-probe cache (design doc
// section 3, section 8 Unit U5). THREAD DEFAULT and the selection ladder
// below follow KOM-1089's ticket text, which supersedes section 3.1/3.2's
// min(4, hardwareConcurrency - 1) and the multi-batch estimate. KOM-1098:
// the ladder compares ms PER POSITION at each backend's OPERATING batch
// (WebGPU B8, wasm multi-thread B4, wasm 1 thread B1) -- batch-1 latency
// picked wasm on a box where WebGPU B8 is ~3x cheaper per position. Never
// a fallback/software adapter, wasm multi-thread only when crossOriginIsolated.

import { fetchModelBytes } from './model_download.ts';
import type { ModelFetchFn } from './model_download.ts';
import type { OrtModule, OrtSession } from './ort_core.ts';

export type BackendKind = 'webgpu' | 'wasm';

// S-3 (design 3.2): every bucket is warmed untimed, cache hit or not, so a
// session is never cold at the first real move.
const BUCKETS: readonly number[] = [1, 2, 4, 8, 16];

const DEFAULT_MAX_AGE_MS = 30 * 24 * 60 * 60 * 1000;

// KOM-1214: how long a threads > 1 wasm session creation + warm-up is given
// before it is declared hung (the nested-worker-start failure this guards
// against neither resolves nor rejects, so a plain try/catch never sees it).
const DEFAULT_THREADS_TIMEOUT_MS = 10000;

// How long requestAdapter(), and separately a WebGPU session creation +
// warm-up + timing runs, may take before WebGPU counts as failed and the
// probe moves on to wasm. Loading the WebGPU build (SessionFactory.loadWebgpu)
// is not counted. Its own constant, not threadsTimeoutMs: that one carries
// the threads-timeout contract (typed error, fresh worker), while a WebGPU
// stall falls back in place. Same 10 s scale; all three bounded steps
// together (30 s) stay under KomugiClient's default 60 s init timeout.
const DEFAULT_WEBGPU_TIMEOUT_MS = 10000;

// Lifetime of a record flagged `webgpuTimedOut`: a stall can be transient
// (cold GPU process, busy machine), so WebGPU is retried after a day rather
// than after maxAgeMs.
const WEBGPU_TIMEOUT_MAX_AGE_MS = 24 * 60 * 60 * 1000;

// backendCacheKey's adapter id when requestAdapter() did not answer in time.
// Real ids are `vendor/architecture`, so it cannot collide with one.
const ADAPTER_TIMEOUT_ID = 'timeout';

// Structural shape of a WebGPU adapter -- only the fields this module reads
// (navigator.gpu's real GPUAdapter has many more). A software adapter says so
// with `isFallbackAdapter`: on the adapter in older browsers, only on its
// `info` in current Chromium.
export interface GpuAdapterLike {
  readonly isFallbackAdapter?: boolean;
  readonly info?: { readonly vendor?: string; readonly architecture?: string; readonly isFallbackAdapter?: boolean };
}

export interface GpuLike {
  requestAdapter(): Promise<GpuAdapterLike | null>;
}

// One probe-time session: untimed warm-up at a bucket shape, and a timed
// run at a given batch. The real implementation (makeOrtSessionFactory
// below) backs both with one onnxruntime-web InferenceSession; tests fake
// this directly, so no real model/tensor ever has to exist for U5's own
// acceptance.
export interface ProbeSession {
  warmup(bucket: number): Promise<void>;
  run(batch: number): Promise<void>;
  // Frees the session. Called only on a WebGPU session the probe gave up on
  // (it started, or its pending warm-up/timing run settled, after the
  // WebGPU timeout).
  release?(): Promise<void> | void;
}

// Builds the two candidate sessions. `setNumThreads` is called exactly once,
// before either `createWebgpu` or `createWasm` (S-2: the wasm runtime --
// shared by the WebGPU JSEP backend -- reads numThreads once, at its own
// first initialisation).
export interface SessionFactory {
  setNumThreads(threads: number): void;
  createWebgpu(): Promise<ProbeSession>;
  createWasm(): Promise<ProbeSession>;
  // Optional: loads what `createWebgpu` needs (the WebGPU build). The probe
  // awaits it before starting the WebGPU timeout, so a slow download is not
  // taken for a stalled GPU.
  loadWebgpu?(): Promise<void>;
}

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

// KOM-1098: the operating batch each backend is timed (and then run) at.
export const WEBGPU_BATCH = 8;
export const WASM_MT_BATCH = 4;

// One backend's probe measurement: median ms per position at `batch`.
export interface BackendTiming {
  batch: number;
  msPerPosition: number;
}

export interface BackendRecord {
  backend: BackendKind;
  threads: number;
  msPerPosition: Record<number, number>;
  chosenBatch: number;
  probedAt: number;
  // KOM-1098: per-backend timings of the probe that produced this record
  // (absent on worker.ts's fallback marks, which time nothing).
  timings?: { webgpu?: BackendTiming; wasm?: BackendTiming };
  // KOM-1098: the device-shape key this record was probed under, so a
  // relayed record (`cachedRecord`) from another device/model is a miss.
  key?: string;
  // Set on a record written by a probe in which a WebGPU step timed out (or
  // that skipped the adapter because an earlier request had timed out).
  // Such a record expires after one day instead of `maxAgeMs`.
  webgpuTimedOut?: boolean;
}

export interface ProbeResult extends BackendRecord {
  fromCache: boolean;
  // KOM-1098 relayable cache: the record the host should persist (and
  // relay back as `cachedRecord` next start) under `cacheKey`.
  record: BackendRecord;
  cacheKey: string;
}

export interface ProbeOptions {
  factory: SessionFactory;
  gpu?: GpuLike | undefined;
  isolated: boolean;
  hardwareConcurrency: number;
  threadsOverride?: number | undefined;
  // KOM-1214: a hard ceiling applied after the default/override is computed
  // (threads = min(that, maxThreads), never below 1) -- a host's way to force
  // 1 thread (or any lower cap) on the NEXT worker after a threads-timeout,
  // without touching `threadsOverride`'s own meaning.
  maxThreads?: number | undefined;
  modelSha256: string;
  storage?: StorageLike | undefined;
  // KOM-1098: a Web Worker has no localStorage -- the host page reads the
  // record it persisted (ProbeResult.record) and relays it here. Takes
  // precedence over `storage`; same expiry/key checks.
  cachedRecord?: BackendRecord | null | undefined;
  now?: (() => number) | undefined;
  maxAgeMs?: number;
  // KOM-1214: how long a threads > 1 wasm session creation + warm-up may run
  // before it is declared hung. Default DEFAULT_THREADS_TIMEOUT_MS. Never
  // applied at threads === 1 (no timer is even created).
  threadsTimeoutMs?: number | undefined;
  // How long requestAdapter(), and separately the WebGPU session creation +
  // warm-up (fresh or cached), may take before WebGPU counts as failed and
  // the probe falls back to wasm. Default DEFAULT_WEBGPU_TIMEOUT_MS.
  webgpuTimeoutMs?: number | undefined;
  // Test seam: overrides the timer backing the threads-timeout and WebGPU
  // timeout races, so tests can observe/short-circuit them without a real
  // setTimeout. Returns a canceller; the default wraps setTimeout/clearTimeout.
  setTimer?: ((callback: () => void, ms: number) => () => void) | undefined;
}

// Ticket THREAD DEFAULT (supersedes design 3.1's min(4, hc-1), F10 of the
// re-review): min(8, max(1, floor(hc / 2))) when cross-origin isolated,
// else 1 (wasm multi-thread needs SharedArrayBuffer, a hard capability gate
// no override can bypass). The site's device-tier benchmark found threads
// beyond the physical core count slower (4C/8T: 8 threads slower than 4),
// hence the floor(hc/2) rather than hc-1.
export function defaultThreads(hardwareConcurrency: number, isolated: boolean): number {
  if (!isolated) return 1;
  return Math.min(8, Math.max(1, Math.floor(hardwareConcurrency / 2)));
}

function effectiveThreads(opts: {
  hardwareConcurrency: number;
  isolated: boolean;
  threadsOverride?: number | undefined;
  maxThreads?: number | undefined;
}): number {
  if (!opts.isolated) return 1;
  const base = opts.threadsOverride ?? defaultThreads(opts.hardwareConcurrency, opts.isolated);
  const threads = Math.min(8, Math.max(1, Math.floor(base)));
  // KOM-1214: applied AFTER the default/override above -- a host-set ceiling
  // (e.g. maxThreads: 1 on the worker restarted after a threads-timeout),
  // never a replacement for it.
  if (opts.maxThreads === undefined) return threads;
  return Math.max(1, Math.min(threads, opts.maxThreads));
}

// KOM-1214: thrown when a threads > 1 wasm session create/warm-up does not
// settle within `threadsTimeoutMs` -- onnxruntime-web's wasm runtime reads
// numThreads once per worker, so a timed-out worker can never usefully
// retry itself; the host must start a FRESH worker with `maxThreads: 1`.
export class ThreadsTimeoutError extends Error {
  readonly code = 'threads-timeout' as const;
  readonly record: BackendRecord;

  constructor(record: BackendRecord) {
    super(
      'wasm multi-thread session creation/warm-up did not finish within the timeout; ' +
        'onnxruntime-web reads numThreads once per worker, so the host must start a ' +
        'fresh worker with maxThreads: 1',
    );
    this.name = 'ThreadsTimeoutError';
    this.record = record;
  }
}

function defaultSetTimer(callback: () => void, ms: number): () => void {
  const handle = setTimeout(callback, ms);
  return () => clearTimeout(handle);
}

// KOM-1214: races `work` (wasm session creation + warm-up) against a timer
// of `timeoutMs`, but only when `threads > 1` -- at threads === 1 no timer
// is ever created, so that path is byte-identical to before this existed.
// On timeout, builds and persists the KOM-1096 failure mark and rejects with
// `ThreadsTimeoutError` carrying it; the timer is always cleared on the
// `work` path, win or lose, so a settled probe never leaves a timer pending.
// `webgpuTimedOut` is copied onto the mark (see BackendRecord).
async function withThreadsTimeout<T>(
  threads: number,
  timeoutMs: number,
  setTimer: (callback: () => void, ms: number) => () => void,
  key: string,
  now: () => number,
  storage: StorageLike | undefined,
  webgpuTimedOut: boolean,
  work: () => Promise<T>,
): Promise<T> {
  if (threads <= 1) return work();
  const timer: { cancel: (() => void) | null } = { cancel: null };
  const timeout = new Promise<never>((_, reject) => {
    timer.cancel = setTimer(() => {
      const record: BackendRecord = {
        backend: 'wasm',
        threads: 1,
        msPerPosition: {},
        chosenBatch: 1,
        probedAt: now(),
        key,
        ...timeoutFlag(webgpuTimedOut),
      };
      writeCache(storage, key, record);
      reject(new ThreadsTimeoutError(record));
    }, timeoutMs);
  });
  try {
    return await Promise.race([work(), timeout]);
  } finally {
    timer.cancel?.();
  }
}

// Cache key (design 3.2): per device shape. Keyed on the real adapter's
// identity when one is available (so a GPU swap invalidates the entry), not
// on whether WebGPU ended up chosen.
export function backendCacheKey(opts: {
  modelSha256: string;
  adapter: GpuAdapterLike | null;
  hardwareConcurrency: number;
  isolated: boolean;
}): string {
  const adapterId = opts.adapter
    ? `${opts.adapter.info?.vendor ?? 'unknown'}/${opts.adapter.info?.architecture ?? 'unknown'}`
    : 'none';
  return cacheKeyWith(opts, adapterId);
}

function cacheKeyWith(
  opts: { modelSha256: string; hardwareConcurrency: number; isolated: boolean },
  adapterId: string,
): string {
  return `komugi.backend.v1:${opts.modelSha256}:${adapterId}:${opts.hardwareConcurrency}:${opts.isolated}`;
}

const TIMED_OUT: unique symbol = Symbol('timed out');

// Races `work` against a `ms` timer; the timer is cleared either way.
// `onTimeout` runs inside the timer callback, before anything awaiting the
// race resumes.
async function raceTimer<T>(
  work: Promise<T>,
  ms: number,
  setTimer: (callback: () => void, ms: number) => () => void,
  onTimeout?: () => void,
): Promise<T | typeof TIMED_OUT> {
  const timer: { cancel: (() => void) | null } = { cancel: null };
  const timeout = new Promise<typeof TIMED_OUT>((resolve) => {
    timer.cancel = setTimer(() => {
      onTimeout?.();
      resolve(TIMED_OUT);
    }, ms);
  });
  try {
    return await Promise.race([work, timeout]);
  } finally {
    timer.cancel?.();
  }
}

// requestAdapter retry (design 3.2 step 2): the first call can return null
// under headless Chromium and some drivers; a second call after a microtask
// has been observed to succeed. A fallback/software adapter is never used
// regardless of which attempt returned it -- it is a real, non-null
// response, just not one the ladder is allowed to pick. Both attempts
// together are bounded by `timeoutMs`; a rejection or a timeout means "no
// adapter" (`timedOut` tells the two apart for the cache key).
async function requestRealAdapter(
  gpu: GpuLike | undefined,
  timeoutMs: number,
  setTimer: (callback: () => void, ms: number) => () => void,
): Promise<{ adapter: GpuAdapterLike | null; timedOut: boolean }> {
  if (!gpu) return { adapter: null, timedOut: false };
  const request = (async (): Promise<GpuAdapterLike | null> => {
    for (let attempt = 0; attempt < 2; attempt++) {
      const adapter = await gpu.requestAdapter();
      if (adapter) return adapter.isFallbackAdapter || adapter.info?.isFallbackAdapter ? null : adapter;
    }
    return null;
  })();
  try {
    const adapter = await raceTimer(request, timeoutMs, setTimer);
    return adapter === TIMED_OUT ? { adapter: null, timedOut: true } : { adapter, timedOut: false };
  } catch {
    return { adapter: null, timedOut: false };
  }
}

async function warmupAll(session: ProbeSession): Promise<void> {
  for (const bucket of BUCKETS) await session.warmup(bucket);
}

function releaseQuietly(session: ProbeSession): void {
  try {
    void Promise.resolve(session.release?.()).catch(() => undefined);
  } catch {
    // best effort: the session is abandoned either way
  }
}

function timeoutFlag(webgpuTimedOut: boolean): { webgpuTimedOut?: boolean } {
  return webgpuTimedOut ? { webgpuTimedOut: true } : {};
}

// Loads the WebGPU build (untimed), then creates, warms and `measure`s a
// WebGPU session within `timeoutMs`; TIMED_OUT on timeout. After the timeout
// no further warm-up or run starts, and the session is released as soon as
// it exists and nothing of it is pending. Errors propagate as before.
async function startWebgpu<T>(
  factory: SessionFactory,
  timeoutMs: number,
  setTimer: (callback: () => void, ms: number) => () => void,
  measure: (session: ProbeSession) => Promise<T>,
): Promise<T | typeof TIMED_OUT> {
  await factory.loadWebgpu?.();
  const state = { timedOut: false };
  const work = (async (): Promise<T> => {
    const session = await factory.createWebgpu();
    const stopped = (): Promise<never> => Promise.reject(new Error('backend.ts: WebGPU start timed out'));
    const guarded: ProbeSession = {
      warmup: (bucket) => (state.timedOut ? stopped() : session.warmup(bucket)),
      run: (batch) => (state.timedOut ? stopped() : session.run(batch)),
    };
    try {
      await warmupAll(guarded);
      return await measure(guarded);
    } finally {
      if (state.timedOut) releaseQuietly(session);
    }
  })();
  return raceTimer(work, timeoutMs, setTimer, () => {
    state.timedOut = true;
  });
}

// Median of 3 per-position timings at `batch` (design 3.2 step 3/4: "times 3
// runs... keeps the median ms per position"). KOM-1098: one extra untimed
// run at the timed batch first -- on top of the bucket warm-up -- so a
// first-run shader compile/allocation at that shape never lands in a sample.
async function medianMsPerPosition(
  session: ProbeSession,
  batch: number,
  now: () => number,
): Promise<number> {
  await session.run(batch);
  const samples: number[] = [];
  for (let i = 0; i < 3; i++) {
    const start = now();
    await session.run(batch);
    samples.push((now() - start) / batch);
  }
  samples.sort((a, b) => a - b);
  return samples[1]!;
}

// wasm's operating batch: on 1 thread batching buys nothing (design
// preamble), so B4 only when multi-thread is actually in play.
function wasmBatch(threads: number): number {
  return threads > 1 ? WASM_MT_BATCH : 1;
}

// A record that carries no timings is a failure mark (worker.ts's
// `writeFallbackCache`, or this module's own wasm multi-thread failure
// below): its `threads` is a ceiling learned from a failure, not a setting.
function isFailureMark(record: BackendRecord): boolean {
  return Object.keys(record.msPerPosition ?? {}).length === 0;
}

// The ladder itself (KOM-1098): WebGPU on a real adapter if its ms per
// position at B8 beats wasm's at its operating batch; otherwise wasm. wasm
// is always timed (it is always available and is the fallback target),
// WebGPU only when a real adapter was obtained. A wasm failure at threads >
// 1 yields a threads=1 failure mark (numThreads is read once per worker, so
// the 1-thread retry is the builder's / next start's job) unless WebGPU
// already measured fine. A WebGPU start (creation, warm-up, timing) that
// stalls past `webgpuTimeoutMs` counts as a WebGPU failure, and every record
// this probe returns then carries `webgpuTimedOut` (as it does when the
// caller passes `webgpuTimedOut` in).
async function runProbe(
  factory: SessionFactory,
  adapter: GpuAdapterLike | null,
  threads: number,
  now: () => number,
  key: string,
  threadsTimeoutMs: number,
  webgpuTimeoutMs: number,
  setTimer: (callback: () => void, ms: number) => () => void,
  storage: StorageLike | undefined,
  webgpuTimedOut: boolean,
): Promise<BackendRecord> {
  let webgpu: BackendTiming | undefined;
  let timedOut = webgpuTimedOut;
  if (adapter) {
    try {
      const measured = await startWebgpu(factory, webgpuTimeoutMs, setTimer, (session) =>
        medianMsPerPosition(session, WEBGPU_BATCH, now),
      );
      if (measured === TIMED_OUT) timedOut = true;
      else webgpu = { batch: WEBGPU_BATCH, msPerPosition: measured };
    } catch {
      webgpu = undefined; // session creation, warm-up or timing failed -> fall through to wasm
    }
  }

  let wasm: BackendTiming | undefined;
  const batch = wasmBatch(threads);
  try {
    const wasmSession = await withThreadsTimeout(threads, threadsTimeoutMs, setTimer, key, now, storage, timedOut, async () => {
      const session = await factory.createWasm();
      await warmupAll(session);
      return session;
    });
    wasm = { batch, msPerPosition: await medianMsPerPosition(wasmSession, batch, now) };
  } catch (error) {
    // KOM-1214: a threads-timeout is never swallowed into a fallback choice
    // (even one already measured fine for WebGPU) -- the host must restart
    // in a fresh worker, never retry/re-probe in this one.
    if (error instanceof ThreadsTimeoutError) throw error;
    if (webgpu === undefined) {
      if (threads <= 1) throw error;
      return { backend: 'wasm', threads: 1, msPerPosition: {}, chosenBatch: 1, probedAt: now(), key, ...timeoutFlag(timedOut) };
    }
  }

  const timings: { webgpu?: BackendTiming; wasm?: BackendTiming } = {};
  if (webgpu !== undefined) timings.webgpu = webgpu;
  if (wasm !== undefined) timings.wasm = wasm;

  if (webgpu !== undefined && (wasm === undefined || webgpu.msPerPosition < wasm.msPerPosition)) {
    return {
      backend: 'webgpu',
      threads,
      msPerPosition: { [WEBGPU_BATCH]: webgpu.msPerPosition },
      chosenBatch: WEBGPU_BATCH,
      probedAt: now(),
      timings,
      key,
    };
  }

  const wasmTiming = wasm as BackendTiming;
  return {
    backend: 'wasm',
    threads,
    msPerPosition: { [batch]: wasmTiming.msPerPosition },
    chosenBatch: batch,
    probedAt: now(),
    timings,
    key,
    ...timeoutFlag(timedOut),
  };
}

function readCache(storage: StorageLike | undefined, key: string): BackendRecord | null {
  if (!storage) return null;
  try {
    const raw = storage.getItem(key);
    if (!raw) return null;
    return JSON.parse(raw) as BackendRecord;
  } catch {
    return null; // a corrupt or inaccessible entry is treated as a miss, not a crash
  }
}

function writeCache(storage: StorageLike | undefined, key: string, record: BackendRecord): void {
  if (!storage) return;
  try {
    storage.setItem(key, JSON.stringify(record));
  } catch {
    // localStorage can throw (quota, private mode); losing the cache just costs the next load a re-probe.
  }
}

// A relayed record is only usable if it is well-formed and (when it says)
// was probed under this call's device-shape key.
function relayedRecord(record: BackendRecord | null | undefined, key: string): BackendRecord | null {
  if (!record || typeof record !== 'object') return null;
  if (record.backend !== 'webgpu' && record.backend !== 'wasm') return null;
  if (typeof record.probedAt !== 'number' || typeof record.threads !== 'number') return null;
  if (record.key !== undefined && record.key !== key) return null;
  return record;
}

// The device probe and its cache (design 3.2). `threads` is the value
// actually in effect for this call -- on a cache hit it is recomputed
// fresh, not read back from the stored record, since a "threads" setting
// change is meant to take effect at the next worker start (S-2), which this
// call represents. Exception (KOM-1096 known gap, KOM-1098): a failure
// mark's threads is a ceiling, so after a multi-thread failure the next
// start stays at 1 thread until the mark expires. Likewise a requestAdapter()
// that timed out keys its record ADAPTER_TIMEOUT_ID, and while that record is
// fresh (one day: it carries `webgpuTimedOut`) the adapter is not asked again.
export async function probeBackend(opts: ProbeOptions): Promise<ProbeResult> {
  const now = opts.now ?? Date.now;
  const maxAge = opts.maxAgeMs ?? DEFAULT_MAX_AGE_MS;
  const threadsTimeoutMs = opts.threadsTimeoutMs ?? DEFAULT_THREADS_TIMEOUT_MS;
  const webgpuTimeoutMs = opts.webgpuTimeoutMs ?? DEFAULT_WEBGPU_TIMEOUT_MS;
  const setTimer = opts.setTimer ?? defaultSetTimer;
  const relayed = opts.cachedRecord !== undefined;
  const lookup = (key: string): BackendRecord | null => {
    const stored = relayed ? relayedRecord(opts.cachedRecord, key) : readCache(opts.storage, key);
    if (!stored) return null;
    const age = stored.webgpuTimedOut === true ? Math.min(maxAge, WEBGPU_TIMEOUT_MAX_AGE_MS) : maxAge;
    return now() - stored.probedAt < age ? stored : null;
  };

  const stalledKey = cacheKeyWith(opts, ADAPTER_TIMEOUT_ID);
  let adapter: GpuAdapterLike | null = null;
  let key: string;
  if (opts.gpu && lookup(stalledKey)?.key === stalledKey) {
    key = stalledKey;
  } else {
    const outcome = await requestRealAdapter(opts.gpu, webgpuTimeoutMs, setTimer);
    adapter = outcome.adapter;
    key = outcome.timedOut
      ? stalledKey
      : backendCacheKey({
          modelSha256: opts.modelSha256,
          adapter,
          hardwareConcurrency: opts.hardwareConcurrency,
          isolated: opts.isolated,
        });
  }
  const cached = lookup(key);

  let threads = effectiveThreads(opts);
  if (cached && isFailureMark(cached)) threads = Math.max(1, Math.min(threads, cached.threads));
  // S-2: exactly once, before any session is created.
  opts.factory.setNumThreads(threads);

  // Records under stalledKey always carry the flag.
  const adapterStalled = key === stalledKey;
  // A cached webgpu backend whose start stalled: the re-probe below skips
  // WebGPU (a second attempt would wait on the same stalled start).
  let webgpuStalled = false;
  if (cached) {
    try {
      if (cached.backend === 'wasm') {
        const flagged = adapterStalled || cached.webgpuTimedOut === true;
        await withThreadsTimeout(threads, threadsTimeoutMs, setTimer, key, now, opts.storage, flagged, async () => {
          const session = await opts.factory.createWasm();
          await warmupAll(session);
          return session;
        });
      } else {
        if (!adapter) throw new Error('backend.ts: cached backend is webgpu but no real adapter is available');
        webgpuStalled = (await startWebgpu(opts.factory, webgpuTimeoutMs, setTimer, async () => undefined)) === TIMED_OUT;
        if (webgpuStalled) throw new Error('backend.ts: cached webgpu session did not start within the timeout');
      }
      const record: BackendRecord = { ...cached, key };
      // wasm's batch follows the threads in effect now, not the probe's.
      const chosenBatch = cached.backend === 'wasm' ? wasmBatch(threads) : cached.chosenBatch;
      return { ...cached, threads, chosenBatch, fromCache: true, record, cacheKey: key };
    } catch (error) {
      // KOM-1214: a threads-timeout on the cached-record path never falls
      // through to a re-probe either -- same "fresh worker only" rule.
      if (error instanceof ThreadsTimeoutError) throw error;
      // The cached backend no longer works on this device/session -- re-probe fully, below.
    }
  }

  const record = await runProbe(
    opts.factory,
    webgpuStalled ? null : adapter,
    threads,
    now,
    key,
    threadsTimeoutMs,
    webgpuTimeoutMs,
    setTimer,
    opts.storage,
    adapterStalled || webgpuStalled,
  );
  writeCache(opts.storage, key, record);
  return { ...record, fromCache: false, record, cacheKey: key };
}

// What makeOrtSessionFactory needs to fetch a model URL: only the fields it
// reads, so a test can inject one. `headers` and `body` are optional; the
// download is bounded by MAX_UNSIZED_MODEL_BYTES (model_download.ts).
export type ModelFetchLike = ModelFetchFn;

export interface OrtSessionFactoryOptions {
  // Forwarded to every InferenceSession.create; absent defaults to 3
  // (errors only).
  logSeverityLevel?: number;
  // The model's SHA-256 as 64 hex digits. Required with a model URL;
  // checked against bytes too when given.
  sha256?: string;
  // Fetches a model URL; default globalThis.fetch.
  fetch?: ModelFetchLike;
}

function codedError(code: string, message: string): Error & { code: string } {
  const error = new Error(message) as Error & { code: string };
  error.code = code;
  return error;
}

function hexOf(digest: ArrayBuffer): string {
  return Array.from(new Uint8Array(digest))
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

// The real SessionFactory: one onnxruntime-web model, two execution-provider
// sessions (design 3.1/2.2's "one dynamic ONNX model"). `ort` is loaded by
// the caller exactly as ort_browser.ts's loadOrtSessionBrowser already does
// (a caller-supplied browser ESM URL, no vendor filesystem path, no
// bundler); this module only ever receives the already-imported module, so
// it stays loadable as a worker script as-is.
//
// Sessions are only ever created from verified bytes. A model URL needs
// `options.sha256` (a TypeError otherwise, at once): the model is fetched
// once, on the first create, and checked; a failed fetch rejects every
// create with code 'model-fetch', a mismatch with 'sha-mismatch'. Bytes are
// taken as already verified by the caller, and checked too when `sha256` is
// given. The factory keeps its own copy of the model and hands each create
// a fresh copy of that: with `env.wasm.proxy = true`, onnxruntime-web
// transfers the model's buffer to its proxy worker, which would otherwise
// detach it for the next session and for the caller.
export function makeOrtSessionFactory(
  ort: OrtModule,
  modelUrl: string,
  obsShape: readonly number[],
  options: OrtSessionFactoryOptions & { sha256: string },
): SessionFactory;
export function makeOrtSessionFactory(
  ort: OrtModule,
  modelBytes: Uint8Array,
  obsShape: readonly number[],
  options?: OrtSessionFactoryOptions,
): SessionFactory;
export function makeOrtSessionFactory(
  ort: OrtModule,
  model: string | Uint8Array,
  obsShape: readonly number[],
  options?: OrtSessionFactoryOptions,
): SessionFactory {
  const logSeverityLevel = options?.logSeverityLevel ?? 3;
  const rowSize = obsShape.reduce((a, b) => a * b, 1);
  const sha256: unknown = options?.sha256;
  if (sha256 !== undefined && (typeof sha256 !== 'string' || !/^[0-9a-fA-F]{64}$/.test(sha256))) {
    throw new TypeError(`makeOrtSessionFactory: options.sha256 must be 64 hex digits, got ${String(sha256)}`);
  }
  if (typeof model === 'string' && sha256 === undefined) {
    throw new TypeError(
      'makeOrtSessionFactory: a model URL needs options.sha256, so the fetched bytes are verified before any session ' +
        'is created (or pass model bytes you have verified)',
    );
  }
  const expected = typeof sha256 === 'string' ? sha256.toLowerCase() : null;

  async function loadVerified(): Promise<Uint8Array<ArrayBuffer>> {
    // The factory's own copy: what is hashed is what every session gets,
    // whatever the caller later does with its bytes.
    const bytes = typeof model === 'string' ? await fetchModelBytes(options?.fetch ?? (globalThis.fetch as unknown as ModelFetchLike), model) : model.slice();
    if (expected !== null) {
      if (globalThis.crypto?.subtle === undefined) {
        throw codedError('init-failed', 'model verification needs crypto.subtle, which requires a secure context');
      }
      const digest = hexOf(await globalThis.crypto.subtle.digest('SHA-256', bytes));
      if (digest !== expected) throw codedError('sha-mismatch', `model sha256 mismatch: expected ${expected}, got ${digest}`);
    }
    return bytes;
  }

  // One fetch and check, shared by both sessions; each create gets a fresh
  // copy, since onnxruntime-web's proxy (`env.wasm.proxy`) transfers it.
  let verified: Promise<Uint8Array<ArrayBuffer>> | null = null;
  async function modelForSession(): Promise<Uint8Array<ArrayBuffer>> {
    verified ??= loadVerified();
    return (await verified).slice();
  }

  function probeSessionOf(session: OrtSession): ProbeSession {
    return {
      async warmup(bucket: number): Promise<void> {
        const data = new Float32Array(rowSize * bucket);
        const tensor = new ort.Tensor('float32', data, [bucket, ...obsShape]);
        await session.run({ obs: tensor });
      },
      async run(batch: number): Promise<void> {
        const data = new Float32Array(rowSize * batch);
        const tensor = new ort.Tensor('float32', data, [batch, ...obsShape]);
        await session.run({ obs: tensor });
      },
      async release(): Promise<void> {
        await session.release?.();
      },
    };
  }

  return {
    setNumThreads(threads: number): void {
      ort.env.wasm.numThreads = threads;
    },
    async createWebgpu(): Promise<ProbeSession> {
      const session = await ort.InferenceSession.create(await modelForSession(), { executionProviders: ['webgpu'], logSeverityLevel });
      return probeSessionOf(session);
    },
    async createWasm(): Promise<ProbeSession> {
      const session = await ort.InferenceSession.create(await modelForSession(), { executionProviders: ['wasm'], logSeverityLevel });
      return probeSessionOf(session);
    },
  };
}
