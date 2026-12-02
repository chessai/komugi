// KOM-1185 unit 4b (design docs/design/ts-engine-library.md section 4.2
// "The split", section 7.1 AC4, section 8 failure contract): the real
// `postMessage` dispatch a worker entry needs -- `init`/`ponderSettings`/
// `ponderNow`/search routing, a FIFO so a search never races an in-flight
// `init`, and typed-error replies instead of the old eager
// `currentBatchEvaluator ?? defaultBatchEvaluator()` read that could hand a
// real search a hash-based fake move (review F2). Side-effect free on
// import -- only `installWorkerHost(scope, ...)` does anything.
//
// Unit 4b2 (section 5.2): the default `makeInitEnv` obtains the model
// bytes -- from `request.modelBytes` when present (no fetch at all), else
// by fetching `modelUrl` -- sha256-verifies them against `modelSha256`, and
// wires `ort_core.ts`'s `makeOrtBackend` from the request's `ortAssets` --
// no storage access in the worker at all (the page relays
// `cachedRecord`/`probeRecord` instead).

import type { BackendKind, GpuLike } from './backend.ts';
import { WorkerEngine } from './engine.ts';
import type { WorkerInitEnv } from './engine.ts';
import type { OrtModule } from './ort_core.ts';
import { makeOrtBackend } from './ort_core.ts';
import { MAX_UNSIZED_MODEL_BYTES } from './model_limits.ts';
import { observationSize } from './observation.ts';
import type { ScoreTerminalHook } from './rules_config.ts';
import type {
  WorkerAnalyzeRequest,
  WorkerInitRequest,
  WorkerLevelRequest,
  WorkerOutgoingMessage,
  WorkerPonderNowRequest,
  WorkerPonderSettingsRequest,
  WorkerReplyErr,
  WorkerRequest,
  WorkerStopRequest,
  WorkerUnreadableReply,
} from './protocol.ts';

// What a real Worker global (or a test's fake one) needs to offer --
// registering with `addEventListener`, never `onmessage =` (installing
// twice must compose, not clobber). The 'messageerror' listener acts only
// on an event whose `type` is 'messageerror', as a real worker global
// dispatches it, so a scope that hands every listener every message still
// works.
export interface WorkerScopeLike {
  addEventListener(type: 'message' | 'messageerror', listener: (event: { data: unknown }) => void): void;
  postMessage(reply: WorkerOutgoingMessage): void;
}

// What `installWorkerHost`'s default `makeInitEnv` needs to fetch the model
// -- narrower than the real `fetch`/`Response` DOM types (only the fields
// this module reads), so a test can inject one with no real network.
// `headers` and `body` are optional: a response without `body` is read
// with `arrayBuffer()`.
export interface FetchLike {
  (url: string): Promise<{
    ok: boolean;
    status: number;
    arrayBuffer(): Promise<ArrayBuffer>;
    headers?: { get(name: string): string | null };
    body?: ReadableStream<Uint8Array> | null;
  }>;
}

type FetchResponse = Awaited<ReturnType<FetchLike>>;

function tooLargeError(url: string): Error & { code: string } {
  return typedError('model-fetch', `model at ${url} is larger than ${MAX_UNSIZED_MODEL_BYTES} bytes, the limit for a model fetched by the worker`);
}

// The worker's own model download, bounded by MAX_UNSIZED_MODEL_BYTES (it
// has no declared size to stop at): a Content-Length over the limit is
// refused before reading, a streamed body is cancelled as soon as it
// passes it, and a non-streamed body over it is rejected. Every failure is
// 'model-fetch', before anything is hashed.
async function readModelBody(response: FetchResponse, url: string): Promise<Uint8Array<ArrayBuffer>> {
  const encoding = response.headers?.get('content-encoding') ?? null;
  const declared = encoding === null || encoding === 'identity' ? Number(response.headers?.get('content-length') ?? NaN) : NaN;
  if (Number.isFinite(declared) && declared > MAX_UNSIZED_MODEL_BYTES) {
    await response.body?.cancel().catch(() => undefined);
    throw tooLargeError(url);
  }
  const reader = response.body?.getReader();
  if (reader === undefined) {
    let raw: ArrayBuffer;
    try {
      raw = await response.arrayBuffer();
    } catch (error) {
      throw typedError('model-fetch', `model read failed for ${url}: ${errorMessage(error)}`);
    }
    if (raw.byteLength > MAX_UNSIZED_MODEL_BYTES) throw tooLargeError(url);
    return new Uint8Array(raw);
  }
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    let next: ReadableStreamReadResult<Uint8Array>;
    try {
      next = await reader.read();
    } catch (error) {
      throw typedError('model-fetch', `model stream failed for ${url}: ${errorMessage(error)}`);
    }
    if (next.done) break;
    if (loaded + next.value.byteLength > MAX_UNSIZED_MODEL_BYTES) {
      await reader.cancel().catch(() => undefined);
      throw tooLargeError(url);
    }
    chunks.push(next.value);
    loaded += next.value.byteLength;
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

// `options.makeInitEnv` overrides the default `makeInitEnv` wholesale (a
// test, or a host with its own asset-loading story); `loadOrt`/`fetch`/
// `gpu` are the injectables the DEFAULT below is actually built from --
// unused when `makeInitEnv` is supplied.
export interface WorkerHostOptions {
  makeInitEnv?: (request: WorkerInitRequest) => Promise<WorkerInitEnv>;
  loadOrt?: (kind: BackendKind) => Promise<OrtModule>;
  fetch?: FetchLike;
  gpu?: GpuLike;
  // KOM-1203 unit 6 (section 4): engine-scoped terminal-scoring hook for
  // behaviour no public RulesProfile covers -- never per-request (it cannot
  // cross postMessage), installed once on the WorkerEngine this host builds.
  scoreTerminal?: ScoreTerminalHook | undefined;
}

type IncomingMessage =
  | WorkerRequest
  | WorkerLevelRequest
  | WorkerAnalyzeRequest
  | WorkerInitRequest
  | WorkerPonderSettingsRequest
  | WorkerPonderNowRequest
  | WorkerStopRequest;

function isEngineMessage(data: unknown): data is IncomingMessage {
  if (typeof data !== 'object' || data === null) return false;
  const id = (data as Record<string, unknown>).id;
  return typeof id === 'string' || typeof id === 'number';
}

const ENGINE_MESSAGE_TYPES: ReadonlySet<unknown> = new Set(['init', 'ponderSettings', 'ponderNow', 'stop']);

// An object meant as an engine request even though its `id` is unusable:
// it has an `id` key, an engine `type`, or a search's `fen`. Anything else
// is left to a host's own listeners, as the README allows.
function looksLikeEngineMessage(data: unknown): data is Record<string, unknown> {
  if (typeof data !== 'object' || data === null || Array.isArray(data)) return false;
  return 'id' in data || 'fen' in data || ENGINE_MESSAGE_TYPES.has((data as { type?: unknown }).type);
}

// A thrown `makeInitEnv` error may carry its own `code` (section 8's
// 'model-fetch'/'sha-mismatch', unit 4b2); anything else -- including the
// default's own rejection -- is 'init-failed'.
function initErrorCode(error: unknown): string {
  if (typeof error === 'object' && error !== null) {
    const code = (error as { code?: unknown }).code;
    if (typeof code === 'string') return code;
  }
  return 'init-failed';
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function typedError(code: string, message: string): Error & { code: string } {
  const error = new Error(message) as Error & { code: string };
  error.code = code;
  return error;
}

// `OrtModule`'s structural check (section 5.2's loadOrt contract): the
// three members every call site here actually touches. The real
// onnxruntime-web ESM build's namespace object carries these directly; a
// module whose namespace lacks them but carries a `default` (some bundler
// interop shapes) is checked there instead.
//
// KOM-1225: real onnxruntime-web (1.31.1, verified in-browser) exports
// `InferenceSession` as a CLASS -- `typeof InferenceSession === 'function'`,
// not `'object'`. Only the fake test modules were object-shaped, so this
// accepts either, as long as `create` is callable.
export function isOrtModule(candidate: unknown): candidate is OrtModule {
  if (typeof candidate !== 'object' || candidate === null) return false;
  const mod = candidate as Record<string, unknown>;
  const env = mod.env as { wasm?: unknown } | undefined;
  const inferenceSession = mod.InferenceSession as { create?: unknown } | undefined;
  const inferenceSessionShape = typeof inferenceSession === 'function' || (typeof inferenceSession === 'object' && inferenceSession !== null);
  return (
    typeof env === 'object' &&
    env !== null &&
    typeof env.wasm === 'object' &&
    env.wasm !== null &&
    inferenceSessionShape &&
    typeof inferenceSession?.create === 'function' &&
    typeof mod.Tensor === 'function'
  );
}

// The default `loadOrt` (section 5.2): a literal bare-specifier dynamic
// `import()` per kind -- WebGPU ships as a separate onnxruntime-web build,
// loaded only when this is actually called for 'webgpu'. `onnxruntime-web`
// is an optional peer dependency, not installed for this package's own
// typecheck/tests (`test/syntax.test.ts` loads every `src` module with no
// `node_modules` present), so each import() is lazy (inside this function,
// never at module top level) and `@ts-ignore`d, not `@ts-expect-error`d --
// the latter would start failing the moment the package IS installed.
async function defaultLoadOrt(kind: BackendKind): Promise<OrtModule> {
  let imported: unknown;
  if (kind === 'webgpu') {
    // @ts-ignore -- optional peer dependency, absent at typecheck; checked structurally below
    imported = await import('onnxruntime-web/webgpu');
  } else {
    // @ts-ignore -- optional peer dependency, absent at typecheck; checked structurally below
    imported = await import('onnxruntime-web/wasm');
  }
  const candidate = isOrtModule(imported) ? imported : (imported as { default?: unknown }).default;
  if (!isOrtModule(candidate)) {
    throw typedError('init-failed', `onnxruntime-web/${kind} did not export the expected ORT module shape`);
  }
  return candidate;
}

function hexDigest(bytes: ArrayBuffer): string {
  return Array.from(new Uint8Array(bytes))
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

// Section 5.2's model-bytes pipeline: obtain the model bytes either from
// `request.modelBytes` (moved via the postMessage transfer list -- no fetch
// at all) or by fetching `modelUrl` (never through `WorkerInitEnv.storage`
// -- there is no storage access in the worker at all, section 4.2/8), then
// sha256 the bytes and compare against `modelSha256` BEFORE anything is
// loaded or a session created, then hand the verified bytes to
// `makeOrtBackend`. `options.gpu`/navigator's own `gpu`/
// `hardwareConcurrency` and `crossOriginIsolated` are read here, once, as
// plain values -- never a storage read.
function buildDefaultMakeInitEnv(options: WorkerHostOptions): (request: WorkerInitRequest) => Promise<WorkerInitEnv> {
  const loadOrt = options.loadOrt ?? defaultLoadOrt;
  const doFetch = options.fetch ?? (globalThis.fetch as unknown as FetchLike);

  return async (request: WorkerInitRequest): Promise<WorkerInitEnv> => {
    if (!request.ortAssets) {
      throw typedError('init-failed', 'init request is missing ortAssets');
    }
    const ortAssets = request.ortAssets;

    // KOM-1226: validated before anything is fetched/created -- an
    // out-of-range level is a request error, never silently clamped.
    const ortLogSeverityLevel = request.ortLogSeverityLevel;
    if (
      ortLogSeverityLevel !== undefined &&
      (!Number.isInteger(ortLogSeverityLevel) || ortLogSeverityLevel < 0 || ortLogSeverityLevel > 4)
    ) {
      throw typedError('init-failed', `ortLogSeverityLevel must be an integer between 0 and 4, got ${ortLogSeverityLevel}`);
    }

    let modelBytes: Uint8Array<ArrayBuffer>;
    if (request.modelBytes !== undefined) {
      if (Object.prototype.toString.call(request.modelBytes) !== '[object ArrayBuffer]') {
        throw typedError('init-failed', 'modelBytes must be an ArrayBuffer');
      }
      if (request.modelBytes.byteLength === 0) {
        throw typedError('init-failed', 'modelBytes is empty');
      }
      modelBytes = new Uint8Array(request.modelBytes);
    } else {
      let response: FetchResponse;
      try {
        response = await doFetch(request.modelUrl);
      } catch (error) {
        throw typedError('model-fetch', `model fetch failed for ${request.modelUrl}: ${errorMessage(error)}`);
      }
      if (!response.ok) {
        throw typedError('model-fetch', `model fetch for ${request.modelUrl} returned status ${response.status}`);
      }
      modelBytes = await readModelBody(response, request.modelUrl);
    }

    const digest = hexDigest(await globalThis.crypto.subtle.digest('SHA-256', modelBytes));
    const expected = request.modelSha256.toLowerCase();
    if (digest !== expected) {
      throw typedError('sha-mismatch', `model sha256 mismatch: expected ${expected}, got ${digest}`);
    }

    const { sessionFactory, createBatchBackend } = makeOrtBackend({
      loadOrt,
      ortAssets,
      modelBytes,
      obsShape: observationSize(),
      ...(ortLogSeverityLevel !== undefined ? { ortLogSeverityLevel } : {}),
    });

    const nav = (globalThis as { navigator?: { gpu?: GpuLike; hardwareConcurrency?: number } }).navigator;
    const isolated = (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === true;

    return {
      sessionFactory,
      createBatchBackend,
      // No WebGPU build to load means no adapter request (and a no-adapter
      // cache key): WebGPU could never be chosen anyway.
      gpu: ortAssets.webgpu !== undefined ? (options.gpu ?? nav?.gpu) : undefined,
      isolated,
      hardwareConcurrency: nav?.hardwareConcurrency ?? 1,
    };
  };
}

// What every search consults instead of racing `init`: `ok: true` once an
// `init` has actually installed a real evaluator, `ok: false` with the
// code/message a following search should relay otherwise.
type InitOutcome = { ok: true } | { ok: false; err: string; code: string };

const NOT_INITIALIZED = { ok: false as const, err: 'no init was ever sent', code: 'not-initialized' };

// Registers a single `message` listener and owns the FIFO promise chain
// (design 4.2's F2 fix) that makes "every search waits for the latest init
// to settle" true regardless of arrival order. No top-level side effects --
// nothing here runs before this function is actually called.
export function installWorkerHost(scope: WorkerScopeLike, options: WorkerHostOptions = {}): void {
  // KOM-1195 design section 4 (U4b/U5): `engine.ts` has no `self` reference,
  // so it calls this option instead of posting directly.
  const engine = new WorkerEngine({
    scoreTerminal: options.scoreTerminal,
    onProgress: (e) => scope.postMessage(e),
  });
  const makeInitEnv = options.makeInitEnv ?? buildDefaultMakeInitEnv(options);

  // Reassigned synchronously by `handleInit` before any `await`, so a
  // search dispatched right after an `init` (both handled synchronously,
  // one `message` event at a time) always captures the NEW chain, never
  // the stale one.
  let initChain: Promise<InitOutcome> = Promise.resolve(NOT_INITIALIZED);

  async function handleInit(request: WorkerInitRequest): Promise<void> {
    const previous = initChain;
    initChain = previous.then(async (): Promise<InitOutcome> => {
      let env: WorkerInitEnv;
      try {
        env = await makeInitEnv(request);
      } catch (error) {
        const code = initErrorCode(error);
        const message = errorMessage(error);
        const reply: WorkerReplyErr = { id: request.id, err: message, code };
        scope.postMessage(reply);
        return { ok: false, err: message, code };
      }
      const reply = await engine.queueInit(request, env);
      scope.postMessage(reply);
      if ('err' in reply) return { ok: false, err: reply.err, code: reply.code ?? 'init-failed' };
      // KOM-1226: every later reply's stats.model_sha256 must carry the
      // init-verified sha, not the null this host's engine started with.
      engine.setVerifiedModelSha256(request.modelSha256);
      return { ok: true };
    });
    await initChain;
  }

  // KOM-1195 design section 3 (U5): `target` was already opened
  // SYNCHRONOUSLY by the listener below, before this async function's first
  // await -- a `stop` arriving while the request is still queued/
  // initialising still finds its target.
  async function handleSearch(
    request: WorkerRequest | WorkerLevelRequest | WorkerAnalyzeRequest,
    target: Exclude<ReturnType<typeof engine.openStopTarget>, WorkerReplyErr>,
  ): Promise<void> {
    const outcome = await initChain;
    if (!outcome.ok) {
      const reply: WorkerReplyErr = { id: request.id, err: outcome.err, code: outcome.code };
      scope.postMessage(reply);
      return;
    }
    // `init` settled ok -- `currentBatchEvaluator` is the real evaluator it
    // installed. Never `engine.defaultBatchEvaluator()`: that is the
    // hash-based fake move the product rule (section 8) bans here.
    const evaluator = engine.currentBatchEvaluator;
    if (evaluator === null) {
      const reply: WorkerReplyErr = { id: request.id, err: NOT_INITIALIZED.err, code: NOT_INITIALIZED.code };
      scope.postMessage(reply);
      return;
    }
    scope.postMessage(await engine.handleFast(request, evaluator, target));
  }

  scope.addEventListener('message', (event) => {
    const data = event.data;
    if (!isEngineMessage(data)) {
      if (looksLikeEngineMessage(data)) {
        const kind = typeof data.type === 'string' ? data.type : 'search';
        const reply: WorkerUnreadableReply = { id: null, err: `${kind} message has no string or number id` };
        scope.postMessage(reply);
      }
      return;
    }
    if ('type' in data) {
      if (data.type === 'init') {
        void handleInit(data);
        return;
      }
      if (data.type === 'ponderSettings') {
        scope.postMessage(engine.handlePonderSettings(data));
        return;
      }
      if (data.type === 'ponderNow') {
        scope.postMessage(engine.handlePonderNow(data));
        return;
      }
      // KOM-1195 design section 3 (U5): `handleStop` never posts the target
      // search's reply, only one `WorkerStopReply` for THIS message, right
      // away -- the search's own reply (if any) follows later, from
      // `handleSearch` below.
      if (data.type === 'stop') {
        scope.postMessage(engine.handleStop(data));
        return;
      }
      // review NIT (i): explicit dispatch, not a ponderNow fallthrough -- an
      // unrecognised `type` (isEngineMessage only checks `id`) gets its own
      // reply instead of being misrouted as a ponder-now request.
      const unrecognised = data as { id: string | number; type: unknown };
      scope.postMessage({ id: unrecognised.id, err: `unknown message type: ${String(unrecognised.type)}` });
      return;
    }
    // KOM-1195 design section 3 (U5): opened SYNCHRONOUSLY, before
    // `void handleSearch(...)` and so before `initChain`/`this.queue`/
    // `this._ponderTask` -- a `stop` arriving in any of those windows finds
    // its target and is honoured at the first chunk boundary. The listener's
    // own `.finally` releases it on paths that never reach `handleFast`
    // (an `initChain` rejection, or no evaluator); `handleFast`'s own
    // `finally` releases it on every path that does.
    const opened = engine.openStopTarget(data);
    if ('err' in opened) {
      scope.postMessage(opened);
      return;
    }
    void handleSearch(data, opened).finally(() => engine.closeStopTarget(opened));
  });

  // A message whose structured clone the worker could not deserialize (an
  // init's `modelBytes`, say) arrives here, never as a 'message': answer it
  // so the page does not wait out a timeout for it.
  scope.addEventListener('messageerror', (event) => {
    if ((event as { type?: unknown }).type !== 'messageerror') return;
    const reply: WorkerUnreadableReply = { id: null, err: 'a message to the worker could not be deserialized (messageerror)' };
    scope.postMessage(reply);
  });
}
