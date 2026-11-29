// worker_host.ts's init path accepting the model as bytes already present on
// the init message (`WorkerInitRequest.modelBytes`), instead of always
// fetching `modelUrl`: a matching ArrayBuffer verifies and loads with no
// fetch; a mismatching one is 'sha-mismatch'; anything that is not really an
// ArrayBuffer (or an empty one) is a typed 'init-failed'; an init with no
// `modelBytes` key behaves exactly as before. makeFakeScope/flushUntil/
// makeFakeOrtModule are COPIED from model_loader.test.ts's end-to-end
// section (never imported), with makeFakeOrtModule changed to record every
// `InferenceSession.create` call's first argument.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ACTION_SIZE } from '../src/constants.ts';
import type { OrtModule, OrtSession } from '../src/ort_core.ts';
import type { WorkerInitReply, WorkerPonderNowReply, WorkerPonderSettingsReply, WorkerReply } from '../src/protocol.ts';
import type { FetchLike } from '../src/worker_host.ts';
import { installWorkerHost } from '../src/worker_host.ts';

// ---------------------------------------------------------------------------
// Helpers.

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest))
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

function fetchSpy(resolve?: (url: string) => Promise<{ ok: boolean; status: number; arrayBuffer(): Promise<ArrayBuffer> }>): { fetch: FetchLike; calls: string[] } {
  const calls: string[] = [];
  const fetch: FetchLike = async (url: string) => {
    calls.push(url);
    if (resolve !== undefined) return resolve(url);
    return Promise.reject(new Error(`unexpected fetch: ${url}`));
  };
  return { fetch, calls };
}

type Posted = WorkerReply | WorkerInitReply | WorkerPonderSettingsReply | WorkerPonderNowReply;

// Copy of model_loader.test.ts's end-to-end makeFakeScope.
function makeFakeScope(onPost?: (reply: Posted) => void): {
  scope: { addEventListener: (type: 'message', listener: (event: { data: unknown }) => void) => void; postMessage: (reply: Posted) => void };
  posted: Posted[];
  send: (data: unknown) => void;
} {
  const listeners: Array<(event: { data: unknown }) => void> = [];
  const posted: Posted[] = [];
  const scope = {
    addEventListener(_type: 'message', listener: (event: { data: unknown }) => void): void {
      listeners.push(listener);
    },
    postMessage(reply: Posted): void {
      posted.push(reply);
      if (onPost !== undefined) onPost(reply);
    },
  };
  const send = (data: unknown): void => {
    for (const listener of listeners) listener({ data });
  };
  return { scope, posted, send };
}

// Copy of model_loader.test.ts's end-to-end flushUntil.
async function flushUntil(predicate: () => boolean, maxTicks = 2000): Promise<void> {
  for (let i = 0; i < maxTicks; i++) {
    if (predicate()) return;
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }
}

// Copy of model_loader.test.ts's end-to-end makeFakeOrtModule, changed so
// `InferenceSession.create`'s first argument is recorded onto `createCalls`.
function makeFakeOrtModule(createCalls: unknown[]): OrtModule {
  let numThreads = 1;
  let wasmPaths: string | { mjs?: string; wasm?: string } | undefined;
  let proxy: boolean | undefined;
  const wasm = {
    get numThreads(): number {
      return numThreads;
    },
    set numThreads(value: number) {
      numThreads = value;
    },
    get wasmPaths(): string | { mjs?: string; wasm?: string } | undefined {
      return wasmPaths;
    },
    set wasmPaths(value: string | { mjs?: string; wasm?: string } | undefined) {
      wasmPaths = value;
    },
    get proxy(): boolean | undefined {
      return proxy;
    },
    set proxy(value: boolean | undefined) {
      proxy = value;
    },
  };

  class FakeTensor {
    readonly kind: string;
    readonly data: Float32Array;
    readonly dims: readonly number[];
    constructor(kind: string, data: Float32Array, dims: readonly number[]) {
      this.kind = kind;
      this.data = data;
      this.dims = dims;
    }
  }

  return {
    env: { wasm },
    InferenceSession: {
      async create(model: string | Uint8Array): Promise<OrtSession> {
        createCalls.push(model);
        return {
          async run(feeds: Record<string, unknown>): Promise<Record<string, { data: Float32Array }>> {
            const obsTensor = feeds.obs as { dims: readonly number[] };
            const bucket = obsTensor.dims[0];
            return {
              policy: { data: new Float32Array(bucket * ACTION_SIZE) },
              wdl: { data: new Float32Array(bucket * 3) },
              moves_left: { data: new Float32Array(bucket) },
            };
          },
        };
      },
    },
    Tensor: FakeTensor,
  };
}

const MODEL_BYTES = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
const ORT_ASSETS = { wasm: { mjs: 'wasm.mjs', wasm: 'wasm.wasm' } };
const MODEL_URL = 'https://models.example.invalid/m.onnx';

function isErr(reply: unknown): reply is { id: unknown; err: string; code?: string } {
  return typeof reply === 'object' && reply !== null && 'err' in reply;
}

// ---------------------------------------------------------------------------
// AC1: matching modelBytes inits with zero fetches and the exact bytes.

test('AC1 matching modelBytes inits with no fetch and uses the exact bytes', async () => {
  const bytes = MODEL_BYTES.slice();
  const kept = bytes.slice();
  const sha = await sha256Hex(bytes);
  const createCalls: unknown[] = [];
  const { scope, posted, send } = makeFakeScope();
  const spy = fetchSpy();
  installWorkerHost(scope, { loadOrt: async () => makeFakeOrtModule(createCalls), fetch: spy.fetch });

  const message: Record<string, unknown> = {
    id: 'init-ac1',
    type: 'init',
    modelUrl: MODEL_URL,
    modelSha256: sha,
    ortAssets: ORT_ASSETS,
    modelBytes: bytes.buffer,
  };
  send(structuredClone(message, { transfer: [message.modelBytes as ArrayBuffer] }));

  await flushUntil(() => posted.length >= 1);
  assert.equal(posted.length, 1, `expected exactly one reply, got ${JSON.stringify(posted)}`);
  assert.ok(!isErr(posted[0]), `init with matching modelBytes must succeed, got ${JSON.stringify(posted[0])}`);
  assert.equal((posted[0] as { id: unknown }).id, 'init-ac1');
  assert.equal(spy.calls.length, 0);
  assert.ok(createCalls.length >= 1, 'InferenceSession.create must be called at least once');
  for (const arg of createCalls) {
    assert.deepEqual(new Uint8Array(arg as Uint8Array), kept);
  }
});

// ---------------------------------------------------------------------------
// AC2: modelBytes present but its sha256 doesn't match modelSha256.

test('AC2 modelBytes sha256 mismatch fails typed, fetches nothing, never creates a session', async () => {
  const sentBytes = MODEL_BYTES.slice();
  const otherBytes = new Uint8Array([9, 9, 9, 9, 9, 9, 9, 9, 9, 9]);
  const sentSha = await sha256Hex(sentBytes);
  const otherSha = await sha256Hex(otherBytes);
  const createCalls: unknown[] = [];
  const { scope, posted, send } = makeFakeScope();
  const spy = fetchSpy();
  installWorkerHost(scope, { loadOrt: async () => makeFakeOrtModule(createCalls), fetch: spy.fetch });

  const message: Record<string, unknown> = {
    id: 'init-ac2',
    type: 'init',
    modelUrl: MODEL_URL,
    modelSha256: otherSha,
    ortAssets: ORT_ASSETS,
    modelBytes: sentBytes.buffer,
  };
  send(structuredClone(message, { transfer: [message.modelBytes as ArrayBuffer] }));

  await flushUntil(() => posted.length >= 1);
  assert.equal(posted.length, 1);
  const reply = posted[0];
  assert.ok(isErr(reply), `expected an error reply, got ${JSON.stringify(reply)}`);
  assert.equal((reply as { id: unknown }).id, 'init-ac2');
  assert.equal((reply as { code?: unknown }).code, 'sha-mismatch');
  assert.equal((reply as { err: string }).err, `model sha256 mismatch: expected ${otherSha}, got ${sentSha}`);
  assert.equal(spy.calls.length, 0);
  assert.equal(createCalls.length, 0);
});

// ---------------------------------------------------------------------------
// AC3: modelBytes present but not really an ArrayBuffer, or an empty one.

test('AC3 modelBytes of the wrong shape is a typed init-failed, never fetched, never created', async () => {
  const wrongTypeValues: unknown[] = ['not-bytes', MODEL_BYTES.slice(), new SharedArrayBuffer(10), null, {}];
  let n = 0;
  for (const value of wrongTypeValues) {
    n += 1;
    const createCalls: unknown[] = [];
    const { scope, posted, send } = makeFakeScope();
    const spy = fetchSpy();
    installWorkerHost(scope, { loadOrt: async () => makeFakeOrtModule(createCalls), fetch: spy.fetch });

    const message: Record<string, unknown> = {
      id: `init-ac3-${n}`,
      type: 'init',
      modelUrl: MODEL_URL,
      modelSha256: 'a'.repeat(64),
      ortAssets: ORT_ASSETS,
      modelBytes: value,
    };
    send(message);

    await flushUntil(() => posted.length >= 1);
    assert.equal(posted.length, 1, `case ${n}`);
    const reply = posted[0];
    assert.ok(isErr(reply), `case ${n}: expected an error reply, got ${JSON.stringify(reply)}`);
    assert.equal((reply as { code?: unknown }).code, 'init-failed', `case ${n}`);
    assert.equal((reply as { err: string }).err, 'modelBytes must be an ArrayBuffer', `case ${n}`);
    assert.equal(spy.calls.length, 0, `case ${n}`);
    assert.equal(createCalls.length, 0, `case ${n}`);
  }

  const createCalls: unknown[] = [];
  const { scope, posted, send } = makeFakeScope();
  const spy = fetchSpy();
  installWorkerHost(scope, { loadOrt: async () => makeFakeOrtModule(createCalls), fetch: spy.fetch });
  const emptyMessage: Record<string, unknown> = {
    id: 'init-ac3-empty',
    type: 'init',
    modelUrl: MODEL_URL,
    modelSha256: 'a'.repeat(64),
    ortAssets: ORT_ASSETS,
    modelBytes: new ArrayBuffer(0),
  };
  send(structuredClone(emptyMessage, { transfer: [emptyMessage.modelBytes as ArrayBuffer] }));

  await flushUntil(() => posted.length >= 1);
  assert.equal(posted.length, 1);
  const emptyReply = posted[0];
  assert.ok(isErr(emptyReply), `expected an error reply, got ${JSON.stringify(emptyReply)}`);
  assert.equal((emptyReply as { code?: unknown }).code, 'init-failed');
  assert.ok((emptyReply as { err: string }).err.includes('modelBytes is empty'));
  assert.equal(spy.calls.length, 0);
  assert.equal(createCalls.length, 0);
});

// ---------------------------------------------------------------------------
// AC4: no modelBytes key falls back to fetching modelUrl, exactly as before.

test('AC4 no modelBytes key fetches modelUrl exactly once; the sha256 check still applies', async () => {
  const bytes = MODEL_BYTES.slice();
  const sha = await sha256Hex(bytes);

  {
    const createCalls: unknown[] = [];
    const { scope, posted, send } = makeFakeScope();
    const spy = fetchSpy(async () => ({ ok: true, status: 200, arrayBuffer: async () => bytes.slice().buffer }));
    installWorkerHost(scope, { loadOrt: async () => makeFakeOrtModule(createCalls), fetch: spy.fetch });

    const message: Record<string, unknown> = { id: 'init-ac4-ok', type: 'init', modelUrl: MODEL_URL, modelSha256: sha, ortAssets: ORT_ASSETS };
    send(message);

    await flushUntil(() => posted.length >= 1);
    assert.equal(posted.length, 1);
    assert.ok(!isErr(posted[0]), `expected init to succeed, got ${JSON.stringify(posted[0])}`);
    assert.equal((posted[0] as { id: unknown }).id, 'init-ac4-ok');
    assert.deepEqual(spy.calls, [MODEL_URL]);
  }

  {
    const createCalls: unknown[] = [];
    const { scope, posted, send } = makeFakeScope();
    const spy = fetchSpy(async () => ({ ok: true, status: 200, arrayBuffer: async () => bytes.slice().buffer }));
    installWorkerHost(scope, { loadOrt: async () => makeFakeOrtModule(createCalls), fetch: spy.fetch });

    const message: Record<string, unknown> = { id: 'init-ac4-bad-sha', type: 'init', modelUrl: MODEL_URL, modelSha256: 'f'.repeat(64), ortAssets: ORT_ASSETS };
    send(message);

    await flushUntil(() => posted.length >= 1);
    assert.equal(posted.length, 1);
    const reply = posted[0];
    assert.ok(isErr(reply), `expected an error reply, got ${JSON.stringify(reply)}`);
    assert.equal((reply as { code?: unknown }).code, 'sha-mismatch');
    assert.deepEqual(spy.calls, [MODEL_URL]);
  }
});
