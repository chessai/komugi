// Issue #5 (client and loader), review round 2: the bounded model download
// called `response.body.getReader()` on any truthy `body`, so an injected
// fetch whose `body` is a Node Readable (node-fetch v2, some polyfills)
// failed with an uncoded TypeError. 0.1.2's worker read `arrayBuffer()`
// only, so the worker's own fetch regressed. Such a body is now read (by
// async iteration, see issue5_async_iterable_body.test.ts); a body that is
// neither a stream nor async-iterable is read with `arrayBuffer()`, checked
// against MAX_UNSIZED_MODEL_BYTES after reading. loadModel does the same.

import assert from 'node:assert/strict';
import { Readable } from 'node:stream';
import { test } from 'node:test';

import { ACTION_ENCODING_VERSION } from '../src/constants.ts';
import { loadModel } from '../src/model_loader.ts';
import type { StreamFetchLike } from '../src/model_loader.ts';
import { fetchModelBytes } from '../src/model_download.ts';
import type { ModelFetchFn } from '../src/model_download.ts';
import type { OrtModule, OrtSession } from '../src/ort_core.ts';

const { installWorkerHost } = await import('../src/worker_host.ts');

const CEILING = 128 * 1024 * 1024;
const MODEL = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

// A node-fetch v2 style response: `body` is a Node Readable, not a WHATWG
// ReadableStream.
function nodeBodyResponse(bytes: ArrayBuffer): { ok: boolean; status: number; headers: { get(name: string): string | null }; body: ReadableStream<Uint8Array>; arrayBuffer(): Promise<ArrayBuffer>; text(): Promise<string> } {
  return {
    ok: true,
    status: 200,
    headers: { get: () => null },
    body: Readable.from([Buffer.from(new Uint8Array(bytes.slice(0, 16)))]) as unknown as ReadableStream<Uint8Array>,
    arrayBuffer: async () => bytes,
    text: async () => '',
  };
}

function fakeOrt(): OrtModule {
  const session: OrtSession = { run: async () => ({}), release: async () => undefined };
  return {
    env: { wasm: { numThreads: 1 } },
    InferenceSession: { create: async () => session },
    Tensor: class {
      constructor(_kind: string, _data: Float32Array, _dims: readonly number[]) {}
    } as unknown as OrtModule['Tensor'],
  };
}

// A `body` that is neither a WHATWG stream nor async-iterable.
function opaqueBodyResponse(bytes: ArrayBuffer): { ok: boolean; status: number; body: ReadableStream<Uint8Array>; arrayBuffer(): Promise<ArrayBuffer> } {
  return { ok: true, status: 200, body: { kind: 'opaque' } as unknown as ReadableStream<Uint8Array>, arrayBuffer: async () => bytes };
}

test('shared model download: a body that is not a WHATWG stream is read without getReader()', async () => {
  const fetch: ModelFetchFn = async () => nodeBodyResponse(MODEL.slice().buffer);
  assert.deepEqual(Array.from(await fetchModelBytes(fetch, 'm.onnx')), Array.from(MODEL));
});

test('shared model download: a body that is neither a stream nor iterable is read with arrayBuffer()', async () => {
  const fetch: ModelFetchFn = async () => opaqueBodyResponse(MODEL.slice().buffer);
  assert.deepEqual(Array.from(await fetchModelBytes(fetch, 'm.onnx')), Array.from(MODEL));
});

test('shared model download: that arrayBuffer() fallback is still bounded, after reading', async () => {
  const fetch: ModelFetchFn = async () => opaqueBodyResponse(new ArrayBuffer(CEILING + 1));
  await assert.rejects(fetchModelBytes(fetch, 'm.onnx'), (error: unknown) => {
    assert.equal((error as { code?: unknown }).code, 'model-fetch', String(error));
    assert.match(String(error), new RegExp(String(CEILING)));
    return true;
  });
});

test('worker init with a fetch whose body is a Node Readable initialises', async () => {
  const listeners: Array<(event: { data: unknown }) => void> = [];
  let settle: (reply: Record<string, unknown>) => void = () => undefined;
  const firstReply = new Promise<Record<string, unknown>>((resolve) => {
    settle = resolve;
  });
  installWorkerHost(
    { addEventListener: (_type, listener) => listeners.push(listener), postMessage: (reply) => settle(reply as unknown as Record<string, unknown>) },
    { fetch: async () => nodeBodyResponse(MODEL.slice().buffer), loadOrt: async () => fakeOrt() },
  );
  const request = { id: 'i1', type: 'init', modelUrl: 'https://x.invalid/model.onnx', modelSha256: await sha256Hex(MODEL), ortAssets: { wasm: { mjs: 'w.mjs', wasm: 'w.wasm' } } };
  for (const listener of listeners) listener({ data: request });
  const reply = await firstReply;
  assert.ok(!('err' in reply), `expected an ok init reply, got ${JSON.stringify(reply)}`);
});

test('loadModel with a fetch whose body is a Node Readable loads', async () => {
  const sha = await sha256Hex(MODEL);
  const card = {
    id: `komugi-c1-s1-${sha.slice(0, 8)}`,
    campaign: 'c1',
    iteration: 1,
    step: 1,
    compatibilityKey: { planeMapVersion: 4, actionEncodingVersion: ACTION_ENCODING_VERSION, rulesProfile: 'komugi', architectureTag: 'b10c128' },
    modesTrained: ['advanced'],
    assets: { pt: { path: 'model.pt', sha256: 'a'.repeat(64) }, onnx: { path: 'm.onnx', sha256: sha } },
    sourceCheckpoint: { name: 'checkpoint.pt', sha256: 'b'.repeat(64) },
    exportOpset: 17,
    exportParity: { n: 1, maxAbsDelta: 0, atol: 0, rtol: 0 },
    evalPointers: [],
    license: 'MIT, Copyright (c) 2026 chessai',
    createdAt: '2026-11-22T00:00:00Z',
  };
  const fetch: StreamFetchLike = async () => nodeBodyResponse(MODEL.slice().buffer);
  const result = await loadModel({ card, resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch, cache: false });
  assert.equal(result.status, 'ok', result.status === 'failed' ? `${result.failure.code}: ${result.failure.message}` : '');
});
