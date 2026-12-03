// Issue #5 (client and loader), PR review: a model body that is not a
// WHATWG stream (node-fetch v2's Node Readable, some polyfills) was read
// with `arrayBuffer()`, so a chunked response without Content-Length was
// held in memory in full before the size limit was checked, and on a
// Content-Length over the limit the body was not released (a Node Readable
// has no `cancel()`, so the socket stayed open until GC). A body that is
// async-iterable is now read chunk by chunk, within MAX_UNSIZED_MODEL_BYTES,
// and destroyed as soon as it passes the limit; the release helper calls
// `destroy()` when there is no `cancel()`. Both the shared download
// (worker fetch, makeOrtSessionFactory) and loadModel are checked.

import assert from 'node:assert/strict';
import { Readable } from 'node:stream';
import { test } from 'node:test';

import { ACTION_ENCODING_VERSION } from '../src/constants.ts';
import { loadModel } from '../src/model_loader.ts';
import type { StreamFetchLike } from '../src/model_loader.ts';
import { fetchModelBytes } from '../src/model_download.ts';

const MiB = 1024 * 1024;
const CEILING = 128 * MiB;
const CHUNK = Buffer.alloc(MiB, 7);
const MODEL = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);

// A Node Readable over `count` chunks (highWaterMark 1, so it reads at most
// one chunk ahead), counting how many the source produced.
function nodeBody(count: number, chunk: Uint8Array = CHUNK): { body: Readable; produced: () => number } {
  let produced = 0;
  function* chunks(): Generator<Uint8Array> {
    for (let i = 0; i < count; i += 1) {
      produced += 1;
      yield chunk;
    }
  }
  return { body: Readable.from(chunks(), { highWaterMark: 1 }), produced: () => produced };
}

// A node-fetch v2 style response. `arrayBuffer()` reads the whole Readable,
// as node-fetch does, and records that it was called.
function nodeResponse(body: Readable, headers: Record<string, string> = {}): { response: { ok: boolean; status: number; headers: { get(name: string): string | null }; body: ReadableStream<Uint8Array>; arrayBuffer(): Promise<ArrayBuffer>; text(): Promise<string> }; arrayBufferCalls: () => number } {
  let calls = 0;
  const map = new Map(Object.entries(headers));
  return {
    response: {
      ok: true,
      status: 200,
      headers: { get: (name: string) => map.get(name.toLowerCase()) ?? null },
      body: body as unknown as ReadableStream<Uint8Array>,
      arrayBuffer: async () => {
        calls += 1;
        const parts: Buffer[] = [];
        for await (const part of body) parts.push(part as Buffer);
        const all = Buffer.concat(parts);
        return all.buffer.slice(all.byteOffset, all.byteOffset + all.byteLength) as ArrayBuffer;
      },
      text: async () => '',
    },
    arrayBufferCalls: () => calls,
  };
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

function makeCard(sha256: string, bytes?: number): Record<string, unknown> {
  const onnx: Record<string, unknown> = { path: 'm.onnx', sha256 };
  if (bytes !== undefined) onnx.bytes = bytes;
  return {
    id: `komugi-c1-s1-${sha256.slice(0, 8)}`,
    campaign: 'c1',
    iteration: 1,
    step: 1,
    compatibilityKey: { planeMapVersion: 4, actionEncodingVersion: ACTION_ENCODING_VERSION, rulesProfile: 'komugi', architectureTag: 'b10c128' },
    modesTrained: ['advanced'],
    assets: { pt: { path: 'model.pt', sha256: 'a'.repeat(64) }, onnx },
    sourceCheckpoint: { name: 'checkpoint.pt', sha256: 'b'.repeat(64) },
    exportOpset: 17,
    exportParity: { n: 1, maxAbsDelta: 0, atol: 0, rtol: 0 },
    evalPointers: [],
    license: 'MIT, Copyright (c) 2026 chessai',
    createdAt: '2026-11-22T00:00:00Z',
  };
}

const BOUND = CEILING / MiB + 3; // the chunk that passes the limit, plus read-ahead

async function rejectsTooLarge(promise: Promise<unknown>): Promise<void> {
  await assert.rejects(promise, (error: unknown) => {
    assert.equal((error as { code?: unknown }).code, 'model-fetch', String(error));
    assert.match(String(error), new RegExp(String(CEILING)));
    return true;
  });
}

test('shared download: a Node Readable body past the limit is read chunk by chunk and destroyed at the limit', async () => {
  const { body, produced } = nodeBody(CEILING / MiB + 8);
  const { response, arrayBufferCalls } = nodeResponse(body);
  await rejectsTooLarge(fetchModelBytes(async () => response, 'm.onnx'));
  assert.equal(arrayBufferCalls(), 0, 'arrayBuffer() reads the whole body before any check');
  assert.ok(produced() <= BOUND, `the source produced ${produced()} chunks; the limit is ${CEILING / MiB}`);
  assert.equal(body.destroyed, true, 'the body must be destroyed');
});

test('shared download: a Content-Length over the limit destroys a Node Readable body', async () => {
  const { body, produced } = nodeBody(1, MODEL);
  const { response } = nodeResponse(body, { 'content-length': String(CEILING + 1) });
  await rejectsTooLarge(fetchModelBytes(async () => response, 'm.onnx'));
  assert.equal(body.destroyed, true, 'a Node Readable has no cancel(): it must be destroyed');
  assert.ok(produced() <= 1);
});

test('shared download: a Node Readable body under the limit comes back intact', async () => {
  const { body } = nodeBody(2, MODEL.subarray(0, 4));
  const { response, arrayBufferCalls } = nodeResponse(body);
  assert.deepEqual(Array.from(await fetchModelBytes(async () => response, 'm.onnx')), [1, 2, 3, 4, 1, 2, 3, 4]);
  assert.equal(arrayBufferCalls(), 0);
});

test('loadModel: a Node Readable body past the limit (card without bytes) is read chunk by chunk and destroyed', async () => {
  const { body, produced } = nodeBody(CEILING / MiB + 8);
  const { response, arrayBufferCalls } = nodeResponse(body);
  const fetch: StreamFetchLike = async () => response;
  const result = await loadModel({ card: makeCard('c'.repeat(64)), resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch, cache: false });
  assert.equal(result.status, 'failed');
  assert.equal(result.status === 'failed' && result.failure.code, 'model-fetch');
  assert.equal(arrayBufferCalls(), 0);
  assert.ok(produced() <= BOUND, `the source produced ${produced()} chunks; the limit is ${CEILING / MiB}`);
  assert.equal(body.destroyed, true);
});

test('loadModel: a Content-Length over the limit destroys a Node Readable body', async () => {
  const { body } = nodeBody(1, MODEL);
  const { response } = nodeResponse(body, { 'content-length': String(CEILING + 1) });
  const fetch: StreamFetchLike = async () => response;
  const result = await loadModel({ card: makeCard('c'.repeat(64)), resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch, cache: false });
  assert.equal(result.status === 'failed' && result.failure.code, 'model-fetch');
  assert.equal(body.destroyed, true);
});

test("loadModel: a Node Readable body longer than the card's bytes is cut there and destroyed", async () => {
  const { body } = nodeBody(3, MODEL.subarray(0, 4));
  const { response, arrayBufferCalls } = nodeResponse(body);
  const fetch: StreamFetchLike = async () => response;
  const card = makeCard(await sha256Hex(new Uint8Array([1, 2, 3, 4, 1, 2])), 6);
  const result = await loadModel({ card, resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch, cache: false });
  assert.equal(result.status, 'ok', result.status === 'failed' ? result.failure.message : '');
  assert.deepEqual(Array.from(result.status === 'ok' ? (result.model.bytes ?? []) : []), [1, 2, 3, 4, 1, 2]);
  assert.equal(arrayBufferCalls(), 0);
  assert.equal(body.destroyed, true);
});

test('loadModel: a Node Readable body under the limit loads', async () => {
  const { body } = nodeBody(2, MODEL.subarray(0, 4));
  const { response } = nodeResponse(body);
  const fetch: StreamFetchLike = async () => response;
  const card = makeCard(await sha256Hex(new Uint8Array([1, 2, 3, 4, 1, 2, 3, 4])));
  const result = await loadModel({ card, resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch, cache: false });
  assert.equal(result.status, 'ok', result.status === 'failed' ? result.failure.message : '');
});
