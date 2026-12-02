// Issue #5 (client and loader), review nit: with the body's size known (a
// card's `bytes`, or an identity Content-Length), loadModel and the shared
// model download (model_download.ts) kept every chunk and joined them at
// the end, holding the body twice. They now copy each chunk, as it
// arrives, into one buffer of that size. Observable with a producer that
// reuses one chunk buffer for every read: keeping chunks by reference and
// joining them later returned the last chunk's bytes repeated.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ACTION_ENCODING_VERSION } from '../src/constants.ts';
import { loadModel } from '../src/model_loader.ts';
import type { StreamFetchLike } from '../src/model_loader.ts';
import { fetchModelBytes } from '../src/model_download.ts';

const BODY = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

// BODY in 4-byte chunks, every one written into the same Uint8Array just
// before it is enqueued (one per read).
function reusedBufferStream(): ReadableStream<Uint8Array> {
  const shared = new Uint8Array(4);
  let offset = 0;
  return new ReadableStream<Uint8Array>(
    {
      pull(controller) {
        if (offset >= BODY.byteLength) {
          controller.close();
          return;
        }
        shared.set(BODY.subarray(offset, offset + 4));
        offset += 4;
        controller.enqueue(shared);
      },
    },
    { highWaterMark: 0 },
  );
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

function streamFetch(stream: ReadableStream<Uint8Array>, headers: Record<string, string> = {}): StreamFetchLike {
  const map = new Map(Object.entries(headers));
  return async () => ({
    ok: true,
    status: 200,
    headers: { get: (name: string) => map.get(name.toLowerCase()) ?? null },
    body: stream,
    arrayBuffer: async () => {
      throw new Error('arrayBuffer must not be called for a streamed body');
    },
    text: async () => '',
  });
}

test("loadModel with the card's bytes: chunks are copied into one buffer as they arrive", async () => {
  const card = makeCard(await sha256Hex(BODY), BODY.byteLength);
  const result = await loadModel({ card, resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch: streamFetch(reusedBufferStream()), cache: false });
  assert.equal(result.status, 'ok', result.status === 'failed' ? result.failure.message : '');
  assert.deepEqual(Array.from(result.status === 'ok' ? (result.model.bytes ?? []) : []), Array.from(BODY));
  assert.equal(result.status === 'ok' ? result.model.bytes?.buffer.byteLength : -1, BODY.byteLength, 'a tight buffer');
});

test('loadModel with only a Content-Length: chunks are copied into one buffer as they arrive', async () => {
  const card = makeCard(await sha256Hex(BODY));
  const fetch = streamFetch(reusedBufferStream(), { 'content-length': String(BODY.byteLength) });
  const result = await loadModel({ card, resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch, cache: false });
  assert.equal(result.status, 'ok', result.status === 'failed' ? result.failure.message : '');
  assert.deepEqual(Array.from(result.status === 'ok' ? (result.model.bytes ?? []) : []), Array.from(BODY));
});

test('shared model download with a Content-Length: chunks are copied into one buffer as they arrive', async () => {
  const bytes = await fetchModelBytes(
    async () => new Response(reusedBufferStream(), { headers: { 'content-length': String(BODY.byteLength) } }),
    'https://x.invalid/m.onnx',
  );
  assert.deepEqual(Array.from(bytes), Array.from(BODY));
  assert.equal(bytes.buffer.byteLength, BODY.byteLength, 'a tight buffer');
});

test('shared model download: a body shorter than its Content-Length comes back as a tight copy of what arrived', async () => {
  const bytes = await fetchModelBytes(
    async () => ({
      ok: true,
      status: 200,
      headers: { get: (name: string) => (name.toLowerCase() === 'content-length' ? '16' : null) },
      body: reusedBufferStream(),
      arrayBuffer: async () => new ArrayBuffer(0),
    }),
    'https://x.invalid/m.onnx',
  );
  assert.deepEqual(Array.from(bytes), Array.from(BODY));
  assert.equal(bytes.buffer.byteLength, BODY.byteLength);
});
