// Issue #5 (client and loader), review nit: loadModel and the shared model
// download (model_download.ts, used by the worker's own fetch and by
// makeOrtSessionFactory) awaited `cancel()` before failing or returning, so
// a stream whose cancel never settles (an injected or polyfilled one) hung
// them. They now start the cancel and go on. Each check races the call
// against a sentinel resolved after a fixed number of event-loop turns, so
// a hang shows as the sentinel winning, with no wall-clock bound.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ACTION_ENCODING_VERSION } from '../src/constants.ts';
import { loadModel } from '../src/model_loader.ts';
import type { StreamFetchLike } from '../src/model_loader.ts';
import { fetchModelBytes } from '../src/model_download.ts';

const MiB = 1024 * 1024;
const CEILING = 128 * MiB;
const CHUNK = new Uint8Array(MiB).fill(7);

const HUNG = Symbol('hung');

// Settles with the call's outcome, or HUNG if it is still pending after
// `turns` macrotask turns (every microtask drains between two turns).
async function settleOrHang<T>(promise: Promise<T>, turns = 2_000): Promise<{ value?: T; error?: unknown } | typeof HUNG> {
  let outcome: { value?: T; error?: unknown } | undefined;
  promise.then(
    (value) => {
      outcome = { value };
    },
    (error: unknown) => {
      outcome = { error };
    },
  );
  for (let i = 0; i < turns && outcome === undefined; i += 1) await new Promise<void>((resolve) => setImmediate(resolve));
  return outcome ?? HUNG;
}

// `chunks` copies of `chunk`, one per read; cancel() never settles.
function stuckCancelStream(chunks: number, chunk: Uint8Array): { stream: ReadableStream<Uint8Array>; cancelled: () => boolean } {
  let pulled = 0;
  let cancelled = false;
  const stream = new ReadableStream<Uint8Array>(
    {
      pull(controller) {
        if (pulled < chunks) {
          pulled += 1;
          controller.enqueue(chunk);
        } else {
          controller.close();
        }
      },
      cancel() {
        cancelled = true;
        return new Promise<void>(() => undefined);
      },
    },
    { highWaterMark: 0 },
  );
  return { stream, cancelled: () => cancelled };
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

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

test('loadModel: a body longer than the card size is cut and loaded even if cancel never settles', async () => {
  const body = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const s = stuckCancelStream(1, body);
  const card = makeCard(await sha256Hex(body.subarray(0, 4)), 4);
  const outcome = await settleOrHang(loadModel({ card, resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch: streamFetch(s.stream), cache: false }));
  assert.notEqual(outcome, HUNG, 'loadModel hung on cancel()');
  assert.equal(outcome !== HUNG && outcome.value?.status, 'ok');
  assert.equal(s.cancelled(), true);
});

test('loadModel: a Content-Length over the ceiling fails even if cancel never settles', async () => {
  const s = stuckCancelStream(1, CHUNK);
  const fetch = streamFetch(s.stream, { 'content-length': String(CEILING + 1) });
  const outcome = await settleOrHang(loadModel({ card: makeCard('c'.repeat(64)), resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch, cache: false }));
  assert.notEqual(outcome, HUNG, 'loadModel hung on cancel()');
  const result = outcome !== HUNG ? outcome.value : undefined;
  assert.equal(result?.status === 'failed' && result.failure.code, 'model-fetch');
});

test('loadModel: a streamed body past the ceiling fails even if cancel never settles', async () => {
  const s = stuckCancelStream(CEILING / MiB + 2, CHUNK);
  const outcome = await settleOrHang(loadModel({ card: makeCard('c'.repeat(64)), resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch: streamFetch(s.stream), cache: false }));
  assert.notEqual(outcome, HUNG, 'loadModel hung on cancel()');
  const result = outcome !== HUNG ? outcome.value : undefined;
  assert.equal(result?.status === 'failed' && result.failure.code, 'model-fetch');
});

test('shared model download: a Content-Length over the ceiling rejects even if cancel never settles', async () => {
  const s = stuckCancelStream(1, CHUNK);
  const outcome = await settleOrHang(fetchModelBytes(async () => new Response(s.stream, { headers: { 'content-length': String(CEILING + 1) } }), 'https://x.invalid/m.onnx'));
  assert.notEqual(outcome, HUNG, 'the download hung on cancel()');
  assert.equal(outcome !== HUNG && (outcome.error as { code?: unknown } | undefined)?.code, 'model-fetch');
});

test('shared model download: a streamed body past the ceiling rejects even if cancel never settles', async () => {
  const s = stuckCancelStream(CEILING / MiB + 2, CHUNK);
  const outcome = await settleOrHang(fetchModelBytes(async () => new Response(s.stream), 'https://x.invalid/m.onnx'));
  assert.notEqual(outcome, HUNG, 'the download hung on cancel()');
  assert.equal(outcome !== HUNG && (outcome.error as { code?: unknown } | undefined)?.code, 'model-fetch');
});
