// Issue #5 (client and loader): when a card has no `assets.onnx.bytes`,
// loadModel used to collect the model body until the stream ended and hash
// it only afterwards, so a server that never stops sending grew the page's
// memory without bound. A card without `bytes` now has a hard ceiling,
// MAX_UNSIZED_MODEL_BYTES: the download is cancelled as soon as it is
// exceeded (or refused up front when Content-Length already exceeds it) and
// the load fails `model-fetch`. A card with `bytes` keeps its own checks.
// No real network: streams are pull-based fakes that reuse one 1 MiB chunk,
// so a long body costs no memory until loadModel itself keeps it.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';

import { ACTION_ENCODING_VERSION } from '../src/constants.ts';
import * as loader from '../src/model_loader.ts';
import type { StreamFetchLike } from '../src/model_loader.ts';

type FetchResponse = Awaited<ReturnType<StreamFetchLike>>;

const MiB = 1024 * 1024;
const DOCUMENTED_CEILING = 128 * MiB;
// Read through the namespace so this file still loads (and fails by
// assertion, not by a link error) on a loader without the constant.
const CEILING = (loader as { MAX_UNSIZED_MODEL_BYTES?: number }).MAX_UNSIZED_MODEL_BYTES ?? DOCUMENTED_CEILING;
const CHUNK = new Uint8Array(MiB).fill(7);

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

// sha256 of `chunks` copies of CHUNK followed by `tail` bytes of it,
// computed incrementally (never materialising the whole body here).
function repeatedSha(chunks: number, tail = 0): string {
  const hash = createHash('sha256');
  for (let i = 0; i < chunks; i += 1) hash.update(CHUNK);
  if (tail > 0) hash.update(CHUNK.subarray(0, tail));
  return hash.digest('hex');
}

function headersFrom(h: Record<string, string>): { get(name: string): string | null } {
  const map = new Map(Object.entries(h).map(([k, v]) => [k.toLowerCase(), v] as const));
  return { get: (name: string) => map.get(name.toLowerCase()) ?? null };
}

// A body of `chunks` 1 MiB chunks plus a `tail`-byte chunk, enqueued one per
// read (highWaterMark 0), so `pulled()` counts exactly what was read.
function repeatingResponse(chunks: number, tail = 0, headers: Record<string, string> = {}): { response: FetchResponse; pulled: () => number; cancelled: () => boolean } {
  let pulled = 0;
  let cancelled = false;
  const body = new ReadableStream<Uint8Array>(
    {
      pull(controller) {
        if (pulled < chunks) {
          pulled += 1;
          controller.enqueue(CHUNK);
        } else if (tail > 0 && pulled === chunks) {
          pulled += 1;
          controller.enqueue(CHUNK.subarray(0, tail));
        } else {
          controller.close();
        }
      },
      cancel() {
        cancelled = true;
      },
    },
    { highWaterMark: 0 },
  );
  const response: FetchResponse = {
    ok: true,
    status: 200,
    headers: headersFrom(headers),
    body,
    arrayBuffer: async () => {
      throw new Error('arrayBuffer must not be called for a streamed body');
    },
    text: async () => {
      throw new Error('text must not be called for a model body');
    },
  };
  return { response, pulled: () => pulled, cancelled: () => cancelled };
}

async function load(card: Record<string, unknown>, response: FetchResponse): Promise<loader.LoadModelResult> {
  const fetch: StreamFetchLike = async () => response;
  return loader.loadModel({ card, resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch, cache: false });
}

function failure(result: loader.LoadModelResult): { code: string; stage: string; message: string } {
  assert.equal(result.status, 'failed', `expected a failed load, got ${result.status}`);
  return (result as { failure: { code: string; stage: string; message: string } }).failure;
}

test('MAX_UNSIZED_MODEL_BYTES is exported and is the documented 128 MiB', () => {
  assert.equal((loader as { MAX_UNSIZED_MODEL_BYTES?: number }).MAX_UNSIZED_MODEL_BYTES, DOCUMENTED_CEILING);
});

test('a card without bytes: a streamed body past the ceiling is cancelled at the ceiling and fails model-fetch', async () => {
  const chunksToCeiling = CEILING / MiB;
  // Four times the ceiling: a loader without the check reads all of it.
  const body = repeatingResponse(chunksToCeiling * 4);
  const result = await load(makeCard('c'.repeat(64)), body.response);
  const f = failure(result);
  assert.equal(f.code, 'model-fetch', `expected model-fetch, got ${f.code}: ${f.message}`);
  assert.equal(f.stage, 'init');
  assert.match(f.message, new RegExp(String(CEILING)));
  assert.ok(body.pulled() <= chunksToCeiling + 1, `read ${body.pulled()} chunks; the ceiling is ${chunksToCeiling} chunks`);
  assert.equal(body.cancelled(), true, 'the stream must be cancelled once the ceiling is passed');
});

test('a card without bytes: a body of exactly the ceiling still loads', async () => {
  const chunks = CEILING / MiB;
  const sha = repeatedSha(chunks);
  const body = repeatingResponse(chunks);
  const result = await load(makeCard(sha), body.response);
  assert.equal(result.status, 'ok', result.status === 'failed' ? result.failure.message : '');
  assert.equal(result.status === 'ok' ? result.model.bytes?.byteLength : -1, CEILING);
});

test('a card without bytes: a Content-Length above the ceiling fails before any chunk is read', async () => {
  // The body itself is small and matches the card: only the declared size
  // is over the limit, so a loader without the check loads it.
  const sha = repeatedSha(2);
  const body = repeatingResponse(2, 0, { 'content-length': String(CEILING + 1) });
  const result = await load(makeCard(sha), body.response);
  const f = failure(result);
  assert.equal(f.code, 'model-fetch', `expected model-fetch, got ${f.code}: ${f.message}`);
  assert.equal(body.pulled(), 0, 'nothing should be read once Content-Length is over the limit');
  assert.equal(body.cancelled(), true, 'the body must be cancelled');
});

test('a card without bytes: a non-streamed body over the ceiling fails model-fetch', async () => {
  const response: FetchResponse = {
    ok: true,
    status: 200,
    headers: headersFrom({}),
    body: null,
    arrayBuffer: async () => new ArrayBuffer(CEILING + 1),
    text: async () => '',
  };
  const f = failure(await load(makeCard('d'.repeat(64)), response));
  assert.equal(f.code, 'model-fetch', `expected model-fetch, got ${f.code}: ${f.message}`);
  assert.match(f.message, new RegExp(String(CEILING)));
});

test('a card with bytes keeps its own checks: a declared size above the ceiling still loads', async () => {
  const chunks = CEILING / MiB + 1;
  const sha = repeatedSha(chunks);
  const body = repeatingResponse(chunks);
  const result = await load(makeCard(sha, chunks * MiB), body.response);
  assert.equal(result.status, 'ok', result.status === 'failed' ? result.failure.message : '');
  assert.equal(result.status === 'ok' ? result.model.bytes?.byteLength : -1, chunks * MiB);
});
