// Issue #5 (client and loader), review round 2: BodyCollector allocated the
// whole declared size up front, so a lying Content-Length (128 MiB declared,
// 3 bytes sent) allocated 128 MiB, which can throw a RangeError on a
// low-memory phone, and an allocation failure surfaced as an uncoded error
// (`init-failed` in loadModel). Now only a card's `bytes` is preallocated in
// full; from Content-Length the buffer starts at min(Content-Length, 8 MiB)
// and grows geometrically, landing on the declared size when the body fits
// it; and any allocation failure is 'model-fetch'. A low-memory device is
// simulated by swapping the global Uint8Array for a subclass that refuses
// lengths above 8 MiB, restored after each test.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ACTION_ENCODING_VERSION } from '../src/constants.ts';
import { loadModel } from '../src/model_loader.ts';
import type { StreamFetchLike } from '../src/model_loader.ts';
import { BodyCollector, fetchModelBytes } from '../src/model_download.ts';

const MiB = 1024 * 1024;
const CEILING = 128 * MiB;
const ALLOCATION_LIMIT = 8 * MiB;
const CHUNK = new Uint8Array(MiB).fill(7);
const SMALL = new Uint8Array([1, 2, 3]);

async function withAllocationLimit<T>(run: () => Promise<T>): Promise<T> {
  const Original = globalThis.Uint8Array;
  class Limited extends Original {
    constructor(...args: unknown[]) {
      if (typeof args[0] === 'number' && args[0] > ALLOCATION_LIMIT) throw new RangeError(`test: cannot allocate ${args[0]} bytes`);
      super(...(args as [number]));
    }
  }
  globalThis.Uint8Array = Limited as unknown as typeof Uint8Array;
  try {
    return await run();
  } finally {
    globalThis.Uint8Array = Original;
  }
}

function stream(chunks: Uint8Array[]): ReadableStream<Uint8Array> {
  let i = 0;
  return new ReadableStream<Uint8Array>(
    {
      pull(controller) {
        if (i < chunks.length) controller.enqueue(chunks[i++]!);
        else controller.close();
      },
    },
    { highWaterMark: 0 },
  );
}

function repeated(count: number): Uint8Array[] {
  return Array.from({ length: count }, () => CHUNK);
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

function streamFetch(body: ReadableStream<Uint8Array>, headers: Record<string, string> = {}): StreamFetchLike {
  const map = new Map(Object.entries(headers));
  return async () => ({
    ok: true,
    status: 200,
    headers: { get: (name: string) => map.get(name.toLowerCase()) ?? null },
    body,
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

test('shared model download: a Content-Length of 128 MiB over a 3-byte body does not allocate 128 MiB', async () => {
  const bytes = await withAllocationLimit(() =>
    fetchModelBytes(async () => new Response(stream([SMALL]), { headers: { 'content-length': String(CEILING) } }), 'm.onnx'),
  );
  assert.deepEqual(Array.from(bytes), Array.from(SMALL));
});

test('shared model download: a failed allocation rejects model-fetch', async () => {
  const declared = 20 * MiB;
  await withAllocationLimit(() =>
    assert.rejects(
      fetchModelBytes(async () => new Response(stream(repeated(20)), { headers: { 'content-length': String(declared) } }), 'm.onnx'),
      (error: unknown) => {
        assert.equal((error as { code?: unknown }).code, 'model-fetch', String(error));
        assert.match(String(error), /allocate/);
        return true;
      },
    ),
  );
});

test('shared model download: an honest Content-Length above 8 MiB grows to exactly that size', async () => {
  const bytes = await fetchModelBytes(async () => new Response(stream(repeated(20)), { headers: { 'content-length': String(20 * MiB) } }), 'm.onnx');
  assert.equal(bytes.byteLength, 20 * MiB);
  assert.equal(bytes.buffer.byteLength, 20 * MiB, 'a tight buffer, no final copy needed');
  assert.ok(bytes.every((b) => b === 7));
});

test('loadModel: a lying Content-Length on a card without bytes does not allocate the declared size', async () => {
  const card = makeCard(await sha256Hex(SMALL));
  const result = await withAllocationLimit(() =>
    loadModel({ card, resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch: streamFetch(stream([SMALL]), { 'content-length': String(CEILING) }), cache: false }),
  );
  assert.equal(result.status, 'ok', result.status === 'failed' ? `${result.failure.code}: ${result.failure.message}` : '');
});

test("loadModel: a failed allocation for the card's bytes fails model-fetch", async () => {
  const card = makeCard('c'.repeat(64), 20 * MiB);
  const result = await withAllocationLimit(() =>
    loadModel({ card, resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch: streamFetch(stream(repeated(20))), cache: false }),
  );
  assert.equal(result.status, 'failed');
  assert.equal(result.status === 'failed' && result.failure.code, 'model-fetch', result.status === 'failed' ? result.failure.message : '');
});

// The review's property check: any chunking, against any declared size
// (exact, short, long, lying, invalid), in either mode, gives back exactly
// what was pushed.
test('BodyCollector: random chunking against any declared size returns exactly what arrived', () => {
  let seed = 7;
  const rnd = (n: number): number => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return seed % n;
  };
  for (let iter = 0; iter < 3000; iter += 1) {
    const total = rnd(300);
    const data = new Uint8Array(total).map(() => rnd(256));
    const choices = [total, total - 1 - rnd(5), total + 1 + rnd(5), null, 0, -3, 1.5, NaN, rnd(400)];
    const expected = choices[rnd(choices.length)] as number | null;
    const exact = rnd(2) === 0;
    const collector = new (BodyCollector as unknown as new (size: number | null, exact: boolean) => InstanceType<typeof BodyCollector>)(expected, exact);
    let offset = 0;
    while (offset < total) {
      const n = Math.min(total - offset, rnd(40));
      collector.push(data.slice(offset, offset + n));
      offset += n;
    }
    const out = collector.bytes();
    assert.equal(out.byteLength, total);
    assert.ok(out.every((b, i) => b === data[i]), `iter ${iter} expected=${expected} exact=${exact}`);
  }
});
