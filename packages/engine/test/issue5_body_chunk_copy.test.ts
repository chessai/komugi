// Issue #5 (client and loader), review round 2 nit: without a usable
// declared size, BodyCollector kept each chunk by reference and joined them
// at the end, so a source that reuses one buffer for every chunk came back
// as its last chunk repeated, and "a tight copy of what arrived" was not
// true. Each chunk is now copied as it arrives in that mode too. Checked
// with the review's random-chunking property (the scratch buffer is
// overwritten after every push) and end to end with no Content-Length.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ACTION_ENCODING_VERSION } from '../src/constants.ts';
import { loadModel } from '../src/model_loader.ts';
import type { StreamFetchLike } from '../src/model_loader.ts';
import { BodyCollector, fetchModelBytes } from '../src/model_download.ts';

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

test('BodyCollector: a pushed chunk may be overwritten right after, in any mode and against any declared size', () => {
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
    const scratch = new Uint8Array(64);
    let offset = 0;
    while (offset < total) {
      const n = Math.min(total - offset, rnd(40));
      scratch.set(data.subarray(offset, offset + n));
      collector.push(scratch.subarray(0, n));
      scratch.fill(0xee);
      offset += n;
    }
    const out = collector.bytes();
    assert.equal(out.byteLength, total);
    assert.ok(out.every((b, i) => b === data[i]), `iter ${iter} expected=${expected} exact=${exact}`);
  }
});

test('shared model download without a Content-Length: a source that reuses its chunk buffer comes back intact', async () => {
  const bytes = await fetchModelBytes(async () => new Response(reusedBufferStream()), 'https://x.invalid/m.onnx');
  assert.deepEqual(Array.from(bytes), Array.from(BODY));
});

test('loadModel without bytes or Content-Length: a source that reuses its chunk buffer loads', async () => {
  const sha = await sha256Hex(BODY);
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
  const fetch: StreamFetchLike = async () => ({
    ok: true,
    status: 200,
    headers: { get: () => null },
    body: reusedBufferStream(),
    arrayBuffer: async () => {
      throw new Error('arrayBuffer must not be called for a streamed body');
    },
    text: async () => '',
  });
  const result = await loadModel({ card, resolveUrl: () => 'https://x.invalid/m.onnx' }, { fetch, cache: false });
  assert.equal(result.status, 'ok', result.status === 'failed' ? result.failure.message : '');
  assert.deepEqual(Array.from(result.status === 'ok' ? (result.model.bytes ?? []) : []), Array.from(BODY));
});
