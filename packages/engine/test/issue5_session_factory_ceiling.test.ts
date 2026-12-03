// Issue #5 (client and loader), review finding: `makeOrtSessionFactory`'s
// own fetch of a model URL read the whole body with `arrayBuffer()`, with
// no size limit, before checking its SHA-256. It now shares the worker's
// bounded read: a Content-Length above MAX_UNSIZED_MODEL_BYTES fails before
// anything is read, a streamed body is cancelled as soon as it passes the
// limit, and a larger non-streamed body is rejected, each with code
// 'model-fetch' and before any session is created. Real `Response` objects
// over pull-based streams that reuse one 1 MiB chunk; ORT is a fake.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { makeOrtSessionFactory } from '../src/backend.ts';
import type { ModelFetchLike } from '../src/backend.ts';
import type { OrtModule } from '../src/ort_core.ts';

const MiB = 1024 * 1024;
const CEILING = 128 * MiB;
const CHUNK = new Uint8Array(MiB).fill(7);
const SMALL_MODEL = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

function fakeOrt(): { ort: OrtModule; creates: () => number } {
  let creates = 0;
  const ort: OrtModule = {
    env: { wasm: { numThreads: 1 } },
    InferenceSession: {
      async create() {
        creates += 1;
        return { run: async () => ({}), release: async () => undefined };
      },
    },
    Tensor: class {
      constructor(_kind: string, _data: Float32Array, _dims: readonly number[]) {}
    } as unknown as OrtModule['Tensor'],
  };
  return { ort, creates: () => creates };
}

function repeatingStream(chunks: number, chunk: Uint8Array = CHUNK): { stream: ReadableStream<Uint8Array>; pulled: () => number; cancelled: () => boolean } {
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
      },
    },
    { highWaterMark: 0 },
  );
  return { stream, pulled: () => pulled, cancelled: () => cancelled };
}

async function createWith(fetch: ModelFetchLike, sha256: string): Promise<{ error: unknown; creates: number }> {
  const { ort, creates } = fakeOrt();
  const factory = makeOrtSessionFactory(ort, 'https://x.invalid/model.onnx', [2, 3], { sha256, fetch });
  try {
    await factory.createWasm();
    return { error: undefined, creates: creates() };
  } catch (error) {
    return { error, creates: creates() };
  }
}

function assertTooLarge(error: unknown): void {
  assert.ok(error instanceof Error, `expected a rejection, got ${String(error)}`);
  assert.equal((error as { code?: unknown }).code, 'model-fetch', `expected model-fetch, got ${String(error)}`);
  assert.match(error.message, new RegExp(String(CEILING)));
}

test('makeOrtSessionFactory: a streamed model past the ceiling is cancelled at the ceiling and rejects model-fetch', async () => {
  const body = repeatingStream(CEILING / MiB + 8);
  const { error, creates } = await createWith(async () => new Response(body.stream), 'c'.repeat(64));
  assertTooLarge(error);
  assert.ok(body.pulled() <= CEILING / MiB + 1, `read ${body.pulled()} chunks; the ceiling is ${CEILING / MiB}`);
  assert.equal(body.cancelled(), true);
  assert.equal(creates, 0);
});

test('makeOrtSessionFactory: a Content-Length above the ceiling rejects before any chunk is read', async () => {
  const body = repeatingStream(1, SMALL_MODEL);
  const fetch: ModelFetchLike = async () => new Response(body.stream, { headers: { 'content-length': String(CEILING + 1) } });
  const { error, creates } = await createWith(fetch, await sha256Hex(SMALL_MODEL));
  assertTooLarge(error);
  assert.equal(body.pulled(), 0);
  assert.equal(body.cancelled(), true);
  assert.equal(creates, 0);
});

test('makeOrtSessionFactory: a non-streamed body over the ceiling rejects model-fetch', async () => {
  const fetch: ModelFetchLike = async () => ({ ok: true, status: 200, arrayBuffer: async () => new ArrayBuffer(CEILING + 1) });
  const { error, creates } = await createWith(fetch, 'd'.repeat(64));
  assertTooLarge(error);
  assert.equal(creates, 0);
});

test('makeOrtSessionFactory: a streamed model under the ceiling creates its session', async () => {
  const body = repeatingStream(1, SMALL_MODEL);
  const { error, creates } = await createWith(async () => new Response(body.stream), await sha256Hex(SMALL_MODEL));
  assert.equal(error, undefined);
  assert.equal(creates, 1);
});
