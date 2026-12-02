// Issue #5 (client and loader), follow-up to the loadModel ceiling: the
// worker's own fallback fetch of `modelUrl` (the default makeInitEnv, used
// when the init carries no `modelBytes`) read the whole body with
// `arrayBuffer()` and hashed it only afterwards, with no size limit. It now
// applies the same MAX_UNSIZED_MODEL_BYTES: a Content-Length above it fails
// before anything is read, a streamed body is cancelled as soon as it
// passes it, and a non-streamed body over it is rejected before hashing.
// Each fails the init `model-fetch`. Responses are real `Response` objects
// over pull-based streams that reuse one 1 MiB chunk; ORT is a fake.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import type { OrtModule, OrtSession } from '../src/ort_core.ts';
import type { FetchLike } from '../src/worker_host.ts';

const { installWorkerHost } = await import('../src/worker_host.ts');

const MiB = 1024 * 1024;
const CEILING = 128 * MiB;
const CHUNK = new Uint8Array(MiB).fill(7);
const ORT_ASSETS = { wasm: { mjs: 'w.mjs', wasm: 'w.wasm' } };
const SMALL_MODEL = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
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

// `chunks` copies of `chunk`, one per read (highWaterMark 0), so `pulled()`
// counts exactly what was read.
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

async function initWith(fetch: FetchLike, modelSha256: string): Promise<{ reply: Record<string, unknown> | undefined; loadOrtCalls: number }> {
  const listeners: Array<(event: { data: unknown }) => void> = [];
  let loadOrtCalls = 0;
  let settle: (reply: Record<string, unknown>) => void = () => undefined;
  // The first reply the worker posts: no timer, the test awaits the worker.
  const firstReply = new Promise<Record<string, unknown>>((resolve) => {
    settle = resolve;
  });
  installWorkerHost(
    { addEventListener: (_type, listener) => listeners.push(listener), postMessage: (reply) => settle(reply as unknown as Record<string, unknown>) },
    {
      fetch,
      loadOrt: async () => {
        loadOrtCalls += 1;
        return fakeOrt();
      },
    },
  );
  const request = { id: 'i1', type: 'init', modelUrl: 'https://x.invalid/model.onnx', modelSha256, ortAssets: ORT_ASSETS };
  for (const listener of listeners) listener({ data: request });
  return { reply: await firstReply, loadOrtCalls };
}

function assertModelFetchFailure(reply: Record<string, unknown> | undefined): void {
  assert.ok(reply !== undefined, 'no init reply');
  assert.equal(reply.id, 'i1');
  assert.equal(reply.code, 'model-fetch', `expected model-fetch, got ${JSON.stringify(reply)}`);
  assert.match(String(reply.err), new RegExp(String(CEILING)));
}

test('worker fetch: a streamed model past the ceiling is cancelled at the ceiling and fails init model-fetch', async () => {
  // A little past the ceiling, so a worker without the check reads it all.
  const body = repeatingStream(CEILING / MiB + 8);
  const { reply, loadOrtCalls } = await initWith(async () => new Response(body.stream), 'c'.repeat(64));
  assertModelFetchFailure(reply);
  assert.ok(body.pulled() <= CEILING / MiB + 1, `read ${body.pulled()} chunks; the ceiling is ${CEILING / MiB}`);
  assert.equal(body.cancelled(), true, 'the stream must be cancelled once the ceiling is passed');
  assert.equal(loadOrtCalls, 0, 'nothing is loaded for a model over the limit');
});

test('worker fetch: a Content-Length above the ceiling fails init before any chunk is read', async () => {
  // The body itself is the small, matching model: only the declared size is
  // over the limit, so a worker without the check initialises.
  const body = repeatingStream(1, SMALL_MODEL);
  const fetch: FetchLike = async () => new Response(body.stream, { headers: { 'content-length': String(CEILING + 1) } });
  const { reply } = await initWith(fetch, await sha256Hex(SMALL_MODEL));
  assertModelFetchFailure(reply);
  assert.equal(body.pulled(), 0, 'nothing should be read once Content-Length is over the limit');
  assert.equal(body.cancelled(), true, 'the body must be cancelled');
});

test('worker fetch: a non-streamed body over the ceiling fails init model-fetch before hashing', async () => {
  const fetch: FetchLike = async () => ({ ok: true, status: 200, arrayBuffer: async () => new ArrayBuffer(CEILING + 1) });
  const { reply } = await initWith(fetch, 'd'.repeat(64));
  assertModelFetchFailure(reply);
});

test('worker fetch: a streamed model under the ceiling still initialises', async () => {
  const body = repeatingStream(2, SMALL_MODEL.subarray(0, 4));
  const both = new Uint8Array([...SMALL_MODEL.subarray(0, 4), ...SMALL_MODEL.subarray(0, 4)]);
  const { reply, loadOrtCalls } = await initWith(async () => new Response(body.stream), await sha256Hex(both));
  assert.ok(reply !== undefined && !('err' in reply), `expected an ok init reply, got ${JSON.stringify(reply)}`);
  assert.equal(loadOrtCalls, 1);
});

test('worker fetch: an injected fetch with only ok/status/arrayBuffer still works', async () => {
  const fetch: FetchLike = async () => ({ ok: true, status: 200, arrayBuffer: async () => SMALL_MODEL.slice().buffer as ArrayBuffer });
  const { reply } = await initWith(fetch, await sha256Hex(SMALL_MODEL));
  assert.ok(reply !== undefined && !('err' in reply), `expected an ok init reply, got ${JSON.stringify(reply)}`);
});
