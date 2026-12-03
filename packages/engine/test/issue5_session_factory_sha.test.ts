// Issue #5 (client and loader): `makeOrtSessionFactory` (exported from the
// core entry) handed a model URL straight to `InferenceSession.create`, so
// onnxruntime-web fetched and ran it with no SHA-256 check, next to the
// verified worker path. It now verifies: given a URL it needs
// `options.sha256` (or throws a TypeError at once), fetches the model once,
// checks the digest, and creates every session from the verified bytes;
// given bytes, it uses them (checking them too when `sha256` is passed). A
// fake ORT module records what each `create` received; no network.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { makeOrtSessionFactory, probeBackend } from '../src/backend.ts';
import type { OrtModule } from '../src/ort_core.ts';

const MODEL = new Uint8Array([8, 6, 7, 5, 3, 0, 9]);
const OTHER = new Uint8Array([1, 2, 3]);
const OBS_SHAPE = [2, 3] as const;

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest))
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

const MODEL_SHA = await sha256Hex(MODEL);

function fakeOrt(): { ort: OrtModule; creates: Array<{ model: unknown; opts: { executionProviders: string[]; logSeverityLevel?: number } }> } {
  const creates: Array<{ model: unknown; opts: { executionProviders: string[]; logSeverityLevel?: number } }> = [];
  const ort: OrtModule = {
    env: { wasm: { numThreads: 1 } },
    InferenceSession: {
      async create(model, opts) {
        creates.push({ model, opts });
        return { run: async () => ({}), release: async () => undefined };
      },
    },
    Tensor: class {
      constructor(_kind: string, _data: Float32Array, _dims: readonly number[]) {}
    } as unknown as OrtModule['Tensor'],
  };
  return { ort, creates };
}

type FetchFn = (url: string) => Promise<{ ok: boolean; status: number; arrayBuffer(): Promise<ArrayBuffer> }>;

function fetchSpy(body: Uint8Array, status = 200): { fetch: FetchFn; calls: string[] } {
  const calls: string[] = [];
  const fetch: FetchFn = async (url) => {
    calls.push(url);
    return { ok: status >= 200 && status < 300, status, arrayBuffer: async () => body.slice().buffer as ArrayBuffer };
  };
  return { fetch, calls };
}

// The options bag as a plain object: a loader that predates `sha256`/`fetch`
// simply ignores them.
function urlFactory(ort: OrtModule, options: Record<string, unknown>): ReturnType<typeof makeOrtSessionFactory> {
  return (makeOrtSessionFactory as unknown as (ort: OrtModule, model: unknown, shape: readonly number[], options?: unknown) => ReturnType<typeof makeOrtSessionFactory>)(
    ort,
    'https://x.invalid/model.onnx',
    OBS_SHAPE,
    options,
  );
}

async function rejectsWithCode(promise: Promise<unknown>, code: string): Promise<void> {
  await assert.rejects(promise, (error: unknown) => {
    assert.equal((error as { code?: unknown }).code, code, `expected code ${code}, got ${String(error)}`);
    return true;
  });
}

test('a URL with the right sha256: the model is fetched once, verified, and every session is created from those bytes', async () => {
  const { ort, creates } = fakeOrt();
  const { fetch, calls } = fetchSpy(MODEL);
  const factory = urlFactory(ort, { sha256: MODEL_SHA, fetch });
  await factory.createWebgpu();
  await factory.createWasm();
  assert.equal(creates.length, 2);
  for (const { model } of creates) {
    assert.ok(model instanceof Uint8Array, `create received ${typeof model === 'string' ? `the URL ${model}` : String(model)}, not verified bytes`);
    assert.deepEqual(Array.from(model), Array.from(MODEL));
  }
  assert.deepEqual(calls, ['https://x.invalid/model.onnx'], 'one fetch for both sessions');
});

test('a URL whose bytes do not match sha256: no session is created, the create rejects sha-mismatch', async () => {
  const { ort, creates } = fakeOrt();
  const { fetch } = fetchSpy(OTHER);
  const factory = urlFactory(ort, { sha256: MODEL_SHA, fetch });
  await rejectsWithCode(factory.createWasm(), 'sha-mismatch');
  await rejectsWithCode(factory.createWebgpu(), 'sha-mismatch');
  assert.equal(creates.length, 0, 'unverified bytes must never reach InferenceSession.create');
});

test('a URL whose fetch fails: the create rejects model-fetch', async () => {
  const { ort, creates } = fakeOrt();
  const { fetch } = fetchSpy(MODEL, 404);
  const factory = urlFactory(ort, { sha256: MODEL_SHA, fetch });
  await rejectsWithCode(factory.createWasm(), 'model-fetch');
  assert.equal(creates.length, 0);
});

test('a URL without a sha256 (or with a malformed one) throws a TypeError at once', () => {
  const { ort } = fakeOrt();
  for (const options of [undefined, {}, { logSeverityLevel: 2 }, { sha256: 'abc' }, { sha256: 42 }]) {
    assert.throws(
      () => urlFactory(ort, options as Record<string, unknown>),
      (error: unknown) => error instanceof TypeError && /sha256/.test(error.message),
      `options ${JSON.stringify(options)}`,
    );
  }
});

test('bytes without sha256 are used as given (the caller verified them); nothing is fetched', async () => {
  const { ort, creates } = fakeOrt();
  const factory = makeOrtSessionFactory(ort, MODEL, OBS_SHAPE, { logSeverityLevel: 2 });
  await factory.createWasm();
  assert.equal(creates.length, 1);
  // A copy of the caller's bytes (each create gets its own, see
  // issue5_session_bytes_copy.test.ts), with the same content.
  assert.ok(creates[0]?.model instanceof Uint8Array);
  assert.deepEqual(Array.from(creates[0].model), Array.from(MODEL));
  assert.equal(creates[0]?.opts.logSeverityLevel, 2);
});

test('bytes with a sha256 they do not match: no session is created', async () => {
  const { ort, creates } = fakeOrt();
  const factory = (makeOrtSessionFactory as unknown as (ort: OrtModule, model: unknown, shape: readonly number[], options?: unknown) => ReturnType<typeof makeOrtSessionFactory>)(
    ort,
    OTHER,
    OBS_SHAPE,
    { sha256: MODEL_SHA },
  );
  await rejectsWithCode(factory.createWasm(), 'sha-mismatch');
  assert.equal(creates.length, 0);
});

test('probeBackend over a URL factory with a mismatched model fails sha-mismatch instead of timing it', async () => {
  const { ort, creates } = fakeOrt();
  const { fetch } = fetchSpy(OTHER);
  const factory = urlFactory(ort, { sha256: MODEL_SHA, fetch });
  await rejectsWithCode(probeBackend({ factory, isolated: false, hardwareConcurrency: 1, modelSha256: MODEL_SHA }), 'sha-mismatch');
  assert.equal(creates.length, 0);
});
