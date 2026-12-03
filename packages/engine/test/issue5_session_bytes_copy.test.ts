// Issue #5 (client and loader), PR review: makeOrtSessionFactory gave both
// `InferenceSession.create` calls the same verified Uint8Array (a caller's
// own model bytes included). With `env.wasm.proxy = true`, onnxruntime-web
// transfers `model.buffer` to its proxy worker, so the second session got a
// detached, empty buffer and the caller's bytes were detached too. Each
// create now gets its own copy. makeOrtBackend (the default worker's path)
// gives both sessions the same bytes too, but sets `proxy = false` on the
// module before any create; the last test pins that. The fake ORT module
// detaches the model's buffer the way the proxy does whenever `proxy` is
// true at the time of the call.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { makeOrtSessionFactory } from '../src/backend.ts';
import { makeOrtBackend } from '../src/ort_core.ts';
import type { OrtModule } from '../src/ort_core.ts';

const MODEL = new Uint8Array([8, 6, 7, 5, 3, 0, 9, 1]);

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

const MODEL_SHA = await sha256Hex(MODEL);

interface CreateCall {
  bytes: number[];
  proxy: boolean | undefined;
}

// Records what each create saw (bytes and the proxy flag), then transfers
// the model's buffer away when `proxy` is on, as onnxruntime-web does.
function proxyOrt(proxy: boolean): { ort: OrtModule; calls: CreateCall[] } {
  const calls: CreateCall[] = [];
  const ort: OrtModule = {
    env: { wasm: { numThreads: 1, proxy } },
    InferenceSession: {
      async create(model) {
        const proxyOn = ort.env.wasm.proxy;
        calls.push({ bytes: typeof model === 'string' ? [] : Array.from(model), proxy: proxyOn });
        if (proxyOn === true && typeof model !== 'string') structuredClone(model.buffer, { transfer: [model.buffer as ArrayBuffer] });
        return { run: async () => ({}), release: async () => undefined };
      },
    },
    Tensor: class {
      constructor(_kind: string, _data: Float32Array, _dims: readonly number[]) {}
    } as unknown as OrtModule['Tensor'],
  };
  return { ort, calls };
}

test('makeOrtSessionFactory from a URL: with proxy on, both sessions get the whole verified model', async () => {
  const { ort, calls } = proxyOrt(true);
  const fetch = async (): Promise<{ ok: boolean; status: number; arrayBuffer(): Promise<ArrayBuffer> }> => ({ ok: true, status: 200, arrayBuffer: async () => MODEL.slice().buffer });
  const factory = makeOrtSessionFactory(ort, 'https://x.invalid/model.onnx', [2, 3], { sha256: MODEL_SHA, fetch });
  await factory.createWebgpu();
  await factory.createWasm();
  assert.deepEqual(
    calls.map((call) => call.bytes),
    [Array.from(MODEL), Array.from(MODEL)],
    'the second session received a detached (empty) buffer',
  );
});

test("makeOrtSessionFactory from the caller's bytes: with proxy on, the caller's bytes stay intact", async () => {
  for (const options of [{ sha256: MODEL_SHA }, undefined]) {
    const { ort, calls } = proxyOrt(true);
    const mine = MODEL.slice();
    const factory = makeOrtSessionFactory(ort, mine, [2, 3], options);
    await factory.createWebgpu();
    await factory.createWasm();
    assert.equal(mine.byteLength, MODEL.byteLength, `caller's bytes detached (options ${JSON.stringify(options)})`);
    assert.deepEqual(Array.from(mine), Array.from(MODEL));
    assert.deepEqual(calls.map((call) => call.bytes), [Array.from(MODEL), Array.from(MODEL)]);
  }
});

test('guard: makeOrtBackend turns proxy off before every create, so its shared bytes are never transferred', async () => {
  const { ort, calls } = proxyOrt(true);
  const modelBytes = MODEL.slice();
  const backend = makeOrtBackend({
    loadOrt: async () => ort,
    ortAssets: { wasm: { mjs: 'w.mjs', wasm: 'w.wasm' }, webgpu: { mjs: 'g.mjs', wasm: 'g.wasm' } },
    modelBytes,
    obsShape: [2, 3],
  });
  await backend.sessionFactory.createWebgpu();
  await backend.sessionFactory.createWasm();
  assert.deepEqual(calls.map((call) => call.proxy), [false, false]);
  assert.deepEqual(calls.map((call) => call.bytes), [Array.from(MODEL), Array.from(MODEL)]);
  assert.equal(modelBytes.byteLength, MODEL.byteLength);
});
