// Issue #5 (client and loader): dispose() is idempotent, so stop() and
// retry() after it are no-ops too (cleanup paths may call any of them in
// any order) instead of throwing.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import type { KomugiWorkerFactory } from '../src/client.ts';

const { KomugiClient } = await import('../src/client.ts');

test('stop() and retry() after dispose() are no-ops', () => {
  let spawned = 0;
  let terminated = 0;
  const factory: KomugiWorkerFactory = () => {
    spawned += 1;
    return { postMessage: () => undefined, terminate: () => { terminated += 1; }, addEventListener: () => undefined };
  };
  const client = new KomugiClient({ createWorker: factory, model: { url: 'model.onnx', sha256: 'sha-a' }, ortAssets: { wasm: { mjs: 'ort.mjs', wasm: 'ort.wasm' } } });
  void client.init();
  client.dispose();
  assert.equal(terminated, 1);

  assert.doesNotThrow(() => client.stop());
  assert.doesNotThrow(() => client.retry());
  assert.doesNotThrow(() => client.dispose());
  assert.equal(client.state, 'disposed', 'retry() must not revive a disposed client');
  assert.equal(spawned, 1);
  assert.equal(terminated, 1);
});
