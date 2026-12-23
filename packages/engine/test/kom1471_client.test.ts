// KOM-1471 U3: the in-tree mate check on the path a page uses. A real
// `KomugiClient` talks to a real worker thread running `installWorkerHost`
// (support/client_test_worker.ts's 'mate-webgpu' mode: the solver registered,
// init settling on a fake WebGPU), and a page spreads
// `resolveLevel(level, ready.info)` into `play()`.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Worker } from 'node:worker_threads';

import { KomugiClient } from '../src/client.ts';
import type { KomugiReady, KomugiWorkerLike, PlayRequest } from '../src/client.ts';
import { LEVEL_NAMES, resolveLevel } from '../src/levels.ts';
import type { WorkerReplyOk } from '../src/protocol.ts';
import { b1Root } from './support/kom1471_roots.ts';

const WORKER_PATH = new URL('./support/client_test_worker.ts', import.meta.url);

// A focused search from this root takes 51 evaluator batches on WebGPU.
const { fen, history, profile } = b1Root(5);
const POSITION = { fen, history, rules: profile };

// One client on one worker, ready; `posted` is every message sent to it.
async function start(fallback: { throwAfter?: number; isolated?: boolean } = {}): Promise<{ client: KomugiClient; info: KomugiReady; posted: unknown[] }> {
  const posted: unknown[] = [];
  const createWorker = (): KomugiWorkerLike => {
    const worker = new Worker(WORKER_PATH, { workerData: { mode: 'mate-webgpu', ...fallback } });
    return {
      postMessage(message: unknown): void {
        posted.push(message);
        worker.postMessage(message);
      },
      terminate(): void {
        void worker.terminate();
      },
      addEventListener(type: string, listener: (event: never) => void): void {
        worker.on(type, (data: unknown) => listener((type === 'message' ? { data } : data) as never));
      },
    };
  };
  const client = new KomugiClient({
    createWorker,
    model: { url: 'model.onnx', sha256: 'sha-a' },
    ortAssets: { wasm: { mjs: 'ort.mjs', wasm: 'ort.wasm' } },
    // A busy machine: no test here is about time.
    moveTimeoutGraceMs: 120_000,
  });
  const init = await client.init();
  if (init.status !== 'ready') {
    client.dispose();
    assert.fail(`init: ${JSON.stringify(init)}`);
  }
  return { client, info: init.info, posted };
}

async function move(client: KomugiClient, request: PlayRequest): Promise<WorkerReplyOk> {
  const result = await client.play(request);
  assert.equal(result.status, 'move', JSON.stringify(result));
  return (result as { reply: WorkerReplyOk }).reply;
}

function assertChecked(reply: WorkerReplyOk, label: string): void {
  const mate = reply.stats.inTreeMate;
  assert.ok(mate !== undefined, `${label}: the check did not run`);
  assert.deepEqual([mate.plies, mate.budget, mate.wasmFailures, mate.tsCalls], [5, 500, 0, 0], label);
  assert.ok(mate.checks > 0, `${label}: the solver was never called`);
}

test('(i) a page that spreads resolveLevel into play() gets the check on WebGPU, at every level', async () => {
  const { client, info, posted } = await start();
  try {
    assert.equal(info.backend, 'webgpu');
    for (const level of LEVEL_NAMES) {
      const { sims, batch, maxMs, inTreeMate } = resolveLevel(level, info);
      const reply = await move(client, { ...POSITION, ...resolveLevel(level, info) });
      assert.equal(reply.stamp, 'present', level);
      assert.equal(reply.stats.backend, 'webgpu', level);
      assertChecked(reply, level);
      const { id, ...message } = posted.at(-1) as { id: unknown };
      assert.equal(id, reply.id);
      assert.deepEqual(message, { fen, sims, history, rules: profile, maxMs, batch, inTreeMate });
      assert.equal(inTreeMate, 'auto', level);
    }
  } finally {
    client.dispose();
  }
});

test('(i) a page that does not forward the field sends none and gets no check, nor does one that sends false', async () => {
  const { client, info, posted } = await start();
  try {
    const { sims, batch, maxMs } = resolveLevel('focused', info);
    const without = await move(client, { ...POSITION, sims, batch, maxMs });
    assert.equal(without.stats.inTreeMate, undefined);
    assert.ok(!('inTreeMate' in (posted.at(-1) as object)));
    const refused = await move(client, { ...POSITION, sims, batch, maxMs, inTreeMate: false });
    assert.equal(refused.stats.inTreeMate, undefined);
    assert.equal((posted.at(-1) as { inTreeMate?: unknown }).inTreeMate, false);
  } finally {
    client.dispose();
  }
});

test("(ii), (iii) 'auto' stays on through a fallback to wasm, for that move and the next; false turns it off there", async () => {
  for (const [isolated, threads] of [[false, 1], [true, 4]] as const) {
    const { client, info } = await start({ throwAfter: 3, isolated });
    try {
      assert.equal(info.backend, 'webgpu');
      const request: PlayRequest = { ...POSITION, ...resolveLevel('focused', info) };
      const retried = await move(client, request);
      const on = `wasm on ${threads}`;
      assert.deepEqual([retried.stats.backend, retried.stats.probeRecord?.threads], ['wasm', threads]);
      assert.equal(typeof retried.stats.fallback, 'string', 'the search did not fall back');
      assertChecked(retried, `the retry, ${on}`);
      assertChecked(await move(client, request), `the next play, from the record init gave, ${on}`);
      const refused = await move(client, { ...request, inTreeMate: false });
      assert.equal(refused.stats.inTreeMate, undefined, `false after the fallback, ${on}`);
      assertChecked(await move(client, { ...request, inTreeMate: true }), `true after the fallback, ${on}`);
    } finally {
      client.dispose();
    }
  }
});
