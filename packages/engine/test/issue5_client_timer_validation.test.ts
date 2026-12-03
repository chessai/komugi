// Issue #5 (client and loader): setTimeout treats NaN, Infinity and delays
// above 2^31 - 1 as about 0, so an unchecked timer value made the client
// time out at once (and, for a search, kill a healthy worker). play()
// validates maxMs with or without sims, the move timer is capped at
// 2^31 - 1, and the constructor rejects timeout options out of range.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ADVANCED_POSITION } from '../src/constants.ts';
import type { KomugiClientOptions, KomugiWorkerFactory, PlayRequest } from '../src/client.ts';

const { KomugiClient } = await import('../src/client.ts');

const MAX_TIMER_MS = 2_147_483_647;

function makeClient(factory: KomugiWorkerFactory, extra: Partial<KomugiClientOptions> = {}): InstanceType<typeof KomugiClient> {
  return new KomugiClient({
    createWorker: factory,
    model: { url: 'model.onnx', sha256: 'sha-a' },
    ortAssets: { wasm: { mjs: 'ort.mjs', wasm: 'ort.wasm' } },
    ...extra,
  });
}

function drivenWorker(): { factory: KomugiWorkerFactory; posted: Record<string, unknown>[]; deliver: (data: unknown) => void } {
  let messageListener: ((event: { data: unknown }) => void) | null = null;
  const posted: Record<string, unknown>[] = [];
  const factory: KomugiWorkerFactory = () => ({
    postMessage(message: unknown): void {
      posted.push(message as Record<string, unknown>);
    },
    terminate(): void {},
    addEventListener(type: 'message' | 'error' | 'messageerror', listener: (event: { data: unknown } | unknown) => void): void {
      if (type === 'message') messageListener = listener as (event: { data: unknown }) => void;
    },
  });
  return { factory, posted, deliver: (data) => messageListener?.({ data }) };
}

async function tick(): Promise<void> {
  for (let i = 0; i < 4; i += 1) await new Promise((resolve) => queueMicrotask(resolve));
}

test('play() validates maxMs alongside sims; nothing is spawned for a bad value', async () => {
  let factoryCalls = 0;
  const client = makeClient(() => {
    factoryCalls += 1;
    throw new Error('must not be called');
  });
  const bad: Array<[string, unknown]> = [
    ['sims + maxMs Infinity', { fen: ADVANCED_POSITION, sims: 4, maxMs: Infinity }],
    ['sims + maxMs NaN', { fen: ADVANCED_POSITION, sims: 4, maxMs: NaN }],
    ['sims + maxMs -1', { fen: ADVANCED_POSITION, sims: 4, maxMs: -1 }],
    ['sims + maxMs 2^31', { fen: ADVANCED_POSITION, sims: 4, maxMs: MAX_TIMER_MS + 1 }],
    ['time-only maxMs 2^31', { fen: ADVANCED_POSITION, maxMs: MAX_TIMER_MS + 1 }],
  ];
  try {
    for (const [label, request] of bad) {
      await assert.rejects(client.play(request as PlayRequest), /play\(\) needs maxMs/, label);
    }
    assert.equal(factoryCalls, 0, 'no worker spawned for any rejected request');
    assert.equal(client.state, 'idle');
  } finally {
    client.dispose();
  }
});

test('the move timer never exceeds 2^31 - 1 ms, even with the grace added', async (t) => {
  const setTimeoutMock = t.mock.method(globalThis, 'setTimeout');
  const w = drivenWorker();
  const client = makeClient(w.factory);
  try {
    const play = client.play({ fen: ADVANCED_POSITION, sims: 4, maxMs: MAX_TIMER_MS });
    const init = w.posted.find((m) => m.type === 'init');
    w.deliver({ id: init?.id, backend: 'wasm', threads: 1, batch: 1, probeRecord: {} });
    await tick();
    assert.equal(client.state, 'searching');
    const delays = setTimeoutMock.mock.calls.map((call) => call.arguments[1] as number);
    assert.ok(delays.length >= 2, `expected the init and move timers, got ${JSON.stringify(delays)}`);
    for (const delay of delays) assert.ok(delay >= 1 && delay <= MAX_TIMER_MS, `timer delay ${delay} out of range`);
    assert.equal(delays[delays.length - 1], MAX_TIMER_MS, 'maxMs + grace is capped at 2^31 - 1');

    const search = w.posted.find((m) => 'fen' in m);
    assert.equal(search?.maxMs, MAX_TIMER_MS, 'the worker still gets the requested maxMs');
    w.deliver({ id: search?.id, san: 'P-5e', action: 0, stamp: 'match', stats: {}, descriptor: {} });
    assert.equal((await play).status, 'move');
  } finally {
    client.dispose();
  }
});

test('sims with maxMs 0 is still accepted (the worker allows a 0 deadline)', async () => {
  const w = drivenWorker();
  const client = makeClient(w.factory);
  try {
    const play = client.play({ fen: ADVANCED_POSITION, sims: 4, maxMs: 0 });
    const init = w.posted.find((m) => m.type === 'init');
    w.deliver({ id: init?.id, backend: 'wasm', threads: 1, batch: 1, probeRecord: {} });
    await tick();
    const search = w.posted.find((m) => 'fen' in m);
    assert.equal(search?.maxMs, 0);
    w.deliver({ id: search?.id, san: 'P-5e', action: 0, stamp: 'match', stats: {}, descriptor: {} });
    assert.equal((await play).status, 'move');
  } finally {
    client.dispose();
  }
});

test('the constructor rejects timeout options outside their range', () => {
  const unused: KomugiWorkerFactory = () => {
    throw new Error('must not be called');
  };
  for (const name of ['initTimeoutMs', 'moveTimeoutMs', 'stopGraceMs'] as const) {
    for (const value of [Infinity, -Infinity, NaN, 0, 0.5, -1, MAX_TIMER_MS + 1]) {
      assert.throws(() => makeClient(unused, { [name]: value }), new RegExp(name), `${name}: ${value}`);
    }
    makeClient(unused, { [name]: 1 }).dispose();
    makeClient(unused, { [name]: MAX_TIMER_MS }).dispose();
  }
  for (const value of [Infinity, NaN, -1, MAX_TIMER_MS + 1]) {
    assert.throws(() => makeClient(unused, { moveTimeoutGraceMs: value }), /moveTimeoutGraceMs/, `moveTimeoutGraceMs: ${value}`);
  }
  makeClient(unused, { moveTimeoutGraceMs: 0 }).dispose();
});
