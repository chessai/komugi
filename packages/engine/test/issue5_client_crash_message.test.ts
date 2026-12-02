// Issue #5 (client and loader): a browser worker reports a crash as an
// ErrorEvent, which is not an Error. The client's failure message must carry
// the event's own message (and its filename:lineno) instead of always
// "worker error". A hand-driven fake worker: no real thread.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ADVANCED_POSITION } from '../src/constants.ts';
import type { KomugiWorkerFactory, PlayResult } from '../src/client.ts';

const { KomugiClient } = await import('../src/client.ts');

function drivenWorker(): { factory: KomugiWorkerFactory; posted: Record<string, unknown>[]; deliver: (data: unknown) => void; crash: (event: unknown) => void } {
  let messageListener: ((event: { data: unknown }) => void) | null = null;
  let errorListener: ((event: unknown) => void) | null = null;
  const posted: Record<string, unknown>[] = [];
  const factory: KomugiWorkerFactory = () => ({
    postMessage(message: unknown): void {
      posted.push(message as Record<string, unknown>);
    },
    terminate(): void {},
    addEventListener(type: 'message' | 'error' | 'messageerror', listener: (event: { data: unknown } | unknown) => void): void {
      if (type === 'message') messageListener = listener as (event: { data: unknown }) => void;
      else if (type === 'error') errorListener = listener as (event: unknown) => void;
    },
  });
  return { factory, posted, deliver: (data) => messageListener?.({ data }), crash: (event) => errorListener?.(event) };
}

function makeClient(factory: KomugiWorkerFactory): InstanceType<typeof KomugiClient> {
  return new KomugiClient({ createWorker: factory, model: { url: 'model.onnx', sha256: 'sha-a' }, ortAssets: { wasm: { mjs: 'ort.mjs', wasm: 'ort.wasm' } } });
}

// What a browser hands a Worker's 'error' listener: an Event with
// message/filename/lineno/colno and (across the worker boundary) error null.
function errorEvent(message: string, filename: string, lineno: number): Event {
  const event = new Event('error');
  Object.defineProperties(event, {
    message: { value: message },
    filename: { value: filename },
    lineno: { value: lineno },
    colno: { value: 7 },
    error: { value: null },
  });
  return event;
}

function failureMessage(result: PlayResult | { status: string; failure?: { message: string } }): string {
  assert.equal(result.status, 'failed', `expected a failure, got ${JSON.stringify(result)}`);
  return (result as { failure: { message: string } }).failure.message;
}

async function tick(): Promise<void> {
  for (let i = 0; i < 4; i += 1) await new Promise((resolve) => queueMicrotask(resolve));
}

test('an init-stage ErrorEvent keeps its message and location', async () => {
  const w = drivenWorker();
  const client = makeClient(w.factory);
  try {
    const init = client.init();
    w.crash(errorEvent('Uncaught SyntaxError: Unexpected token', 'https://example.test/komugi.worker.js', 12));
    const message = failureMessage(await init);
    assert.match(message, /Uncaught SyntaxError: Unexpected token/);
    assert.match(message, /komugi\.worker\.js:12/);
  } finally {
    client.dispose();
  }
});

test('a search-stage ErrorEvent keeps its message', async () => {
  const w = drivenWorker();
  const client = makeClient(w.factory);
  try {
    const play = client.play({ fen: ADVANCED_POSITION, sims: 4 });
    const init = w.posted.find((m) => m.type === 'init');
    w.deliver({ id: init?.id, backend: 'wasm', threads: 1, batch: 1, probeRecord: {} });
    await tick();
    assert.equal(client.state, 'searching');
    w.crash(errorEvent('Uncaught RangeError: out of memory', 'komugi.worker.js', 3));
    const result = await play;
    assert.equal(result.status === 'failed' && result.failure.code, 'worker-crash');
    assert.match(failureMessage(result), /Uncaught RangeError: out of memory/);
  } finally {
    client.dispose();
  }
});

test('an Error keeps its message; an event with no message stays "worker error"', async () => {
  {
    const w = drivenWorker();
    const client = makeClient(w.factory);
    const init = client.init();
    w.crash(new Error('worker exited unexpectedly'));
    assert.equal(failureMessage(await init), 'worker exited unexpectedly');
    client.dispose();
  }
  {
    const w = drivenWorker();
    const client = makeClient(w.factory);
    const init = client.init();
    w.crash(new Event('error'));
    assert.equal(failureMessage(await init), 'worker error');
    client.dispose();
  }
});
