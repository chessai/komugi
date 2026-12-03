// Issue #5 (client and loader): a regression guard, not a reproduction.
// A host that shares the worker with its own message type
// (installWorkerHost next to its own listener) may send objects with a
// `fen` and no id. 0.1.2 ignored them, so these tests pass there too; they
// failed only against an earlier draft of this change, whose worker
// answered such messages with `{ id: null }` and whose client then failed a
// healthy init or search. They pin that such messages stay ignored. The
// client and the real worker host are joined in-process; a gated evaluator
// keeps the search in flight while the host message arrives.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ACTION_SIZE, ADVANCED_POSITION } from '../src/constants.ts';
import type { KomugiWorkerFactory, KomugiWorkerLike, PlayResult, InitResult } from '../src/client.ts';
import type { ProbeSession, SessionFactory } from '../src/backend.ts';
import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import type { WorkerInitEnv } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';

const { KomugiClient } = await import('../src/client.ts');
const { installWorkerHost } = await import('../src/worker_host.ts');

type Listener = (event: { data: unknown; type?: string }) => void;
const fakeSession = (): ProbeSession => ({ warmup: async () => undefined, run: async () => undefined });
const factory = (): SessionFactory => ({ setNumThreads: () => undefined, createWebgpu: async () => fakeSession(), createWasm: async () => fakeSession() });
const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
const evaluator: MlhBatchEvaluator = (states) => states.map((s) => leaf(s));
// Slow evaluator: keeps the search in flight while the host message arrives.
let gate: Promise<void> = Promise.resolve();
const HOST_OPTIONS = {
  makeInitEnv: async (): Promise<WorkerInitEnv> => ({ sessionFactory: factory(), createBatchBackend: async () => (async (states: Parameters<MlhBatchEvaluator>[0]) => { await gate; return evaluator(states); }) as unknown as MlhBatchEvaluator }),
};

function bridge(): { factory: KomugiWorkerFactory; hostPost: (m: unknown) => void; spawned: () => number; hostReplies: unknown[] } {
  let spawned = 0;
  let current: KomugiWorkerLike | null = null;
  const hostReplies: unknown[] = [];
  const f: KomugiWorkerFactory = () => {
    spawned += 1;
    const listeners = new Map<string, Listener[]>();
    const clientListeners: Array<(e: { data: unknown }) => void> = [];
    let terminated = false;
    const scope = {
      addEventListener(type: string, l: Listener) { const a = listeners.get(type) ?? []; a.push(l); listeners.set(type, a); },
      postMessage(reply: unknown) { queueMicrotask(() => { if (!terminated) for (const l of clientListeners) l({ data: structuredClone(reply) }); }); },
    } as Parameters<typeof installWorkerHost>[0];
    installWorkerHost(scope, HOST_OPTIONS);
    // The host's own worker-side listener for its own message type.
    scope.addEventListener('message', ((e: { data: unknown }) => {
      const d = e.data as { kind?: string };
      if (d?.kind === 'legal') scope.postMessage({ kind: 'legal-reply', count: 1 } as never);
    }) as never);
    const w: KomugiWorkerLike = {
      postMessage(message: unknown) { queueMicrotask(() => { if (!terminated) for (const l of listeners.get('message') ?? []) l({ type: 'message', data: structuredClone(message) }); }); },
      terminate() { terminated = true; },
      addEventListener(type: string, l: (e: never) => void) { if (type === 'message') clientListeners.push(l as never); },
    } as KomugiWorkerLike;
    clientListeners.push((e) => hostReplies.push(e.data));
    current = w;
    return w;
  };
  return { factory: f, hostPost: (m) => current!.postMessage(m), spawned: () => spawned, hostReplies };
}

const mk = (f: KomugiWorkerFactory) => new KomugiClient({ createWorker: f, model: { url: 'model.onnx', sha256: 'sha-a' }, ortAssets: { wasm: { mjs: 'ort.mjs', wasm: 'ort.wasm' } } });
const ticks = async (n = 50) => { for (let i = 0; i < n; i += 1) await new Promise((r) => setImmediate(r)); };

test('host fen message during a healthy search must not fail the search', async () => {
  const b = bridge();
  const client = mk(b.factory);
  try {
    assert.equal((await client.init()).status, 'ready');
    let release!: () => void;
    gate = new Promise((r) => { release = r; });
    const play = client.play({ fen: ADVANCED_POSITION, sims: 8, batch: 1 });
    await ticks(5);
    b.hostPost({ kind: 'legal', fen: ADVANCED_POSITION }); // host's own message
    await ticks(5);
    release();
    const result: PlayResult = await play;
    assert.equal(result.status, 'move', `healthy search failed: ${JSON.stringify(result)}`);
    assert.equal(b.spawned(), 1, 'worker was restarted');
  } finally { gate = Promise.resolve(); client.dispose(); }
});

test('host fen message during init must not fail (and latch) a healthy init', async () => {
  const b = bridge();
  const client = mk(b.factory);
  try {
    const init: Promise<InitResult> = client.init();
    b.hostPost({ kind: 'legal', fen: ADVANCED_POSITION });
    const r = await init;
    assert.equal(r.status, 'ready', `healthy init failed: ${JSON.stringify(r)}; state=${client.state}`);
  } finally { client.dispose(); }
});

test('three host fen messages over three searches leave all three moves (and the client usable)', async () => {
  const b = bridge();
  const client = mk(b.factory);
  try {
    const statuses: string[] = [];
    for (let i = 0; i < 3; i += 1) {
      let release!: () => void;
      gate = new Promise((r) => { release = r; });
      const play = client.play({ fen: ADVANCED_POSITION, sims: 8, batch: 1 });
      await ticks(20);
      b.hostPost({ kind: 'legal', fen: ADVANCED_POSITION });
      await ticks(5);
      release();
      statuses.push((await play).status);
    }
    assert.deepEqual(statuses, ['move', 'move', 'move'], `client state=${client.state}`);
  } finally { gate = Promise.resolve(); client.dispose(); }
});
