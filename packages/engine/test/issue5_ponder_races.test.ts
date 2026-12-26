// Issue #5 (search): races in the ponder-session bookkeeping, one section
// per race. Where ordering matters, the evaluator is a fake "session" whose
// calls are held until the test releases them (ponder_overlap.test.ts's
// technique); every test counts evaluator calls, never wall time.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { decodeAction } from '../src/actions.ts';
import type { ProbeSession, SessionFactory } from '../src/backend.ts';
import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardToFen } from '../src/fen.ts';
import { predictReplies } from '../src/ponder.ts';
import type { WorkerInitRequest, WorkerPonderNowRequest, WorkerReply, WorkerRequest } from '../src/protocol.ts';
import { gameFromHistory } from '../src/root.ts';
import { buildSan, sanRecords } from '../src/san.ts';
import type { MlhLeafEval } from '../src/search/mlh.ts';
import type { MatchState } from '../src/search/state.ts';
import { WorkerEngine } from '../src/engine.ts';
import type { WorkerInitEnv } from '../src/engine.ts';
import { installWorkerHost } from '../src/worker_host.ts';
import type { WorkerHostOptions } from '../src/worker_host.ts';

function isOk(reply: WorkerReply): reply is WorkerReply & { action: number; san: string; stats: Record<string, unknown> } {
  return !('err' in reply);
}

function fakeBatchEvaluator(): MlhBatchEvaluator {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  return (states) => states.map((state) => leaf(state));
}

// An init env whose probe sessions do nothing and whose batch backend is
// `evaluator`, whatever backend the probe picks.
function fakeInitEnv(evaluator: MlhBatchEvaluator): WorkerInitEnv {
  const probe = (): ProbeSession => ({ warmup: async () => undefined, run: async () => undefined });
  const factory: SessionFactory = {
    setNumThreads: () => undefined,
    createWebgpu: async () => probe(),
    createWasm: async () => probe(),
  };
  return { sessionFactory: factory, createBatchBackend: async () => evaluator };
}

function initRequest(id: string, modelSha256: string): WorkerInitRequest {
  return { id, type: 'init', modelUrl: `${modelSha256}.onnx`, modelSha256 } as WorkerInitRequest;
}

// `installWorkerHost` on a fake scope: `send` delivers a worker message,
// `reply(id)` is the first message posted back for `id` (undefined if none).
function fakeHost(options: WorkerHostOptions): { send: (data: unknown) => void; reply: (id: unknown) => unknown } {
  const posted: unknown[] = [];
  const listeners: Array<(event: { data: unknown }) => void> = [];
  installWorkerHost(
    {
      addEventListener: (_type, listener) => {
        listeners.push(listener);
      },
      postMessage: (message) => {
        posted.push(message);
      },
    },
    options,
  );
  return {
    send: (data) => {
      for (const listener of listeners) listener({ data });
    },
    reply: (id) => posted.find((message) => (message as { id?: unknown }).id === id),
  };
}

async function untilReplied(host: { reply: (id: unknown) => unknown }, id: unknown): Promise<unknown> {
  for (let i = 0; i < 20000 && host.reply(id) === undefined; i++) await nextTurn();
  const reply = host.reply(id);
  assert.ok(reply !== undefined, `no reply to ${String(id)}`);
  return reply;
}

// Every call is held until the test releases it; `inFlight`/`maxConcurrent`
// are updated when a call is entered and left, where a real `session.run`
// would be.
class HeldSession {
  calls = 0;
  inFlight = 0;
  maxConcurrent = 0;
  private readonly leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  private pending: { rows: MlhLeafEval[]; resolve: (rows: MlhLeafEval[]) => void }[] = [];

  run: MlhBatchEvaluator = (states: MatchState[]): Promise<MlhLeafEval[]> => {
    this.calls += 1;
    this.inFlight += 1;
    this.maxConcurrent = Math.max(this.maxConcurrent, this.inFlight);
    const rows = states.map((state) => this.leaf(state));
    const promise = new Promise<MlhLeafEval[]>((resolve) => {
      this.pending.push({ rows, resolve });
    });
    return promise.finally(() => {
      this.inFlight -= 1;
    });
  };

  get pendingCount(): number {
    return this.pending.length;
  }

  releaseOldest(): void {
    const next = this.pending.shift();
    if (next === undefined) throw new Error('releaseOldest: no pending call');
    next.resolve(next.rows);
  }
}

function nextTurn(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

async function turns(n: number): Promise<void> {
  for (let i = 0; i < n; i++) await nextTurn();
}

// Releases pending calls one at a time, one per macrotask (the ponder driver
// yields a macrotask before each batch), until `until` settles.
async function drainOneAtATime(session: HeldSession, until: Promise<unknown>): Promise<void> {
  let settled = false;
  until.then(
    () => {
      settled = true;
    },
    () => {
      settled = true;
    },
  );
  let iterations = 0;
  while (!settled) {
    iterations += 1;
    if (iterations > 20000) throw new Error(`drainOneAtATime: stuck, pendingCount=${session.pendingCount}`);
    if (session.pendingCount > 0) session.releaseOldest();
    await nextTurn();
  }
}

async function waitForPending(session: HeldSession): Promise<void> {
  let iterations = 0;
  while (session.pendingCount === 0) {
    iterations += 1;
    if (iterations > 20000) throw new Error('waitForPending: stuck');
    await nextTurn();
  }
}

function buildHistory(n: number): { history: string[]; fen: string } {
  const history: string[] = [];
  let board = gameFromHistory(history).board;
  for (let i = 0; i < n; i++) {
    const records = sanRecords(board);
    assert.ok(records.length > 0, `no legal move at ply ${i}`);
    history.push(records[0].san);
    board = gameFromHistory(history).board;
  }
  return { history, fen: boardToFen(board) };
}

const BASE = buildHistory(2);

function baseRequest(id: number | string, overrides: Partial<WorkerRequest> = {}): WorkerRequest {
  return { id, fen: BASE.fen, history: BASE.history, sims: 16, batch: 4, ...overrides };
}

function standingAfter(engineSan: string): { fen: string; history: string[] } {
  const history = [...BASE.history, engineSan];
  return { fen: boardToFen(gameFromHistory(history).board), history };
}

function ponderNowRequest(id: string, standing: { fen: string; history: string[] }): WorkerPonderNowRequest {
  return { id, type: 'ponderNow', fen: standing.fen, history: standing.history };
}

// Evaluator calls `request`'s own search makes, on an engine with pondering off.
async function countOwnCalls(request: WorkerRequest): Promise<number> {
  const calib = new WorkerEngine();
  calib.handlePonderSettings({ id: 'calib', type: 'ponderSettings', enabled: false });
  const session = new HeldSession();
  const reply = calib.handleFast(request, session.run);
  await drainOneAtATime(session, reply);
  assert.ok(isOk(await reply));
  return session.calls;
}

// Runs `request` to its reply, releasing exactly its own calls, so the first
// batch of the ponder session the reply starts stays held.
async function replyLeavingPonderHeld(engine: WorkerEngine, session: HeldSession, request: WorkerRequest): Promise<WorkerReply> {
  const own = await countOwnCalls(request);
  const reply = engine.handleFast(request, session.run);
  for (let i = 0; i < own; i++) {
    await waitForPending(session);
    session.releaseOldest();
  }
  return reply;
}

// ---- 1. a session that ended no longer counts as pondering ------------------

// The position after the engine's `reply` (to BASE) and the reply it
// predicted at `index` (read off the main tree, which pondering never changes).
function afterPredictedReply(engine: WorkerEngine, reply: { san: string; action: number }, index = 0): { history: string[]; fen: string } {
  const afterEngineMove = [...BASE.history, reply.san];
  const board = gameFromHistory(afterEngineMove).board;
  const predicted = predictReplies(engine.tree!.root!, reply.action, index + 1)[index];
  assert.ok(predicted !== undefined, `no predicted reply at ${index}`);
  const history = [...afterEngineMove, buildSan(board, decodeAction(board, predicted).struct)];
  return { history, fen: boardToFen(gameFromHistory(history).board) };
}

function countingEvaluator(): { evaluator: MlhBatchEvaluator; calls: () => number } {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  let calls = 0;
  return {
    evaluator: (states) => {
      calls += 1;
      return states.map((state) => leaf(state));
    },
    calls: () => calls,
  };
}

test('#5 ponderNow: after a ponder session ran to its end, it starts nothing and keeps the cached results', async () => {
  const engine = new WorkerEngine();
  const counted = countingEvaluator();
  const reply1 = await engine.handleFast(baseRequest(1), counted.evaluator);
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 1, 'setup: the reply`s ponder session ran to its end');
  const callsBefore = counted.calls();

  const standing = standingAfter(reply1.san);
  const notPondering = { started: false, reason: 'already_pondered' };
  assert.deepEqual(engine.handlePonderNow(ponderNowRequest('pn1', standing)), { id: 'pn1', ...notPondering });
  // A gating toggle in between changes nothing.
  engine.handlePonderSettings({ id: 'h1', type: 'ponderSettings', hidden: true });
  engine.handlePonderSettings({ id: 'h2', type: 'ponderSettings', hidden: false });
  assert.deepEqual(engine.handlePonderNow(ponderNowRequest('pn2', standing)), { id: 'pn2', ...notPondering });
  await engine.ponderingPromise();
  assert.equal(counted.calls(), callsBefore, 'ponderNow searched a cached prediction again');
  assert.equal(engine.ponderCacheSize, 1);

  const reply2 = await engine.handleFast({ ...baseRequest(2), ...afterPredictedReply(engine, reply1) }, counted.evaluator);
  assert.ok(isOk(reply2), JSON.stringify(reply2));
  assert.equal((reply2 as { stats: { pondered?: boolean } }).stats.pondered, true, 'the cached result was lost');
});

test('#5 ponderNow: the predicted reply right after ponderNow is still a ponder hit', async () => {
  const engine = new WorkerEngine();
  const evaluator = fakeBatchEvaluator();
  const reply1 = await engine.handleFast(baseRequest(1), evaluator);
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 1, 'setup: the reply`s ponder session ran to its end');
  const next = afterPredictedReply(engine, reply1);
  const now = engine.handlePonderNow(ponderNowRequest('pn', standingAfter(reply1.san)));
  // The human's (predicted) move arrives before any recompute could finish.
  const reply2 = await engine.handleFast({ ...baseRequest(2), ...next }, evaluator);
  assert.ok(isOk(reply2), JSON.stringify(reply2));
  assert.equal(
    (reply2 as { stats: { pondered?: boolean } }).stats.pondered,
    true,
    `ponder hit lost after ponderNow answered ${JSON.stringify(now)}`,
  );
  await engine.ponderingPromise();
});

test('#5 ponderNow: after a ponder session failed, ponderNow starts a new one', async () => {
  const engine = new WorkerEngine();
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  let failing = false;
  let failed = 0;
  const evaluator: MlhBatchEvaluator = (states) => {
    if (failing) {
      failed += 1;
      throw new Error('fake backend failure');
    }
    return states.map((state) => leaf(state));
  };
  const reply1 = await engine.handleFast(baseRequest(1), evaluator);
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  failing = true;
  await engine.ponderingPromise();
  assert.equal(failed, 1, 'setup: the ponder session failed on its first batch');
  assert.equal(engine.ponderCacheSize, 0);

  failing = false;
  const now = engine.handlePonderNow(ponderNowRequest('pn', standingAfter(reply1.san)));
  assert.deepEqual(now, { id: 'pn', started: true });
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 1);
});

// ---- 2. ponderNow while a search is pending --------------------------------

test('#5 ponderNow: refused while a search waits for the in-flight ponder batch; no batches overlap', async () => {
  const engine = new WorkerEngine();
  const session = new HeldSession();
  const reply1 = await replyLeavingPonderHeld(engine, session, baseRequest(1));
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  await waitForPending(session);
  assert.equal(session.pendingCount, 1, 'setup: the ponder session`s first batch is held');

  // A miss (different sims): it aborts the session and waits for its batch.
  const p2 = engine.handleFast(baseRequest(2, { sims: 17 }), session.run);
  await turns(5);
  assert.equal(session.pendingCount, 1, 'setup: the search waits for the held ponder batch');

  const standing = standingAfter(reply1.san);
  assert.deepEqual(engine.handlePonderNow(ponderNowRequest('pn', standing)), {
    id: 'pn',
    started: false,
    reason: 'search_pending',
  });
  await turns(5);
  assert.equal(session.pendingCount, 1, 'nothing may start a batch while the ponder batch is held');

  session.releaseOldest();
  await drainOneAtATime(session, p2);
  assert.ok(isOk(await p2));
  assert.equal(session.maxConcurrent, 1, 'two evaluator calls were in flight at once');
});

test('#5 ponderNow: refused while a search is queued behind another one', async () => {
  const engine = new WorkerEngine();
  const session = new HeldSession();
  const reply1 = await replyLeavingPonderHeld(engine, session, baseRequest(1));
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  // Fen-only, so neither starts a ponder session of its own.
  const p2 = engine.handleFast({ id: 2, fen: BASE.fen, sims: 17, batch: 4 }, session.run);
  const p3 = engine.handleFast({ id: 3, fen: BASE.fen, sims: 18, batch: 4 }, session.run);
  const standing = standingAfter(reply1.san);
  assert.equal(engine.handlePonderNow(ponderNowRequest('pn1', standing)).reason, 'search_pending');
  await drainOneAtATime(session, p2);
  assert.ok(isOk(await p2));
  assert.equal(engine.handlePonderNow(ponderNowRequest('pn2', standing)).reason, 'search_pending');
  await drainOneAtATime(session, p3);
  assert.ok(isOk(await p3));
  // Both searches replied: the reason is now the search that ran.
  assert.equal(engine.handlePonderNow(ponderNowRequest('pn3', standing)).reason, 'real_search_since');
  assert.equal(session.maxConcurrent, 1);
});

test('#5 ponderNow (worker host): refused while a search waits behind a re-init', async () => {
  const evaluator = fakeBatchEvaluator();
  let inits = 0;
  let releaseInit: (() => void) | null = null;
  const host = fakeHost({
    makeInitEnv: async () => {
      inits += 1;
      if (inits === 2) await new Promise<void>((resolve) => (releaseInit = resolve));
      return fakeInitEnv(evaluator);
    },
  });
  host.send(initRequest('init-1', 'aa'));
  host.send(baseRequest(1));
  const reply1 = (await untilReplied(host, 1)) as { san: string };
  assert.ok(typeof reply1.san === 'string', JSON.stringify(reply1));
  await turns(200); // the reply's ponder session runs to its end
  const standing = standingAfter(reply1.san);

  host.send(initRequest('init-2', 'aa'));
  host.send(baseRequest(2, { sims: 17 }));
  await turns(5);
  host.send(ponderNowRequest('pn', standing));
  const pn = host.reply('pn');
  releaseInit!();
  await untilReplied(host, 2);
  assert.deepEqual(pn, { id: 'pn', started: false, reason: 'search_pending' });
});

test('#5 ponderNow: refused once a search`s stop target is open, before it reaches handleFast', async () => {
  const engine = new WorkerEngine();
  const reply1 = await engine.handleFast(baseRequest(1), fakeBatchEvaluator());
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  await engine.ponderingPromise();
  const standing = standingAfter(reply1.san);
  // What `installWorkerHost` does as a search message arrives.
  const target = engine.openStopTarget(baseRequest(2, { sims: 17 }));
  assert.ok(!('err' in target));
  if ('err' in target) return;
  assert.equal(engine.handlePonderNow(ponderNowRequest('pn1', standing)).reason, 'search_pending');
  engine.closeStopTarget(target);
  assert.equal(engine.handlePonderNow(ponderNowRequest('pn2', standing)).reason, 'already_pondered');
});

// ---- 3. a new ponder session waits for the one it replaces ------------------

// Without the memory of the network's answers, for the tests below count
// evaluator calls: what a stopped session asked would not be asked again.
const K2_REQUEST = baseRequest(1, { sims: 32, answerMemory: false });

// Pondering with k 2: releases the reply's session until its first
// prediction is cached and the second prediction's first batch is held.
// Returns the request that hits the cached prediction.
async function secondPredictionHeld(engine: WorkerEngine, session: HeldSession): Promise<WorkerRequest> {
  engine.handlePonderSettings({ id: 'k', type: 'ponderSettings', k: 2 });
  const reply1 = await replyLeavingPonderHeld(engine, session, K2_REQUEST);
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) throw new Error('unreachable');
  const predictions = predictReplies(engine.tree!.root!, reply1.action, 2);
  assert.equal(predictions.length, 2, 'setup: two predicted replies');
  let iterations = 0;
  while (engine.ponderCacheSize < 1) {
    iterations += 1;
    if (iterations > 20000) throw new Error('secondPredictionHeld: stuck');
    if (session.pendingCount > 0) session.releaseOldest();
    await nextTurn();
  }
  await waitForPending(session);
  assert.equal(session.pendingCount, 1, 'setup: the second prediction`s first batch is held');

  const afterEngineMove = [...BASE.history, reply1.san];
  const board = gameFromHistory(afterEngineMove).board;
  const replySan = buildSan(board, decodeAction(board, predictions[0]!).struct);
  const history = [...afterEngineMove, replySan];
  return { ...K2_REQUEST, id: 2, history, fen: boardToFen(gameFromHistory(history).board) };
}

test('#5 ponder hit: the new session starts no batch while the replaced session`s batch is in flight', async () => {
  const engine = new WorkerEngine();
  const session = new HeldSession();
  const hitRequest = await secondPredictionHeld(engine, session);

  const reply2 = await engine.handleFast(hitRequest, session.run);
  assert.ok(isOk(reply2), JSON.stringify(reply2));
  if (!isOk(reply2)) return;
  assert.equal(reply2.stats.pondered, true, 'setup: a ponder hit');
  await turns(20);
  assert.equal(session.pendingCount, 1, 'the new ponder session started a batch alongside the replaced one');

  // The replaced session drains (it was aborted), then the new one runs.
  session.releaseOldest();
  const pondering = engine.ponderingPromise();
  await drainOneAtATime(session, pondering);
  await pondering;
  assert.ok(engine.ponderCacheSize > 0, 'the new session ran once the replaced one had drained');
  assert.equal(session.maxConcurrent, 1, 'two evaluator calls were in flight at once');
});

test('#5 ponder hit: the next request also waits for the replaced session`s in-flight batch', async () => {
  const engine = new WorkerEngine();
  const session = new HeldSession();
  const hitRequest = await secondPredictionHeld(engine, session);

  const reply2 = await engine.handleFast(hitRequest, session.run);
  assert.ok(isOk(reply2), JSON.stringify(reply2));
  if (!isOk(reply2)) return;
  assert.equal(reply2.stats.pondered, true, 'setup: a ponder hit');
  // Before the new session reaches its first batch, a miss arrives
  // (fen-only, so it starts no session of its own).
  const p3 = engine.handleFast({ id: 3, fen: hitRequest.fen, sims: 17, batch: 4 }, session.run);
  await turns(20);
  assert.equal(session.pendingCount, 1, 'the next request started a batch while the replaced session`s batch was in flight');

  session.releaseOldest();
  await drainOneAtATime(session, p3);
  assert.ok(isOk(await p3));
  await engine.ponderingPromise();
  assert.equal(session.maxConcurrent, 1, 'two evaluator calls were in flight at once');
});

test('#5 ponderNow after gating aborted a session mid-batch: the new session waits for that batch', async () => {
  const engine = new WorkerEngine();
  const session = new HeldSession();
  const reply1 = await replyLeavingPonderHeld(engine, session, baseRequest(1));
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  await waitForPending(session);
  assert.equal(session.pendingCount, 1, 'setup: the ponder session`s first batch is held');

  engine.handlePonderSettings({ id: 'h1', type: 'ponderSettings', hidden: true });
  engine.handlePonderSettings({ id: 'h2', type: 'ponderSettings', hidden: false });
  const now = engine.handlePonderNow(ponderNowRequest('pn', standingAfter(reply1.san)));
  assert.deepEqual(now, { id: 'pn', started: true });
  await turns(20);
  assert.equal(session.pendingCount, 1, 'the resumed session started a batch alongside the aborted one');

  session.releaseOldest();
  const pondering = engine.ponderingPromise();
  await drainOneAtATime(session, pondering);
  assert.equal(engine.ponderCacheSize, 1, 'the resumed session ran once the aborted one had drained');
  assert.equal(session.maxConcurrent, 1, 'two evaluator calls were in flight at once');
});

// A session's cleanup clears the signal and the task only if they are still
// its own: the aborted session draining after its replacement started must
// not clear the replacement's.
test('#5 chained session: after the replaced session drains, a request still aborts and waits for the new one', async () => {
  const engine = new WorkerEngine();
  const session = new HeldSession();
  const reply1 = await replyLeavingPonderHeld(engine, session, baseRequest(1));
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  await waitForPending(session);
  engine.handlePonderSettings({ id: 'h1', type: 'ponderSettings', hidden: true });
  engine.handlePonderSettings({ id: 'h2', type: 'ponderSettings', hidden: false });
  assert.equal(engine.handlePonderNow(ponderNowRequest('pn', standingAfter(reply1.san))).started, true);
  session.releaseOldest(); // the aborted session's batch; the chained one starts
  await waitForPending(session);
  assert.equal(session.pendingCount, 1, 'setup: the chained session`s first batch is held');

  const req2: WorkerRequest = { id: 2, fen: BASE.fen, sims: 17, batch: 4 }; // fen-only: starts no session
  const own2 = await countOwnCalls(req2);
  const before = session.calls;
  const p2 = engine.handleFast(req2, session.run);
  await turns(20);
  assert.equal(session.pendingCount, 1, 'the request started a batch alongside the chained session`s batch');
  await drainOneAtATime(session, p2);
  assert.ok(isOk(await p2));
  await engine.ponderingPromise();
  assert.equal(session.calls - before, own2, 'the chained session kept running after the request arrived');
  assert.equal(session.maxConcurrent, 1);
});

// Evaluator calls the ponder session after K2_REQUEST's reply makes when it
// runs to its end at `k` (each predicted reply is its own search, from the
// same bias snapshot, so the second one alone costs `k 2 - k 1`).
async function fullSessionCalls(k: number): Promise<number> {
  const engine = new WorkerEngine();
  engine.handlePonderSettings({ id: 'k', type: 'ponderSettings', k });
  const counted = countingEvaluator();
  assert.ok(isOk(await engine.handleFast(K2_REQUEST, counted.evaluator)));
  const own = counted.calls();
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, k, `calibration: k ${k} session ran to its end`);
  return counted.calls() - own;
}

test('#5 ponderNow after gating stopped a session part-way: it searches only the predicted reply not cached', async () => {
  const secondAlone = (await fullSessionCalls(2)) - (await fullSessionCalls(1));
  const engine = new WorkerEngine();
  const session = new HeldSession();
  const hitRequest = await secondPredictionHeld(engine, session);
  engine.handlePonderSettings({ id: 'h1', type: 'ponderSettings', hidden: true });
  session.releaseOldest(); // the stopped session's last batch
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 1, 'setup: only the first predicted reply is cached');
  engine.handlePonderSettings({ id: 'h2', type: 'ponderSettings', hidden: false });

  const afterEngineMove = hitRequest.history!.slice(0, -1) as string[];
  const standing = { history: afterEngineMove, fen: boardToFen(gameFromHistory(afterEngineMove).board) };
  const before = session.calls;
  assert.deepEqual(engine.handlePonderNow(ponderNowRequest('pn', standing)), { id: 'pn', started: true });
  assert.equal(engine.ponderCacheSize, 1, 'ponderNow dropped the cached result');
  const pondering = engine.ponderingPromise();
  await drainOneAtATime(session, pondering);
  assert.equal(session.calls - before, secondAlone, 'the resumed session searched the cached predicted reply again');
  assert.equal(engine.ponderCacheSize, 2);
  assert.equal(session.maxConcurrent, 1);

  const reply2 = engine.handleFast(hitRequest, session.run);
  await drainOneAtATime(session, reply2);
  const ok2 = await reply2;
  assert.ok(isOk(ok2), JSON.stringify(ok2));
  assert.equal((ok2 as { stats: { pondered?: boolean } }).stats.pondered, true);
});

// ---- 4. a request aborts pondering as it leaves the queue, once it is valid --

test('#5 queue: a request queued behind a search does not wait for the ponder session that search starts', async () => {
  // req1 carries history, so its reply starts a ponder session; req2 is
  // fen-only (it starts none of its own) and is queued behind req1.
  const req1 = baseRequest(1);
  const req2: WorkerRequest = { id: 2, fen: BASE.fen, sims: 17, batch: 4 };

  const plain = new WorkerEngine();
  plain.handlePonderSettings({ id: 's', type: 'ponderSettings', enabled: false });
  const plainSession = new HeldSession();
  const plainBoth = Promise.all([plain.handleFast(req1, plainSession.run), plain.handleFast(req2, plainSession.run)]);
  await drainOneAtATime(plainSession, plainBoth);
  const [plain1, plain2] = await plainBoth;
  assert.ok(isOk(plain1) && isOk(plain2));

  const engine = new WorkerEngine();
  const session = new HeldSession();
  const both = Promise.all([engine.handleFast(req1, session.run), engine.handleFast(req2, session.run)]);
  await drainOneAtATime(session, both);
  const [reply1, reply2] = await both;
  assert.ok(isOk(reply1) && isOk(reply2));
  assert.equal(
    session.calls - plainSession.calls,
    0,
    'evaluator calls the ponder session made while req2 waited in the queue',
  );
  if (isOk(reply2) && isOk(plain2)) assert.equal(reply2.action, plain2.action);
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 0);
  assert.equal(session.maxConcurrent, 1);
});

test('#5 queue: a request queued behind a ponder hit does not wait for the session the hit starts', async () => {
  const engine = new WorkerEngine();
  const session = new HeldSession();
  const reply1 = engine.handleFast(baseRequest(1), session.run);
  await drainOneAtATime(session, reply1);
  const ok1 = await reply1;
  assert.ok(isOk(ok1), JSON.stringify(ok1));
  if (!isOk(ok1)) return;
  const pondering = engine.ponderingPromise();
  await drainOneAtATime(session, pondering);
  assert.equal(engine.ponderCacheSize, 1, 'setup: the predicted reply is cached');

  const board = gameFromHistory([...BASE.history, ok1.san]).board;
  const predicted = predictReplies(engine.tree!.root!, ok1.action, 1)[0]!;
  const history = [...BASE.history, ok1.san, buildSan(board, decodeAction(board, predicted).struct)];
  const fen = boardToFen(gameFromHistory(history).board);
  // The hit's evaluator is the one the session it starts uses; the queued
  // request (fen-only, a miss) gets its own, so the two counts separate.
  let sessionCalls = 0;
  const hitEvaluator: MlhBatchEvaluator = (states) => {
    sessionCalls += 1;
    return session.run(states);
  };
  const p2 = engine.handleFast({ ...baseRequest(2), history, fen }, hitEvaluator);
  const p3 = engine.handleFast({ id: 3, fen, sims: 17, batch: 4 }, session.run);
  const both = Promise.all([p2, p3]);
  await drainOneAtATime(session, both);
  const [reply2, reply3] = await both;
  assert.ok(isOk(reply2) && isOk(reply3));
  assert.equal((reply2 as { stats: { pondered?: boolean } }).stats.pondered, true, 'setup: a ponder hit');
  assert.equal(sessionCalls, 0, 'evaluator calls the hit`s ponder session made while the next request waited');
  await engine.ponderingPromise();
  assert.equal(session.maxConcurrent, 1);
});

test('#5 rejected request: a play rejected before searching leaves the running ponder session running', async () => {
  const engine = new WorkerEngine();
  const session = new HeldSession();
  const reply1 = await replyLeavingPonderHeld(engine, session, baseRequest(1));
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  await waitForPending(session);
  assert.equal(session.pendingCount, 1, 'setup: the ponder session`s first batch is held');

  const rejected = await engine.handleFast({ ...baseRequest(2), batch: 0 }, session.run);
  assert.ok('err' in rejected, JSON.stringify(rejected));
  const pondering = engine.ponderingPromise();
  await drainOneAtATime(session, pondering);
  assert.equal(engine.ponderCacheSize, 1, 'the rejected request stopped the ponder session');

  const reply3 = engine.handleFast({ ...baseRequest(3), ...afterPredictedReply(engine, reply1) }, session.run);
  await drainOneAtATime(session, reply3);
  const ok3 = await reply3;
  assert.ok(isOk(ok3), JSON.stringify(ok3));
  assert.equal((ok3 as { stats: { pondered?: boolean } }).stats.pondered, true);
  assert.equal(session.maxConcurrent, 1);
});

test('#5 rejected request: one queued behind a search leaves the session that search starts running', async () => {
  const engine = new WorkerEngine();
  const session = new HeldSession();
  const p1 = engine.handleFast(baseRequest(1), session.run);
  const p2 = engine.handleFast({ ...baseRequest(2), fen: 'not a fen' }, session.run);
  const both = Promise.all([p1, p2]);
  await drainOneAtATime(session, both);
  const [reply1, rejected] = await both;
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  assert.ok('err' in rejected, JSON.stringify(rejected));
  const pondering = engine.ponderingPromise();
  await drainOneAtATime(session, pondering);
  assert.equal(engine.ponderCacheSize, 1, 'the rejected request stopped the ponder session');
  assert.equal(session.maxConcurrent, 1);
});

// ---- 5. a re-init drops the ponder state built on the old evaluator --------

test('#5 re-init: stops the ponder session, waits for its batch in flight, and drops its results', async () => {
  const engine = new WorkerEngine();
  const session = new HeldSession();
  const reply1 = await replyLeavingPonderHeld(engine, session, baseRequest(1));
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  await waitForPending(session);
  assert.equal(session.pendingCount, 1, 'setup: the ponder session`s first batch is held');
  const callsBefore = session.calls;

  let initDone = false;
  const init = engine.queueInit(initRequest('init', 'bb'), fakeInitEnv(fakeBatchEvaluator())).then((reply) => {
    initDone = true;
    return reply;
  });
  await turns(20);
  assert.equal(initDone, false, 'the re-init ran while the ponder session`s batch was in flight');
  session.releaseOldest();
  const initReply = await init;
  assert.ok(!('err' in initReply), JSON.stringify(initReply));
  await engine.ponderingPromise();
  await turns(20);
  assert.equal(session.calls, callsBefore, 'the ponder session kept searching on the old evaluator');
  assert.equal(engine.ponderCacheSize, 0);
});

test('#5 re-init: ponderNow while the re-init waits for the stopped session`s batch starts nothing', async () => {
  const engine = new WorkerEngine();
  const session = new HeldSession();
  const reply1 = await replyLeavingPonderHeld(engine, session, baseRequest(1));
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  await waitForPending(session);
  let initDone = false;
  const init = engine.queueInit(initRequest('init', 'bb'), fakeInitEnv(fakeBatchEvaluator())).then((reply) => {
    initDone = true;
    return reply;
  });
  await turns(5);
  assert.equal(initDone, false, 'setup: the re-init waits for the held batch');

  const now = engine.handlePonderNow(ponderNowRequest('pn', standingAfter(reply1.san)));
  assert.deepEqual(now, { id: 'pn', started: false, reason: 'no_prior_reply' });
  session.releaseOldest();
  const initReply = await init;
  assert.ok(!('err' in initReply), JSON.stringify(initReply));
  const callsAtInit = session.calls;
  const pondering = engine.ponderingPromise();
  await drainOneAtATime(session, pondering);
  await turns(20);
  assert.equal(session.calls, callsAtInit, 'a ponder session kept running on the old evaluator after the re-init');
  assert.equal(engine.ponderCacheSize, 0);
});

test('#5 re-init: ponderNow afterwards does not resume the standing tree on the old evaluator', async () => {
  const engine = new WorkerEngine();
  let oldCalls = 0;
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const oldEvaluator: MlhBatchEvaluator = (states) => {
    oldCalls += 1;
    return states.map((state) => leaf(state));
  };
  const reply1 = await engine.handleFast(baseRequest(1), oldEvaluator);
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 1, 'setup: the reply`s session cached its prediction');

  const initReply = await engine.queueInit(initRequest('init', 'bb'), fakeInitEnv(fakeBatchEvaluator()));
  assert.ok(!('err' in initReply), JSON.stringify(initReply));
  assert.equal(engine.ponderCacheSize, 0, 'results computed on the old evaluator survived the re-init');
  const calls = oldCalls;
  const now = engine.handlePonderNow(ponderNowRequest('pn', standingAfter(reply1.san)));
  assert.deepEqual(now, { id: 'pn', started: false, reason: 'no_prior_reply' });
  await engine.ponderingPromise();
  assert.equal(oldCalls, calls, 'ponderNow pondered on the evaluator the re-init replaced');
});

test('#5 re-init: a result is keyed by the model its session started on, not the one current when it is stored', async () => {
  const engine = new WorkerEngine();
  engine.setVerifiedModelSha256('aa');
  const session = new HeldSession();
  const reply1 = await replyLeavingPonderHeld(engine, session, baseRequest(1));
  assert.ok(isOk(reply1), JSON.stringify(reply1));
  if (!isOk(reply1)) return;
  await waitForPending(session);
  // The model changes while the session runs.
  engine.setVerifiedModelSha256('bb');
  const pondering = engine.ponderingPromise();
  await drainOneAtATime(session, pondering);
  assert.equal(engine.ponderCacheSize, 1, 'setup: the session cached its prediction');

  const board = gameFromHistory([...BASE.history, reply1.san]).board;
  const predicted = predictReplies(engine.tree!.root!, reply1.action, 1)[0]!;
  const history = [...BASE.history, reply1.san, buildSan(board, decodeAction(board, predicted).struct)];
  const reply2 = engine.handleFast({ ...baseRequest(2), history, fen: boardToFen(gameFromHistory(history).board) }, session.run);
  await drainOneAtATime(session, reply2);
  const ok2 = await reply2;
  assert.ok(isOk(ok2), JSON.stringify(ok2));
  assert.notEqual((ok2 as { stats: { pondered?: boolean } }).stats.pondered, true, 'a model aa result was served under bb');
});

test('#5 re-init (worker host): a session spanning a re-init to another model is not a ponder hit afterwards', async () => {
  const host = fakeHost({ makeInitEnv: async () => fakeInitEnv(fakeBatchEvaluator()) });
  host.send(initRequest('init-1', 'aa'));
  host.send({ id: 1, fen: BASE.fen, history: BASE.history, sims: 64, batch: 1 });
  // Microtasks only: the reply's ponder session has not reached its first batch.
  for (let i = 0; i < 100000 && host.reply(1) === undefined; i++) await Promise.resolve();
  const reply1 = host.reply(1) as { san: string; predictedReply?: { san: string } };
  assert.ok(reply1?.predictedReply !== undefined, JSON.stringify(reply1));
  host.send(initRequest('init-2', 'bb'));
  await untilReplied(host, 'init-2');
  await turns(400);
  const history = [...BASE.history, reply1.san, reply1.predictedReply!.san];
  host.send({ id: 2, fen: boardToFen(gameFromHistory(history).board), history, sims: 64, batch: 1 });
  const reply2 = (await untilReplied(host, 2)) as { stats?: { pondered?: boolean; model_sha256?: string } };
  assert.ok(reply2.stats !== undefined, JSON.stringify(reply2));
  assert.notEqual(reply2.stats.pondered, true, `a model aa result came back as a ponder hit under ${reply2.stats.model_sha256}`);
});
