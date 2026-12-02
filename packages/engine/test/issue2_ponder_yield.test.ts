// Issue #2: on single-threaded wasm `session.run` resolves through
// microtasks only, so a ponder session that never yields a macrotask keeps
// the worker's message loop from dispatching the next request (whose
// `handleFast` is what aborts pondering) until the whole ponder search ends.
// These tests emulate that with an evaluator that computes synchronously
// and returns an already-resolved promise, deliver the next request from a
// macrotask (as a worker message would be), and count ponder batches --
// never wall time.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardToFen } from '../src/fen.ts';
import type { WorkerReply, WorkerRequest } from '../src/protocol.ts';
import { gameFromHistory } from '../src/root.ts';
import { sanRecords } from '../src/san.ts';
import { WorkerEngine } from '../src/engine.ts';

function isOk(reply: WorkerReply): reply is WorkerReply & { action: number; san: string; stats: Record<string, unknown> } {
  return !('err' in reply);
}

// Microtask-only, like wasm1t: the rows are computed synchronously and the
// promise is already resolved when it is returned.
function countingEvaluator(): { evaluator: MlhBatchEvaluator; calls: () => number; onCall: (fn: () => void) => void } {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  let calls = 0;
  let hook: (() => void) | null = null;
  return {
    evaluator: (states) => {
      calls += 1;
      if (hook !== null) {
        const fn = hook;
        hook = null;
        fn();
      }
      return Promise.resolve(states.map((state) => leaf(state)));
    },
    calls: () => calls,
    onCall: (fn) => {
      hook = fn;
    },
  };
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

// batch 1, as a wasm 1-thread session runs; enough playouts that a full
// ponder search is many batches long.
const REQ1: WorkerRequest = { id: 1, fen: BASE.fen, history: BASE.history, sims: 96, batch: 1 };
// The next request: no history, so it starts no ponder session of its own.
const REQ2: WorkerRequest = { id: 2, fen: BASE.fen, sims: 8, batch: 1 };

// Evaluator calls REQ1's own search makes (pondering off), and the calls a
// full, never-aborted ponder session after it makes.
async function calibrate(): Promise<{ own: number; fullPonder: number }> {
  const plain = new WorkerEngine();
  plain.handlePonderSettings({ id: 's', type: 'ponderSettings', enabled: false });
  const a = countingEvaluator();
  assert.ok(isOk(await plain.handleFast(REQ1, a.evaluator)));
  const own = a.calls();

  const pondering = new WorkerEngine();
  const b = countingEvaluator();
  assert.ok(isOk(await pondering.handleFast(REQ1, b.evaluator)));
  await pondering.ponderingPromise();
  assert.equal(pondering.ponderCacheSize, 1, 'calibration: the ponder session should run to completion');
  return { own, fullPonder: b.calls() - own };
}

interface Trace {
  scheduled: number;
  dispatched: number;
  req2FirstCall: number;
  final: number;
}

// Runs REQ1 (which starts pondering), then delivers REQ2 from a macrotask
// produced by `schedule`, recording the ponder evaluator's call count at
// each point.
async function runWithNextRequestFromMacrotask(schedule: (fn: () => void) => void): Promise<Trace> {
  const engine = new WorkerEngine();
  const ponderEval = countingEvaluator();
  const reply1 = await engine.handleFast(REQ1, ponderEval.evaluator);
  assert.ok(isOk(reply1), JSON.stringify(reply1));

  const req2Eval = countingEvaluator();
  const trace: Trace = { scheduled: ponderEval.calls(), dispatched: -1, req2FirstCall: -1, final: -1 };
  req2Eval.onCall(() => {
    trace.req2FirstCall = ponderEval.calls();
  });
  const reply2 = await new Promise<WorkerReply>((resolve) => {
    schedule(() => {
      trace.dispatched = ponderEval.calls();
      resolve(engine.handleFast(REQ2, req2Eval.evaluator));
    });
  });
  assert.ok(isOk(reply2), JSON.stringify(reply2));
  await engine.ponderingPromise();
  trace.final = ponderEval.calls();
  return trace;
}

test('#2: the next request, delivered by a macrotask, aborts a microtask-only ponder session within one batch', async () => {
  const { own, fullPonder } = await calibrate();
  assert.ok(fullPonder >= 20, `calibration: a full ponder session should be many batches long, got ${fullPonder}`);

  const trace = await runWithNextRequestFromMacrotask((fn) => setImmediate(fn));
  const ponderCalls = trace.final - own;
  // Batches the ponder session ran between the next request being queued
  // and the worker getting to dispatch it.
  assert.ok(
    trace.dispatched - trace.scheduled <= 2,
    `the next request waited ${trace.dispatched - trace.scheduled} ponder batches to be dispatched ` +
      `(full ponder session: ${fullPonder})`,
  );
  // Once dispatched, the real search waits at most the one batch in flight.
  assert.ok(
    trace.req2FirstCall - trace.dispatched <= 1,
    `the real search waited ${trace.req2FirstCall - trace.dispatched} ponder batches after its abort`,
  );
  assert.ok(ponderCalls < fullPonder, `the ponder session ran to completion (${ponderCalls} of ${fullPonder} calls)`);
});

test('#2: fresh-MessageChannel branch (no setImmediate): a posted message aborts the ponder session, no hang', async () => {
  const { own, fullPonder } = await calibrate();
  const g = globalThis as { setImmediate?: unknown };
  const saved = g.setImmediate;
  g.setImmediate = undefined;
  try {
    const trace = await runWithNextRequestFromMacrotask((fn) => {
      const channel = new MessageChannel();
      channel.port1.onmessage = () => {
        channel.port1.close();
        channel.port2.close();
        fn();
      };
      channel.port2.postMessage(null);
    });
    const ponderCalls = trace.final - own;
    assert.ok(
      trace.final - trace.dispatched <= 1,
      `${trace.final - trace.dispatched} ponder batches ran after the abort`,
    );
    assert.ok(ponderCalls < fullPonder, `the ponder session ran to completion (${ponderCalls} of ${fullPonder} calls)`);
  } finally {
    g.setImmediate = saved;
  }
});
