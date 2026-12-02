// Issue #1: the ponder cache must only ever hold the current ponder
// session's entries. Its keys fold in the main tree's evaluation count, so
// once the next real search (or a reply) has happened, an older entry can
// never match again; each holds a whole scratch tree plus a bias-table copy.
// Fake evaluator throughout, one WorkerEngine kept across moves (as a page
// keeping one worker across games does).

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { decodeAction } from '../src/actions.ts';
import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardToFen } from '../src/fen.ts';
import { predictReplies } from '../src/ponder.ts';
import type { WorkerReply, WorkerRequest } from '../src/protocol.ts';
import { gameFromHistory } from '../src/root.ts';
import { buildSan, sanRecords } from '../src/san.ts';
import { WorkerEngine } from '../src/engine.ts';

function isOk(reply: WorkerReply): reply is WorkerReply & { action: number; san: string; stats: Record<string, unknown> } {
  return !('err' in reply);
}

function fakeBatchEvaluator(): MlhBatchEvaluator {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  return (states) => states.map((state) => leaf(state));
}

function buildHistory(n: number): string[] {
  const history: string[] = [];
  let board = gameFromHistory(history).board;
  for (let i = 0; i < n; i++) {
    const records = sanRecords(board);
    assert.ok(records.length > 0, `no legal move at ply ${i}`);
    history.push(records[0].san);
    board = gameFromHistory(history).board;
  }
  return history;
}

function request(id: number | string, history: string[], overrides: Partial<WorkerRequest> = {}): WorkerRequest {
  return { id, fen: boardToFen(gameFromHistory(history).board), history, sims: 16, batch: 4, ...overrides };
}

// The engine's predicted replies to `reply`, read off its standing tree.
function predictedSans(engine: WorkerEngine, history: string[], reply: { action: number; san: string }, k: number): string[] {
  const after = gameFromHistory([...history, reply.san]).board;
  return predictReplies(engine.tree!.root!, reply.action, k).map((a) => buildSan(after, decodeAction(after, a).struct));
}

// A legal reply outside the predicted set.
function unpredictedSan(history: string[], engineSan: string, predicted: string[]): string {
  const after = gameFromHistory([...history, engineSan]).board;
  const record = sanRecords(after).find((r) => !predicted.includes(r.san));
  assert.ok(record !== undefined, 'no legal reply outside the predicted set');
  return record.san;
}

// Plays `moves` engine moves, each answered with a reply the engine did not
// predict; returns the cache size after each move's ponder session settled.
async function playMispredicted(engine: WorkerEngine, k: number, moves: number): Promise<{ sizes: number[]; history: string[] }> {
  let history = buildHistory(2);
  const sizes: number[] = [];
  for (let move = 0; move < moves; move++) {
    const reply = await engine.handleFast(request(move, history), fakeBatchEvaluator());
    assert.ok(isOk(reply), JSON.stringify(reply));
    if (!isOk(reply)) break;
    assert.notEqual(reply.stats.pondered, true, `move ${move} unexpectedly hit the ponder cache`);
    await engine.ponderingPromise();
    sizes.push(engine.ponderCacheSize);
    const predicted = predictedSans(engine, history, reply, k);
    history = [...history, reply.san, unpredictedSan(history, reply.san, predicted)];
  }
  return { sizes, history };
}

test('#1: mispredicted replies leave no dead entries -- the cache never holds more than k entries', async () => {
  for (const k of [1, 3]) {
    const engine = new WorkerEngine();
    engine.handlePonderSettings({ id: 's', type: 'ponderSettings', k });
    const { sizes } = await playMispredicted(engine, k, 6);
    assert.equal(sizes.length, 6);
    assert.ok(
      sizes.every((size) => size >= 1 && size <= k),
      `k ${k}: cache size after each move ${JSON.stringify(sizes)}`,
    );
  }
});

test('#1: a correctly predicted reply still hits after earlier misses, and the cache stays within k', async () => {
  const k = 2;
  const engine = new WorkerEngine();
  engine.handlePonderSettings({ id: 's', type: 'ponderSettings', k });
  let { history } = await playMispredicted(engine, k, 3);

  const reply = await engine.handleFast(request('pre-hit', history), fakeBatchEvaluator());
  assert.ok(isOk(reply), JSON.stringify(reply));
  if (!isOk(reply)) return;
  await engine.ponderingPromise();
  assert.ok(engine.ponderCacheSize >= 1 && engine.ponderCacheSize <= k, `size ${engine.ponderCacheSize}`);

  // The human plays the SECOND prediction: the first entry is dropped with it.
  const predicted = predictedSans(engine, history, reply, k);
  assert.equal(predicted.length, k);
  history = [...history, reply.san, predicted[k - 1]!];
  const hit = await engine.handleFast(request('hit', history), fakeBatchEvaluator());
  assert.ok(isOk(hit), JSON.stringify(hit));
  if (!isOk(hit)) return;
  assert.equal(hit.stats.pondered, true, 'a correctly predicted reply must hit');
  await engine.ponderingPromise();
  assert.ok(engine.ponderCacheSize >= 1 && engine.ponderCacheSize <= k, `size after the hit ${engine.ponderCacheSize}`);
});

// Requests that never reach (or never use) the ponder lookup still drop the
// previous session's entries once the position or the main tree has moved on.
async function pondered(engine: WorkerEngine): Promise<string[]> {
  const history = buildHistory(2);
  const reply = await engine.handleFast(request('p', history), fakeBatchEvaluator());
  assert.ok(isOk(reply), JSON.stringify(reply));
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 1, 'setup: one predicted reply cached');
  return history;
}

test('#1: an analysis request (no ponder lookup) drops the previous session`s entries', async () => {
  const engine = new WorkerEngine();
  const history = await pondered(engine);
  const reply = await engine.handleFast(
    { id: 'a', fen: boardToFen(gameFromHistory(history).board), history, analyze: true, nodeCeiling: 16, batch: 4 },
    fakeBatchEvaluator(),
  );
  assert.ok(isOk(reply), JSON.stringify(reply));
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 0);
});

test('#1: a request without history drops the previous session`s entries', async () => {
  const engine = new WorkerEngine();
  const history = await pondered(engine);
  const { history: _history, ...noHistory } = request('nh', history);
  const reply = await engine.handleFast(noHistory, fakeBatchEvaluator());
  assert.ok(isOk(reply), JSON.stringify(reply));
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 0);
});

// Under `rules: 'ligungi'` this position has exactly one legal action (the
// same oracle record forced_move.test.ts uses).
const FORCED_FEN =
  'j6g1/2r|A:N|mf1|s:s|1/d2Ad3d/1r|f:G|3|I:a|2/1w1|S:W|2d2/j|D:n|7/J1F2|W:n|2n/5wM|R:N|1/S5J1F -/- w 1 - 49';

test('#1: a forced reply drops the previous session`s entries', async () => {
  const engine = new WorkerEngine();
  await pondered(engine);
  const reply = await engine.handleFast({ id: 'f', fen: FORCED_FEN, rules: 'ligungi', sims: 4 }, fakeBatchEvaluator());
  assert.ok(isOk(reply), JSON.stringify(reply));
  assert.equal(reply.stats.forced, true, JSON.stringify(reply.stats));
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 0);
});

test('#1: a resumed ponder session (ponderNow) never leaves more than k entries', async () => {
  const engine = new WorkerEngine();
  engine.handlePonderSettings({ id: 's1', type: 'ponderSettings', k: 3 });
  const history = buildHistory(2);
  const reply = await engine.handleFast(request(1, history), fakeBatchEvaluator());
  assert.ok(isOk(reply), JSON.stringify(reply));
  if (!isOk(reply)) return;
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 3, 'setup: three predicted replies cached');

  // Gate pondering off and back on with k 1, then resume from the standing tree.
  engine.handlePonderSettings({ id: 's2', type: 'ponderSettings', hidden: true });
  engine.handlePonderSettings({ id: 's3', type: 'ponderSettings', hidden: false, k: 1 });
  const standing = [...history, reply.san];
  const ponderNow = (id: string) =>
    engine.handlePonderNow({ id, type: 'ponderNow', fen: boardToFen(gameFromHistory(standing).board), history: standing });
  // The one predicted reply left at k 1 is cached already: nothing to
  // search, and the entries beyond k are dropped.
  assert.deepEqual(ponderNow('pn1'), { id: 'pn1', started: false, reason: 'already_pondered' });
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 1);
  // At k 2 the resumed session searches the second one again.
  engine.handlePonderSettings({ id: 's4', type: 'ponderSettings', k: 2 });
  assert.deepEqual(ponderNow('pn2'), { id: 'pn2', started: true });
  await engine.ponderingPromise();
  assert.equal(engine.ponderCacheSize, 2);
});
