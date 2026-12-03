// Issue #5 (Search, review of the bias reset): the bias table is capped
// within a game. Before each real or ponder search the engine drops entries
// past BIAS_TABLE_CAP: never-updated (gen-0) entries first, oldest first, then
// the least recently updated. Dropping a gen-0 entry changes nothing. Fake
// evaluator throughout.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { decodeAction } from '../src/actions.ts';
import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import { BIAS_TABLE_CAP, WorkerEngine } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardToFen } from '../src/fen.ts';
import type { WorkerReply, WorkerRequest } from '../src/protocol.ts';
import { gameFromHistory } from '../src/root.ts';
import { buildSan } from '../src/san.ts';
import { SubtreeValueBias } from '../src/search/bias.ts';
import type { BiasEntry } from '../src/search/bias.ts';

const SIMS = 24;
const BATCH = 4;

function freshTable(): SubtreeValueBias {
  return new SubtreeValueBias({ freeProp: 0.8, weightFloor: 1e-6 });
}

function entry(gen: number, weight = gen === 0 ? 0 : 1): BiasEntry {
  return { errSum: Float64Array.from(gen === 0 ? [0, 0, 0] : [0.1 * gen, -0.2, 0.05]), weightSum: weight, gen };
}

test('evictToCap drops never-updated entries first, then the least recently written, down to exactly the cap', () => {
  const zero = new Float64Array(3);
  const write = (b: SubtreeValueBias, key: number): void => {
    b.update({ key, contribution: zero, weight: 0, gen: 0, delta: Float64Array.from([0.1, 0, -0.1]), newWeight: 1 });
  };
  const bias = freshTable();
  for (let key = 0; key < 8; key++) bias.generation(key);
  // Keys 1 and 3 updated early and often; 5, then 7, once each, later; 1
  // once more between them. The rest are never-updated placeholders.
  for (let i = 0; i < 6; i++) {
    write(bias, 1);
    write(bias, 3);
  }
  write(bias, 5);
  write(bias, 1);
  write(bias, 7);
  assert.equal(bias.evictToCap(10), 0, 'under the cap: nothing dropped');
  assert.equal(bias.evictToCap(5), 3);
  assert.deepEqual(bias.keys(), [1, 3, 5, 6, 7], 'the three oldest placeholders went first');
  assert.equal(bias.evictToCap(3), 2);
  assert.deepEqual(bias.keys(), [1, 5, 7], 'then the last placeholder, then 3 (written least recently, count 6)');
  assert.equal(bias.evictToCap(2), 1);
  assert.deepEqual(bias.keys(), [1, 7], 'then 5, written before the last update of 1');
});

test('dropping gen-0 entries changes no later read, generation or update', () => {
  const zero = new Float64Array(3);
  const run = (evict: boolean): unknown[] => {
    const bias = freshTable();
    for (let key = 0; key < 6; key++) bias.entries.set(key, entry(key % 2 === 0 ? 0 : 2));
    if (evict) assert.equal(bias.evictToCap(3), 3);
    const out: unknown[] = [];
    for (let key = 0; key < 6; key++) {
      out.push(Array.from(bias.read(key)), bias.generation(key));
      const r = bias.update({ key, contribution: zero, weight: 0, gen: 0, delta: Float64Array.from([0.1, 0, -0.1]), newWeight: 1.5 });
      out.push(Array.from(r.contribution), r.weight, r.gen, Array.from(bias.read(key)));
    }
    return out;
  };
  assert.deepEqual(run(true), run(false));
});

type OkReply = WorkerReply & { action: number; san: string; stats: Record<string, unknown> };

function expectOk(reply: WorkerReply): OkReply {
  assert.ok(!('err' in reply), JSON.stringify(reply));
  return reply as OkReply;
}

function fenOf(history: string[]): string {
  return boardToFen(gameFromHistory(history).board);
}

function request(id: string, history: string[]): WorkerRequest {
  return { id, fen: fenOf(history), history: [...history], sims: SIMS, batch: BATCH };
}

// Records the engine's table size and gen>=1 keys at the next evaluator call
// once armed: the root evaluation, before the search writes anything.
function probe(engine: () => WorkerEngine): {
  evaluator: MlhBatchEvaluator;
  arm: () => void;
  seen: () => { size: number; updated: Set<number> };
} {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  let armed = false;
  let seen: { size: number; updated: Set<number> } | null = null;
  return {
    evaluator: (states) => {
      if (armed) {
        armed = false;
        const entries = engine().tree!.bias.entries;
        seen = { size: entries.size, updated: new Set([...entries].filter(([, e]) => e.gen > 0).map(([k]) => k)) };
      }
      return states.map((state) => leaf(state));
    },
    arm: () => {
      armed = true;
      seen = null;
    },
    seen: () => {
      assert.ok(seen !== null, 'the armed probe never saw an evaluator call');
      return seen!;
    },
  };
}

// Fills the table past the cap with synthetic entries on keys a search never
// uses: `updated` of them with gen >= 1, the rest gen-0 placeholders.
function overfill(engine: WorkerEngine, total: number, updated: number): void {
  const entries = engine.tree!.bias.entries;
  for (let i = 0; i < total; i++) entries.set(2 ** 40 + i, entry(i < updated ? 1 + (i % 3) : 0));
}

test('a real search starts from at most BIAS_TABLE_CAP entries, keeping every updated entry while gen-0 ones suffice', async () => {
  const engine = new WorkerEngine();
  engine.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });
  const p = probe(() => engine);
  const first = expectOk(await engine.handleFast(request('g0', []), p.evaluator));
  // The opponent's reply: the first legal move.
  const game = gameFromHistory([first.san]);
  const h = [first.san, buildSan(game.board, decodeAction(game.board, game.validMoves().indexOf(1)).struct)];

  overfill(engine, BIAS_TABLE_CAP + 5_000, BIAS_TABLE_CAP / 2);
  const updatedBefore = new Set([...engine.tree!.bias.entries].filter(([, e]) => e.gen > 0).map(([k]) => k));
  assert.ok(engine.tree!.bias.size > BIAS_TABLE_CAP, 'precondition: over the cap');

  p.arm();
  expectOk(await engine.handleFast(request('g2', h), p.evaluator));
  const seen = p.seen();
  assert.equal(seen.size, BIAS_TABLE_CAP, 'table size at the start of the search');
  assert.deepEqual([...updatedBefore].filter((k) => !seen.updated.has(k)), [], 'updated entries dropped');
});

test('an analysis never evicts: it searches from the whole table and leaves it as it was', async () => {
  const engine = new WorkerEngine();
  engine.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });
  const p = probe(() => engine);
  expectOk(await engine.handleFast(request('g0', []), p.evaluator));
  overfill(engine, BIAS_TABLE_CAP + 1_000, 10);
  const size = engine.tree!.bias.size;
  p.arm();
  expectOk(await engine.handleFast({ id: 'an', fen: fenOf([]), analyze: true, nodeCeiling: 32, batch: BATCH }, p.evaluator));
  assert.equal(p.seen().size, size, 'the analysis started from the whole table');
  assert.equal(engine.tree!.bias.size, size, 'and restored it');
});

test('dropping the placeholders a real game left changes no later reply', async () => {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const evaluator: MlhBatchEvaluator = (states) => states.map((state) => leaf(state));
  const play = async (engine: WorkerEngine, history: string[]): Promise<OkReply> =>
    expectOk(await engine.handleFast(request(`r${history.length}`, history), evaluator));
  const a = new WorkerEngine();
  const b = new WorkerEngine();
  for (const engine of [a, b]) engine.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });
  const h: string[] = [];
  for (let i = 0; i < 6; i++) {
    const ra = await play(a, h);
    const rb = await play(b, h);
    assert.equal(ra.san, rb.san);
    h.push(ra.san);
  }
  const table = a.tree!.bias;
  const placeholders = [...table.entries.values()].filter((e) => e.gen === 0).length;
  assert.ok(placeholders > 0, 'precondition: the game left placeholders');
  assert.equal(table.evictToCap(table.size - placeholders), placeholders);
  const zero = (r: OkReply): unknown => ({ ...r, stats: { ...r.stats, ms: 0 } });
  assert.deepEqual(zero(await play(a, h)), zero(await play(b, h)));
});

// Copy-on-write snapshots: `share()` hands out a Map sharing every entry
// object and `adopt()` installs one; an entry is copied on its first write.
test('share() copies no entry, and writes on either side never reach the other', () => {
  const zero = new Float64Array(3);
  const plain = (b: SubtreeValueBias): unknown =>
    b.keys().map((k) => [k, Array.from(b.entry(k)!.errSum), b.entry(k)!.weightSum, b.entry(k)!.gen]);
  const write = (b: SubtreeValueBias, key: number): void => {
    b.update({ key, contribution: zero, weight: 0, gen: 0, delta: Float64Array.from([0.3, 0, -0.3]), newWeight: 2 });
  };
  const live = freshTable();
  for (let key = 0; key < 4; key++) write(live, key);
  const before = plain(live);
  const snapshot = live.share();
  for (const [key, stored] of snapshot) assert.equal(stored, live.entry(key), 'the snapshot shares the entry object');

  write(live, 1);
  live.decayAll();
  const a = freshTable();
  const b = freshTable();
  a.adopt(snapshot);
  b.adopt(snapshot);
  write(a, 2);
  write(b, 3);
  const asTable = (map: Map<number, BiasEntry>): SubtreeValueBias => {
    const t = freshTable();
    t.entries = map;
    return t;
  };
  assert.deepEqual(plain(asTable(snapshot)), before, 'the snapshot never moved');
  assert.notDeepEqual(plain(live), before);
  assert.equal(a.entry(3), snapshot.get(3), 'a shares what it did not write');
  assert.notEqual(a.entry(2), snapshot.get(2), 'a copied what it wrote');
  assert.deepEqual(plain(a).slice(3), (before as unknown[]).slice(3), 'b wrote nothing into a');
  assert.deepEqual(plain(b).slice(2, 3), (before as unknown[]).slice(2, 3), 'a wrote nothing into b');
});

test('a ponder hit adopts a table that shares the untouched entries of the main table', async () => {
  const engine = new WorkerEngine();
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const evaluator: MlhBatchEvaluator = (states) => states.map((state) => leaf(state));
  const first = expectOk(await engine.handleFast(request('g0', []), evaluator));
  await engine.ponderingPromise();
  const main = engine.tree!;
  const predicted = (first as { predictedReply?: { san: string } }).predictedReply!.san;
  const hit = expectOk(await engine.handleFast(request('g2', [first.san, predicted]), evaluator));
  assert.equal(hit.stats.pondered, true, 'precondition: a ponder hit');
  const adopted = engine.tree!;
  assert.notEqual(adopted, main, 'precondition: the pondered tree was adopted');
  let shared = 0;
  for (const [key, stored] of adopted.bias.entries) if (main.bias.entries.get(key) === stored) shared += 1;
  assert.ok(shared > 0, `entries shared between the main and the pondered table: ${shared} of ${adopted.bias.size}`);
});

// F1 (review): a ponder search starts from the table the real search at the
// same position would start from, cap applied, so a ponder hit over the cap
// still equals the unpondered reply and leaves the same table.
test('F1: over the cap, a ponder hit equals the unpondered reply and leaves the same table', async () => {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const evaluator: MlhBatchEvaluator = (states) => states.map((state) => leaf(state));
  const withoutTiming = (reply: OkReply): unknown => {
    const stats = { ...reply.stats };
    delete stats.ms;
    delete stats.phases;
    delete stats.pondered;
    return { ...reply, stats };
  };
  const sorted = (engine: WorkerEngine): unknown =>
    [...engine.tree!.bias.entries]
      .map(([k, e]) => [k, Array.from(e.errSum), e.weightSum, e.gen])
      .sort((a, b) => (a[0] as number) - (b[0] as number));
  const pondering = new WorkerEngine();
  const quiet = new WorkerEngine();
  for (const e of [pondering, quiet]) e.handlePonderSettings({ id: 'p0', type: 'ponderSettings', enabled: false });
  const r0 = expectOk(await pondering.handleFast(request('r0', []), evaluator));
  assert.equal(expectOk(await quiet.handleFast(request('r0', []), evaluator)).san, r0.san);
  // The same synthetic fill on both: CAP much-updated entries on keys a
  // search never uses.
  for (const e of [pondering, quiet]) {
    for (let i = 0; i < BIAS_TABLE_CAP; i++) e.tree!.bias.entries.set(2 ** 40 + i, entry(1000));
  }
  pondering.handlePonderSettings({ id: 'p1', type: 'ponderSettings', enabled: true });
  const reply0 = gameFromHistory([r0.san]);
  const h1 = [r0.san, buildSan(reply0.board, decodeAction(reply0.board, reply0.validMoves().indexOf(1)).struct)];
  const r1 = expectOk(await pondering.handleFast(request('r1', h1), evaluator));
  const q1 = expectOk(await quiet.handleFast(request('r1', h1), evaluator));
  assert.deepEqual(withoutTiming(r1), withoutTiming(q1));
  await pondering.ponderingPromise();
  assert.ok(pondering.tree!.bias.size > BIAS_TABLE_CAP, 'precondition: over the cap when pondering started');
  const predicted = (r1 as { predictedReply?: { san: string } }).predictedReply!.san;
  const h2 = [...h1, r1.san, predicted];
  const r2 = expectOk(await pondering.handleFast(request('r2', h2), evaluator));
  const q2 = expectOk(await quiet.handleFast(request('r2', h2), evaluator));
  assert.equal(r2.stats.pondered, true, 'precondition: a ponder hit');
  assert.deepEqual(withoutTiming(r2), withoutTiming(q2), 'replies');
  assert.deepEqual(sorted(pondering), sorted(quiet), 'tables');
});
