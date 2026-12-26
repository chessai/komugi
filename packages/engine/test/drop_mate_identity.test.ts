// KOM-1355 (Unit 7b, U7/V6; docs/design/kom1355-drop-mate-defence.md
// section 6): the drop-mate defence through the worker protocol. A request
// with no `config` runs under PRODUCTION_IDENTITY, which ships the check on;
// `config.dropMateDefence: false` turns it off; with `config.discovery:
// false` the check never runs whatever `dropMateDefence` says (the effective
// flag is `discovery && dropMateDefence`). Every case runs through
// `handle()` and through `handleFast()`, each on a fresh engine, so a search
// call site in engine.ts that drops the flag goes red. The ponder call sites
// are covered by `ponder_chain_keeps_drop_mate` (a reply, a ponder hit, and a
// second hit on the continuation that hit started) together with
// ponder.test.ts's own hit-equals-unpondered test.

import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, relative, resolve } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { decodeAction } from '../src/actions.ts';
import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import { configIdentityString, WorkerEngine } from '../src/engine.ts';
import { fakeLogits, fakeMovesLeft, fakeWdl, makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardToFen } from '../src/fen.ts';
import { predictReplies } from '../src/ponder.ts';
import type { RequestConfig, WorkerReply, WorkerReplyOk, WorkerRequest } from '../src/protocol.ts';
import { gameFromHistory } from '../src/root.ts';
import { buildSan, sanRecords } from '../src/san.ts';
import type { MlhLeafEval } from '../src/search/mlh.ts';
import { tscOrSkip } from './support/tsc.ts';

// Section 8's F-MOTIF (black to move; black's own mate-in-three starts
// with 新兵(2-1-1), action 34280) -- the same literal as drop_mate.test.ts.
const F_MOTIF = '7|G:D|M/7|G:D|1/8W/6|d:g|2/9/9/9/9/m8 -/d1 b 3 - 40';
const WITNESS = 34280;
const SIMS = 16;
// The move the full 16-playout search plays when the check does not run
// (measured under the h = 0 evaluator below).
const OFF_ACTION = 2688;

// The h = 0 fake evaluator: the deterministic fake's outputs for hash 0,
// returned for every state.
const H0: MlhLeafEval = { policyLogits: fakeLogits(0, ACTION_SIZE), wdl: fakeWdl(0), movesLeft: fakeMovesLeft(0) };

function request(config?: RequestConfig): WorkerRequest {
  const req: WorkerRequest = { id: 'f-motif', fen: F_MOTIF, sims: SIMS };
  if (config !== undefined) req.config = config;
  return req;
}

function ok(reply: WorkerReply, label: string): WorkerReplyOk {
  assert.ok(!('err' in reply), `${label}: ${JSON.stringify(reply)}`);
  return reply as WorkerReplyOk;
}

// The request through handle() and through handleFast() (ponder off, so no
// speculative search outlives the test), each on its own fresh engine.
async function bothPaths(req: WorkerRequest): Promise<Array<[string, WorkerReplyOk]>> {
  const exact = new WorkerEngine({ leafEvaluator: () => H0 });
  const fast = new WorkerEngine({ leafEvaluator: () => H0 });
  fast.handlePonderSettings({ id: 'ponder-off', type: 'ponderSettings', enabled: false });
  return [
    ['handle', ok(exact.handle(req), 'handle')],
    ['handleFast', ok(await fast.handleFast(req, fast.defaultBatchEvaluator()), 'handleFast')],
  ];
}

test('production_request_defends', async () => {
  for (const [label, reply] of await bothPaths(request())) {
    assert.equal(reply.action, WITNESS, `${label}: action`);
    assert.ok(reply.stats.tactical !== null, `${label}: tactical present`);
    assert.equal(reply.stats.tactical.dropMateWitness, WITNESS, `${label}: dropMateWitness`);
    assert.equal(reply.stats.dropMate, 'on', `${label}: stats.dropMate`);
  }
  for (const [label, reply] of await bothPaths(request({ dropMateDefence: false }))) {
    assert.equal(reply.stats.dropMate, 'off', `${label}: off stats.dropMate`);
    assert.ok(reply.stats.tactical !== null, `${label}: off tactical present`);
    assert.ok(!('dropMateWitness' in reply.stats.tactical), `${label}: off has no dropMateWitness`);
    assert.equal(reply.action, OFF_ACTION, `${label}: off action`);
  }
});

test('discovery_off_disables_check', async () => {
  for (const [label, reply] of await bothPaths(request({ discovery: false, dropMateDefence: true }))) {
    assert.equal(reply.stats.dropMate, 'off', `${label}: stats.dropMate`);
    assert.equal(reply.stats.discovery, 'off', `${label}: stats.discovery`);
    // Discovery off builds no survey, so there is no tactical record at all
    // (hence no dropMateWitness), and the full search runs.
    assert.equal(reply.stats.tactical, null, `${label}: tactical`);
    assert.equal(reply.stats.playouts, SIMS, `${label}: playouts`);
    assert.equal(reply.action, OFF_ACTION, `${label}: action`);
  }
  assert.equal(
    configIdentityString(false, 10, { lam: 0.05, tau0: 0.8, tau1: 0.9, slope: 32 }, true),
    '{"discovery":false,"draftmin":10,"mlh":{"lam":0.05,"tau0":0.8,"tau1":0.9,"slope":32}}',
  );
});

// ---- the ponder chain -------------------------------------------------------

function fakeBatchEvaluator(): MlhBatchEvaluator {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  return (states) => states.map((state) => leaf(state));
}

// record_kom1198_golden.ts's own walk: at each ply, the first legal SAN of the
// position reached so far. 70 plies is past the draft, so the drop-mate check
// actually runs (dropMateSkipped null) in every search below.
function walk(n: number): string[] {
  const history: string[] = [];
  for (let i = 0; i < n; i++) history.push(sanRecords(gameFromHistory(history).board)[0]!.san);
  return history;
}

function historyRequest(id: string, history: string[], config?: RequestConfig): WorkerRequest {
  const req: WorkerRequest = { id, fen: boardToFen(gameFromHistory(history).board), history, sims: SIMS, batch: 4 };
  if (config !== undefined) req.config = config;
  return req;
}

// The history the next request carries when the human plays the engine's top
// predicted reply to `reply` (ponder.ts's `predictReplies`, k = 1, read off
// the engine's current tree -- after a hit, the adopted pondered tree).
function predictedHistory(engine: WorkerEngine, history: string[], reply: WorkerReplyOk): string[] {
  const board = gameFromHistory([...history, reply.san]).board;
  const [predicted] = predictReplies(engine.tree!.root!, reply.action, 1);
  assert.ok(predicted !== undefined, 'no predicted reply under the chosen child');
  return [...history, reply.san, buildSan(board, decodeAction(board, predicted).struct)];
}

// Like ponder.test.ts's `statsOf`: the stats minus the fields a ponder hit may
// differ in (`ms`, `phases`, `pondered`, `remembered`, and the refutation
// survey's bookkeeping: a ponder search surveys only the move it would play).
function statsOf(reply: WorkerReplyOk): Record<string, unknown> {
  const stats: Record<string, unknown> = { ...reply.stats };
  delete stats.ms;
  delete stats.phases;
  delete stats.pondered;
  delete stats.remembered;
  if (reply.stats.tactical !== null) {
    const { candidateTransitions: _t, providerCalls: _c, refuted: _r, truncated: _x, ...kept } = reply.stats.tactical;
    stats.tactical = kept;
  }
  return stats;
}

test('ponder_chain_keeps_drop_mate', async () => {
  const h1 = walk(70);
  const engine = new WorkerEngine();
  const r1 = ok(await engine.handleFast(historyRequest('c1', h1), fakeBatchEvaluator()), 'reply 1');
  await engine.ponderingPromise();
  const h2 = predictedHistory(engine, h1, r1);
  const r2 = ok(await engine.handleFast(historyRequest('c2', h2), fakeBatchEvaluator()), 'reply 2');
  assert.equal(r2.stats.pondered, true, 'reply 2 is a ponder hit');
  await engine.ponderingPromise();
  const h3 = predictedHistory(engine, h2, r2);
  const r3 = ok(await engine.handleFast(historyRequest('c3', h3), fakeBatchEvaluator()), 'reply 3');
  assert.equal(r3.stats.pondered, true, 'reply 3 is a ponder hit on the post-hit continuation');
  assert.equal(r3.stats.dropMate, 'on', 'reply 3: stats.dropMate');
  assert.ok(r3.stats.tactical !== null, 'reply 3: tactical present');
  assert.deepEqual(r3.stats.tactical.dropMateRefuted, [], 'reply 3: dropMateRefuted');
  assert.equal(r3.stats.tactical.dropMateWitness, null, 'reply 3: dropMateWitness');
  assert.equal(r3.stats.tactical.dropMateSkipped, null, 'reply 3: dropMateSkipped');

  // ponder.test.ts's baseline: a fresh engine, pondering off, processing the
  // same three requests for real.
  const plain = new WorkerEngine();
  plain.handlePonderSettings({ id: 'ponder-off', type: 'ponderSettings', enabled: false });
  ok(await plain.handleFast(historyRequest('c1', h1), fakeBatchEvaluator()), 'unpondered 1');
  ok(await plain.handleFast(historyRequest('c2', h2), fakeBatchEvaluator()), 'unpondered 2');
  const p3 = ok(await plain.handleFast(historyRequest('c3', h3), fakeBatchEvaluator()), 'unpondered 3');
  assert.equal(r3.action, p3.action, 'reply 3 action equals the unpondered reply');
  assert.equal(r3.stamp, p3.stamp, 'reply 3 stamp equals the unpondered reply');
  assert.deepEqual(statsOf(r3), statsOf(p3), 'reply 3 stats equal the unpondered reply');
});

// ---- KOM-1400 (KOM-1376 review F1/F2): non-boolean flags and the override ----

const MLH = { lam: 0.05, tau0: 0.8, tau1: 0.9, slope: 32 };
const PLAIN_IDENTITY = '{"discovery":true,"draftmin":10,"mlh":{"lam":0.05,"tau0":0.8,"tau1":0.9,"slope":32}}';

// Review F1: the worker protocol is JSON over postMessage, so an untyped host
// can send a non-boolean flag. search.ts runs the check only for `=== true`;
// the label and the identity string must read the same rule.
test('nonboolean_flag_reads_off', async () => {
  const wire = 1 as unknown as boolean;
  for (const [label, reply] of await bothPaths(request({ dropMateDefence: wire }))) {
    assert.equal(reply.stats.dropMate, 'off', `${label}: stats.dropMate`);
    assert.ok(reply.stats.tactical !== null, `${label}: tactical present`);
    assert.ok(!('dropMateWitness' in reply.stats.tactical), `${label}: the check did not run`);
    assert.equal(reply.action, OFF_ACTION, `${label}: action`);
  }
  assert.equal(configIdentityString(true, 10, MLH, wire), PLAIN_IDENTITY);
});

// Review F1, ponder side: a tree searched with a non-boolean flag (check off)
// must never answer a production request (check on) as a ponder hit.
test('ponder_no_cross_flag_hit_nonboolean', async () => {
  const h1 = walk(70);
  const engine = new WorkerEngine();
  const wire: RequestConfig = { dropMateDefence: 1 as unknown as boolean };
  const r1 = ok(await engine.handleFast(historyRequest('n1', h1, wire), fakeBatchEvaluator()), 'reply 1');
  assert.equal(r1.stats.dropMate, 'off', 'reply 1: stats.dropMate');
  await engine.ponderingPromise();
  const h2 = predictedHistory(engine, h1, r1);
  const r2 = ok(await engine.handleFast(historyRequest('n2', h2), fakeBatchEvaluator()), 'reply 2');
  assert.notEqual(r2.stats.pondered, true, 'reply 2 (production) must not hit the check-off ponder entry');
  assert.equal(r2.stats.dropMate, 'on', 'reply 2: stats.dropMate');
  assert.ok(r2.stats.tactical !== null && 'dropMateRefuted' in r2.stats.tactical, 'reply 2: the check ran');
});

// Review F2: the ponder path with the request-level override off. Both hits
// happen, are labelled off, carry no drop-mate fields, and equal a fresh
// ponder-off engine's replies to the same three requests.
test('ponder_chain_override_off', async () => {
  const off: RequestConfig = { dropMateDefence: false };
  const h1 = walk(70);
  const engine = new WorkerEngine();
  const r1 = ok(await engine.handleFast(historyRequest('o1', h1, off), fakeBatchEvaluator()), 'reply 1');
  await engine.ponderingPromise();
  const h2 = predictedHistory(engine, h1, r1);
  const r2 = ok(await engine.handleFast(historyRequest('o2', h2, off), fakeBatchEvaluator()), 'reply 2');
  assert.equal(r2.stats.pondered, true, 'reply 2 is a ponder hit');
  await engine.ponderingPromise();
  const h3 = predictedHistory(engine, h2, r2);
  const r3 = ok(await engine.handleFast(historyRequest('o3', h3, off), fakeBatchEvaluator()), 'reply 3');
  assert.equal(r3.stats.pondered, true, 'reply 3 is a ponder hit on the post-hit continuation');
  for (const [label, r] of [['reply 2', r2], ['reply 3', r3]] as const) {
    assert.equal(r.stats.dropMate, 'off', `${label}: stats.dropMate`);
    assert.ok(r.stats.tactical !== null, `${label}: tactical present`);
    assert.ok(!('dropMateRefuted' in r.stats.tactical), `${label}: no drop-mate fields`);
  }
  const plain = new WorkerEngine();
  plain.handlePonderSettings({ id: 'ponder-off', type: 'ponderSettings', enabled: false });
  ok(await plain.handleFast(historyRequest('o1', h1, off), fakeBatchEvaluator()), 'unpondered 1');
  const p2 = ok(await plain.handleFast(historyRequest('o2', h2, off), fakeBatchEvaluator()), 'unpondered 2');
  const p3 = ok(await plain.handleFast(historyRequest('o3', h3, off), fakeBatchEvaluator()), 'unpondered 3');
  assert.equal(r2.action, p2.action, 'reply 2 action equals the unpondered reply');
  assert.equal(r3.action, p3.action, 'reply 3 action equals the unpondered reply');
  assert.deepEqual(statsOf(r2), statsOf(p2), 'reply 2 stats equal the unpondered reply');
  assert.deepEqual(statsOf(r3), statsOf(p3), 'reply 3 stats equal the unpondered reply');
});

// Review F2 (B10t): after a production reply's ponder, an override-off request
// on the predicted continuation must not hit the check-on entry.
test('ponder_alternating_flags', async () => {
  const h1 = walk(70);
  const engine = new WorkerEngine();
  const r1 = ok(await engine.handleFast(historyRequest('a1', h1), fakeBatchEvaluator()), 'reply 1');
  assert.equal(r1.stats.dropMate, 'on', 'reply 1: stats.dropMate');
  await engine.ponderingPromise();
  const h2 = predictedHistory(engine, h1, r1);
  const r2 = ok(await engine.handleFast(historyRequest('a2', h2, { dropMateDefence: false }), fakeBatchEvaluator()), 'reply 2');
  assert.notEqual(r2.stats.pondered, true, 'reply 2 (off) must not hit the check-on ponder entry');
  assert.equal(r2.stats.dropMate, 'off', 'reply 2: stats.dropMate');
  assert.ok(r2.stats.tactical !== null && !('dropMateRefuted' in r2.stats.tactical), 'reply 2: no drop-mate fields');
});

// Review F3: `WorkerStats.dropMate` is optional in the type, so a consumer that
// builds WorkerStats literals (a host's test double, say) still typechecks
// against 0.3.0 (design section 6: not a breaking change to the API shape).
// Checked with a real strict-tsc spawn, as kom1226_host.test.ts does
// (tsconfig.strict.json covers src/ only). The bad-label case proves the
// fixture really is typechecked.
const PROTOCOL_PATH = resolve(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'protocol.ts');

function tscStatsLiteral(tsc: string, dropMateField: string): { status: number | null; output: string } {
  const dir = mkdtempSync(join(tmpdir(), 'komugi-kom1400-stats-'));
  try {
    let spec = relative(dir, PROTOCOL_PATH).replace(/\\/g, '/');
    if (!spec.startsWith('.')) spec = `./${spec}`;
    writeFileSync(
      join(dir, 'fixture.ts'),
      `import type { WorkerStats } from '${spec}';\n` +
        `export const stats: WorkerStats = { playouts: 1, evaluations: 1, nodes: 1, rootWdl: [0, 1, 0], q: 0, tactical: null, ` +
        `ms: 1, model_sha256: null, sims: 1, draftmin: 10, discovery: 'on', ${dropMateField}mlh: 'mlh', deadlineHit: false };\n`,
    );
    // tsconfig.strict.json's options (as kom1226_host.test.ts's fixture uses them).
    const compilerOptions = {
      target: 'ES2022', module: 'ESNext', lib: ['ES2022', 'DOM', 'DOM.Iterable'], moduleResolution: 'bundler',
      rewriteRelativeImportExtensions: true, strict: true, skipLibCheck: true, verbatimModuleSyntax: true,
      noUncheckedSideEffectImports: true, noEmit: true, allowImportingTsExtensions: true, exactOptionalPropertyTypes: true,
      noUncheckedIndexedAccess: true, noFallthroughCasesInSwitch: true, noImplicitOverride: true, isolatedModules: true,
      types: [] as string[],
    };
    writeFileSync(join(dir, 'tsconfig.json'), JSON.stringify({ compilerOptions, include: ['fixture.ts'] }));
    const run = spawnSync(process.execPath, [tsc, '-p', join(dir, 'tsconfig.json')], { cwd: dir, encoding: 'utf8' });
    return { status: run.status, output: `${run.stdout}${run.stderr}` };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

test('stats_literal_without_drop_mate_typechecks', (t) => {
  const tsc = tscOrSkip(t);
  if (tsc === null) return;
  const without = tscStatsLiteral(tsc, '');
  assert.equal(without.status, 0, `a WorkerStats literal without dropMate must typecheck:\n${without.output}`);
  const withOn = tscStatsLiteral(tsc, "dropMate: 'on', ");
  assert.equal(withOn.status, 0, `a WorkerStats literal with dropMate 'on' must typecheck:\n${withOn.output}`);
  const bad = tscStatsLiteral(tsc, "dropMate: 'maybe', ");
  assert.notEqual(bad.status, 0, 'the fixture must really be typechecked: a bad dropMate label must be rejected');
  assert.match(bad.output, /TS2322[^\n]*"maybe"/, `the rejection is the bad label:\n${bad.output}`);
});
