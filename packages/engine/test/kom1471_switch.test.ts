// KOM-1471 U3: when the in-tree mate check runs. The rule is engine.ts's
// `inTreeMateFor`: the engine's constructor option, the request's
// `inTreeMate` (a level request says 'auto'), the backend the search runs on,
// the registered solver, the request's history and its rules. "On" means the
// reply has `stats.inTreeMate`; off means the reply is the one an engine
// without the check gives. The positions are battery B1's synthetic roots
// (support/kom1471_roots.ts); no backend, session or GPU below is real.

import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, relative } from 'node:path';
import { beforeEach, test } from 'node:test';
import { fileURLToPath } from 'node:url';

import type { BackendKind, ProbeSession } from '../src/backend.ts';
import { BackendError } from '../src/batch_evaluator.ts';
import type { MlhBatchEvaluator } from '../src/batch_evaluator.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import { configIdentityString, WorkerEngine } from '../src/engine.ts';
import type { WorkerInitEnv } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardToFen } from '../src/fen.ts';
import { IN_TREE_MATE_BACKENDS, inTreeMateAutoOn, LEVEL_NAMES, LEVELS, resolveLevel } from '../src/levels.ts';
import { decodeMateWasm, registerMateSolver } from '../src/mate.ts';
import { _resetMateRegistryForTests, registeredMateModule, setRegisteredMateModule } from '../src/mate/registry.ts';
import type {
  WorkerAnalyzeRequest,
  WorkerLevelRequest,
  WorkerReply,
  WorkerReplyOk,
  WorkerRequest,
} from '../src/protocol.ts';
import { gameFromHistory } from '../src/root.ts';
import { RULES_PRESETS } from '../src/rules_config.ts';
import { tsMateSolver } from '../src/search/intree_mate.ts';
import type { MateSolver } from '../src/search/intree_mate.ts';
import { B1_ROOT_COUNT, b1Root } from './support/kom1471_roots.ts';
import type { G1Root } from './support/kom1471_roots.ts';
import { sourceWithBackends } from './support/kom1471_table.ts';
import type { EngineSource } from './support/kom1471_table.ts';
import { tscOrSkip } from './support/tsc.ts';

// ---- fixtures ------------------------------------------------------------------

// 'webgpu-mt' is WebGPU on a page that can start wasm threads. WebGPU falls
// back to wasm on as many threads as that: four there, one under 'webgpu'.
type BackendCase = 'webgpu' | 'webgpu-mt' | 'wasm-mt' | 'wasm-1t';
const BACKENDS: Record<BackendCase, { backend: BackendKind; threads: number }> = {
  webgpu: { backend: 'webgpu', threads: 1 },
  'webgpu-mt': { backend: 'webgpu', threads: 4 },
  'wasm-mt': { backend: 'wasm', threads: 4 },
  'wasm-1t': { backend: 'wasm', threads: 1 },
};
type EngineOptions = NonNullable<ConstructorParameters<typeof WorkerEngine>[0]>;
type EngineRequest = WorkerRequest | WorkerLevelRequest | WorkerAnalyzeRequest;

const BATTERY_ROOTS =
  process.env.KOM_FULL_REGRESSION === '1' ? Array.from({ length: B1_ROOT_COUNT }, (_, i) => i) : [0, 1, 8, 9];

const roots = new Map<number, G1Root>();
function rootOf(i: number): G1Root {
  let root = roots.get(i);
  if (root === undefined) {
    const { fen, history, profile } = b1Root(i);
    root = { fen, history, profile };
    roots.set(i, root);
  }
  return root;
}

function fakeBatchEvaluator(): MlhBatchEvaluator {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  return (states) => states.map((state) => leaf(state));
}

const cleanBackend: WorkerInitEnv['createBatchBackend'] = async () => fakeBatchEvaluator();

// levels_worker.test.ts's: WebGPU loses its device after `throwAfter` batches.
// `source` is the engine's, as in `engineOn`.
function throwingWebgpuBackend(throwAfter: number, source?: EngineSource): WorkerInitEnv['createBatchBackend'] {
  const DeviceError = source?.errors.BackendError ?? BackendError;
  let calls = 0;
  const evaluate = fakeBatchEvaluator();
  return async (backend) => {
    if (backend !== 'webgpu') return fakeBatchEvaluator();
    return (states) => {
      calls += 1;
      if (calls > throwAfter) throw new DeviceError('fake: webgpu device lost mid-search');
      return evaluate(states);
    };
  };
}

// A copy of the engine whose table has threaded wasm off and the rest on, its
// solver registered. The shipped table has no backend off.
let threadedOff: Promise<EngineSource> | undefined;
function threadedWasmOff(): Promise<EngineSource> {
  threadedOff ??= sourceWithBackends({ webgpu: true, wasmMt: false, wasm1t: true }).then((source) => {
    assert.equal(source.mate.registerMateSolver(), 'registered');
    return source;
  });
  return threadedOff;
}

// An engine on a frozen clock whose `init` settled on `kase` (null: no init),
// of `extra.source` when it is given.
async function engineOn(
  kase: BackendCase | null,
  options: EngineOptions = {},
  extra: { ponder?: boolean; createBatchBackend?: WorkerInitEnv['createBatchBackend']; source?: EngineSource } = {},
): Promise<WorkerEngine> {
  const Engine = extra.source?.engine.WorkerEngine ?? WorkerEngine;
  const engine = new Engine({ clock: () => 0, ...options });
  if (extra.ponder !== true) engine.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });
  if (kase === null) return engine;
  let now = 0;
  const session = (msPerPosition: number): ProbeSession => ({
    warmup: async () => undefined,
    run: async (batch: number) => {
      now += msPerPosition * batch;
    },
  });
  const reply = await engine.init(
    { id: 'i', modelUrl: 'model.onnx', modelSha256: 'sha-a' },
    {
      sessionFactory: { setNumThreads: () => undefined, createWebgpu: async () => session(1), createWasm: async () => session(14) },
      gpu: kase.startsWith('webgpu') ? { requestAdapter: async () => ({ isFallbackAdapter: false }) } : undefined,
      isolated: kase.endsWith('-mt'),
      hardwareConcurrency: 8,
      now: () => now,
      createBatchBackend: extra.createBatchBackend ?? cleanBackend,
    },
  );
  assert.ok(!('err' in reply), JSON.stringify(reply));
  assert.deepEqual({ backend: reply.backend, threads: reply.threads }, BACKENDS[kase], 'init landed on another backend');
  return engine;
}

function ok(reply: WorkerReply): WorkerReplyOk {
  assert.ok(!('err' in reply), JSON.stringify(reply));
  return reply as WorkerReplyOk;
}

// The request as an untyped host may send it.
function requestFor(root: { fen: string; history: string[]; profile: string }, fields: Record<string, unknown>): EngineRequest {
  return { id: 'r', fen: root.fen, history: root.history, rules: root.profile, ...fields } as unknown as EngineRequest;
}

async function play(engine: WorkerEngine, request: EngineRequest): Promise<WorkerReplyOk> {
  return ok(await engine.handleFast(request, engine.currentBatchEvaluator ?? fakeBatchEvaluator()));
}

// The reply without its timing fields, at every depth.
function untimed(value: unknown, alsoDrop: RegExp = /^$/): unknown {
  if (Array.isArray(value)) return value.map((entry) => untimed(entry, alsoDrop));
  if (typeof value !== 'object' || value === null) return value;
  return Object.fromEntries(
    Object.entries(value)
      .filter(([key]) => !/^ms$|Ms$|^phases$/.test(key) && !alsoDrop.test(key))
      .map(([key, entry]) => [key, untimed(entry, alsoDrop)]),
  );
}
const plain = (reply: WorkerReplyOk): unknown => untimed(JSON.parse(JSON.stringify(reply)));

const isOn = (reply: WorkerReplyOk): boolean => reply.stats.inTreeMate !== undefined;

// The check really ran, with the shipped solver and settings, and nothing broke.
function assertChecked(reply: WorkerReplyOk, label: string): void {
  const mate = reply.stats.inTreeMate;
  assert.ok(mate !== undefined, `${label}: the check did not run`);
  assert.deepEqual([mate.plies, mate.budget, mate.wasmFailures, mate.tsCalls], [5, 500, 0, 0], label);
  assert.ok(mate.checks > 0, `${label}: the solver was never called`);
}

const harness = (): EngineOptions => ({ inTreeMate: { plies: 5, budget: 500, wasm: registeredMateModule()! } });

function register(): void {
  assert.equal(registerMateSolver(), 'registered');
}

beforeEach(() => _resetMateRegistryForTests());

// ---- S1, S2: the table -----------------------------------------------------------

test('S1: the table has every backend on and is frozen, and LEVELS is unchanged', () => {
  assert.deepEqual(IN_TREE_MATE_BACKENDS, { webgpu: true, wasmMt: true, wasm1t: true });
  assert.ok(Object.isFrozen(IN_TREE_MATE_BACKENDS));
  assert.deepEqual(LEVELS, {
    casual: { playouts: 100, capMs: 2_000, batch: { webgpu: 2, wasmMt: 2, wasm1t: 1 } },
    focused: { playouts: 400, capMs: 8_000, batch: { webgpu: 8, wasmMt: 4, wasm1t: 1 } },
    sharp: { playouts: 800, capMs: 15_000, batch: { webgpu: 8, wasmMt: 4, wasm1t: 1 } },
    awakened: { playouts: 1600, capMs: 30_000, batch: { webgpu: 8, wasmMt: 4, wasm1t: 1 } },
  });
});

test("S2: 'auto' is on for WebGPU and for wasm at any thread count, and every level resolves to it", () => {
  for (const [backend, threads, on] of [
    ['webgpu', 1, true],
    ['webgpu', 4, true],
    ['wasm', 4, true],
    ['wasm', 2, true],
    ['wasm', 1, true],
  ] as const) {
    assert.equal(inTreeMateAutoOn({ backend, threads }), on, `${backend} ${threads}`);
  }
  for (const level of LEVEL_NAMES) {
    for (const record of Object.values(BACKENDS)) {
      const resolved = resolveLevel(level, record);
      assert.equal(resolved.inTreeMate, 'auto');
      assert.deepEqual(Object.keys(resolved), ['sims', 'batch', 'maxMs', 'inTreeMate']);
    }
  }
});

test("S2: 'auto' is off where the table has the backend off, and only there", async () => {
  const records = {
    webgpu: [BACKENDS.webgpu, BACKENDS['webgpu-mt']],
    wasmMt: [BACKENDS['wasm-mt'], { backend: 'wasm', threads: 2 }],
    wasm1t: [BACKENDS['wasm-1t']],
  } as const;
  for (const off of Object.keys(records)) {
    const { levels } = await sourceWithBackends({ webgpu: true, wasmMt: true, wasm1t: true, [off]: false });
    for (const [entry, of] of Object.entries(records)) {
      for (const record of of) {
        assert.equal(levels.inTreeMateAutoOn(record), entry !== off, `${off} off: ${record.backend} ${record.threads}`);
      }
    }
  }
});

// ---- S3: the matrix --------------------------------------------------------------

const FIELDS: Record<string, Record<string, unknown>> = {
  absent: {},
  auto: { inTreeMate: 'auto' },
  true: { inTreeMate: true },
  false: { inTreeMate: false },
  yes: { inTreeMate: 'yes' },
};
const REQUESTS: Record<string, Record<string, unknown>> = {
  focused: { level: 'focused' },
  casual: { level: 'casual' },
  raw: { sims: 50 },
};
const CONSTRUCTORS: Record<string, EngineOptions> = {
  absent: {},
  null: { inTreeMate: null },
  object: { inTreeMate: { plies: 5, budget: 500 } },
};
// For each constructor option and registry, the field values that turn the
// check on, per kind of request and backend. Nothing else does.
const ROWS = ['webgpu', 'wasm-mt', 'wasm-1t'] as const;
type OnRows = Record<(typeof ROWS)[number], string[]>;
type OnFields = { level: OnRows; raw: OnRows };
const everywhere = (fields: string[]): OnRows => ({ webgpu: fields, 'wasm-mt': fields, 'wasm-1t': fields });
const NEVER: OnFields = { level: everywhere([]), raw: everywhere([]) };
const NOT_FALSE = ['absent', 'auto', 'true', 'yes'];
const ALWAYS: OnFields = { level: everywhere(NOT_FALSE), raw: everywhere(NOT_FALSE) };
const ON: Record<string, OnFields> = {
  'absent/empty': NEVER,
  'absent/registered': { level: everywhere(['absent', 'auto', 'true']), raw: everywhere(['auto', 'true']) },
  'null/empty': NEVER,
  'null/registered': NEVER,
  'object/empty': ALWAYS,
  'object/registered': ALWAYS,
};

// Every field, kind of request and backend: how many were played, and those that
// are not as `on` says.
async function fieldMatrix(
  on: OnFields,
  kinds: string[],
  options: EngineOptions = {},
  source?: EngineSource,
): Promise<{ cases: number; wrong: string[] }> {
  let cases = 0;
  const wrong: string[] = [];
  for (const [field, fields] of Object.entries(FIELDS)) {
    for (const kind of kinds) {
      for (const backend of ROWS) {
        const engine = await engineOn(backend, options, { source });
        const reply = await play(engine, requestFor(rootOf(5), { ...REQUESTS[kind], ...fields }));
        const expected = on[kind === 'raw' ? 'raw' : 'level'][backend].includes(field);
        if (isOn(reply) !== expected) wrong.push(`field ${field}, ${kind}, ${backend}: ${isOn(reply) ? 'on' : 'off'}`);
        cases += 1;
      }
    }
  }
  return { cases, wrong };
}

test('S3: constructor option x registry x field x request x backend, all 270', async () => {
  let cases = 0;
  const wrong: string[] = [];
  for (const [constructor, options] of Object.entries(CONSTRUCTORS)) {
    for (const registry of ['empty', 'registered']) {
      _resetMateRegistryForTests();
      if (registry === 'registered') register();
      const played = await fieldMatrix(ON[`${constructor}/${registry}`]!, Object.keys(REQUESTS), options);
      cases += played.cases;
      wrong.push(...played.wrong.map((label) => `constructor ${constructor}, registry ${registry}, ${label}`));
    }
  }
  assert.deepEqual(wrong, []);
  assert.equal(cases, 270);
});

test("S3: with threaded wasm off in the table 'auto' is off there, sent or implied, and true is on", async () => {
  const { level, raw } = ON['absent/registered']!;
  const on: OnFields = { level: { ...level, 'wasm-mt': ['true'] }, raw: { ...raw, 'wasm-mt': ['true'] } };
  assert.deepEqual(await fieldMatrix(on, ['casual', 'raw'], {}, await threadedWasmOff()), { cases: 30, wrong: [] });
});

test("S3: with no backend under the search 'auto' is off: before init, and in exact mode even after it", async () => {
  register();
  const raw = (fields: Record<string, unknown>): WorkerRequest => requestFor(rootOf(5), { sims: 20, ...fields }) as WorkerRequest;
  for (const [mode, on] of [['auto', false], [true, true]] as const) {
    const request = raw({ inTreeMate: mode });
    assert.equal(isOn(await play(await engineOn(null), request)), on, `handleFast before init, ${mode}`);
    assert.equal(isOn(ok((await engineOn('webgpu')).handle(request))), on, `handle after init, ${mode}`);
    assert.equal(isOn(ok(await (await engineOn('webgpu')).handleAsync(request))), on, `handleAsync after init, ${mode}`);
  }
});

// The rule itself, for what no reply shows yet: the settings, and the two
// switches of the root own-mate tier.
test('S3: what a search is told: the measured settings, the tier on, and whether the history replayed', async () => {
  register();
  type Told = { plies: number; budget: number; rootOwnMate?: boolean; historyPresent?: boolean } | null;
  const told = async (options: EngineOptions, stamp: string, analysis: boolean): Promise<unknown> => {
    const engine = (await engineOn('webgpu', options)) as unknown as {
      inTreeMateFor(request: unknown, built: unknown, backendNow: unknown, analysis: boolean): Told;
    };
    const built = { stamp, config: RULES_PRESETS.ligungi };
    const run = engine.inTreeMateFor({ inTreeMate: 'auto' }, built, BACKENDS.webgpu, analysis);
    return run === null ? null : [run.plies, run.budget, run.rootOwnMate, run.historyPresent];
  };
  assert.deepEqual(await told({}, 'present', false), [5, 500, true, true]);
  assert.equal(await told({}, 'absent', false), null);
  assert.equal(await told({}, 'mismatch', false), null);
  assert.equal(await told({}, 'present', true), null);

  const constructed: EngineOptions = { inTreeMate: { plies: 3, budget: 70 } };
  assert.deepEqual(await told(constructed, 'present', false), [3, 70, true, true]);
  assert.deepEqual(await told(constructed, 'absent', false), [3, 70, true, false]);
  assert.deepEqual(await told(constructed, 'mismatch', false), [3, 70, true, false]);
  assert.deepEqual(await told(constructed, 'present', true), [3, 70, false, true]);
  const noTier: EngineOptions = { inTreeMate: { plies: 3, budget: 70, rootOwnMate: false } };
  assert.deepEqual(await told(noTier, 'present', false), [3, 70, false, true]);
});

// ---- S4: ponder ------------------------------------------------------------------

// The root after the reply and the engine's own top predicted answer to it:
// the position it pondered.
function predicted(root: G1Root, reply: WorkerReplyOk): G1Root {
  assert.ok(reply.predictedReply !== undefined, 'no predicted reply');
  const history = [...root.history, reply.san, reply.predictedReply.san];
  return { fen: boardToFen(gameFromHistory(history, undefined, root.profile).board), history, profile: root.profile };
}

// What a hit may differ in from the unpondered reply: the `pondered` mark and
// the refutation survey's bookkeeping (a ponder search surveys only the move
// it would play), as in drop_mate_identity.test.ts.
const HIT_ONLY = /^(pondered|candidateTransitions|providerCalls|refuted|truncated)$/;
const settled = (reply: WorkerReplyOk): unknown => untimed(plain(reply), HIT_ONLY);

test('S4: a chain of ponder hits with the check on plays what an unpondered engine plays, check on', async () => {
  register();
  const engine = await engineOn('webgpu', {}, { ponder: true });
  const unpondered = await engineOn('webgpu');
  let root = rootOf(5);
  for (const n of [1, 2, 3]) {
    const reply = await play(engine, requestFor(root, { level: 'focused' }));
    assertChecked(reply, `reply ${n}`);
    assert.equal(reply.stats.pondered, n === 1 ? undefined : true, `reply ${n}: pondered`);
    const twin = await play(unpondered, requestFor(root, { level: 'focused' }));
    assert.equal(twin.stats.pondered, undefined);
    assert.deepEqual(settled(reply), settled(twin), `reply ${n}`);
    await engine.ponderingPromise();
    root = predicted(root, reply);
  }
});

test('S4: a result pondered one way never answers a request the other way', async () => {
  register();
  const off = { inTreeMate: false };
  for (const [first, second, on] of [[{}, off, false], [off, {}, true], [off, { inTreeMate: true }, true]] as const) {
    const label = `${JSON.stringify(first)} then ${JSON.stringify(second)}`;
    const engine = await engineOn('webgpu', {}, { ponder: true });
    const r1 = await play(engine, requestFor(rootOf(5), { level: 'focused', ...first }));
    assert.equal(isOn(r1), !on, `${label}: reply 1`);
    await engine.ponderingPromise();
    assert.equal(engine.ponderCacheSize, 1, `${label}: nothing was pondered`);
    const r2 = await play(engine, requestFor(predicted(rootOf(5), r1), { level: 'focused', ...second }));
    assert.equal(r2.stats.pondered, undefined, `${label}: reply 2 is a ponder hit`);
    assert.equal(isOn(r2), on, `${label}: reply 2`);
  }
});

test('S4: a request with the check off still gets a ponder hit found with it off', async () => {
  register();
  const engine = await engineOn('webgpu', {}, { ponder: true });
  const r1 = await play(engine, requestFor(rootOf(5), { level: 'focused', inTreeMate: false }));
  await engine.ponderingPromise();
  const r2 = await play(engine, requestFor(predicted(rootOf(5), r1), { level: 'focused', inTreeMate: false }));
  assert.equal(r2.stats.pondered, true);
  assert.equal(isOn(r2), false);
});

test("S4: the ponder key's config identity names the check last, and only when it runs", () => {
  const mlh = { lam: 0.05, tau0: 0.8, tau1: 0.9, slope: 32 };
  const head = (discovery: boolean) =>
    `{"discovery":${discovery},"draftmin":10,"mlh":{"lam":0.05,"tau0":0.8,"tau1":0.9,"slope":32}`;
  assert.equal(configIdentityString(true, 10, mlh, true), `${head(true)},"dropMateDefence":true}`);
  assert.equal(configIdentityString(false, 10, mlh, true), `${head(false)}}`);
  assert.equal(configIdentityString(true, 10, mlh, true, false), `${head(true)},"dropMateDefence":true}`);
  assert.equal(configIdentityString(true, 10, mlh, true, true), `${head(true)},"dropMateDefence":true,"inTreeMate":true}`);
  assert.equal(configIdentityString(false, 10, mlh, true, true), `${head(false)},"inTreeMate":true}`);
});

// ---- S5: fallback ----------------------------------------------------------------

test("S5: 'auto' is decided again for a retry on another backend, and stays as decided after it", async () => {
  register();
  const off = await threadedWasmOff();
  for (const [first, threads, on, source] of [
    ['webgpu-mt', 4, true, undefined],
    ['webgpu', 1, true, undefined],
    ['webgpu-mt', 4, false, off],
  ] as const) {
    const engine = await engineOn(first, {}, { source, createBatchBackend: throwingWebgpuBackend(5, source) });
    const retried = await play(engine, requestFor(rootOf(5), { level: 'focused' }));
    assert.equal(typeof retried.stats.fallback, 'string', 'the search did not fall back');
    const { probeRecord } = retried.stats;
    assert.deepEqual([retried.stats.backend, probeRecord?.backend, probeRecord?.threads], ['wasm', 'wasm', threads]);
    const replies = {
      'the retry': retried,
      // The raw form a page still sends from the record it got at init.
      "the next 'auto' request": await play(engine, requestFor(rootOf(5), { ...resolveLevel('focused', BACKENDS[first]) })),
      'the next level request': await play(engine, requestFor(rootOf(5), { level: 'focused' })),
    };
    for (const [name, reply] of Object.entries(replies)) {
      const label = `${name}, wasm on ${threads}, 'auto' ${on ? 'on' : 'off'} there`;
      if (on) assertChecked(reply, label);
      else assert.equal(isOn(reply), false, label);
    }
    const refused = await play(engine, requestFor(rootOf(5), { level: 'focused', inTreeMate: false }));
    assert.equal(isOn(refused), false, `false after it, wasm on ${threads}`);
    assertChecked(await play(engine, requestFor(rootOf(5), { level: 'focused', inTreeMate: true })), `true after it, wasm on ${threads}`);
  }
});

// The next three fall back to a backend where 'auto' is off: threaded wasm, in
// the copy that has it off.

test("S5: a failed attempt's proofs leave nothing behind: the retry and the next move are an engine's that never checked", async () => {
  const source = await threadedWasmOff();
  // Late enough (40 of 51 batches) for the attempt's proofs to have changed
  // the bias table a retry would start from.
  const replies: unknown[][] = [];
  for (const fields of [{}, { inTreeMate: false }]) {
    const engine = await engineOn('webgpu-mt', {}, { source, createBatchBackend: throwingWebgpuBackend(40, source) });
    const retried = await play(engine, requestFor(rootOf(5), { level: 'focused', ...fields }));
    assert.equal(typeof retried.stats.fallback, 'string', 'the search did not fall back');
    const next = await play(engine, requestFor(predicted(rootOf(5), retried), { level: 'focused', ...fields }));
    replies.push([plain(retried), plain(next)]);
  }
  assert.deepEqual(replies[0], replies[1]);
});

test('S5: true stays on through a fallback', async () => {
  const source = await threadedWasmOff();
  const engine = await engineOn('webgpu-mt', {}, { source, createBatchBackend: throwingWebgpuBackend(5, source) });
  const retried = await play(engine, requestFor(rootOf(5), { level: 'focused', inTreeMate: true }));
  assert.equal(typeof retried.stats.fallback, 'string', 'the search did not fall back');
  assertChecked(retried, 'the retry');
});

test('S5: pondering after a fallback runs as the retry did, not as the failed attempt', async () => {
  const source = await threadedWasmOff();
  const engine = await engineOn('webgpu-mt', {}, { source, ponder: true, createBatchBackend: throwingWebgpuBackend(5, source) });
  // What a page sends for both moves, from the record it got at init.
  const settings = { ...resolveLevel('focused', BACKENDS['webgpu-mt']) };
  const r1 = await play(engine, requestFor(rootOf(5), settings));
  assert.equal(typeof r1.stats.fallback, 'string', 'the search did not fall back');
  await engine.ponderingPromise();
  const r2 = await play(engine, requestFor(predicted(rootOf(5), r1), settings));
  assert.equal(r2.stats.pondered, true);
  assert.equal(isOn(r2), false);
});

// ---- S6: unavailable is off --------------------------------------------------------

// The two requests on two fresh engines built alike: equal replies, both off.
async function assertBothOff(
  label: string,
  root: { fen: string; history: string[]; profile: string },
  wanted: Record<string, unknown>,
  off: Record<string, unknown>,
  options: EngineOptions = {},
): Promise<WorkerReplyOk> {
  const got = await play(await engineOn('webgpu', options), requestFor(root, wanted));
  const main = await play(await engineOn('webgpu', options), requestFor(root, off));
  assert.equal(isOn(got), false, `${label}: the check ran`);
  assert.deepEqual(plain(got), plain(main), label);
  return got;
}
const FOCUSED_RAW = { sims: 400, batch: 8, maxMs: 8000 };

test('S6: with no solver registered a level request is the raw one of the engine before the check', async () => {
  await assertBothOff('unregistered', rootOf(5), { level: 'focused' }, FOCUSED_RAW);
  await assertBothOff('unregistered, true', rootOf(5), { ...FOCUSED_RAW, inTreeMate: true }, FOCUSED_RAW);
});

test("S6: without a history, or with one that does not replay to the FEN, even true is off", async () => {
  register();
  const wanted = { ...FOCUSED_RAW, inTreeMate: true };
  const absent = await assertBothOff('no history', rootOf(5), { ...wanted, history: undefined }, { ...FOCUSED_RAW, history: undefined });
  assert.equal(absent.stamp, 'absent');
  const short = rootOf(5).history.slice(0, -1);
  const mismatch = await assertBothOff('mismatch', rootOf(5), { ...wanted, history: short }, { ...FOCUSED_RAW, history: short });
  assert.equal(mismatch.stamp, 'mismatch');
});

test('S6: under rules that are no preset it is off', async () => {
  register();
  const rules = { ...RULES_PRESETS.ligungi, plyCap: 512 };
  const reply = await assertBothOff('custom rules', rootOf(5), { level: 'focused', rules }, { level: 'focused', rules, inTreeMate: false });
  assert.equal(reply.stamp, 'present');
  // The ligungi preset by value is the preset.
  const preset = { ...RULES_PRESETS.ligungi };
  assertChecked(await play(await engineOn('webgpu'), requestFor(rootOf(5), { level: 'focused', rules: preset })), 'the preset');
});

test('S6: an analysis is off, whatever it asks for', async () => {
  register();
  const analysis = { analyze: true, nodeCeiling: 101 };
  for (const inTreeMate of [true, 'auto']) {
    await assertBothOff(`analysis, ${inTreeMate}`, rootOf(5), { ...analysis, inTreeMate }, analysis);
  }
});

test('S6: under a scoreTerminal hook it is off', async () => {
  register();
  const options: EngineOptions = { scoreTerminal: () => null };
  await assertBothOff('hook', rootOf(5), { level: 'focused' }, { level: 'focused', inTreeMate: false }, options);
});

// A solver module whose every call traps (as in kom1471_trap.test.ts).
const TRAP_WASM_HEX =
  '0061736d01000000010e0260017f017f60047f7f7f7f017f03030200010503010001072203086d6174655f62756600000a6d6174655f636865636b0001066d656d6f727902000a0b0205004180080b0300000b';

test('S6: a registered solver that traps costs the search its proofs, never its move or a slower solver', async () => {
  const trap = new WebAssembly.Module(Buffer.from(TRAP_WASM_HEX, 'hex'));
  setRegisteredMateModule(trap);
  const engine = await engineOn('webgpu');
  for (const n of [1, 2]) {
    const reply = await play(engine, requestFor(rootOf(5), { level: 'focused' }));
    const legal = gameFromHistory(rootOf(5).history, undefined, rootOf(5).profile).validMoves();
    assert.equal(legal[reply.action], 1, `search ${n}: the move is legal`);
    const mate = reply.stats.inTreeMate!;
    // Each search tries a new instance, and reports its failure once.
    assert.equal(mate.wasmFailures, 1, `search ${n}: wasmFailures`);
    assert.ok(mate.checks > 1, `search ${n}: checks`);
    assert.deepEqual([mate.errors, mate.tsCalls, mate.provenLeaves], [mate.checks, 0, 0], `search ${n}`);
  }
});

test('S6: a raw request that does not ask for the check is off, registered or not', async () => {
  const main = plain(await play(await engineOn('webgpu'), requestFor(rootOf(5), FOCUSED_RAW)));
  register();
  for (const fields of [{}, { inTreeMate: false }, { inTreeMate: 'yes' }, { inTreeMate: 1 }, { inTreeMate: null }]) {
    const reply = await play(await engineOn('webgpu'), requestFor(rootOf(5), { ...FOCUSED_RAW, ...fields }));
    assert.deepEqual(plain(reply), main, JSON.stringify(fields));
  }
});

// ---- S7: the constructor form's solver ---------------------------------------------

test('S7: a constructed engine with no wasm module searches the same with the TS solver', async () => {
  const wasm = new WebAssembly.Module(decodeMateWasm() as BufferSource);
  let tsCalls = 0;
  for (const i of [0, 1, 2, 3]) {
    const request = requestFor(rootOf(i), { sims: 100 });
    const ts = await play(await engineOn(null, { inTreeMate: { plies: 5, budget: 500 } }), request);
    const built = await play(await engineOn(null, { inTreeMate: { plies: 5, budget: 500, wasm } }), request);
    tsCalls += ts.stats.inTreeMate!.tsCalls;
    assert.equal(built.stats.inTreeMate!.tsCalls, 0, `root ${i}: the module did not answer`);
    assert.deepEqual(untimed(plain(ts), /^tsCalls$/), untimed(plain(built), /^tsCalls$/), `root ${i}`);
  }
  assert.ok(tsCalls > 0, 'the TS solver was never called');
});

test('S7: a constructed engine takes the registered module when it is given none, and checks an analysis too', async () => {
  register();
  const engine = await engineOn('wasm-1t', { inTreeMate: { plies: 5, budget: 500 } });
  assertChecked(await play(engine, requestFor(rootOf(5), { sims: 50 })), 'registered');
  assertChecked(await play(engine, requestFor(rootOf(5), { analyze: true, nodeCeiling: 51 })), 'analysis');
});

test('S7: a constructed engine given a solver uses that one', async () => {
  register();
  let made = 0;
  const solver = (): MateSolver => {
    made += 1;
    return tsMateSolver();
  };
  const engine = await engineOn(null, { inTreeMate: { plies: 5, budget: 500, wasm: registeredMateModule()!, solver } });
  const mate = (await play(engine, requestFor(rootOf(5), { sims: 20 }))).stats.inTreeMate!;
  assert.equal(made, 1);
  assert.ok(mate.checks > 0);
  assert.equal(mate.tsCalls, mate.checks);
});

// ---- S8, E2b: the product path against its raw and constructed twins -----------------

test("S8: every level on every backend is its raw 'auto' twin, checked", async () => {
  register();
  for (const level of LEVEL_NAMES) {
    for (const kase of ROWS) {
      const byLevel = await play(await engineOn(kase), requestFor(rootOf(7), { level }));
      const raw = await play(await engineOn(kase), requestFor(rootOf(7), { ...resolveLevel(level, BACKENDS[kase]) }));
      assert.deepEqual(plain(byLevel), plain(raw), `${level}, ${kase}`);
      assertChecked(byLevel, `${level}, ${kase}`);
    }
  }
});

test('E2b: on every backend a level plays exactly what the measured engine plays', async () => {
  register();
  for (const i of BATTERY_ROOTS) {
    for (const [kase, level, raw] of [
      ['webgpu', 'focused', { sims: 400, batch: 8, maxMs: 8000 }],
      ['webgpu', 'casual', { sims: 100, batch: 2, maxMs: 2000 }],
      ['wasm-mt', 'focused', { sims: 400, batch: 4, maxMs: 8000 }],
      ['wasm-mt', 'casual', { sims: 100, batch: 2, maxMs: 2000 }],
      ['wasm-1t', 'focused', { sims: 400, batch: 1, maxMs: 8000 }],
      ['wasm-1t', 'casual', { sims: 100, batch: 1, maxMs: 2000 }],
    ] as const) {
      const product = await play(await engineOn(kase), requestFor(rootOf(i), { level }));
      const measured = await play(await engineOn(kase, harness()), requestFor(rootOf(i), raw));
      assertChecked(product, `root ${i}, ${kase}, ${level}`);
      assert.deepEqual(plain(product), plain(measured), `root ${i}, ${kase}, ${level}`);
    }
  }
});

test('E2b: with threaded wasm off in the table a level plays there exactly the raw request without the check', async () => {
  const source = await threadedWasmOff();
  for (const i of BATTERY_ROOTS) {
    for (const [level, raw] of [
      ['focused', { sims: 400, batch: 4, maxMs: 8000 }],
      ['casual', { sims: 100, batch: 2, maxMs: 2000 }],
    ] as const) {
      const product = await play(await engineOn('wasm-mt', {}, { source }), requestFor(rootOf(i), { level }));
      const main = await play(await engineOn('wasm-mt', {}, { source }), requestFor(rootOf(i), raw));
      assert.equal(isOn(product), false, `root ${i}, ${level}`);
      assert.deepEqual(plain(product), plain(main), `root ${i}, ${level}`);
    }
  }
});

// ---- S9: types ---------------------------------------------------------------

// Compiled under tsconfig.strict.json's options, which cover src/ only, so no
// typecheck of the package reads a test file. An unused `@ts-expect-error` is
// itself an error (TS2578), so each marked line must be refused and every
// other line accepted.
function typesFixture(dir: string): string {
  const src = relative(dir, fileURLToPath(new URL('../src', import.meta.url))).replace(/\\/g, '/');
  const from = src.startsWith('.') ? src : `./${src}`;
  return `
import type { AnalyzeRequest, KomugiClient, PlayRequest } from '${from}/client.ts';
import { resolveLevel, type ResolvedLevel } from '${from}/levels.ts';
import type { WorkerAnalyzeRequest, WorkerLevelRequest, WorkerRequest } from '${from}/protocol.ts';

export const raw: WorkerRequest[] = [
  { id: 1, fen: 'f', sims: 1 },
  { id: 1, fen: 'f', sims: 1, inTreeMate: 'auto' },
  { id: 1, fen: 'f', sims: 1, inTreeMate: true },
  { id: 1, fen: 'f', sims: 1, inTreeMate: false },
];
// @ts-expect-error -- not a mode
export const badMode: WorkerRequest = { id: 1, fen: 'f', sims: 1, inTreeMate: 'yes' };

export const level: WorkerLevelRequest = { id: 1, fen: 'f', level: 'casual', inTreeMate: 'auto' };

export const analysis: WorkerAnalyzeRequest = { id: 1, fen: 'f', analyze: true };
// @ts-expect-error -- an analysis never runs the check
export const badAnalysis: WorkerAnalyzeRequest = { id: 1, fen: 'f', analyze: true, inTreeMate: 'auto' };
export const analyze: AnalyzeRequest = { fen: 'f' };
// @ts-expect-error -- an analysis never runs the check
export const badAnalyze: AnalyzeRequest = { fen: 'f', inTreeMate: true };

// A host's own ResolvedLevel literal, written before the field existed.
export const hostLevel: ResolvedLevel = { sims: 1, batch: 1, maxMs: 1 };
export const spread: PlayRequest = { fen: 'f', ...resolveLevel('focused', { backend: 'webgpu', threads: 1 }) };
export const play = (client: KomugiClient) =>
  client.play({ fen: 'f', ...resolveLevel('focused', { backend: 'webgpu', threads: 1 }) });
`;
}

test('KOM-1471 S9: inTreeMate is typed on raw and level requests and plays, and refused on analyses (strict tsc)', (t) => {
  const tsc = tscOrSkip(t);
  if (tsc === null) return;
  const dir = mkdtempSync(join(tmpdir(), 'komugi-kom1471-types-'));
  try {
    writeFileSync(join(dir, 'fixture.ts'), typesFixture(dir));
    const compilerOptions = {
      target: 'ES2022', module: 'ESNext', lib: ['ES2022', 'DOM', 'DOM.Iterable'], moduleResolution: 'bundler',
      rewriteRelativeImportExtensions: true, strict: true, skipLibCheck: true, verbatimModuleSyntax: true,
      noUncheckedSideEffectImports: true, noEmit: true, allowImportingTsExtensions: true, exactOptionalPropertyTypes: true,
      noUncheckedIndexedAccess: true, noFallthroughCasesInSwitch: true, noImplicitOverride: true, isolatedModules: true,
      types: [] as string[],
    };
    writeFileSync(join(dir, 'tsconfig.json'), JSON.stringify({ compilerOptions, include: ['fixture.ts'] }));
    const run = spawnSync(process.execPath, [tsc, '-p', join(dir, 'tsconfig.json')], { cwd: dir, encoding: 'utf8' });
    assert.equal(run.status, 0, `the types do not say what they should:\n${run.stdout}${run.stderr}`);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
