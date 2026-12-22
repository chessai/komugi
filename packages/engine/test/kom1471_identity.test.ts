// KOM-1471 U5: the evidence that shipping the in-tree mate check changed no
// search it should not change. With the check off this tree searches exactly as
// the engine before the check did (E1), and with it on, and the root own-mate
// tier off, exactly as the source the check was measured with (E2).
// tools/kom1471_identity.mjs plays battery B1, 32 synthetic roots in 7 modes,
// and six roots with a forced mate, and hashes each search; its header says how
// the two goldens were made. The searches here run on four roots and one mating
// root, and on all of them with KOM_FULL_REGRESSION=1 (about a quarter of an
// hour). Nothing skips: no_python_regression.test.ts pins the suite's skips.
//
// The goldens come from two older sources, so E1 and E2 also fail when the
// search is changed on purpose. Then first look at which searches differ: only
// those the change is meant to touch may. After that, either
//   - remove the goldens, E1, E2 and the tests of the goldens. They show what
//     the release that brought the check did, and git keeps them; or
//   - keep them, as a guard against accidental changes. Make both goldens again
//     from the changed source, as the tool's header says, and put its tree id
//     there and in the first test below. Before making the `on` golden, add
//     `rootOwnMate: false` to the tool's measuredCheck(): the measured source
//     had no root tier, and a newer one runs it unless told not to. Remove
//     MEASURED_EVENT, which then has nothing to put back.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { beforeEach, test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { ACTION_SIZE } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { registerMateSolver } from '../src/mate.ts';
import { _resetMateRegistryForTests } from '../src/mate/registry.ts';
import type { WorkerProgressEvent, WorkerReplyOk } from '../src/protocol.ts';
import {
  describeMatingRoot,
  describeRoot,
  GENERATOR,
  MATING_MODES,
  MATING_ROOT_IDS,
  MODES,
  runBattery,
  runMatingRoots,
  runSequence,
} from '../tools/kom1471_identity.mjs';
import { B1_ROOT_COUNT } from './support/kom1471_roots.ts';

const FULL = process.env.KOM_FULL_REGRESSION === '1';
const ALL_ROOTS = Array.from({ length: B1_ROOT_COUNT }, (_, i) => i);
// One plain and one rep root of each profile.
const ROOTS = FULL ? ALL_ROOTS : [0, 1, 8, 9];
const MODE_NAMES = Object.keys(MODES);
// Root 2 is the one whose winning move the searches prove.
const MATING_ROOTS = FULL ? MATING_ROOT_IDS : [2];
const HEAD = fileURLToPath(new URL('..', import.meta.url));

type Hashes = Record<string, string>;
interface Golden {
  generator: string;
  engineSrcTree: string;
  roots: { i: number }[];
  hashes: Hashes;
  bare: Hashes;
  mating?: { roots: unknown[]; hashes: Hashes; bare: Hashes; counters: Record<string, number> };
  counters?: Record<string, number>;
}
const golden = (name: string): Golden =>
  JSON.parse(readFileSync(new URL(`./fixtures/kom1471_identity_${name}.json`, import.meta.url), 'utf8')) as Golden;
const MAIN = golden('main');
const TESTED = golden('tested');

const batteryKeys = (roots: number[]): string[] => roots.flatMap((i) => MODE_NAMES.map((mode) => `${i}/${mode}`));
const matingKeys = (roots: number[]): string[] => roots.flatMap((i) => Object.keys(MATING_MODES).map((mode) => `${i}/${mode}`));
const pick = (hashes: Hashes, keys: string[]): Hashes => Object.fromEntries(keys.map((key) => [key, hashes[key]!]));

// Every hash of the run equals the golden's; a failure lists the searches that
// differ.
function assertSameSearches(got: Hashes, want: Hashes, keys: string[] = batteryKeys(ROOTS)): void {
  assert.deepEqual(got, pick(want, keys));
}

beforeEach(() => _resetMateRegistryForTests());

function register(): void {
  assert.equal(registerMateSolver(), 'registered');
}

// ---- the goldens ---------------------------------------------------------------

test('the goldens: the two sources, and every search of the 32 roots and the 6 mating roots', () => {
  assert.equal(MAIN.engineSrcTree, '0e89f1d1baecbbd8e12e304d87c205316e405cff');
  assert.equal(TESTED.engineSrcTree, '1077234b839703371160aa69030bb8acba7897ef');
  const sequences = ALL_ROOTS.map((i) => `seq/${i}`);
  assert.deepEqual(Object.keys(MAIN.hashes), [...batteryKeys(ALL_ROOTS), ...sequences]);
  assert.deepEqual(Object.keys(TESTED.hashes), batteryKeys(ALL_ROOTS));
  for (const { generator, roots, hashes, bare } of [MAIN, TESTED]) {
    assert.equal(generator, GENERATOR);
    assert.deepEqual(Object.keys(bare), batteryKeys(ALL_ROOTS));
    for (const hash of [...Object.values(hashes), ...Object.values(bare)]) assert.match(hash, /^[0-9a-f]{64}$/);
    assert.deepEqual(roots.map(({ i }) => i), ALL_ROOTS);
    assert.deepEqual(roots.filter(({ i }) => ROOTS.includes(i)), ROOTS.map(describeRoot));
  }
  const { roots, hashes, bare } = TESTED.mating!;
  assert.equal(MATING_ROOT_IDS.length, 6);
  assert.deepEqual(roots, MATING_ROOT_IDS.map(describeMatingRoot));
  assert.deepEqual(Object.keys(hashes), matingKeys(MATING_ROOT_IDS));
  assert.deepEqual(Object.keys(bare), matingKeys(MATING_ROOT_IDS));
  for (const hash of [...Object.values(hashes), ...Object.values(bare)]) assert.match(hash, /^[0-9a-f]{64}$/);
});

test('the goldens can tell searches apart: the roots in each mode, and the check from no check', () => {
  for (const mode of MODE_NAMES) {
    const keys = ALL_ROOTS.map((i) => `${i}/${mode}`);
    assert.equal(new Set(keys.map((key) => MAIN.hashes[key])).size, B1_ROOT_COUNT, mode);
    // `bare` leaves out `stats.inTreeMate`, which every checked search has and
    // no unchecked one, so that only a changed search counts.
    assert.deepEqual(pick(MAIN.bare, keys), pick(MAIN.hashes, keys), mode);
    assert.ok(keys.every((key) => TESTED.bare[key] !== TESTED.hashes[key]), mode);
    const changed = keys.filter((key) => MAIN.bare[key] !== TESTED.bare[key]);
    assert.ok(changed.length >= 8, `${mode}: the check changed ${changed.length} searches`);
  }
});

test('the measured searches proved leaves, dropped proofs near repetitions and reached the root, all in wasm', () => {
  const { searches, provenLeaves, downgraded, rootFlagged, wasmFailures, tsCalls } = TESTED.counters!;
  assert.equal(searches, batteryKeys(ALL_ROOTS).length);
  assert.ok(provenLeaves! >= 1);
  assert.ok(rootFlagged! >= 1);
  assert.ok(downgraded! >= 1);
  assert.equal(wasmFailures, 0);
  assert.equal(tsCalls, 0);
});

test('the measured searches of the mating roots proved the win at the root, and once it changed the move', () => {
  const { hashes, bare, counters } = TESTED.mating!;
  const { searches, rootWins, choiceChanged, wasmFailures, tsCalls } = counters;
  assert.equal(searches, matingKeys(MATING_ROOT_IDS).length);
  assert.equal(new Set(Object.values(hashes)).size, searches);
  assert.ok(Object.keys(hashes).every((key) => bare[key] !== hashes[key]));
  assert.ok(rootWins! >= 1);
  assert.ok(choiceChanged! >= 1);
  assert.equal(wasmFailures, 0);
  assert.equal(tsCalls, 0);
});

// ---- E1: off is the engine before the check ----------------------------------------

test('E1 (a): a default engine with no solver registered', async () => {
  assertSameSearches((await runBattery(HEAD, 'off', ROOTS)).hashes, MAIN.hashes);
});

// `null` wins over a registered solver and a request that asks for the check.
test('E1 (b): an engine built with inTreeMate: null', async () => {
  register();
  const variant = { options: { inTreeMate: null }, fields: { inTreeMate: true } };
  assertSameSearches((await runBattery(HEAD, 'off', ROOTS, variant)).hashes, MAIN.hashes);
});

test('E1 (c): a registered solver no request asks for', async () => {
  register();
  assertSameSearches((await runBattery(HEAD, 'off', ROOTS)).hashes, MAIN.hashes);
});

test("E1 (d): a registered solver and 'auto', before init", async () => {
  register();
  const variant = { fields: { inTreeMate: 'auto' } };
  assertSameSearches((await runBattery(HEAD, 'off', ROOTS, variant)).hashes, MAIN.hashes);
});

// A game keeps its bias table, so a checked move can change a later unchecked
// one of the same game; that is why the promise is made per game. Nothing of a
// game survives it.
test('E1 (e): an unchecked game plays as before the check, and a checked game leaves nothing to the next', async () => {
  register();
  const unchecked = await runSequence(HEAD, ROOTS);
  const checked = await runSequence(HEAD, ROOTS, { inTreeMate: true });
  let carried = 0;
  for (const i of ROOTS) {
    assert.equal(unchecked[i].first.stats.inTreeMate, undefined, `root ${i}`);
    assert.equal(unchecked[i].second, MAIN.hashes[`seq/${i}`], `root ${i}: the second move, unchecked game`);
    assert.equal(unchecked[i].last, MAIN.hashes[`${i}/M5`], `root ${i}: after the unchecked game`);
    assert.ok(checked[i].first.stats.inTreeMate !== undefined, `root ${i}: the first move was not checked`);
    assert.equal(checked[i].last, MAIN.hashes[`${i}/M5`], `root ${i}: after the checked game`);
    if (checked[i].second !== MAIN.hashes[`seq/${i}`]) carried += 1;
  }
  if (FULL) assert.ok(carried >= 1, 'no checked first move changed the second');
});

// ---- E2: on, without the tier, is the measured source ------------------------------

// The hashes leave out the root tier's own stats, so `tiers` collects them.
function tierOff(): { variant: object; tiers: Set<string> } {
  const tiers = new Set<string>();
  const onReply = (_key: string, reply: WorkerReplyOk): unknown => tiers.add(reply.stats.inTreeMate!.rootTier);
  return { variant: { check: { rootOwnMate: false }, onReply }, tiers };
}

test('E2: the measured settings with the root tier off', async () => {
  const { variant, tiers } = tierOff();
  const { hashes, bare, counters } = await runBattery(HEAD, 'on', ROOTS, variant);
  assertSameSearches(hashes, TESTED.hashes);
  assertSameSearches(bare, TESTED.bare);
  assert.deepEqual([...tiers], ['off']);
  if (FULL) assert.deepEqual(counters, TESTED.counters);
});

// The one thing the measured source reported otherwise. In root 2's M1 search
// the 100th playout proves the win while another move still has the best score.
// The event sent then shows the win, which the search would play; the measured
// source's event showed the other move. With that move and its line put back,
// the search must hash as the golden's does, so nothing else in it differs.
const MEASURED_EVENT = {
  key: '2/M1',
  playouts: 100,
  bestSan: '忍(8-2-2)(9-3-1)',
  pv: [
    '忍(8-2-2)(9-3-1)', '筒(2-6-3)(1-7-1)', '中(1-6-3)(2-7-1)', '槍(1-4-1)(2-4-2)付',
    '中(2-7-1)(1-8-1)', '帥(2-9-1)取(1-8-1)', '弓(5-3-2)取(2-1-1)', '帥(1-8-1)(2-9-1)',
  ],
};

test('E2: the same from the roots with a forced mate, but for the event that shows the win', async () => {
  const { variant, tiers } = tierOff();
  const replaced: string[] = [];
  const shown = (key: string, event: WorkerProgressEvent): WorkerProgressEvent => {
    const { key: search, playouts, bestSan, pv } = MEASURED_EVENT;
    if (key !== search || event.playouts !== playouts) return event;
    replaced.push(event.bestSan);
    return { ...event, bestSan, pv };
  };
  const { hashes, bare, counters } = await runMatingRoots(HEAD, MATING_ROOTS, { ...variant, shown });
  assert.deepEqual(replaced, ['中(1-6-3)(1-9-2)付']);
  const keys = matingKeys(MATING_ROOTS);
  assertSameSearches(hashes, TESTED.mating!.hashes, keys);
  assertSameSearches(bare, TESTED.mating!.bare, keys);
  assert.deepEqual([...tiers], ['off']);
  if (FULL) assert.deepEqual(counters, TESTED.mating!.counters);
});

// ---- topMoves ----------------------------------------------------------------------

interface TierRoot {
  seed: number;
  profile: 'komugi' | 'ligungi';
  fen: string;
  history: string[];
  tierAction: number;
}
const { tier5 } = JSON.parse(readFileSync(new URL('./fixtures/kom1471_tier.json', import.meta.url), 'utf8')) as {
  tier5: TierRoot[];
};

test("a mate the root tier plays is listed first in topMoves, as 0.3.0's mates are", async () => {
  register();
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  assert.equal(tier5.length, 6);
  let movedUp = 0;
  for (const { seed, profile, fen, history, tierAction } of tier5) {
    const engine = new WorkerEngine({ clock: () => 0 });
    engine.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });
    const reply = await engine.handleFast(
      { id: 'top', fen, history, rules: profile, sims: 100, inTreeMate: true, topN: 3 },
      (states) => states.map((state) => leaf(state)),
    );
    assert.ok(!('err' in reply), JSON.stringify(reply));
    assert.equal(reply.stats.inTreeMate?.rootTier, 'played', `seed ${seed}`);
    assert.equal(reply.action, tierAction, `seed ${seed}`);
    const top = reply.topMoves!;
    assert.equal(top.length, 3, `seed ${seed}`);
    assert.equal(top[0]!.action, reply.action, `seed ${seed}`);
    if (top[0]!.prior < top[1]!.prior) movedUp += 1;
  }
  assert.ok(movedUp >= 1, 'every mate was already ranked first, so the list shows nothing');
});
