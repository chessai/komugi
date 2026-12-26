#!/usr/bin/env node
// KOM-1471: battery B1, for comparing two engine sources search by search.
// It plays 32 synthetic roots (test/support/kom1471_roots.ts) in the 7 ways
// hosts and the test matches drive the engine, on the fake evaluator and a
// frozen clock, and hashes everything each search did. Two sources whose
// hashes agree played the same searches.
//
// No search from those roots proves a win at the root, so with the check on it
// also plays six roots that have one, a forced mate of 5 plies (tier5 in
// test/fixtures/kom1471_tier.json).
//
// test/kom1471_identity.test.ts runs it on this tree and compares with the two
// committed goldens, which this command wrote from other sources:
//
//   node tools/kom1471_identity.mjs --engine DIR --mode off|on --roots 0-31 --out FILE
//
// DIR holds the source to run, in DIR/src. `off` builds the engine with no
// option for the mate check, `on` with the settings the check was measured
// with. Each golden names its source by the git tree id of that src directory:
//
//   kom1471_identity_main.json    off  0e89f1d1baecbbd8e12e304d87c205316e405cff
//     (the engine before the mate check)
//   kom1471_identity_tested.json  on   1077234b839703371160aa69030bb8acba7897ef
//     (the source the check's matches were played with)
//
// To make one again, unpack its source below packages/engine, so that Node
// reads the files as modules, and remove it afterwards:
//
//   mkdir -p .kom1471/src
//   git -C "$(git rev-parse --show-toplevel)" archive TREE | tar -x -C .kom1471/src
//   node tools/kom1471_identity.mjs --engine .kom1471 --mode ... --roots 0-31 --out ...

import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import process from 'node:process';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

import { boardToFen } from '../src/fen.ts';
import { decodeMateWasm } from '../src/mate.ts';
import { gameFromHistory } from '../src/root.ts';
import { b1Root } from '../test/support/kom1471_roots.ts';

export const GENERATOR = 'kom1471_identity v1';

// M1 and M2 ask for progress events; M3 is exact mode, one leaf at a time;
// M4 to M7 send what a level does (batch 8 as focused on WebGPU, 1 on
// one-thread wasm, 4 on threaded wasm, and casual's 100 playouts by 2).
export const MODES = {
  M1: { batch: 1, sims: 400, progressEveryPlayouts: 50 },
  M2: { batch: 4, sims: 200, progressEveryPlayouts: 50 },
  M3: { sims: 200 },
  M4: { batch: 8, sims: 400, maxMs: 600_000 },
  M5: { batch: 1, sims: 400, maxMs: 600_000 },
  M6: { batch: 4, sims: 400, maxMs: 600_000 },
  M7: { batch: 2, sims: 100, maxMs: 600_000 },
};
// The mating roots run in one mode more, casual's 100 playouts on one-thread
// wasm. From root 2 it proves the win with its last playouts, while another
// move still leads: the one search here in which the proof changes the move.
export const MATING_MODES = { ...MODES, M8: { batch: 1, sims: 100, maxMs: 600_000 } };
const EXACT_MODE = 'M3';
const SEQUENCE_MODE = 'M5';
const PV_PLIES = 6;
const TIMING_KEY = /(^ms$|Ms$|^phases$|^at$|^elapsed)/;

const sha256 = (value) => createHash('sha256').update(JSON.stringify(value)).digest('hex');

// The value without its timing fields, at every depth.
function untimed(value) {
  if (Array.isArray(value) || ArrayBuffer.isView(value)) return Array.from(value, untimed);
  if (typeof value !== 'object' || value === null) return value;
  return Object.fromEntries(
    Object.entries(value)
      .filter(([key]) => !TIMING_KEY.test(key))
      .map(([key, entry]) => [key, untimed(entry)]),
  );
}

// The action ids of the most visited line below `root`, ties to the lowest id.
function mostVisitedLine(root) {
  const line = [];
  for (let node = root; node !== undefined && line.length < PV_PLIES; ) {
    let best = -1;
    for (let i = 0; i < node.actions.length; i++) {
      if (node.visits[i] > (best < 0 ? 0 : node.visits[best])) best = i;
    }
    if (best < 0) break;
    line.push(node.actions[best]);
    node = node.children.get(best);
  }
  return line;
}

const roots = new Map();
function rootOf(i) {
  if (!roots.has(i)) roots.set(i, b1Root(i));
  return roots.get(i);
}

const matingRoots = JSON.parse(readFileSync(new URL('../test/fixtures/kom1471_tier.json', import.meta.url), 'utf8')).tier5;
export const MATING_ROOT_IDS = matingRoots.map((_, i) => i);

// The position two plies before the root, in the same game.
function twoPliesEarlier({ history, profile }) {
  const earlier = history.slice(0, -2);
  return { fen: boardToFen(gameFromHistory(earlier, undefined, profile).board), history: earlier, profile };
}

async function loadEngine(engineDir) {
  const load = (file) => import(pathToFileURL(resolve(engineDir, 'src', file)).href);
  const { WorkerEngine } = await load('engine.ts');
  const { ACTION_SIZE } = await load('constants.ts');
  const { makeFakeMlhEvaluator } = await load('fake_evaluator.ts');
  const { predictReplies } = await load('ponder.ts');
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  return { WorkerEngine, predictReplies, evaluate: (states) => states.map((state) => leaf(state)) };
}

// One engine with pondering off, and the function that runs a search on it.
// `shown` may replace a progress event before it is hashed.
function player(engine, options, shown = (_label, event) => event) {
  const events = [];
  const worker = new engine.WorkerEngine({ clock: () => 0, onProgress: (event) => events.push(event), ...options });
  worker.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });

  // The search's reply, the hash of its record, and the hash of the same
  // record without `stats.inTreeMate` (`bare`), which only a check that
  // changed the search itself moves. The root tier's own stats and
  // `stats.remembered` are left out of both: the older sources did not have
  // them. So the goldens also say that the memory of the network's answers
  // changes no search.
  const search = async (label, { fen, history, profile }, mode, fields) => {
    events.length = 0;
    const request = { id: 'b1', fen, history, rules: profile, ...MATING_MODES[mode], ...fields };
    const reply = mode === EXACT_MODE ? await worker.handleAsync(request) : await worker.handleFast(request, engine.evaluate);
    if ('err' in reply) throw new Error(`${label}: ${reply.err}`);
    // A forced move is answered without a search; the tree is then an older one's.
    const root = reply.stats.forced === true ? undefined : worker.tree.root;
    const record = {
      reply: untimed(reply),
      root: root && {
        actions: Array.from(root.actions),
        visits: Array.from(root.visits),
        wdlSum: Array.from(root.wdlSum),
        moment: Array.from(root.moment),
      },
      pv: mostVisitedLine(root),
      replies: root && engine.predictReplies(root, reply.action, 3),
      progress: events
        .map((event) => shown(label, event))
        .map(({ playouts, bestSan, pv, rootWdl }) => ({ playouts, bestSan, pv, rootWdl })),
    };
    const { stats } = record.reply;
    delete stats.remembered;
    for (const key of Object.keys(stats.inTreeMate ?? {})) {
      if (key.startsWith('rootTier')) delete stats.inTreeMate[key];
    }
    const hash = sha256(record);
    delete stats.inTreeMate;
    return { reply, hash, bare: sha256(record) };
  };
  return { worker, search };
}

const measuredCheck = () => ({ plies: 5, budget: 500, wasm: new WebAssembly.Module(decodeMateWasm()) });

// Every root of `rootIds` in every mode, each on a new engine. `mode` is 'off'
// (no option for the check) or 'on' (the measured check). `variant` is the
// test's: `options` replaces constructor options, `check` adds to the measured
// check's, `fields` adds to every request, `onReply` sees every reply, and
// `shown` may replace a progress event before it is hashed.
export function runBattery(engineDir, mode, rootIds, variant) {
  return playAll(engineDir, mode, rootIds, rootOf, MODES, variant);
}

// The same for the mating roots, with the check on.
export function runMatingRoots(engineDir, rootIds, variant) {
  return playAll(engineDir, 'on', rootIds, (i) => matingRoots[i], MATING_MODES, variant);
}

async function playAll(engineDir, mode, rootIds, rootById, modes, variant = {}) {
  const engine = await loadEngine(engineDir);
  const options = mode === 'on' ? { inTreeMate: { ...measuredCheck(), ...variant.check } } : { ...variant.options };
  const hashes = {};
  const bare = {};
  // rootWins: searches that proved a winning move at the root; choiceChanged:
  // searches that played another move because of what they had proved there.
  const counters = {
    searches: 0, checks: 0, provenLeaves: 0, downgraded: 0, rootFlagged: 0, rootWins: 0, choiceChanged: 0, wasmFailures: 0, tsCalls: 0,
  };
  for (const i of rootIds) {
    for (const m of Object.keys(modes)) {
      const key = `${i}/${m}`;
      const result = await player(engine, options, variant.shown).search(key, rootById(i), m, variant.fields);
      hashes[key] = result.hash;
      bare[key] = result.bare;
      variant.onReply?.(key, result.reply);
      const mate = result.reply.stats.inTreeMate;
      if (mate === undefined) continue;
      counters.searches += 1;
      counters.rootFlagged += mate.rootPL + mate.rootPW >= 1 ? 1 : 0;
      counters.rootWins += mate.rootPL >= 1 ? 1 : 0;
      counters.choiceChanged += mate.rootFrom !== null ? 1 : 0;
      for (const name of ['checks', 'provenLeaves', 'downgraded', 'wasmFailures', 'tsCalls']) counters[name] += mate[name];
    }
  }
  return { hashes, bare, counters };
}

// One engine through one game and out of it, for each root: the position two
// plies earlier (with `firstFields` on its request), the root, the game
// abandoned, the root again. The first search's reply, and the hashes of the
// two at the root.
export async function runSequence(engineDir, rootIds, firstFields = {}) {
  const engine = await loadEngine(engineDir);
  const results = {};
  for (const i of rootIds) {
    const { worker, search } = player(engine, {});
    const play = (step, root, fields) => search(`seq/${i} ${step}`, root, SEQUENCE_MODE, fields);
    const first = await play('s1', twoPliesEarlier(rootOf(i)), firstFields);
    const second = await play('s2', rootOf(i));
    worker.handlePonderAbandon({ id: 'a', type: 'ponderAbandon' });
    const last = await play('s4', rootOf(i));
    results[i] = { first: first.reply, second: second.hash, last: last.hash };
  }
  return results;
}

// What the goldens record of a root.
export function describeRoot(id) {
  const { i, seed, profile, post, mode, fen, history } = rootOf(id);
  return { i, seed, profile, post, mode, fen, historyLength: history.length };
}

export function describeMatingRoot(i) {
  const { seed, profile, history } = matingRoots[i];
  return { i, seed, profile, historyLength: history.length };
}

// The git tree id of a directory: what `git rev-parse COMMIT:path` prints.
export function gitTreeId(dir) {
  const object = (type, body) => createHash('sha1').update(`${type} ${body.length}\0`).update(body).digest();
  const treeOf = (path) => {
    const entries = readdirSync(path, { withFileTypes: true }).map((entry) => {
      const child = join(path, entry.name);
      if (entry.isDirectory()) return { sortKey: `${entry.name}/`, name: entry.name, mode: '40000', id: treeOf(child) };
      if (!entry.isFile()) throw new Error(`${child} is neither a file nor a directory`);
      const mode = statSync(child).mode & 0o100 ? '100755' : '100644';
      return { sortKey: entry.name, name: entry.name, mode, id: object('blob', readFileSync(child)) };
    });
    entries.sort((a, b) => Buffer.compare(Buffer.from(a.sortKey), Buffer.from(b.sortKey)));
    return object('tree', Buffer.concat(entries.flatMap(({ mode, name, id }) => [Buffer.from(`${mode} ${name}\0`), id])));
  };
  return treeOf(dir).toString('hex');
}

export async function buildGolden(engineDir, mode, rootIds) {
  const { hashes, bare, counters } = await runBattery(engineDir, mode, rootIds);
  if (mode === 'off') {
    for (const [i, { second }] of Object.entries(await runSequence(engineDir, rootIds))) hashes[`seq/${i}`] = second;
  }
  return {
    generator: GENERATOR,
    engineSrcTree: gitTreeId(resolve(engineDir, 'src')),
    roots: rootIds.map(describeRoot),
    hashes,
    bare,
    ...(mode === 'on'
      ? { mating: { roots: MATING_ROOT_IDS.map(describeMatingRoot), ...(await runMatingRoots(engineDir, MATING_ROOT_IDS)) }, counters }
      : {}),
  };
}

// '0-31', or '0,1,8,9'.
function parseRoots(text) {
  const range = /^(\d+)-(\d+)$/.exec(text);
  if (range === null) return text.split(',').map(Number);
  const [first, last] = [Number(range[1]), Number(range[2])];
  return Array.from({ length: last - first + 1 }, (_, k) => first + k);
}

async function main() {
  const option = { type: 'string' };
  const { values } = parseArgs({ options: { engine: option, mode: option, roots: option, out: option } });
  const { engine, mode, roots: rootText, out } = values;
  if (engine === undefined || (mode !== 'off' && mode !== 'on') || rootText === undefined || out === undefined) {
    throw new Error('usage: kom1471_identity.mjs --engine DIR --mode off|on --roots 0-31 --out FILE');
  }
  const golden = await buildGolden(engine, mode, parseRoots(rootText));
  writeFileSync(out, `${JSON.stringify(golden, null, 1)}\n`);
  console.log(`${out}: ${Object.keys(golden.hashes).length} hashes of src tree ${golden.engineSrcTree}`);
  if (golden.counters !== undefined) console.log(`${JSON.stringify(golden.counters)}\nmating: ${JSON.stringify(golden.mating.counters)}`);
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
