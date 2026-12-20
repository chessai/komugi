// KOM-1413: the drop-mate check's 5-ply tier (design revision 4.1, sections
// 3-5). Each candidate first gets a 5-ply checks-only solve (at
// most 2,000 nodes, out of 2,000 per move); the 0.3.0 3-ply call (500, out of
// its own 2,000) runs only on a candidate that solve did not prove MATE. `dropMateDepth: 3` is
// the 0.3.0 loop, call for call.
//
// Every expected value is a literal: the A1 roots and their moves come from
// fixtures/kom1413_a1_roots.json (shared byte for byte with the Python
// reference's suite), and the call logs, node counts and row ids were
// measured once on the design's reference build and are restated here, never
// recomputed by the code under test. A call-log entry is SearchOptions'
// dropMateLog entry: [action, node budget, plies, verdict, nodes spent].

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { fakeLogits, fakeWdl } from '../src/fake_evaluator.ts';
import { boardFromFen, boardToFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { RepetitionRule } from '../src/repetition.ts';
import type { RulesProfile } from '../src/rules_config.ts';
import type { MatchNode } from '../src/search/node.ts';
import * as searchModule from '../src/search/search.ts';
import {
  dropMateSelect,
  search,
  searchFast,
  type DropMateVerify,
  type ReplacementCheck,
  type SearchConfig,
  type SearchOptions,
} from '../src/search/search.ts';
import { selectAction } from '../src/search/select.ts';
import { MatchGameState, type WdlEval } from '../src/search/state.ts';
import { MatchTree } from '../src/search/tree.ts';
import { verifyOpponentMate } from '../src/tsume.ts';

const NUM_ACTIONS = 37341;

// drop_mate.test.ts's CONFIG: engine.ts's base match config at the Casual
// level's 100 playouts.
const CONFIG: SearchConfig = {
  num_actions: NUM_ACTIONS,
  playouts: 100,
  contempt: 0,
  dynamic_cpuct: true,
  c_puct: 1.0,
  c_explore: 1.0,
  c_log: 0.45,
  c_base: 500,
  sigma_prior: 0.4,
  sigma_prior_weight: 2.0,
  sigma_scale: 0.85,
  sigma_floor: 0.02,
  fpu_reduction: 0.2,
  fpu_reduction_root: 0.1,
  subtree_bias_factor: 0.45,
  bias_weight_exponent: 0.85,
  bias_free_prop: 0.8,
  bias_weight_floor: 1e-6,
  k_lcb: 5.0,
  min_visit_prop_for_lcb: 0.15,
  var_floor: 0.05,
  variance_mode: 'moment',
};

const PROFILES: readonly RulesProfile[] = ['komugi', 'ligungi', 'gungijs'];
const BODIES = ['search', 'searchFast'] as const;
type Body = (typeof BODIES)[number];
type LogEntry = [number, number, number, string, number];

function fixtureUrl(name: string): URL {
  return new URL(`./fixtures/${name}`, import.meta.url);
}

// ---- fixtures ---------------------------------------------------------------

type A1Row = {
  name: string;
  fen?: string;
  realistic?: string;
  h?: number;
  boost: number | null;
  S: number;
  refuted: number[];
};

const A1_BYTES = readFileSync(fixtureUrl('kom1413_a1_roots.json'));
const A1_SHA256 = '26acb967a114c9326ad7f258b45be53b5f82539102eff03e0918a4eb28109bc7';
const A1 = JSON.parse(A1_BYTES.toString('utf8')) as { version: number; rows: A1Row[] };
const A1_BY_NAME = new Map(A1.rows.map((row) => [row.name, row]));
const REALISTIC = JSON.parse(readFileSync(fixtureUrl('kom1355_realistic.json'), 'utf8')) as Record<string, string>;
const CORPUS = readFileSync(fixtureUrl('kom1355_checking_corpus.jsonl'), 'utf8')
  .trim()
  .split('\n')
  .map((line) => (JSON.parse(line) as { fen: string }).fen);

function a1Row(name: string): A1Row {
  const row = A1_BY_NAME.get(name);
  assert.ok(row !== undefined, `A1 fixture has no row ${name}`);
  return row!;
}

// The A1 rows taken from the checking corpus, by line.
const A1_CORPUS_LINES: Record<string, number> = {
  C577: 577,
  C547: 547,
  C139: 139,
  C1430: 1430,
  C1479: 1479,
  C891: 891,
  K657: 32,
};

// s5p50 under the fake evaluator's h = 0 at depth 3 plays 2779, which loses
// to a mate in 5 (design 1.5; drop_mate.test.ts's a2_non_interference).
const S5P50_H0_DEPTH3 = 2779;

// ---- helpers ------------------------------------------------------------------

function makeState(fen: string, rules: RulesProfile, turns = 0): MatchGameState {
  const game = new Game(boardFromFen(fen), RepetitionRule.FULL, 1, rules);
  game.turns = turns;
  return new MatchGameState(game, { minPlacements: 10, isRoot: true });
}

// +10 on `id` (none for null), flat WDL, whatever the state.
function boost(id: number | null): () => WdlEval {
  const logits = new Float32Array(NUM_ACTIONS);
  if (id !== null) logits[id] = 10;
  const wdl = Float64Array.from([1 / 3, 1 / 3, 1 / 3]);
  return () => ({ policyLogits: logits, wdl });
}

// The deterministic fake's outputs for hash h, for every state.
function fakeH(h: number): () => WdlEval {
  const ev: WdlEval = { policyLogits: fakeLogits(h, NUM_ACTIONS), wdl: fakeWdl(h) };
  return () => ev;
}

function makeTree(ev: () => WdlEval): MatchTree {
  return new MatchTree(CONFIG, ev, (states) => states.map(() => ev()));
}

type Move = { action: number; refuted: number[]; log: LogEntry[] };

// One Casual move, defence on, at `depth`, on a fresh tree and state.
function playMove(
  fen: string,
  rules: RulesProfile,
  ev: () => WdlEval,
  depth: 3 | 5,
  body: Body,
  turns = 0,
): Move {
  const log: LogEntry[] = [];
  const opts: SearchOptions = { discovery: true, dropMateDefence: true, dropMateDepth: depth, dropMateLog: log };
  const state = makeState(fen, rules, turns);
  const r =
    body === 'search'
      ? search(makeTree(ev), state, CONFIG, opts)
      : searchFast(makeTree(ev), state, CONFIG, { ...opts, shouldStop: () => false }, 1);
  assert.ok(r.tactical !== null, 'tactical must be present');
  const refuted = r.tactical!.dropMateRefuted;
  assert.ok(refuted !== undefined, 'dropMateRefuted must be present');
  return { action: r.action, refuted: refuted!, log };
}

// The A1 and A3 moves, shared by the tests that read them (a search is
// deterministic, so a second test asking for the same move reuses it).
const MOVES = new Map<string, Move>();

function a1Move(row: A1Row, rules: RulesProfile, depth: 3 | 5, body: Body): Move {
  const key = `a1|${row.name}|${rules}|${depth}|${body}`;
  let move = MOVES.get(key);
  if (move === undefined) {
    move =
      row.fen !== undefined
        ? playMove(row.fen, rules, boost(row.boost), depth, body)
        : playMove(REALISTIC[row.realistic!]!, rules, fakeH(row.h!), depth, body);
    MOVES.set(key, move);
  }
  return move;
}

// design 1.5: the realistic roots x h in {0, 1}, s5p50 h = 0 aside (A1's).
// The action every profile plays at both depths, none refuted: the values
// drop_mate.test.ts's a2_non_interference pins under ligungi.
const A3_ACTIONS: Record<number, Record<string, number>> = {
  0: { s2p30: 3353, s3p30: 4494, s5p30: 4109, s6p30: 3262, s6p50: 2961 },
  1: { s2p30: 3352, s3p30: 4500, s5p30: 5083, s5p50: 3599, s6p30: 3263, s6p50: 3016 },
};

function a3Move(root: string, h: number, rules: RulesProfile, depth: 3 | 5, body: Body): Move {
  const key = `a3|${root}|${h}|${rules}|${depth}|${body}`;
  let move = MOVES.get(key);
  if (move === undefined) {
    move = playMove(REALISTIC[root]!, rules, fakeH(h), depth, body);
    MOVES.set(key, move);
  }
  return move;
}

function a3Cases(): Array<[string, number]> {
  const out: Array<[string, number]> = [];
  for (const h of [0, 1]) for (const root of Object.keys(A3_ACTIONS[h]!)) out.push([root, h]);
  return out;
}

function pliesOf(log: LogEntry[], plies: number): LogEntry[] {
  return log.filter((entry) => entry[2] === plies);
}

function nodesOf(log: LogEntry[]): number {
  return log.reduce((sum, entry) => sum + entry[4], 0);
}

// ---- A1 -------------------------------------------------------------------------

test('a1_fixture', () => {
  assert.equal(createHash('sha256').update(A1_BYTES).digest('hex'), A1_SHA256, 'byte copy of the shared fixture');
  assert.equal(A1.version, 1);
  assert.deepEqual(
    A1.rows.map((row) => row.name),
    ['R-BLOCK', 'R-DECOY', 'R-DECOY-B', 'R33', 'C577', 'C547', 'C139', 'C1430', 'C1479', 'C891', 'K657', 'K1816', 's5p50-h0'],
  );
  for (const [name, line] of Object.entries(A1_CORPUS_LINES)) {
    assert.equal(a1Row(name).fen, CORPUS[line], `${name} is corpus line ${line}`);
  }
  // K1816 is constructed: corpus line 1543, then the checking move 24742.
  const k1816Root = new Game(boardFromFen(CORPUS[1543]!), RepetitionRule.FULL, 1, 'ligungi');
  k1816Root.play(24742);
  assert.equal(a1Row('K1816').fen, boardToFen(k1816Root.board), 'K1816 is corpus line 1543 + 24742');
  const s5p50 = a1Row('s5p50-h0');
  assert.equal(s5p50.fen, undefined);
  assert.equal(REALISTIC[s5p50.realistic!], REALISTIC['s5p50']);
  assert.equal(s5p50.h, 0);
});

test('deep_tier_constants', () => {
  // Read through the module object so this file still loads where they are
  // missing (0.3.0), and fails here instead.
  const mod = searchModule as unknown as Record<string, unknown>;
  assert.equal(mod['DROP_MATE_DEEP_PLIES'], 5);
  assert.equal(mod['DROP_MATE_DEEP_CANDIDATE_NODE_BUDGET'], 2000);
  assert.equal(mod['DROP_MATE_CANDIDATE_NODE_BUDGET'], 500);
  assert.equal(mod['DROP_MATE_MOVE_NODE_BUDGET'], 2000);
});

// Design 4.1 / A1: depth 3 plays the boosted move L, refuting nothing; depth
// 5 strikes it and plays S. Every profile, both search bodies.
test('a1_roots', () => {
  for (const row of A1.rows) {
    const shallowAction = row.boost ?? S5P50_H0_DEPTH3;
    for (const rules of PROFILES) {
      for (const body of BODIES) {
        const where = `${row.name} ${rules} ${body}`;
        const shallow = a1Move(row, rules, 3, body);
        assert.deepEqual([shallow.action, shallow.refuted], [shallowAction, []], `${where}: depth 3`);
        assert.deepEqual(pliesOf(shallow.log, 5), [], `${where}: depth 3 makes no 5-ply call`);
        const deep = a1Move(row, rules, 5, body);
        assert.deepEqual([deep.action, deep.refuted], [row.S, row.refuted], `${where}: depth 5`);
      }
    }
  }
});

// K657: the candidate 34955 is mated in 5, and the proof takes 657 nodes.
function k657Child(rules: RulesProfile) {
  const game = new Game(boardFromFen(a1Row('K657').fen!), RepetitionRule.FULL, 1, rules);
  game.play(34955);
  return game.board.copy();
}

test('k657_needs_1000', () => {
  for (const rules of PROFILES) {
    const observed = [656, 657, 1000].map((budget) => {
      const r = verifyOpponentMate(k657Child(rules), rules, budget, { maxPlies: 5, withLine: false });
      return [budget, r.verdict, r.nodes];
    });
    assert.deepEqual(
      observed,
      [
        [656, 'UNKNOWN', 656],
        [657, 'MATE', 657],
        [1000, 'MATE', 657],
      ],
      rules,
    );
  }
});

const K657_LOG: LogEntry[] = [
  [34955, 2000, 5, 'MATE', 657],
  [2779, 1343, 5, 'MATE', 104],
  [2780, 1239, 5, 'MATE', 7],
  [2789, 1232, 5, 'NO_MATE', 237],
  [2789, 500, 3, 'NO_MATE', 95],
];

// The loop-level K657 root: a 5-ply candidate budget below 657 leaves 34955
// standing.
test('k657_loop', () => {
  const row = a1Row('K657');
  for (const rules of PROFILES) {
    for (const body of BODIES) {
      const move = a1Move(row, rules, 5, body);
      assert.deepEqual([move.action, move.refuted], [2789, [2779, 2780, 34955]], `${rules} ${body}`);
      assert.deepEqual(move.log, K657_LOG, `${rules} ${body}: call log`);
    }
  }
});

// K1816 (design 4.1, revision 4): the candidate 1567 passes the 3-ply call
// (NO_MATE in 283 nodes) and is mated in 5. The proof takes 1,814 nodes under
// komugi and gungijs and 1,816 under ligungi, so C5 1000 misses it and 2000
// finds it.
const K1816_PROOF: Record<RulesProfile, number> = { komugi: 1814, ligungi: 1816, gungijs: 1814 };

function k1816Child(rules: RulesProfile) {
  const game = new Game(boardFromFen(a1Row('K1816').fen!), RepetitionRule.FULL, 1, rules);
  game.play(1567);
  return game.board.copy();
}

test('k1816_needs_2000', () => {
  for (const rules of PROFILES) {
    const proof = K1816_PROOF[rules];
    const observed = [1000, proof - 1, proof, 2000].map((budget) => {
      const r = verifyOpponentMate(k1816Child(rules), rules, budget, { maxPlies: 5, withLine: false });
      return [budget, r.verdict, r.nodes];
    });
    assert.deepEqual(
      observed,
      [
        [1000, 'UNKNOWN', 1000],
        [proof - 1, 'UNKNOWN', proof - 1],
        [proof, 'MATE', proof],
        [2000, 'MATE', proof],
      ],
      rules,
    );
    const shallow = verifyOpponentMate(k1816Child(rules), rules, 500, { maxPlies: 3, withLine: false });
    assert.deepEqual([shallow.verdict, shallow.nodes], ['NO_MATE', 283], `${rules}: 3 plies at 500`);
  }
});

const K1816_LOG: Record<RulesProfile, LogEntry[]> = {
  komugi: [
    [1567, 2000, 5, 'MATE', 1814],
    [1542, 186, 5, 'NO_MATE', 3],
    [1542, 500, 3, 'NO_MATE', 3],
  ],
  ligungi: [
    [1567, 2000, 5, 'MATE', 1816],
    [1542, 184, 5, 'NO_MATE', 3],
    [1542, 500, 3, 'NO_MATE', 3],
  ],
  gungijs: [
    [1567, 2000, 5, 'MATE', 1814],
    [1542, 186, 5, 'NO_MATE', 3],
    [1542, 500, 3, 'NO_MATE', 3],
  ],
};

// The loop-level K1816 root: a 5-ply candidate budget below 1,816 (1,814
// under komugi and gungijs) leaves 1567 standing, as at depth 3.
test('k1816_loop', () => {
  const row = a1Row('K1816');
  for (const rules of PROFILES) {
    for (const body of BODIES) {
      const shallow = a1Move(row, rules, 3, body);
      assert.deepEqual(shallow.log, [[1567, 500, 3, 'NO_MATE', 283]], `${rules} ${body}: depth 3 call log`);
      const move = a1Move(row, rules, 5, body);
      assert.deepEqual([move.action, move.refuted], [1542, [1567]], `${rules} ${body}`);
      assert.deepEqual(move.log, K1816_LOG[rules], `${rules} ${body}: call log`);
    }
  }
});

// Design 7 (revision 4.1, F1): corpus line 1393 with 3771 boosted. 3771
// passes the 3-ply call (NO_MATE in 148 nodes) and is mated in 5 in 1,280.
// The tier strikes it, then 3754 (697 of the 720 left), and plays 3763 with
// 23 left, itself mated in 5 in about 660 nodes. The root has 135 mates in 5
// that pass the 3-ply call, 106 of them above 1,000 nodes: the pool strikes
// at most one of those per move. At C5 1000 depth 5 plays 3771 unstruck, log
// [[3771, 1000, 5, 'UNKNOWN', 1000], [3771, 500, 3, 'NO_MATE', 148]].
const C1393_LOG: Record<RulesProfile, LogEntry[]> = {
  komugi: [
    [3771, 2000, 5, 'MATE', 1280],
    [3754, 720, 5, 'MATE', 697],
    [3763, 23, 5, 'UNKNOWN', 23],
    [3763, 500, 3, 'NO_MATE', 163],
  ],
  ligungi: [
    [3771, 2000, 5, 'MATE', 1280],
    [3754, 720, 5, 'MATE', 697],
    [3763, 23, 5, 'UNKNOWN', 23],
    [3763, 500, 3, 'NO_MATE', 159],
  ],
  gungijs: [
    [3771, 2000, 5, 'MATE', 1280],
    [3754, 720, 5, 'MATE', 697],
    [3763, 23, 5, 'UNKNOWN', 23],
    [3763, 500, 3, 'NO_MATE', 163],
  ],
};

test('c1393_loop', () => {
  const fen = CORPUS[1393]!;
  for (const rules of PROFILES) {
    for (const body of BODIES) {
      const shallow = playMove(fen, rules, boost(3771), 3, body);
      assert.deepEqual(
        [shallow.action, shallow.refuted, shallow.log],
        [3771, [], [[3771, 500, 3, 'NO_MATE', 148]]],
        `${rules} ${body}: depth 3`,
      );
      const move = playMove(fen, rules, boost(3771), 5, body);
      assert.deepEqual([move.action, move.refuted], [3763, [3754, 3771]], `${rules} ${body}`);
      assert.deepEqual(move.log, C1393_LOG[rules], `${rules} ${body}: call log`);
    }
  }
});

// Design 2 E6 / 4.2: R-BLOCK with the root game's ply count set. A 5-ply mate
// from a root at `turns` lands on ply turns + 6, a draw at the 512-ply cap
// (komugi, gungijs), so the 5-ply tier runs only while turns + 6 < 512.
// ligungi has no cap. Depth 3 plays (33331, []) throughout.
test('ply_cap_skip', () => {
  const fen = a1Row('R-BLOCK').fen!;
  const capped: Record<number, [number, number[]]> = {
    505: [4010, [33331]],
    506: [33331, []],
    509: [33331, []],
  };
  for (const rules of PROFILES) {
    for (const turns of [505, 506, 509]) {
      const want = rules === 'ligungi' ? [4010, [33331]] : capped[turns]!;
      for (const body of BODIES) {
        const where = `${rules} turns ${turns} ${body}`;
        const deep = playMove(fen, rules, boost(33331), 5, body, turns);
        assert.deepEqual([deep.action, deep.refuted], want, `${where}: depth 5`);
        const shallow = playMove(fen, rules, boost(33331), 3, body, turns);
        assert.deepEqual([shallow.action, shallow.refuted], [33331, []], `${where}: depth 3`);
      }
    }
  }
});

// ---- N1: the tier order -------------------------------------------------------------

// s5p50 h = 0 at depth 5 (design 1.5): 18 five-ply strikes, then 34307 gets
// the 414 deep nodes left (UNKNOWN) and its own 3-ply check.
const S5P50_LOG: LogEntry[] = [
  [2779, 2000, 5, 'MATE', 104],
  [3780, 1896, 5, 'MATE', 90],
  [4109, 1806, 5, 'MATE', 90],
  [5075, 1716, 5, 'MATE', 90],
  [5320, 1626, 5, 'MATE', 90],
  [5831, 1536, 5, 'MATE', 90],
  [6132, 1446, 5, 'MATE', 90],
  [6377, 1356, 5, 'MATE', 90],
  [30926, 1266, 5, 'MATE', 90],
  [31577, 1176, 5, 'MATE', 90],
  [33320, 1086, 5, 'MATE', 90],
  [33327, 996, 5, 'MATE', 90],
  [33334, 906, 5, 'MATE', 42],
  [33341, 864, 5, 'MATE', 90],
  [33355, 774, 5, 'MATE', 90],
  [33362, 684, 5, 'MATE', 90],
  [33369, 594, 5, 'MATE', 90],
  [34300, 504, 5, 'MATE', 90],
  [34307, 414, 5, 'UNKNOWN', 414],
  [34307, 500, 3, 'NO_MATE', 448],
];

function s5p50Root(): MatchGameState {
  return makeState(REALISTIC['s5p50']!, 'ligungi');
}

test('n1_s5p50_call_log', () => {
  const log: LogEntry[] = [];
  const opts: SearchOptions = { discovery: true, dropMateDefence: true, dropMateDepth: 5, dropMateLog: log };
  const r = search(makeTree(fakeH(0)), s5p50Root(), CONFIG, opts);
  assert.equal(r.action, 34307);
  assert.deepEqual(log, S5P50_LOG);
  assert.equal(nodesOf(pliesOf(log, 3)), 448, '3-ply nodes');
});

test('n1_one_call', () => {
  const tree = makeTree(fakeH(0));
  search(tree, s5p50Root(), CONFIG, { discovery: true, dropMateDefence: false });
  const node = tree.root!;
  const filtered = 0;
  const calls: Array<[number, number, number]> = [];
  // Candidate `filtered`: NO_MATE at 3 plies (120 nodes), MATE at 5 plies
  // (20 nodes). Every other: NO_MATE at both.
  const verify: DropMateVerify = (i, budget, plies = 3) => {
    calls.push([i, budget, plies]);
    if (i === filtered) return plies === 5 ? ['MATE', 20] : ['NO_MATE', 120];
    return ['NO_MATE', plies === 5 ? 300 : 100];
  };
  const base = new Uint8Array(node.width).fill(1);
  const [played, refuted] = dropMateSelect(node, CONFIG, tree, filtered, node.actions, base, verify, 2000, () => true, 2000);
  assert.deepEqual(
    calls.filter((c) => c[0] === filtered),
    [[filtered, 2000, 5]],
  );
  assert.deepEqual(refuted, [node.actions[filtered]]);
  assert.deepEqual(
    calls.filter((c) => c[0] === played),
    [
      [played, 1980, 5],
      [played, 500, 3],
    ],
  );
  assert.equal(calls.length, 3);
});

// ---- the scripted loop fixture --------------------------------------------------------

// drop_mate.test.ts's loop fixture: R-MOTIF under ligungi, boost(3927), the
// check off; `filtered` is index 4 (3927).
const R_MOTIF = '7|G:D|M/7|G:D|1/8W/6|d:g|2/9/3F5/9/9/m8 -/d1 w 3 - 40';
const LOOP_ACTIONS = [1321, 1330, 2123, 2141, 3927, 3935, 3937, 3944, 3946, 8845, 11752];
const LOOP_FILTERED = 4;

function buildLoopFixture(): { root: MatchNode; tree: MatchTree } {
  const tree = makeTree(boost(3927));
  search(tree, makeState(R_MOTIF, 'ligungi'), CONFIG, { discovery: true });
  const root = tree.root;
  assert.ok(root !== null, 'search must populate the root');
  assert.deepEqual(Array.from(root!.actions), LOOP_ACTIONS, 'root.actions');
  return { root: root!, tree };
}

// dropMateSelect as released in 0.3.0, verbatim: the reference the depth-3
// loop must equal call for call.
function select030(
  root: MatchNode,
  config: SearchConfig,
  tree: MatchTree,
  filtered: number,
  actions: ArrayLike<number>,
  base: Uint8Array,
  verify: DropMateVerify,
  moveBudget: number,
  surveyed?: ReplacementCheck,
): [number, number[]] {
  let i = filtered;
  const refuted: number[] = [];
  const struck = new Uint8Array(root.width);
  let remaining = moveBudget;
  const sorted = (): number[] => [...refuted].sort((a, b) => a - b);
  for (;;) {
    let mated = false;
    if (remaining > 0) {
      const [verdict, nodes] = verify(i, Math.min(500, remaining));
      remaining -= nodes;
      mated = verdict === 'MATE';
    }
    if (!mated) {
      const passed = i === filtered || surveyed === undefined ? true : surveyed(i);
      if (passed === null) return [filtered, sorted()];
      if (passed) return [i, sorted()];
    }
    refuted.push(actions[i]!);
    struck[i] = 1;
    const mask = new Uint8Array(root.width);
    for (let k = 0; k < root.width; k++) mask[k] = base[k] && !struck[k] ? 1 : 0;
    let any = false;
    for (let k = 0; k < mask.length; k++) if (mask[k]) any = true;
    if (!any) return [filtered, sorted()];
    i = selectAction(root, config, { bias: tree.bias, allowed: mask });
  }
}

// A seeded generator (mulberry32), so every script below is fixed.
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type Verdict = [string, number];

// A solve that needs `full[1]` nodes to reach `full[0]`, asked with `budget`:
// df-pn's verdicts are budget-monotone, so it either finishes or is UNKNOWN
// having spent the whole budget.
function at(full: Verdict, budget: number): Verdict {
  return full[0] !== 'UNKNOWN' && full[1] <= budget ? full : ['UNKNOWN', budget];
}

type LoopRun = { played: number; refuted: number[]; log: Array<[number, number, number]>; candidates: number[] };

// Runs a loop with a recording verify and survey. `candidates` is the order
// the loop asked about candidates (verify or survey).
function recordRun(
  answer: (i: number, budget: number, plies: number) => Verdict,
  survey: (i: number) => boolean | null,
  loop: (verify: DropMateVerify, surveyed: ReplacementCheck) => [number, number[]],
): LoopRun {
  const log: Array<[number, number, number]> = [];
  const candidates: number[] = [];
  const visit = (i: number): void => {
    if (candidates[candidates.length - 1] !== i) candidates.push(i);
  };
  const verify: DropMateVerify = (i, budget, plies) => {
    visit(i);
    log.push([i, budget, plies ?? 3]);
    return answer(i, budget, plies ?? 3);
  };
  const surveyed: ReplacementCheck = (i) => {
    visit(i);
    return survey(i);
  };
  const [played, refuted] = loop(verify, surveyed);
  return { played, refuted, log, candidates };
}

// ---- A2 -------------------------------------------------------------------------------

// Design 5 A2: the kom1355_tsume_parity rows, as a candidate's
// child, where 3 plies at 500 nodes is not MATE and 5 plies at 2000 is. The
// same 236 ids under every profile.
const A2_ADDED_ROWS = [
  70, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102,
  103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 119, 120, 121, 122, 123, 124, 125, 126,
  127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 139, 140, 141, 142, 143, 145, 146, 147, 148, 149, 150, 151,
  152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174,
  175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 186, 187, 188, 189, 190, 192, 193, 194, 195, 196, 197, 198, 199,
  200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222,
  223, 224, 225, 226, 227, 228, 229, 230, 231, 233, 234, 235, 236, 237, 239, 240, 241, 242, 243, 244, 245, 246, 247,
  248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270,
  271, 272, 273, 274, 275, 276, 277, 278, 280, 281, 282, 283, 284, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295,
  296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318,
  319,
];

// Each parity row stands for the candidate `filtered` of the loop fixture,
// solved for real at whatever depth and budget the loop asks; every other
// candidate is NO_MATE at once. A row is struck at depth 3 iff 0.3.0 struck
// it. Under komugi and gungijs row 337's defender is already in check, so
// the solver refuses it before any solve (dropMateVerdict's guard decides
// such a candidate first).
test('a2_no_lost_refutation', () => {
  const rows = (JSON.parse(readFileSync(fixtureUrl('kom1355_tsume_parity.json'), 'utf8')) as { rows: { fen: string }[] })
    .rows;
  assert.equal(rows.length, 338, 'parity rows');
  assert.equal(A2_ADDED_ROWS.length, 236);
  const { root, tree } = buildLoopFixture();
  const base = new Uint8Array(root.width).fill(1);
  const candidate = LOOP_ACTIONS[LOOP_FILTERED]!;
  for (const rules of PROFILES) {
    const lost: number[] = [];
    const added: number[] = [];
    const guarded: number[] = [];
    rows.forEach((row, k) => {
      const verify: DropMateVerify = (i, budget, plies = 3) => {
        if (i !== LOOP_FILTERED) return ['NO_MATE', 0];
        const r = verifyOpponentMate(boardFromFen(row.fen), rules, budget, { maxPlies: plies, withLine: false });
        return [r.verdict, r.nodes];
      };
      let shallow: number[];
      let deep: number[];
      try {
        shallow = dropMateSelect(root, CONFIG, tree, LOOP_FILTERED, root.actions, base, verify, 2000, undefined, 0)[1];
        deep = dropMateSelect(root, CONFIG, tree, LOOP_FILTERED, root.actions, base, verify, 2000, undefined, 2000)[1];
      } catch {
        guarded.push(k);
        return;
      }
      const struck3 = shallow.includes(candidate);
      const struck5 = deep.includes(candidate);
      if (struck3 && !struck5) lost.push(k);
      if (!struck3 && struck5) added.push(k);
    });
    assert.deepEqual(lost, [], `${rules}: 3-ply refutations lost at depth 5`);
    assert.deepEqual(added, A2_ADDED_ROWS, `${rules}: rows only the 5-ply tier refutes`);
    assert.deepEqual(guarded, rules === 'ligungi' ? [] : [337], `${rules}: rows refused before any solve`);
  }
});

// Design 5 A2 (F5), a scripted property over 200 seeded scripts on the loop
// fixture: per candidate a full 3-ply and 5-ply (verdict, nodes), answered
// budget-monotonically, and a fixed survey answer. 0.3.0's candidates are a
// prefix of depth 5's, its struck set a subset, and wherever depth 5 makes a
// 3-ply call on one of 0.3.0's candidates its budget is at least 0.3.0's.
// With a deep move budget of 0 the loop is 0.3.0's, call for call.
//
// The argument needs nothing of the 5-ply answers, so the scripts do not tie
// them to the 3-ply ones: a 3-ply mate's 5-ply solve is usually cheap (as
// measured) but may also be dear or never finish, which is where the 3-ply
// call keeps 0.3.0's refutation.
test('a2_call_log', () => {
  const { root, tree } = buildLoopFixture();
  const width = root.width;
  const base = new Uint8Array(width).fill(1);
  const random = rng(1413);
  let deeperStrikes = 0;
  let threePlyStrikes = 0;
  for (let s = 0; s < 200; s++) {
    const t3: Verdict[] = [];
    const t5: Verdict[] = [];
    const answers: Array<boolean | null> = [];
    const upTo = (n: number): number => 1 + Math.floor(random() * n);
    for (let i = 0; i < width; i++) {
      const u = random();
      const mate3 = u < 0.25;
      const mate5 = mate3 || u < 0.5;
      t3.push(mate3 ? ['MATE', upTo(400)] : random() < 0.2 ? ['UNKNOWN', 1e9] : ['NO_MATE', upTo(450)]);
      const w = random();
      if (mate3) t5.push(w < 0.6 ? ['MATE', upTo(47)] : w < 0.8 ? ['MATE', 47 + upTo(2500)] : ['UNKNOWN', 1e9]);
      else if (mate5) t5.push(w < 0.7 ? ['MATE', upTo(1900)] : ['UNKNOWN', 1e9]);
      else t5.push(w < 0.7 ? ['NO_MATE', upTo(950)] : ['UNKNOWN', 1e9]);
      const v = random();
      answers.push(v < 0.75 ? true : v < 0.9 ? false : null);
    }
    const filtered = Math.floor(random() * width);
    const answer = (i: number, budget: number, plies: number): Verdict =>
      at(plies === 5 ? t5[i]! : t3[i]!, budget);
    const survey = (i: number): boolean | null => answers[i]!;
    const where = `script ${s}`;

    const ref = recordRun(answer, survey, (v, sv) =>
      select030(root, CONFIG, tree, filtered, root.actions, base, v, 2000, sv),
    );
    const shallow = recordRun(answer, survey, (v, sv) =>
      dropMateSelect(root, CONFIG, tree, filtered, root.actions, base, v, 2000, sv, 0),
    );
    const deep = recordRun(answer, survey, (v, sv) =>
      dropMateSelect(root, CONFIG, tree, filtered, root.actions, base, v, 2000, sv, 2000),
    );

    assert.deepEqual(shallow, ref, `${where}: deep budget 0 is 0.3.0`);
    assert.deepEqual(deep.log[0], [filtered, 2000, 5], `${where}: the 5-ply tier runs first`);
    assert.deepEqual(
      deep.candidates.slice(0, ref.candidates.length),
      ref.candidates,
      `${where}: 0.3.0's candidates are a prefix of depth 5's`,
    );
    for (const action of ref.refuted) {
      assert.ok(deep.refuted.includes(action), `${where}: 0.3.0 struck ${action}, depth 5 did not`);
    }
    for (const [i, budget] of ref.log) {
      const call = deep.log.find((c) => c[0] === i && c[2] === 3);
      if (call !== undefined) assert.ok(call[1] >= budget, `${where}: candidate ${i}: 3-ply budget ${call[1]} < ${budget}`);
    }
    if (deep.refuted.length > ref.refuted.length) deeperStrikes++;
    if (deep.log.some(([i, budget, plies]) => plies === 3 && answer(i, budget, 3)[0] === 'MATE')) threePlyStrikes++;
  }
  // Neither side of the property is idle: depth 5 strikes moves 0.3.0
  // plays, and the 3-ply call strikes moves the 5-ply tier left standing.
  assert.ok(deeperStrikes > 0, 'no script where depth 5 strikes more than 0.3.0');
  assert.ok(threePlyStrikes > 0, 'no script where depth 5 strikes with its 3-ply call');
});

// Design RC2 / E1 (revision 4.1, F2): revision 4 can lose a 5-ply strike
// revision 3 made. Scripted by visit order on the loop fixture: candidate 0
// (the filtered start) is a 3-ply mate (MATE in 100) whose 5-ply solve never
// finishes; candidate 1 is a mate in 5 only (MATE in 500 at 5 plies, NO_MATE
// in 100 at 3); every later candidate is NO_MATE in at most 100. At C5 2000
// candidate 0's 5-ply solve spends the whole pool, so candidate 1 gets only
// its 3-ply call and is played. At C5 1000 (revision 3) the log is
// [[0, 1000, 5, 'UNKNOWN'], [0, 500, 3, 'MATE'], [1, 1000, 5, 'MATE'],
// [2, 500, 5, 'NO_MATE'], [2, 500, 3, 'NO_MATE']] and candidate 2 is played.
// Accepted: 0 realized cases measured (design 1.14).
test('rc2_trade_off', () => {
  const { root, tree } = buildLoopFixture();
  const base = new Uint8Array(root.width).fill(1);
  const order: number[] = [];
  const calls: Array<[number, number, number, string]> = [];
  const answer = (i: number, budget: number, plies: number): Verdict => {
    if (!order.includes(i)) order.push(i);
    const k = order.indexOf(i);
    const r: Verdict =
      k === 0
        ? plies === 5
          ? ['UNKNOWN', budget]
          : ['MATE', 100]
        : k === 1
          ? plies === 5
            ? at(['MATE', 500], budget)
            : ['NO_MATE', 100]
          : ['NO_MATE', Math.min(100, budget)];
    calls.push([k, budget, plies, r[0]]);
    return r;
  };
  const run = recordRun(answer, () => true, (v, sv) =>
    dropMateSelect(root, CONFIG, tree, LOOP_FILTERED, root.actions, base, v, 2000, sv, 2000),
  );
  assert.deepEqual(calls, [
    [0, 2000, 5, 'UNKNOWN'],
    [0, 500, 3, 'MATE'],
    [1, 500, 3, 'NO_MATE'],
  ]);
  assert.deepEqual(run.candidates, [LOOP_FILTERED, 0]);
  assert.equal(run.played, 0, 'index 0 (1321)');
  assert.deepEqual(run.refuted, [LOOP_ACTIONS[LOOP_FILTERED]]);
});

// ---- A3 -------------------------------------------------------------------------------

// Design 5 A3: on the realistic roots with no mate within 5 against the
// move played, depth 5 plays what depth 3 plays and strikes nothing, after
// running its 5-ply tier on that move.
test('a3_depth5_non_interference', () => {
  for (const [root, h] of a3Cases()) {
    const action = A3_ACTIONS[h]![root]!;
    for (const rules of PROFILES) {
      for (const body of BODIES) {
        const where = `${root} h=${h} ${rules} ${body}`;
        const shallow = a3Move(root, h, rules, 3, body);
        const deep = a3Move(root, h, rules, 5, body);
        assert.deepEqual([shallow.action, shallow.refuted], [action, []], `${where}: depth 3`);
        assert.deepEqual([deep.action, deep.refuted], [action, []], `${where}: depth 5`);
        assert.ok(
          deep.log.some((entry) => entry[0] === action && entry[2] === 5),
          `${where}: the played move had its 5-ply check`,
        );
      }
    }
  }
});

// Design 5 A3: at a deep move budget of 0 the loop makes 0.3.0's calls, in
// 0.3.0's order, with 0.3.0's budgets, and returns 0.3.0's result: 300
// seeded scripts, the move budget spent or not, the survey passing, failing
// or out of budget. Through the search, dropMateDepth 3 is that loop.
test('depth3_is_0_3_0', () => {
  const { root, tree } = buildLoopFixture();
  const width = root.width;
  const base = new Uint8Array(width).fill(1);
  const random = rng(3);
  const verdicts = ['MATE', 'NO_MATE', 'UNKNOWN'];
  for (let s = 0; s < 300; s++) {
    const moveBudget = [0, 1, 7, 499, 500, 2000][Math.floor(random() * 6)]!;
    const script: Verdict[] = [];
    for (let k = 0; k < 2 * width + 1; k++) {
      script.push([verdicts[random() < 0.6 ? 0 : random() < 0.5 ? 1 : 2]!, Math.floor(random() * 700)]);
    }
    const answers: Array<boolean | null> = [];
    for (let i = 0; i < width; i++) {
      const v = random();
      answers.push(v < 0.7 ? true : v < 0.85 ? false : null);
    }
    const filtered = Math.floor(random() * width);
    const runWith = (loop: (verify: DropMateVerify, surveyed: ReplacementCheck) => [number, number[]]): LoopRun => {
      let k = 0;
      return recordRun(
        () => script[k++]!,
        (i) => answers[i]!,
        loop,
      );
    };
    const ref = runWith((v, sv) => select030(root, CONFIG, tree, filtered, root.actions, base, v, moveBudget, sv));
    const zero = runWith((v, sv) =>
      dropMateSelect(root, CONFIG, tree, filtered, root.actions, base, v, moveBudget, sv, 0),
    );
    const omitted = runWith((v, sv) => dropMateSelect(root, CONFIG, tree, filtered, root.actions, base, v, moveBudget, sv));
    assert.deepEqual(zero, ref, `script ${s} (move budget ${moveBudget}): deep budget 0`);
    assert.deepEqual(omitted, ref, `script ${s} (move budget ${moveBudget}): deep budget omitted`);
  }

  // R-MOTIF, boost(3927), ligungi: 3927 is mated in 3 (8 nodes), 1321 is not
  // (4 nodes) -- drop_mate.test.ts's drop_mate_verdict_node_counts.
  for (const body of BODIES) {
    const move = playMove(R_MOTIF, 'ligungi', boost(3927), 3, body);
    assert.deepEqual([move.action, move.refuted], [1321, [3927]], `${body}: result`);
    assert.deepEqual(
      move.log,
      [
        [3927, 500, 3, 'MATE', 8],
        [1321, 500, 3, 'NO_MATE', 4],
      ],
      `${body}: call log`,
    );
  }
});

// Design 7 (F6): the engine can still play a struck move. Depth 5, scripted,
// on the loop fixture.
test('struck_fallback', () => {
  const { root, tree } = buildLoopFixture();
  const base = new Uint8Array(root.width).fill(1);
  const filteredAction = LOOP_ACTIONS[LOOP_FILTERED]!;

  // (a) Every candidate is a 5-ply MATE: all are struck and `filtered` is
  // played; no 3-ply call is made.
  {
    const calls: Array<[number, number]> = [];
    const verify: DropMateVerify = (i, _budget, plies = 3) => {
      calls.push([root.actions[i]!, plies]);
      return plies === 5 ? ['MATE', 1] : ['NO_MATE', 1];
    };
    const [played, refuted] = dropMateSelect(root, CONFIG, tree, LOOP_FILTERED, root.actions, base, verify, 2000, () => true, 2000);
    assert.equal(root.actions[played], filteredAction, '(a) played');
    assert.deepEqual(refuted, [...LOOP_ACTIONS].sort((a, b) => a - b), '(a) refuted');
    assert.equal(calls.length, LOOP_ACTIONS.length, '(a) one call per candidate');
    assert.ok(
      calls.every(([, plies]) => plies === 5),
      '(a) only 5-ply calls',
    );
  }

  // (b) `filtered` is a 5-ply MATE; the replacement passes both checks but
  // its survey is out of budget (null): `filtered` stands, struck.
  {
    const asked: number[] = [];
    const verify: DropMateVerify = (i, _budget, plies = 3) =>
      i === LOOP_FILTERED && plies === 5 ? ['MATE', 10] : ['NO_MATE', 10];
    const surveyed: ReplacementCheck = (i) => {
      asked.push(root.actions[i]!);
      return null;
    };
    const [played, refuted] = dropMateSelect(root, CONFIG, tree, LOOP_FILTERED, root.actions, base, verify, 2000, surveyed, 2000);
    assert.equal(root.actions[played], filteredAction, '(b) played');
    assert.deepEqual(refuted, [filteredAction], '(b) refuted');
    assert.equal(asked.length, 1, '(b) one replacement surveyed');
  }
});

// Design 5 A4 (N7): the node budgets hold on every A1 and A3 move at depth 5,
// read through the call log. Each solve's budget is the pool identity: the
// k-th 5-ply call gets min(2,000, 2,000 - the 5-ply nodes spent before it)
// and the k-th 3-ply call min(500, 2,000 - the 3-ply nodes before it). (At
// C5 = M5 a bare "at most 2,000 per 5-ply solve" holds for any C5.) Each
// solve spends at most its budget, and each tier at most 2,000 per move.
test('node_budget_invariant', () => {
  const moves: Array<[string, Move]> = [];
  for (const rules of PROFILES) {
    for (const body of BODIES) {
      for (const row of A1.rows) moves.push([`${row.name} ${rules} ${body}`, a1Move(row, rules, 5, body)]);
      for (const [root, h] of a3Cases()) moves.push([`${root} h=${h} ${rules} ${body}`, a3Move(root, h, rules, 5, body)]);
    }
  }
  assert.equal(moves.length, (13 + 11) * 3 * 2);
  for (const [where, move] of moves) {
    const deep = pliesOf(move.log, 5);
    const shallow = pliesOf(move.log, 3);
    assert.ok(deep.length > 0, `${where}: no 5-ply call`);
    assert.equal(deep.length + shallow.length, move.log.length, `${where}: plies`);
    let pool5 = 2000;
    for (const [action, budget, , , nodes] of deep) {
      assert.equal(budget, Math.min(2000, pool5), `${where}: 5-ply ${action} budget`);
      assert.ok(nodes <= budget, `${where}: 5-ply ${action}: ${nodes} of ${budget}`);
      pool5 -= nodes;
    }
    let pool3 = 2000;
    for (const [action, budget, , , nodes] of shallow) {
      assert.equal(budget, Math.min(500, pool3), `${where}: 3-ply ${action} budget`);
      assert.ok(nodes <= budget, `${where}: 3-ply ${action}: ${nodes} of ${budget}`);
      pool3 -= nodes;
    }
    assert.ok(nodesOf(deep) <= 2000, `${where}: 5-ply nodes ${nodesOf(deep)}`);
    assert.ok(nodesOf(shallow) <= 2000, `${where}: 3-ply nodes ${nodesOf(shallow)}`);
  }
});

// Design 2.E2 (C5 = M5): with a deep move budget of 4,000, above M5, the
// first 5-ply call still gets C5 = 2,000, so the per-candidate cap is pinned
// in the loop and not only as the exported constant. Red at any other C5, and
// if the loop stops applying it. The Python twin is test_c5_binds_above_m5.
test('c5_binds_above_m5', () => {
  const { root, tree } = buildLoopFixture();
  const base = new Uint8Array(root.width).fill(1);
  const calls: Array<[number, number, number]> = [];
  const verify: DropMateVerify = (i, budget, plies = 3) => {
    calls.push([i, budget, plies]);
    return ['UNKNOWN', budget];
  };
  const [played, refuted] = dropMateSelect(root, CONFIG, tree, LOOP_FILTERED, root.actions, base, verify, 2000, () => true, 4000);
  assert.deepEqual(calls, [[LOOP_FILTERED, 2000, 5], [LOOP_FILTERED, 500, 3]]);
  assert.deepEqual([played, refuted], [LOOP_FILTERED, []]);
});
