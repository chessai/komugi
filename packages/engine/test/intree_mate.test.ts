// KOM-1448 (experiment) AC2: the in-tree mate check's rules (design D1-D7 as
// amended by DESIGN REVISION 1), with a scripted solver (keyed by FEN) and a
// scripted evaluator over real positions. Each search test runs through
// search() and the batched path (searchFast with a shouldStop, batch 1, and
// batch 4 where its assertions do not depend on the batch's order), each
// over a fresh tree and state (R6 (f)).

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { decodeAction } from '../src/actions.ts';
import { ADVANCED_POSITION } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardFromFen, boardToFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { fullKey, placementKey, RepetitionRule, squaresChanged, type RepetitionCounts } from '../src/repetition.ts';
import { RULES_PRESETS, type RulesConfig } from '../src/rules_config.ts';
import { buildSan } from '../src/san.ts';
import {
  compileMateWasm,
  InTreeMateRun,
  provenLostMask,
  tsMateSolver,
  wasmMateSolver,
  type InTreeMateEvent,
  type InTreeMateOptions,
  type MateSolver,
  type MateVerdict,
} from '../src/search/intree_mate.ts';
import { MatchNode } from '../src/search/node.ts';
import {
  inTreeMateRootFlags,
  inTreeMateRootPick,
  search,
  searchFast,
  type MatchResult,
  type SearchConfig,
  type SearchOptions,
} from '../src/search/search.ts';
import { selectAction } from '../src/search/select.ts';
import { MatchGameState, type MatchState, type WdlEval } from '../src/search/state.ts';
import { MatchTree, runGenSync } from '../src/search/tree.ts';
import { MATE_WASM_BASE64 } from '../src/mate/wasm_bytes.ts';

const NUM_ACTIONS = 37341;

const BASE: SearchConfig = {
  num_actions: NUM_ACTIONS,
  playouts: 40,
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

// Copied verbatim from test/fixtures/kom1355_realistic.json.
const S2P30 =
  '|a:n|s4j1c/jw|r:w|1|k:m|1|f:f|2/2|r:i|4d|g:a|/1Nt2d3/5J3/4|W:M|1A2/2N3I2/W|F:S|2|K:S|1N2/A|R:C:G|1F2R2 J1D4T1/n2s1d2 w 3 - 31';
const S6P50 =
  '1wa1cdm|s:s|f/5iwjj/1nr3|r:k|2/2n6/NRt1g2a1/9/1DT3d2/3|F:D|1|A:J|nJ1/R1K1|S:D|2C|F:M| W2N2S1D1/f1d1 w 3 - 41';

// S2P30 facts (each asserted where a test relies on it): 23117 leaves the
// other side 7 legal replies under ligungi, 7 non-exposing ones among 165
// under komugi; under komugi the survey refutes 3998 (a 1-reply loss), and
// after 4028 13101 the mover has 1 non-exposing move (25726) among 209.
const CHECKING = 23117;

type Rules = 'komugi' | 'ligungi' | RulesConfig;

function makeState(fen: string, rules: Rules, occurrences = 1): MatchGameState {
  const full = rules === 'ligungi' || (typeof rules === 'object' && rules.repetitionKey === 'full');
  const game = new Game(boardFromFen(fen), full ? RepetitionRule.FULL : RepetitionRule.PLACEMENT, occurrences, rules);
  return new MatchGameState(game, { minPlacements: 10, isRoot: true });
}

function legalIds(state: MatchState): number[] {
  const mask = state.legalMask();
  const out: number[] = [];
  for (let i = 0; i < mask.length; i++) if (mask[i]) out.push(i);
  return out;
}

function fenAfter(fen: string, rules: Rules, actions: number[]): string {
  const state = makeState(fen, rules);
  for (const a of actions) state.play(a);
  return boardToFen(state.game.board);
}

// A scripted evaluator: +`boost[id]` logits at those ids, flat WDL, and a
// log of the FEN of every state it was asked about.
function scriptedEvaluator(boost: Record<number, number>): { ev: (s: MatchState) => WdlEval; seen: string[] } {
  const logits = new Float32Array(NUM_ACTIONS);
  for (const [id, v] of Object.entries(boost)) logits[Number(id)] = v;
  const wdl = Float64Array.from([1 / 3, 1 / 3, 1 / 3]);
  const seen: string[] = [];
  return {
    ev: (s) => {
      seen.push(boardToFen(s.game.board));
      return { policyLogits: logits, wdl };
    },
    seen,
  };
}

// A scripted solver: the verdict for each FEN in `mates` is MATE, NO_MATE
// elsewhere; every call's FEN is logged.
function scriptedSolver(mates: Iterable<string>): { solver: () => MateSolver; calls: string[] } {
  const set = new Set(mates);
  const calls: string[] = [];
  return {
    solver: () => (board) => {
      const fen = boardToFen(board);
      calls.push(fen);
      const verdict: MateVerdict = set.has(fen) ? 'MATE' : 'NO_MATE';
      return { verdict, nodes: 1, engine: 'scripted' };
    },
    calls,
  };
}

type Body = 'search' | 'batched1' | 'batched4';

interface Run {
  result: MatchResult;
  tree: MatchTree;
  root: MatchNode;
}

function run(
  body: Body,
  state: MatchGameState,
  ev: (s: MatchState) => WdlEval,
  mate: InTreeMateOptions,
  extra: SearchOptions = {},
  config: SearchConfig = BASE,
): Run {
  const tree = new MatchTree(config, ev, (states) => states.map((s) => ev(s)));
  const opts: SearchOptions = { discovery: false, ...extra, inTreeMate: mate };
  const result =
    body === 'search'
      ? search(tree, state, config, opts)
      : searchFast(tree, state, config, { ...opts, shouldStop: () => false }, body === 'batched1' ? 1 : 4);
  const root = tree.root;
  assert.ok(root !== null);
  return { result, tree, root };
}

function mateOpts(solver: () => MateSolver, observe?: (e: InTreeMateEvent) => void): InTreeMateOptions {
  return observe === undefined ? { plies: 5, budget: 500, solver } : { plies: 5, budget: 500, solver, observe };
}

function child(node: MatchNode, action: number): MatchNode {
  const i = node.childIndex(action);
  assert.ok(i !== null, `action ${action} is not legal here`);
  const c = node.children.get(i) as MatchNode | undefined;
  assert.ok(c !== undefined, `action ${action} was never expanded`);
  return c;
}

function wdlAt(node: MatchNode, action: number): number[] {
  const i = node.childIndex(action)!;
  return [node.wdlSum[i * 3]!, node.wdlSum[i * 3 + 1]!, node.wdlSum[i * 3 + 2]!];
}

const ALL_BODIES: Body[] = ['search', 'batched1', 'batched4'];

// D5 (avoidance) + R6 (b), (c): the top-prior root move leads to a position
// the solver proves for the other side. It is created once, terminal-shaped,
// never evaluated, backs up exactly [0, 0, 1] at the root, and is never
// selected again.
test('a proven-lost root edge is visited once, never evaluated, and backs up an exact loss', () => {
  for (const body of ALL_BODIES) {
    const state = makeState(S6P50, 'ligungi');
    const top = legalIds(state)[0]!;
    const provenFen = fenAfter(S6P50, 'ligungi', [top]);
    const { ev, seen } = scriptedEvaluator({ [top]: 10 });
    const { solver, calls } = scriptedSolver([provenFen]);
    const { result, root } = run(body, state, ev, mateOpts(solver));
    const i = root.childIndex(top)!;
    assert.equal(root.visits[i], 1, `${body}: the proven-lost edge was re-selected`);
    const leaf = child(root, top);
    assert.equal(leaf.proven, 1, `${body}: leaf flag`);
    assert.equal(leaf.isTerminal, true);
    assert.equal(leaf.width, 0);
    assert.deepEqual(Array.from(leaf.wdlNet), [1, 0, 0], `${body}: the leaf's own frame`);
    assert.deepEqual(wdlAt(root, top), [0, 0, 1], `${body}: the parent edge`);
    assert.ok(!seen.includes(provenFen), `${body}: the evaluator saw the proven leaf`);
    assert.ok(calls.includes(provenFen));
    assert.notEqual(result.action, top);
    assert.equal(result.inTreeMate!.provenLeaves, 1);
    assert.equal(result.inTreeMate!.rootPW, 1);
    assert.equal(result.playoutsUsed, BASE.playouts, `${body}: a proven playout counts toward sims`);
  }
});

// D5 (exhaustion and the winning edge) + R6 (a), (d): after 23117 the other
// side has 7 replies, each scripted as a mate for the root's mover. The
// root's own FEN is scripted MATE too, and must never reach the solver.
test('exhaustion proves a loss, the root plays the proven win, and revisits back up the exact value', () => {
  const rootFen = S2P30;
  const state0 = makeState(rootFen, 'ligungi');
  state0.play(CHECKING);
  const replies = legalIds(state0);
  assert.equal(replies.length, 7);
  const mates = replies.map((r) => fenAfter(rootFen, 'ligungi', [CHECKING, r]));
  const checkedFen = fenAfter(rootFen, 'ligungi', [CHECKING]);
  for (const body of ALL_BODIES) {
    const { ev, seen } = scriptedEvaluator({ [CHECKING]: 10 });
    const { solver, calls } = scriptedSolver([...mates, rootFen]);
    const { result, root } = run(body, makeState(rootFen, 'ligungi'), ev, mateOpts(solver));
    // (a) the root was evaluated, never checked, and searched.
    assert.equal(seen[0], rootFen, `${body}: the root was not evaluated first`);
    assert.ok(!calls.includes(rootFen), `${body}: the root reached the solver`);
    const visits = root.visits.reduce((a, b) => a + b, 0);
    assert.ok(visits >= BASE.playouts - 1, `${body}: root visits ${visits}`);
    assert.equal(result.action, CHECKING, `${body}: the mating move was not played`);
    // D5: every reply proven, so the reply node is PROVEN_LOSS and the root
    // PROVEN_WIN.
    const c = child(root, CHECKING);
    assert.equal(c.proven, -1, `${body}: exhaustion`);
    assert.equal(root.proven, 1, `${body}: the winning edge`);
    assert.equal(result.inTreeMate!.rootStatus, 'win');
    assert.equal(result.inTreeMate!.rootPlayed, 'win');
    // (d) the reply node was evaluated once (1/3 each) and every other
    // backup through it is exact: W = visits - 1 + 1/3, D = L = 1/3.
    assert.ok(seen.includes(checkedFen));
    const v = root.visits[root.childIndex(CHECKING)!]!;
    assert.ok(v > replies.length + 1, `${body}: too few visits (${v}) to revisit the proven node`);
    const [w, d, l] = wdlAt(root, CHECKING);
    assert.ok(Math.abs(w! - (v - 1 + 1 / 3)) < 1e-9, `${body}: W ${w} after ${v} visits`);
    assert.ok(Math.abs(d! - 1 / 3) < 1e-12, `${body}: D ${d}`);
    assert.ok(Math.abs(l! - 1 / 3) < 1e-12, `${body}: L ${l}`);
  }
});

// R4: under komugi the same reply node has 165 legal replies, 7 of them
// non-exposing. The other 158 are flagged lost when it is created, so 7
// scripted mates prove it within a dozen playouts.
test('komugi: exposing replies are flagged lost, so a few proofs exhaust the node', () => {
  const state0 = makeState(S2P30, 'komugi');
  state0.play(CHECKING);
  const replies = legalIds(state0);
  assert.equal(replies.length, 165);
  const safe: number[] = [];
  for (const r of replies) {
    state0.play(r);
    if (!state0.isTerminal()) {
      // A non-exposing reply leaves the other side unable to take the marshal.
      const b = state0.game.board;
      const fen = boardToFen(b);
      const s = makeState(fen, 'komugi');
      if (!canTake(s)) safe.push(r);
    }
    state0.undo();
  }
  assert.equal(safe.length, 7);
  const mates = safe.map((r) => fenAfter(S2P30, 'komugi', [CHECKING, r]));
  const config = { ...BASE, playouts: 12 };
  for (const body of ALL_BODIES) {
    const { ev } = scriptedEvaluator({ [CHECKING]: 10 });
    const { solver } = scriptedSolver(mates);
    const { result, root } = run(body, makeState(S2P30, 'komugi'), ev, mateOpts(solver), {}, config);
    assert.equal(child(root, CHECKING).proven, -1, `${body}: not exhausted`);
    assert.equal(root.proven, 1);
    assert.equal(result.action, CHECKING);
    assert.equal(result.inTreeMate!.exposingLosses, 1);
    assert.ok(result.inTreeMate!.exposingFlags >= 158);
  }
});

// The side to move can take the other marshal.
function canTake(state: MatchGameState): boolean {
  for (const a of legalIds(state)) {
    state.play(a);
    const over = state.isTerminal();
    state.undo();
    if (over) return true;
  }
  return false;
}

// R6 (e): the skip conditions. Each runs a search whose every check the
// script would prove, and asserts the solver was never asked (or asked only
// where the guard allows).
test('skip: the draft', () => {
  for (const body of ALL_BODIES) {
    const { ev } = scriptedEvaluator({});
    const all = alwaysMate();
    const { result } = run(body, makeState(ADVANCED_POSITION, 'komugi'), ev, mateOpts(all.solver), {}, { ...BASE, playouts: 20 });
    assert.equal(all.calls.length, 0, `${body}: the solver ran in the draft`);
    assert.ok(result.inTreeMate!.skippedDraft > 0);
  }
});

test('skip: the ply-cap guard is turns + plies < cap at the node, turns + 1 < cap for CAPTURE', () => {
  for (const body of ALL_BODIES) {
    const state = makeState(S6P50, 'komugi');
    state.game.turns = 505;
    const top = legalIds(state)[0]!;
    // The event's Game is the live search state: read its turns at once.
    const checks: Array<{ turns: number; captureOnly: boolean }> = [];
    const observe = (e: InTreeMateEvent): void => {
      if (e.kind === 'check') checks.push({ turns: e.game.turns, captureOnly: e.captureOnly });
    };
    const { ev } = scriptedEvaluator({ [top]: 10 });
    const all = scriptedSolver([]);
    const { result } = run(body, state, ev, mateOpts(all.solver, observe), {}, { ...BASE, playouts: 30 });
    const solved = checks.filter((e) => !e.captureOnly);
    assert.ok(solved.some((e) => e.turns === 506), `${body}: no depth-1 node was solved`);
    for (const e of solved) assert.ok(e.turns + 5 < 512, `${body}: solver called at turns ${e.turns}`);
    assert.equal(all.calls.length, solved.length);
    const band = checks.filter((e) => e.captureOnly);
    assert.ok(band.some((e) => e.turns === 507), `${body}: no depth-2 node in the CAPTURE-only band`);
    for (const e of band) assert.ok(e.turns + 1 < 512 && e.turns + 5 >= 512);
    assert.equal(result.inTreeMate!.captureOnly, band.length);
  }
});

test('skip: a scoreTerminal hook', () => {
  for (const body of ALL_BODIES) {
    const state = makeState(S6P50, 'komugi');
    state.game.scoreTerminal = () => null;
    const { ev } = scriptedEvaluator({});
    const all = alwaysMate();
    const { result } = run(body, state, ev, mateOpts(all.solver), {}, { ...BASE, playouts: 20 });
    assert.equal(all.calls.length, 0);
    assert.ok(result.inTreeMate!.skippedHook > 0);
  }
});

test('skip: rules that are not exactly a preset', () => {
  const custom: RulesConfig = { ...RULES_PRESETS.ligungi, plyCap: 512 };
  for (const body of ALL_BODIES) {
    const { ev } = scriptedEvaluator({});
    const all = alwaysMate();
    const { result } = run(body, makeState(S6P50, custom), ev, mateOpts(all.solver), {}, { ...BASE, playouts: 20 });
    assert.equal(all.calls.length, 0);
    assert.ok(result.inTreeMate!.skippedRules > 0);
  }
});

// R2: the root's key already occurred twice, so every MATE verdict below it
// is downgraded and the "proven" child is searched like any other.
test('skip: a repetition count >= 2 downgrades MATE to UNKNOWN', () => {
  for (const body of ALL_BODIES) {
    const state = makeState(S6P50, 'ligungi', 2);
    const top = legalIds(state)[0]!;
    const provenFen = fenAfter(S6P50, 'ligungi', [top]);
    const { ev, seen } = scriptedEvaluator({ [top]: 10 });
    const { solver } = scriptedSolver([provenFen]);
    const { result, root } = run(body, state, ev, mateOpts(solver));
    assert.ok(result.inTreeMate!.downgraded >= 1, `${body}: nothing downgraded`);
    assert.equal(result.inTreeMate!.provenLeaves, 0);
    assert.equal(child(root, top).proven, 0);
    assert.ok(seen.includes(provenFen));
    assert.ok(root.visits[root.childIndex(top)!]! > 1);
  }
});

function alwaysMate(): { solver: () => MateSolver; calls: number[] } {
  const calls: number[] = [];
  return {
    solver: () => () => {
      calls.push(1);
      return { verdict: 'MATE', nodes: 1, engine: 'scripted' };
    },
    calls,
  };
}

// R6 (g) / R3: at 4 playouts the plain choice is 4028 (most visits), proven
// lost on its third visit (13101 leaves the mover one non-exposing move,
// 25726, scripted as a mate for the other side). The best edge that is not
// proven lost is 3998, which the survey refutes. The flags go in front of
// the survey's pick chain, so 3998 is checked and struck; neither is played.
test('a replacement for a proven-lost move goes through the survey', () => {
  const X = 4028;
  const R = 13101;
  const SAFE = 25726;
  const Y = 3998;
  const mateFen = fenAfter(S2P30, 'komugi', [X, R, SAFE]);
  const config = { ...BASE, playouts: 4 };
  for (const body of ['search', 'batched1'] as Body[]) {
    const { ev } = scriptedEvaluator({ [X]: 10, [R]: 10, [Y]: 8 });
    const { solver } = scriptedSolver([mateFen]);
    const { result, root, tree } = run(
      body,
      makeState(S2P30, 'komugi'),
      ev,
      mateOpts(solver),
      { discovery: true, dropMateDefence: false, tacticalTransitionCap: 50 },
      config,
    );
    assert.equal(child(root, X).proven, 1, `${body}: 4028 was not proven lost`);
    assert.equal(root.actions[selectAction(root, config, { bias: tree.bias })], X, `${body}: plain choice`);
    assert.ok(result.tactical!.refuted.includes(Y), `${body}: the survey did not refute 3998`);
    assert.notEqual(result.action, X, `${body}: played the proven-lost move`);
    assert.notEqual(result.action, Y, `${body}: played the refuted replacement`);
    assert.equal(result.inTreeMate!.rootFrom, X);
  }
});

// D5 selection, directly: a node with three edges whose scores favour edge
// 0. Built with the tree's own node class and a run with a never-called
// solver.
function node3(): MatchNode {
  const logits = Float32Array.from([5, 1, 0]);
  return new MatchNode({
    toPlay: 0,
    isTerminal: false,
    actions: Int32Array.from([1, 2, 3]),
    logits,
    wdlNet: Float64Array.from([1 / 3, 1 / 3, 1 / 3]),
    biasKey: 0,
  });
}

function leafChild(toPlay: number, proven: number): MatchNode {
  const n = new MatchNode({
    toPlay,
    isTerminal: true,
    actions: new Int32Array(0),
    logits: new Float32Array(0),
    wdlNet: Float64Array.from([1, 0, 0]),
    biasKey: 0,
  });
  n.proven = proven;
  return n;
}

function bareRun(): InTreeMateRun {
  return new InTreeMateRun({ plies: 5, budget: 1, solver: () => () => assert.fail('solver called') });
}

test('selection takes a winning edge, avoids losing ones, and falls back when every edge loses', () => {
  const config = { ...BASE, playouts: 1 };
  // Edge 2's child (other side to move) is proven lost: a win here.
  {
    const node = node3();
    const r = bareRun();
    const c = leafChild(1, -1);
    node.children.set(2, c);
    r.propagate(node, 2, c);
    assert.equal(node.proven, 1);
    assert.equal(r.select(node, config), 2);
    assert.equal(r.selectVirtual(node, config, new Map([[node, Int32Array.from([1, 0, 0])]])), 2);
  }
  // Edge 0's child is proven won by the other side: never selected.
  {
    const node = node3();
    const r = bareRun();
    const c = leafChild(1, 1);
    node.children.set(0, c);
    r.propagate(node, 0, c);
    assert.equal(node.proven, 0);
    assert.notEqual(r.select(node, config), 0);
    assert.notEqual(r.selectVirtual(node, config, new Map([[node, Int32Array.from([0, 1, 0])]])), 0);
  }
  // Every edge lost: PROVEN_LOSS, and the plain choice.
  {
    const node = node3();
    const r = bareRun();
    for (let i = 0; i < 3; i++) {
      const c = leafChild(1, 1);
      node.children.set(i, c);
      r.propagate(node, i, c);
    }
    assert.equal(node.proven, -1);
    assert.equal(r.select(node, config), 0);
  }
  // A terminal draw (unflagged) blocks the proven loss.
  {
    const node = node3();
    const r = bareRun();
    for (let i = 0; i < 2; i++) {
      const c = leafChild(1, 1);
      node.children.set(i, c);
      r.propagate(node, i, c);
    }
    const draw = leafChild(1, 0);
    node.children.set(2, draw);
    r.propagate(node, 2, draw);
    assert.equal(node.proven, 0);
    assert.equal(r.select(node, config), 2);
  }
});

// D6 / R3 at the root, directly: visits and values set by hand.
function rootWith(visits: number[], wins: number[]): { root: MatchNode; tree: MatchTree } {
  const width = visits.length;
  const root = new MatchNode({
    toPlay: 0,
    isTerminal: false,
    actions: Int32Array.from(visits.map((_, i) => i + 1)),
    logits: new Float32Array(width),
    wdlNet: Float64Array.from([1 / 3, 1 / 3, 1 / 3]),
    biasKey: 0,
    isRoot: true,
  });
  for (let i = 0; i < width; i++) {
    const v = visits[i]!;
    root.visits[i] = v;
    root.weight[i] = v;
    const w = wins[i]!;
    root.wdlSum[i * 3] = w;
    root.wdlSum[i * 3 + 2] = v - w;
    root.moment[i * 6] = w;
    root.moment[i * 6 + 5] = v - w;
  }
  const tree = new MatchTree(BASE, () => assert.fail('evaluated'));
  return { root, tree };
}

function flag(root: MatchNode, run: InTreeMateRun, index: number, rootWins: boolean): void {
  const c = leafChild(1, rootWins ? -1 : 1);
  root.children.set(index, c);
  run.propagate(root, index, c);
}

test('root choice: PL first (LCB best among them), then not PW, else the filters\' choice', () => {
  // Edge 0 is the plain best; edges 1 and 2 are PL, 2 the better of them.
  {
    const { root, tree } = rootWith([40, 20, 30, 10], [30, 10, 20, 5]);
    const r = bareRun();
    flag(root, r, 1, true);
    flag(root, r, 2, true);
    const plain = selectAction(root, BASE, { bias: tree.bias });
    assert.equal(plain, 0);
    const flags = inTreeMateRootFlags(root, r)!;
    assert.equal(inTreeMateRootPick(root, BASE, tree.bias, flags, null, plain), 2);
    // A mask that strikes edge 2 leaves edge 1.
    assert.equal(inTreeMateRootPick(root, BASE, tree.bias, flags, Uint8Array.from([1, 1, 0, 1]), plain), 1);
  }
  // Edge 0 is PW: the best other edge.
  {
    const { root, tree } = rootWith([40, 20, 30, 10], [30, 10, 20, 5]);
    const r = bareRun();
    flag(root, r, 0, false);
    const plain = selectAction(root, BASE, { bias: tree.bias });
    const flags = inTreeMateRootFlags(root, r)!;
    assert.equal(inTreeMateRootPick(root, BASE, tree.bias, flags, null, plain), 2);
    // Every candidate the mask allows is PW: the filters' own choice.
    assert.equal(inTreeMateRootPick(root, BASE, tree.bias, flags, Uint8Array.from([1, 0, 0, 0]), 3), 3);
  }
});

// ---- KOM-1448 implementation review dispositions (R11, R13, R20) -----------

const ALL_REF = 'm8/9/9/9/9/9/5g2g/9/8M -/- w 3 - 60';
// ALL_REF facts under komugi (each asserted where a test relies on it):
// White has 3 legal moves; 6550 and 6551 leave the marshal capturable, and
// after 6550 Black takes it with 5092 (after 6551, with 5093). After 6550,
// Black's move 1 is legal, leaves nothing capturable and ends nothing.
const EXPOSE = 6550;
const EXPOSE2 = 6551;
const TAKE = 5092;
const TAKE2 = 5093;
const QUIET = 1;

// R11 (a): a decisive real terminal is flagged with its own sign. corpus:98
// (the KOM-1355 checking corpus, 1-based line 98) has an immediate win,
// 17268. With discovery off (no rootWin shortcut) and a solver that never
// proves anything, only the real terminal is flagged: the child PROVEN_LOSS
// (its side to move lost), the root PROVEN_WIN, and the root plays it.
const CORPUS = readFileSync(new URL('./fixtures/kom1355_checking_corpus.jsonl', import.meta.url), 'utf8')
  .split('\n')
  .filter((l) => l.trim() !== '')
  .map((l) => (JSON.parse(l) as { fen: string }).fen);
const CORPUS_98 = CORPUS[97]!;
const WIN_98 = 17268;

test('R11 (a): a decisive real terminal is flagged by its sign, so the root plays an immediate win', () => {
  for (const rules of ['komugi', 'ligungi'] as const) {
    const st = makeState(CORPUS_98, rules);
    st.play(WIN_98);
    assert.ok(st.isTerminal() && st.terminalWdl()[2] === 1, `${rules}: 17268 is not an immediate win`);
    for (const body of ['search', 'batched1'] as Body[]) {
      const { ev } = scriptedEvaluator({ [WIN_98]: 10 });
      const { solver } = scriptedSolver([]);
      const { result, root } = run(body, makeState(CORPUS_98, rules), ev, mateOpts(solver));
      const win = child(root, WIN_98);
      assert.equal(win.isTerminal, true);
      assert.equal(win.proven, -1, `${rules} ${body}: the terminal's flag`);
      assert.equal(root.proven, 1, `${rules} ${body}: the root's flag`);
      assert.equal(result.inTreeMate!.rootPL, 1, `${rules} ${body}: rootPL`);
      assert.equal(result.inTreeMate!.rootPW, 0, `${rules} ${body}: rootPW`);
      assert.equal(result.inTreeMate!.terminalFlags >= 1, true);
      assert.equal(result.action, WIN_98, `${rules} ${body}: the win was not played`);
      assert.equal(result.inTreeMate!.rootPlayed, 'win');
    }
  }
});

// R11 (b) + R20: the shipped wasm build exports only the in-tree check, and
// wasmMateSolver decodes its verdict and node count exactly as the TS
// solver answers, over corpus positions that include at least 10 MATEs.
test('R11 (b): the wasm build decodes verdict and nodes as the TS solver answers (>= 10 MATE)', () => {
  const bytes = Buffer.from(MATE_WASM_BASE64, 'base64');
  const module = compileMateWasm(bytes);
  const exports = WebAssembly.Module.exports(module);
  assert.deepEqual(
    exports.filter((e) => e.kind === 'function').map((e) => e.name).sort(),
    ['mate_buf', 'mate_check'],
    'R20: the shipped build exports no function but mate_buf and mate_check',
  );
  assert.ok(exports.some((e) => e.kind === 'memory' && e.name === 'memory'));
  const verdicts: Record<string, number> = {};
  let compared = 0;
  for (const profile of ['komugi', 'ligungi'] as const) {
    const wasm = wasmMateSolver(module);
    const ts = tsMateSolver();
    for (let i = 0; i < CORPUS.length; i += 21) {
      const board = boardFromFen(CORPUS[i]!);
      if (board.draftW || board.draftB) continue;
      const a = wasm(board, RULES_PRESETS[profile], 5, 500, profile);
      const b = ts(board, RULES_PRESETS[profile], 5, 500, profile);
      assert.equal(a.engine, 'wasm', `${profile} corpus:${i + 1}: answered by ${a.engine}`);
      assert.equal(a.verdict, b.verdict, `${profile} corpus:${i + 1}: verdict`);
      assert.equal(a.nodes, b.nodes, `${profile} corpus:${i + 1}: nodes`);
      verdicts[a.verdict] = (verdicts[a.verdict] ?? 0) + 1;
      compared += 1;
    }
  }
  assert.ok(compared >= 150, `only ${compared} positions compared`);
  assert.ok((verdicts.MATE ?? 0) >= 10, `only ${verdicts.MATE ?? 0} MATE verdicts: ${JSON.stringify(verdicts)}`);
  assert.ok((verdicts.NO_MATE ?? 0) >= 10, `only ${verdicts.NO_MATE ?? 0} NO_MATE verdicts`);
});

function allRefFacts(): { third: number } {
  const st = makeState(ALL_REF, 'komugi');
  const legal = legalIds(st);
  assert.equal(legal.length, 3);
  assert.ok(legal.includes(EXPOSE) && legal.includes(EXPOSE2));
  for (const [e, take] of [[EXPOSE, TAKE], [EXPOSE2, TAKE2]] as const) {
    st.play(e);
    assert.ok(!st.isTerminal());
    st.play(take);
    assert.ok(st.isTerminal() && st.terminalWdl()[2] === 1, `${take} does not take the marshal after ${e}`);
    st.undo();
    st.undo();
  }
  st.play(EXPOSE);
  st.play(QUIET);
  assert.ok(!st.isTerminal());
  assert.ok(!canTake(st), 'the quiet reply leaves something capturable');
  st.undo();
  st.undo();
  return { third: legal.find((a) => a !== EXPOSE && a !== EXPOSE2)! };
}

// R11 (c) / R6 (d): a node proven a win by propagation, not by the solver,
// backs up its exact value on every visit from the one that proves it on.
// ALL_REF under komugi: the third root move is scripted proven lost; after
// 6550 and 6551 Black takes the marshal at once (boosted), so each of those
// children becomes PROVEN_WIN through its terminal child. Every root edge
// then loses, the root is PROVEN_LOSS, and its plain selection revisits the
// propagated nodes. Every backup through such an edge is either a network
// evaluation (the flat 1/3 each, before the proof) or the exact [0, 0, 1]
// at the root, so W == D exactly, and at least three of them are exact (the
// proof and two later visits).
test('R11 (c): a node proven a win by propagation backs up its exact value on every later visit', () => {
  const { third } = allRefFacts();
  const provenFen = fenAfter(ALL_REF, 'komugi', [third]);
  for (const body of ALL_BODIES) {
    const { ev } = scriptedEvaluator({ [TAKE]: 10, [TAKE2]: 10 });
    const { solver } = scriptedSolver([provenFen]);
    const { result, root } = run(body, makeState(ALL_REF, 'komugi'), ev, mateOpts(solver));
    assert.equal(root.proven, -1, `${body}: the root is not PROVEN_LOSS`);
    assert.equal(result.inTreeMate!.rootPW, 3);
    for (const e of [EXPOSE, EXPOSE2]) {
      const c = child(root, e);
      assert.equal(c.isTerminal, false, `${body}: ${e}'s child is a leaf`);
      assert.equal(c.proven, 1, `${body}: ${e}'s child is not PROVEN_WIN`);
      const v = root.visits[root.childIndex(e)!]!;
      const [w, d, l] = wdlAt(root, e);
      const evaluated = Math.round(3 * w!);
      assert.ok(evaluated >= 1 && Math.abs(w! - evaluated / 3) < 1e-12, `${body}: ${e}: W ${w}`);
      assert.ok(Math.abs(d! - w!) < 1e-12, `${body}: ${e}: W ${w} != D ${d} after ${v} visits`);
      assert.ok(Math.abs(l! - (v - evaluated + evaluated / 3)) < 1e-9, `${body}: ${e}: L ${l} after ${v} visits`);
      assert.ok(v - evaluated >= 3, `${body}: ${e}: only ${v - evaluated} exact backups`);
    }
    assert.ok(result.inTreeMate!.provenStops > 4, `${body}: provenStops ${result.inTreeMate!.provenStops}`);
  }
});

// R11 (d): the batched path, driven by hand. One descent is held through
// 6550's child C (to C's quiet move) while a second descent takes the
// marshal from C: C becomes PROVEN_WIN, the root's 6550 edge is counted
// losing once, and the held descent's completion through that edge neither
// counts it again nor backs up anything but the exact loss there.
test('R11 (d): a completion through an edge whose child became PROVEN_WIN while in flight counts it once', () => {
  allRefFacts();
  const { ev } = scriptedEvaluator({ [EXPOSE]: 10, [QUIET]: 10, [TAKE]: 8 });
  const { solver } = scriptedSolver([]);
  const state = makeState(ALL_REF, 'komugi');
  const tree = new MatchTree(BASE, ev, (states) => states.map((s) => ev(s)));
  const r = new InTreeMateRun(mateOpts(solver), state.game);
  tree.inTreeMate = r;
  runGenSync(tree.ensureRootGen(state));
  const root = tree.root!;
  const iE = root.childIndex(EXPOSE)!;
  const overlay = new Map<MatchNode, Int32Array>();
  const d0 = tree.beginPlayout(state, overlay);
  assert.equal(d0.kind, 'pending');
  if (d0.kind !== 'pending') return;
  assert.deepEqual(d0.path.map(([n, i]) => n.actions[i]), [EXPOSE]);
  tree.completePlayout(d0, ev(d0.simulation), overlay);
  const c = child(root, EXPOSE);
  const d1 = tree.beginPlayout(state, overlay);
  assert.equal(d1.kind, 'pending', 'the first descent through C was not held');
  if (d1.kind !== 'pending') return;
  assert.deepEqual(d1.path.map(([n, i]) => n.actions[i]), [EXPOSE, QUIET]);
  const d2 = tree.beginPlayout(state, overlay);
  assert.equal(d2.kind, 'terminal', 'the second descent did not take the marshal');
  assert.equal(c.proven, 1, 'C did not become PROVEN_WIN');
  assert.equal(root.visits[iE], 2, 'the second descent did not pass through 6550');
  assert.equal(r.losingEdges(root), 1);
  tree.completePlayout(d1, ev(d1.simulation), overlay);
  assert.equal(overlay.size, 0);
  assert.equal(root.visits[iE], 3);
  assert.equal(r.losingEdges(root), 1, 'the in-flight completion counted the edge again');
  assert.equal(root.proven, 0);
  const [w, d, l] = wdlAt(root, EXPOSE);
  assert.ok(Math.abs(w! - 1 / 3) < 1e-12 && Math.abs(d! - 1 / 3) < 1e-12, `W ${w} D ${d}`);
  assert.ok(Math.abs(l! - (2 + 1 / 3)) < 1e-12, `L ${l}`);
});

// R11 (e): R2 also withholds R4's exposure flags: with the root's key at
// count 3, a child that repeats it would be a fourfold draw, not a loss.
// Without the repetition the same search flags exposing edges.
test('R11 (e): a count-3 key within reach withholds the R4 exposure flags', () => {
  allRefFacts();
  for (const body of ALL_BODIES) {
    for (const occurrences of [3, 1]) {
      const { ev } = scriptedEvaluator({});
      const { solver } = scriptedSolver([]);
      const { result } = run(body, makeState(ALL_REF, 'komugi', occurrences), ev, mateOpts(solver));
      const m = result.inTreeMate!;
      assert.ok(m.checks > 0, `${body}: nothing was checked`);
      if (occurrences === 3) assert.equal(m.exposingFlags, 0, `${body}: exposure flags at a count-3 key`);
      else assert.ok(m.exposingFlags > 0, `${body}: no exposure flags without the repetition`);
      assert.equal(m.rootRepeatedKeys, occurrences >= 2 ? 1 : 0);
      assert.equal(m.r2ActiveAtRoot, occurrences >= 2);
    }
  }
});

// R20: the progress PV's mask (lostMask) drops exactly the edges selection
// avoids: R4-flagged ones and those to a child proven won by the other side.
test('R20: lostMask drops every R4-flagged and proven-lost edge, as selection does', () => {
  allRefFacts();
  let checked = 0;
  for (const body of ALL_BODIES) {
    const { ev } = scriptedEvaluator({});
    const { solver } = scriptedSolver([]);
    const state = makeState(ALL_REF, 'komugi');
    const tree = new MatchTree(BASE, ev, (states) => states.map((s) => ev(s)));
    const opts: SearchOptions = { discovery: false, inTreeMate: mateOpts(solver) };
    if (body === 'search') search(tree, state, BASE, opts);
    else searchFast(tree, state, BASE, { ...opts, shouldStop: () => false }, body === 'batched1' ? 1 : 4);
    const r = tree.inTreeMate!;
    const stack: MatchNode[] = [tree.root!];
    while (stack.length > 0) {
      const n = stack.pop()!;
      for (const c of n.children.values()) stack.push(c as MatchNode);
      if (n.width === 0) continue;
      const mask = r.lostMask(n);
      let lost = 0;
      for (let i = 0; i < n.width; i++) if (r.isExposingEdge(n, i) || r.edgeOutcome(n, i) < 0) lost += 1;
      if (lost === 0 || lost === n.width) {
        assert.equal(mask, null);
        continue;
      }
      checked += 1;
      for (let i = 0; i < n.width; i++) {
        const avoided = r.isExposingEdge(n, i) || r.edgeOutcome(n, i) < 0;
        assert.equal(mask![i], avoided ? 0 : 1, `${body}: edge ${i}`);
      }
    }
  }
  assert.ok(checked >= 3, `only ${checked} nodes had a partial mask`);
});

// R11 (f) / R3: with the drop-mate defence on, the replacement for a move
// the defence strikes never is an edge proven lost. R_MOTIF (drop_mate.test.ts),
// with 3927 boosted and 1321 boosted less (so it is expanded): with nothing
// proven the defence strikes 3927 and plays 1321; here 1321 is scripted
// proven lost, so the defence plays something else.
const R_MOTIF = '7|G:D|M/7|G:D|1/8W/6|d:g|2/9/3F5/9/9/m8 -/d1 w 3 - 40';

test('R11 (f): with the drop-mate defence on, no replacement is proven lost', () => {
  const struck = 3927;
  const replacement = 1321;
  const provenFen = fenAfter(R_MOTIF, 'ligungi', [replacement]);
  const config = { ...BASE, playouts: 100 };
  for (const body of ['search', 'batched1'] as Body[]) {
    const { ev } = scriptedEvaluator({ [struck]: 10, [replacement]: 8 });
    const off = run(body, makeState(R_MOTIF, 'ligungi'), ev, mateOpts(scriptedSolver([]).solver), { discovery: true, dropMateDefence: true }, config);
    assert.equal(off.result.action, replacement, `${body}: with nothing proven the defence plays 1321`);
    assert.deepEqual(off.result.tactical!.dropMateRefuted, [struck]);
    const { solver } = scriptedSolver([provenFen]);
    const { result, root } = run(body, makeState(R_MOTIF, 'ligungi'), ev, mateOpts(solver), { discovery: true, dropMateDefence: true }, config);
    assert.equal(child(root, replacement).proven, 1, `${body}: 1321 was not proven lost`);
    assert.ok(result.tactical!.dropMateRefuted!.includes(struck), `${body}: 3927 was not struck`);
    assert.notEqual(result.action, replacement, `${body}: played the proven-lost replacement`);
    assert.notEqual(result.action, struck, `${body}: played the struck move`);
  }
});

// R13: a count-2 key downgrades a proof only when its placement is within
// 2 x plies squares of the node's. The root S6P50 (ligungi) gets one extra
// key at count 2, `distance` squares from the placement after its first
// legal move, whose position the script proves.
function seededKey(fen: string, distance: number): Uint8Array {
  const key = fullKey(boardFromFen(fen));
  let changed = 0;
  for (let s = 0; s < 81 && changed < distance; s++) {
    if (key[s * 3] !== 0) continue;
    key[s * 3] = 1;
    changed += 1;
  }
  assert.equal(changed, distance);
  return key;
}

test('R13: a count-2 key out of reach keeps the proof; one within 2 x plies squares downgrades it', () => {
  for (const body of ALL_BODIES) {
    for (const distance of [10, 11]) {
      const state = makeState(S6P50, 'ligungi');
      const top = legalIds(state)[0]!;
      const provenFen = fenAfter(S6P50, 'ligungi', [top]);
      const key = seededKey(provenFen, distance);
      assert.equal(squaresChanged(key, fullKey(boardFromFen(provenFen))), distance);
      (state.game as unknown as { counts: RepetitionCounts }).counts.setCount(key, 2);
      const { ev } = scriptedEvaluator({ [top]: 10 });
      const { solver } = scriptedSolver([provenFen]);
      const { result, root } = run(body, state, ev, mateOpts(solver));
      const m = result.inTreeMate!;
      assert.equal(m.rootRepeatedKeys, 1);
      assert.equal(m.r2ActiveAtRoot, true);
      if (distance <= 10) {
        assert.ok(m.downgraded >= 1, `${body} d=${distance}: not downgraded`);
        assert.equal(child(root, top).proven, 0, `${body} d=${distance}: proven`);
      } else {
        assert.equal(m.downgraded, 0, `${body} d=${distance}: downgraded`);
        assert.equal(child(root, top).proven, 1, `${body} d=${distance}: not proven`);
        assert.equal(m.provenLeaves, 1);
      }
    }
  }
});

// R13's premise: one ply changes at most two of the 81 squares (from and to;
// a drop changes one), on corpus positions under both profiles and through a
// seeded draft from the start position.
test('R13: one ply changes at most two squares', () => {
  let plies = 0;
  for (const rules of ['komugi', 'ligungi'] as const) {
    for (let i = 0; i < CORPUS.length; i += 30) {
      const st = makeState(CORPUS[i]!, rules);
      const before = placementKey(st.game.board);
      for (const a of legalIds(st)) {
        st.play(a);
        const n = squaresChanged(before, placementKey(st.game.board));
        assert.ok(n >= 1 && n <= 2, `${rules} corpus:${i + 1} action ${a} changed ${n} squares`);
        st.undo();
        plies += 1;
      }
    }
    const st = makeState(ADVANCED_POSITION, rules);
    for (let k = 0; k < 30 && (st.game.board.draftW || st.game.board.draftB); k++) {
      const before = placementKey(st.game.board);
      const legal = legalIds(st);
      for (const a of legal) {
        st.play(a);
        assert.ok(squaresChanged(before, placementKey(st.game.board)) <= 2);
        st.undo();
        plies += 1;
      }
      st.play(legal[(k * 7919) % legal.length]!);
    }
  }
  assert.ok(plies > 10000, `only ${plies} plies checked`);
});

// R13: the root's repetition stats with no repeated key.
test('R13: no repeated key at the root, R2 inactive', () => {
  const { ev } = scriptedEvaluator({});
  const { result } = run('search', makeState(S6P50, 'ligungi'), ev, mateOpts(scriptedSolver([]).solver));
  assert.equal(result.inTreeMate!.rootRepeatedKeys, 0);
  assert.equal(result.inTreeMate!.r2ActiveAtRoot, false);
});

// R28: R4 needs plies >= 3. Its capture lands on ply turns + 2, which the
// ply-cap guard keeps below the cap only from plies 3 on, so at plies 1 R4
// flags nothing. The R11 (e) search without the repetition: plies 1 checks
// nodes and flags none; plies 3 flags.
test('R28: at plies 1 R4 flags nothing; at plies 3 it flags exposing edges', () => {
  allRefFacts();
  for (const body of ALL_BODIES) {
    for (const plies of [1, 3]) {
      const { ev } = scriptedEvaluator({});
      const { solver } = scriptedSolver([]);
      const { result } = run(body, makeState(ALL_REF, 'komugi'), ev, { plies, budget: 500, solver });
      const m = result.inTreeMate!;
      assert.ok(m.checks > 0, `${body} plies ${plies}: nothing was checked`);
      if (plies === 1) assert.equal(m.exposingFlags, 0, `${body}: exposure flags at plies 1`);
      else assert.ok(m.exposingFlags > 0, `${body}: no exposure flags at plies 3`);
    }
  }
});

// R27 (the re-review's nit E5) / R20: the progress PV walks past exactly the
// edges selection avoids. A WorkerEngine with the check on (every check
// scripted NO_MATE, so R4 flags the exposing edges) searches ALL_REF under
// komugi on the fake evaluator. At every progress event the PV must be the
// walk rebuilt here: at each node, selection's choice among the edges
// neither R4-flagged nor proven lost (read from isExposingEdge and
// edgeOutcome, not lostMask). So no PV edge is R4-exposing or proven lost.
// And on this fixture the walk with the proven-lost mask alone (the PV
// before R20) leaves it at least once -- picks another edge where either
// choice has a child -- so the check can fail.
test('R27: no progress-event PV edge is R4-exposing or proven lost', async () => {
  allRefFacts();
  const leaf = makeFakeMlhEvaluator(NUM_ACTIONS);
  const batch = (states: MatchState[]) => states.map(leaf);
  const failures: string[] = [];
  let events = 0;
  let deep = 0;
  let changed = 0;
  const engine: WorkerEngine = new WorkerEngine({
    inTreeMate: { plies: 5, budget: 500, solver: scriptedSolver([]).solver },
    onProgress: (event) => {
      events += 1;
      const tree = engine.tree!;
      const mate = tree.inTreeMate!;
      const select = (node: MatchNode, allowed: Uint8Array | null) =>
        allowed === null ? selectAction(node, tree.config, { bias: tree.bias }) : selectAction(node, tree.config, { bias: tree.bias, allowed });
      const game = new Game(boardFromFen(ALL_REF), RepetitionRule.PLACEMENT, 1, 'komugi');
      let node = tree.root!;
      const want: string[] = [];
      for (let depth = 0; depth < 8 && node.width > 0; depth++) {
        const mask = new Uint8Array(node.width).fill(1);
        let lost = 0;
        for (let i = 0; i < node.width; i++) {
          if (mate.isExposingEdge(node, i) || mate.edgeOutcome(node, i) < 0) {
            mask[i] = 0;
            lost += 1;
          }
        }
        const partial = lost > 0 && lost < node.width;
        const idx = select(node, partial ? mask : null);
        const before = select(node, provenLostMask(node));
        if (before !== idx && (node.children.has(idx) || node.children.has(before))) changed += 1;
        if (partial && mask[idx] === 0) failures.push(`event ${events} depth ${depth}: an avoided edge chosen`);
        const c = node.children.get(idx) as MatchNode | undefined;
        if (c === undefined) break;
        const action = node.actions[idx]!;
        want.push(buildSan(game.board, decodeAction(game.board, action).struct));
        game.play(action);
        node = c;
      }
      if (want.length >= 3) deep += 1;
      if (JSON.stringify(event.pv) !== JSON.stringify(want)) {
        failures.push(`event ${events}: pv ${JSON.stringify(event.pv)}, want ${JSON.stringify(want)}`);
      }
    },
  });
  engine.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });
  const reply = await engine.handleFast({ id: 'e5', fen: ALL_REF, sims: 64, batch: 1, rules: 'komugi', progressEveryPlayouts: 1 }, batch);
  assert.ok(!('err' in reply), JSON.stringify(reply));
  assert.deepEqual(failures, []);
  assert.equal(events, 64);
  assert.ok(deep >= 1, 'no PV reached depth 3');
  assert.ok(changed >= 1, 'the proven-lost mask alone never left the walk');
});
