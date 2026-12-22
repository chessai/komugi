// KOM-1377 (KOM-1355 Unit 7c; docs/design/kom1355-drop-mate-defence.md
// sections 3 and 9, S8/S12/U8; review 5's W11): the A4 cost readout of the
// drop-mate defence on the six realistic roots (section 1's cost suite,
// bench/kom1355_cost_suite.json, a byte copy of
// test/fixtures/kom1355_realistic.json).
//
//   node bench/drop_mate.ts bench/kom1355_cost_suite.json
//
// prints exactly two lines and exits 0 whenever it completes:
//   A4-move: PASS|MISS max_ms=<x>   max over the six roots' Casual moves of
//                                    phases.dropMateMs x 2.0, vs 20 ms
//   A4-check: PASS|MISS p95_ms=<y>  p95 over the 1,317 children of one
//                                    verifyOpponentMate(child, rules, 500,
//                                    { withLine: false }) x 2.0, vs 20 ms
// A MISS is a readout for section 11's budget question, never a failure.
// Anything that would make the readout meaningless (a suite that is not six
// roots with 1,317 children, a Casual level that is not 100 playouts, a
// candidate budget that is not 500, a move whose check did not run) throws
// instead, so the run does not complete.
//
// Timing: performance.now() throughout (search.ts's own phase clock is
// handed it). Every quantity is the minimum of REPEATS timed runs after one
// untimed warm-up pass over the whole population (tsume.test.ts's
// per_check_p95 discipline), so the s5p50 subset here reads the same
// estimator as that test.

import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

import { applyMove } from '../src/apply.ts';
import type { Board } from '../src/board.ts';
import { ACTION_SIZE } from '../src/constants.ts';
import { fakeLogits, fakeWdl } from '../src/fake_evaluator.ts';
import { boardFromFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { LEVELS } from '../src/levels.ts';
import { generateRecords } from '../src/movegen.ts';
import { RepetitionRule } from '../src/repetition.ts';
import { DROP_MATE_CANDIDATE_NODE_BUDGET, search, type SearchConfig } from '../src/search/search.ts';
import { MatchGameState, type WdlEval } from '../src/search/state.ts';
import { MatchTree } from '../src/search/tree.ts';
import { verifyOpponentMate, type Verdict } from '../src/tsume.ts';

// The profile the six roots were generated and counted under (section 1:
// gen_positions.py's RulesProfile.LIGUNGI; the TS benches ran under
// toRulesConfig('ligungi')). 1,317 is the 'ligungi' child count; 'komugi'
// gives 1,333.
export const RULES = 'ligungi';
export const EXPECTED_ROOTS = 6;
export const EXPECTED_CHILDREN = 1317;
// Section 3: desktop single-thread time x 2.0 = assumed laptop-tier time.
export const LAPTOP_FACTOR = 2.0;
export const TARGET_MS = 20;
// The Casual level's playouts (levels.ts), pre-registered as 100.
export const CASUAL_PLAYOUTS = 100;
// The candidate node budget, pre-registered as 500 (section 3's constants
// table); the check itself passes the production constant (W11).
export const CHECK_BUDGET = 500;
export const REPEATS = 3;
// The draft minimum the product identity uses (PRODUCTION_IDENTITY.draftmin,
// drop_mate.test.ts's makeState).
const DRAFT_MIN = 10;

// engine.ts's BASE_MATCH_CONFIG (not exported) at the Casual playouts,
// duplicated as drop_mate.test.ts's CONFIG and bench/fast.ts already do.
const CASUAL_CONFIG: SearchConfig = {
  num_actions: ACTION_SIZE,
  playouts: CASUAL_PLAYOUTS,
  contempt: 0.0,
  dynamic_cpuct: true,
  c_puct: 1.0,
  c_explore: 1.0,
  c_log: 0.45,
  c_base: 500.0,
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

export type Suite = Record<string, string>;

export function loadSuite(path: string): Suite {
  const raw: unknown = JSON.parse(readFileSync(path, 'utf8'));
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new Error(`${path}: expected a JSON object mapping root name to FEN`);
  }
  const suite: Suite = {};
  for (const [name, fen] of Object.entries(raw)) {
    if (typeof fen !== 'string') throw new Error(`${path}: root ${name} is not a FEN string`);
    suite[name] = fen;
  }
  if (Object.keys(suite).length !== EXPECTED_ROOTS) {
    throw new Error(`${path}: expected ${EXPECTED_ROOTS} roots, got ${Object.keys(suite).length}`);
  }
  return suite;
}

// The fixed-h=0 fake evaluator: the deterministic fake's outputs for hash 0,
// returned for every state (drop_mate.test.ts's a2_non_interference at h = 0).
function h0Evaluator(): () => WdlEval {
  const ev: WdlEval = { policyLogits: fakeLogits(0, ACTION_SIZE), wdl: fakeWdl(0) };
  return () => ev;
}

function rootState(fen: string): MatchGameState {
  return new MatchGameState(new Game(boardFromFen(fen), RepetitionRule.FULL, 1, RULES), {
    minPlacements: DRAFT_MIN,
    isRoot: true,
  });
}

export type MoveSample = { name: string; action: number; dropMateMs: number[] };

// One Casual move at `fen`, check on, on a fresh tree and state: the
// action played and phases.dropMateMs (D4 + the selection loop). The check
// runs at the 3-ply depth this readout was registered for (KOM-1413: the
// engine's default is now 5), so the A4-move line stays comparable.
function casualMove(fen: string): { action: number; dropMateMs: number } {
  const ev = h0Evaluator();
  const tree = new MatchTree(CASUAL_CONFIG, ev, (states) => states.map(() => ev()));
  const result = search(tree, rootState(fen), CASUAL_CONFIG, {
    discovery: true,
    dropMateDefence: true,
    dropMateDepth: 3,
    clock: () => performance.now(),
  });
  const ms = result.phases?.dropMateMs;
  if (ms === undefined || result.tactical === null || result.tactical.dropMateSkipped !== null) {
    throw new Error('the drop-mate check did not run on this move');
  }
  return { action: result.action, dropMateMs: ms };
}

// The readout is only ever against the pre-registered level and budget.
function refuseUnregistered(): void {
  if (LEVELS.casual.playouts !== CASUAL_PLAYOUTS) {
    throw new Error(`LEVELS.casual.playouts is ${LEVELS.casual.playouts}, not the pre-registered ${CASUAL_PLAYOUTS}`);
  }
  if (DROP_MATE_CANDIDATE_NODE_BUDGET !== CHECK_BUDGET) {
    throw new Error(
      `DROP_MATE_CANDIDATE_NODE_BUDGET is ${DROP_MATE_CANDIDATE_NODE_BUDGET}, not the pre-registered ${CHECK_BUDGET}`,
    );
  }
}

export function measureMoves(suite: Suite): MoveSample[] {
  refuseUnregistered();
  for (const fen of Object.values(suite)) casualMove(fen);
  const out: MoveSample[] = [];
  for (const [name, fen] of Object.entries(suite)) {
    const sample: MoveSample = { name, action: -1, dropMateMs: [] };
    for (let k = 0; k < REPEATS; k++) {
      const move = casualMove(fen);
      sample.action = move.action;
      sample.dropMateMs.push(move.dropMateMs);
    }
    out.push(sample);
  }
  return out;
}

export type CheckSample = { root: string; verdict: Verdict; nodes: number; ms: number[] };

// Every 'ligungi' child of every root, built as per_check_p95 builds
// s5p50's (copy + applyMove per generated record).
export function suiteChildren(suite: Suite): Array<{ root: string; child: Board }> {
  const out: Array<{ root: string; child: Board }> = [];
  for (const [name, fen] of Object.entries(suite)) {
    const root = boardFromFen(fen);
    for (const rec of generateRecords(root, RULES)) {
      const child = root.copy();
      applyMove(child, rec.struct);
      out.push({ root: name, child });
    }
  }
  if (out.length !== EXPECTED_CHILDREN) {
    throw new Error(`expected ${EXPECTED_CHILDREN} children, got ${out.length}`);
  }
  return out;
}

export function measureChecks(suite: Suite): CheckSample[] {
  refuseUnregistered();
  const children = suiteChildren(suite);
  for (const { child } of children) {
    verifyOpponentMate(child, RULES, DROP_MATE_CANDIDATE_NODE_BUDGET, { withLine: false });
  }
  const out: CheckSample[] = [];
  for (const { root, child } of children) {
    const sample: CheckSample = { root, verdict: 'UNKNOWN', nodes: 0, ms: [] };
    for (let k = 0; k < REPEATS; k++) {
      const t0 = performance.now();
      const result = verifyOpponentMate(child, RULES, DROP_MATE_CANDIDATE_NODE_BUDGET, { withLine: false });
      sample.ms.push(performance.now() - t0);
      sample.verdict = result.verdict;
      sample.nodes = result.nodes;
    }
    out.push(sample);
  }
  return out;
}

// Nearest-rank p95 (tsume.test.ts's per_check_p95 and Unit 3's
// test_s5p50_per_check_p95): sorted[ceil(0.95 n) - 1], an observed value.
export function p95(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.ceil(0.95 * sorted.length) - 1]!;
}

function verdictLine(label: string, key: string, value: number): string {
  return `${label}: ${value <= TARGET_MS ? 'PASS' : 'MISS'} ${key}=${value.toFixed(2)}`;
}

function main(): void {
  const path = process.argv[2];
  if (path === undefined) throw new Error('usage: node bench/drop_mate.ts <cost suite json>');
  const suite = loadSuite(path);
  const moves = measureMoves(suite);
  const moveMs = Math.max(...moves.map((m) => Math.min(...m.dropMateMs))) * LAPTOP_FACTOR;
  const checks = measureChecks(suite);
  const checkMs = p95(checks.map((c) => Math.min(...c.ms))) * LAPTOP_FACTOR;
  console.log(verdictLine('A4-move', 'max_ms', moveMs));
  console.log(verdictLine('A4-check', 'p95_ms', checkMs));
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
