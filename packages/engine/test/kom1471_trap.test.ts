// KOM-1471: what wasmMateSolver does when its wasm build traps, in a call or
// as it starts, for both values of `onTrap`; and the values the in-tree mate
// check's shared declarations start with. The two modules are hand-written:
// each has the solver's exports (mate_buf, mate_check, memory) and traps
// where its name says.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { ACTION_SIZE } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardFromFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { RepetitionRule } from '../src/repetition.ts';
import { RULES_PRESETS } from '../src/rules_config.ts';
import {
  IN_TREE_MATE_BUDGET,
  IN_TREE_MATE_PLIES,
  InTreeMateRun,
  tsMateSolver,
  wasmMateSolver,
  type MateCheckResult,
  type MateSolver,
} from '../src/search/intree_mate.ts';
import type { MatchState } from '../src/search/state.ts';

// mate_buf returns 1024; mate_check is `unreachable`: every call traps.
const TRAP_WASM_HEX =
  '0061736d01000000010e0260017f017f60047f7f7f7f017f03030200010503010001072203086d6174655f62756600000a6d6174655f636865636b0001066d656d6f727902000a0b0205004180080b0300000b';
// The same, with an `unreachable` start function: it cannot be instantiated.
const TRAP_START_WASM_HEX =
  '0061736d0100000001110360017f017f60047f7f7f7f017f6000000304030001020503010001072203086d6174655f62756600000a6d6174655f636865636b0001066d656d6f727902000801020a0f0305004180080b0300000b0300000b';

const TRAP = new WebAssembly.Module(Buffer.from(TRAP_WASM_HEX, 'hex'));
const TRAP_START = new WebAssembly.Module(Buffer.from(TRAP_START_WASM_HEX, 'hex'));

// Line 1 of the KOM-1355 checking corpus (synthetic positions).
const LINE_1 = (
  JSON.parse(readFileSync(new URL('./fixtures/kom1355_checking_corpus.jsonl', import.meta.url), 'utf8').split('\n')[0]!) as {
    fen: string;
  }
).fen;

const FIRST_ERROR: MateCheckResult = { verdict: 'ERROR', nodes: 0, engine: 'wasm', wasmFailure: true };
const LATER_ERROR: MateCheckResult = { verdict: 'ERROR', nodes: 0, engine: 'wasm' };

function solveLine1(solver: MateSolver): MateCheckResult {
  return solver(boardFromFen(LINE_1), RULES_PRESETS.komugi, 5, 500, 'komugi');
}

test('the tested settings: 5 plies, 500 nodes', () => {
  assert.equal(IN_TREE_MATE_PLIES, 5);
  assert.equal(IN_TREE_MATE_BUDGET, 500);
});

test("onTrap 'error': the first trap is reported once, every later call is a plain ERROR", () => {
  const solver = wasmMateSolver(TRAP, 'error');
  assert.deepEqual(solveLine1(solver), FIRST_ERROR);
  assert.deepEqual(solveLine1(solver), LATER_ERROR);
  assert.deepEqual(solveLine1(solver), LATER_ERROR);
  // The state is the instance's: a new one tries, and reports, again.
  assert.deepEqual(solveLine1(wasmMateSolver(TRAP, 'error')), FIRST_ERROR);
});

test("onTrap 'error': after a trap the module is not called again", () => {
  const Real = WebAssembly.Instance;
  let calls = 0;
  class Counting {
    readonly exports: WebAssembly.Exports;
    constructor(module: WebAssembly.Module, imports?: WebAssembly.Imports) {
      const real = new Real(module, imports).exports;
      const counted = (name: string) => (...args: unknown[]): unknown => {
        calls += 1;
        return (real[name] as (...a: unknown[]) => unknown)(...args);
      };
      this.exports = { memory: real.memory!, mate_buf: counted('mate_buf'), mate_check: counted('mate_check') };
    }
  }
  let solver: MateSolver;
  try {
    WebAssembly.Instance = Counting as unknown as typeof WebAssembly.Instance;
    solver = wasmMateSolver(TRAP, 'error');
  } finally {
    WebAssembly.Instance = Real;
  }
  assert.deepEqual(solveLine1(solver), FIRST_ERROR);
  assert.equal(calls, 2, 'the first call makes one mate_buf and one mate_check call');
  assert.deepEqual(solveLine1(solver), LATER_ERROR);
  assert.deepEqual(solveLine1(solver), LATER_ERROR);
  assert.equal(calls, 2, 'a later call reached the module');
});

test("the default is 'ts': the TS solver answers the call that trapped and every later one", () => {
  const ts = solveLine1(tsMateSolver());
  // Not what an ERROR answer looks like, so the comparison can fail.
  assert.equal(ts.verdict, 'NO_MATE');
  assert.ok(ts.nodes > 0);
  for (const solver of [wasmMateSolver(TRAP), wasmMateSolver(TRAP, 'ts')]) {
    assert.deepEqual(solveLine1(solver), { verdict: ts.verdict, nodes: ts.nodes, engine: 'ts', wasmFailure: true });
    assert.deepEqual(solveLine1(solver), { verdict: ts.verdict, nodes: ts.nodes, engine: 'ts' });
  }
});

test("a build that cannot start: 'error' reports it as the first trap, 'ts' throws", () => {
  const solver = wasmMateSolver(TRAP_START, 'error');
  assert.deepEqual(solveLine1(solver), FIRST_ERROR);
  assert.deepEqual(solveLine1(solver), LATER_ERROR);
  assert.throws(() => wasmMateSolver(TRAP_START), WebAssembly.RuntimeError);
  assert.throws(() => wasmMateSolver(TRAP_START, 'ts'), WebAssembly.RuntimeError);
});

test("a check-on search whose build traps, or cannot start, still plays a legal move ('error')", async () => {
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const batch = (states: MatchState[]) => states.map(leaf);
  const legal = new Game(boardFromFen(LINE_1), RepetitionRule.PLACEMENT, 1, 'komugi').validMoves();
  for (const [name, module] of [['traps in a call', TRAP], ['cannot start', TRAP_START]] as const) {
    const engine = new WorkerEngine({ inTreeMate: { plies: 5, budget: 500, solver: () => wasmMateSolver(module, 'error') } });
    engine.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });
    const reply = await engine.handleFast({ id: 1, fen: LINE_1, sims: 50, batch: 8, rules: 'komugi' }, batch);
    if ('err' in reply) assert.fail(`${name}: ${reply.err}`);
    assert.equal(legal[reply.action], 1, `${name}: ${reply.action} is not legal`);
    const mate = reply.stats.inTreeMate!;
    assert.equal(mate.wasmFailures, 1, `${name}: wasmFailures`);
    // The solver was asked again after the failure, and no answer was the
    // TS solver's or a proof.
    assert.ok(mate.checks > 1, `${name}: ${mate.checks} checks`);
    assert.equal(mate.errors, mate.checks, `${name}: errors`);
    assert.equal(mate.tsCalls, 0, `${name}: tsCalls`);
    assert.equal(mate.provenLeaves, 0, `${name}: provenLeaves`);
  }
});

test("a fresh run's stats carry the root tier's six defaults", () => {
  const run = new InTreeMateRun({ plies: IN_TREE_MATE_PLIES, budget: IN_TREE_MATE_BUDGET, solver: tsMateSolver });
  for (const stats of [run.stats, run.finish(null)]) {
    const tier = Object.fromEntries(Object.entries(stats).filter(([key]) => key.startsWith('rootTier')));
    assert.deepEqual(tier, {
      rootTier: 'off',
      rootTierSkip: null,
      rootTierNodes: 0,
      rootTierPlies: null,
      rootTierAction: null,
      rootTierMs: 0,
    });
  }
});
