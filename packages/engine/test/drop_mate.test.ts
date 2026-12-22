// KOM-1355 (Unit 7a-i): the drop-mate defence wired into both search
// bodies. Twins of Unit 3's kernel literals (tickets/KOM-1375.md's
// "Literal fixtures" section), each run through search() and through
// searchFast(..., 1) with a fresh state and tree per run (D8).

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { ADVANCED_POSITION } from '../src/constants.ts';
import { fakeLogits, fakeWdl } from '../src/fake_evaluator.ts';
import { boardFromFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { RepetitionRule } from '../src/repetition.ts';
import type { MatchNode } from '../src/search/node.ts';
import { selectAction } from '../src/search/select.ts';
import {
  dropMateSelect,
  search,
  searchFast,
  type DropMateVerify,
  type MatchResult,
  type MatchTactical,
  type SearchConfig,
  type SearchOptions,
} from '../src/search/search.ts';
import { MatchGameState, type WdlEval } from '../src/search/state.ts';
import { MatchTree } from '../src/search/tree.ts';
import {
  dropMateVerdict,
  DROP_MATE_CANDIDATE_NODE_BUDGET,
  DROP_MATE_MOVE_NODE_BUDGET,
  DROP_MATE_OWN_NODE_BUDGET,
} from '../src/search/search.ts';
import { boardToFen } from '../src/fen.ts';
import { ownMateWitness } from '../src/tsume.ts';

const NUM_ACTIONS = 37341;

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

const R_MOTIF = '7|G:D|M/7|G:D|1/8W/6|d:g|2/9/3F5/9/9/m8 -/d1 w 3 - 40';
const R_MOTIF_ROT = '8M/9/9/5f3/9/2|D:G|6/w8/1|g:d|7/m|g:d|7 D1/- b 3 - 40';
const F_MOTIF = '7|G:D|M/7|G:D|1/8W/6|d:g|2/9/9/9/9/m8 -/d1 b 3 - 40';
const ALL_REF = 'm8/9/9/9/9/9/5g2g/9/8M -/- w 3 - 60';

// The six A2 roots, copied verbatim from test/fixtures/kom1355_realistic.json.
const A2_ROOTS: Record<string, string> = {
  s2p30:
    '|a:n|s4j1c/jw|r:w|1|k:m|1|f:f|2/2|r:i|4d|g:a|/1Nt2d3/5J3/4|W:M|1A2/2N3I2/W|F:S|2|K:S|1N2/A|R:C:G|1F2R2 J1D4T1/n2s1d2 w 3 - 31',
  s3p30:
    '1|w:f|2dm2|a:r|/|s:f|4nr2/j|g:w|1s3|c:d||a:t|/3k5/1j3A3/5WiK1/1|D:N|1G1|F:S|N1|D:I|/T1|N:J|R3S1/MR2F2|C:W|1 J1D2A1/n2d2 w 3 - 32',
  s5p30:
    '1m1|s:g:j|4j/1|i:s:d|4rc1/2w1kw3/3n1t1a1/3r5/5N3/3|I:n|4|N:M|/2S3|A:A:R|1|C:W|/|W:R|1SDGF1|F:D|1 J2N1D2K1T1/n1f2d3a1 w 3 - 32',
  s5p50:
    '1md|s:g|3nj/1|i:s:d|4rc1/2|w:j|1kw3/3n3M1/3rt3J/1Sfd1N3/3|I:n|4N/2S2NA1|C:W|/W1R|D:G|1F|R:A||F:D|1 J1D2K1T1/f1d1a1 w 3 - 42',
  s6p30:
    '1w1i|c:g|d1|s:s|f/4dmwjj/2r3|r:k|2/2n6/4A2a1/1Rt6/|G:R|DTD3n1/3F1A1J1/2K1|S:D|1JC|F:M| W2N3S1D1/n1f1d2a1 w 3 - 31',
  s6p50:
    '1wa1cdm|s:s|f/5iwjj/1nr3|r:k|2/2n6/NRt1g2a1/9/1DT3d2/3|F:D|1|A:J|nJ1/R1K1|S:D|2C|F:M| W2N2S1D1/f1d1 w 3 - 41',
};

function makeState(fen: string, rules: 'ligungi' | 'komugi'): MatchGameState {
  return new MatchGameState(new Game(boardFromFen(fen), RepetitionRule.FULL, 1, rules), {
    minPlacements: 10,
    isRoot: true,
  });
}

// boost(...ids): a Float32Array(37341) of zeros with +10 at `ids`, and
// wdl [1/3, 1/3, 1/3] -- a flat evaluator that ignores the state it is
// handed (the literal fixtures section's own recipe).
function boost(...ids: number[]): () => WdlEval {
  const logits = new Float32Array(NUM_ACTIONS);
  for (const id of ids) logits[id] = 10;
  const wdl = Float64Array.from([1 / 3, 1 / 3, 1 / 3]);
  return () => ({ policyLogits: logits, wdl });
}

function makeTree(ev: () => WdlEval): MatchTree {
  return new MatchTree(CONFIG, ev, (states) => states.map(() => ev()));
}

// A clock that advances by exactly 1 per reading (phases.test.ts's own
// counterClock), needed only by the tests that read phases.dropMateMs.
function counterClock(): () => number {
  let t = 0;
  return () => ++t;
}

function tactical(r: MatchResult): MatchTactical {
  assert.ok(r.tactical !== null, 'tactical must be present');
  return r.tactical!;
}

// D8: every named test but the two loop tests and discovery_off_never_checks
// asserts through both search() and searchFast(..., 1), each over its own
// fresh state and tree.
function forBothBodies(
  makeS: () => MatchGameState,
  opts: SearchOptions,
  ev: () => WdlEval,
  check: (r: MatchResult, label: string) => void,
): void {
  check(search(makeTree(ev), makeS(), CONFIG, opts), 'search');
  check(searchFast(makeTree(ev), makeS(), CONFIG, { ...opts, shouldStop: () => false }, 1), 'searchFast');
}

test('r_motif_baseline_and_defended', () => {
  const makeS = () => makeState(R_MOTIF, 'ligungi');
  const ev = boost(3927);
  forBothBodies(makeS, { discovery: true }, ev, (r, label) => {
    assert.equal(r.action, 3927, `${label}: off action`);
    assert.deepEqual(tactical(r).refuted, [2123, 2141], `${label}: off refuted`);
    assert.ok(!('dropMateRefuted' in tactical(r)), `${label}: off has no dropMateRefuted key`);
  });
  forBothBodies(makeS, { discovery: true, dropMateDefence: true }, ev, (r, label) => {
    const t = tactical(r);
    assert.equal(r.action, 1321, `${label}: on action`);
    assert.deepEqual(t.refuted, [2123, 2141], `${label}: on refuted`);
    assert.deepEqual(t.dropMateRefuted, [3927], `${label}: on dropMateRefuted`);
    assert.equal(t.dropMateWitness, null, `${label}: on dropMateWitness`);
    assert.equal(t.dropMateSkipped, null, `${label}: on dropMateSkipped`);
  });
});

test('r_motif_rot_multi_refutation', () => {
  const makeS = () => makeState(R_MOTIF_ROT, 'ligungi');
  const ev = boost(2633);
  forBothBodies(makeS, { discovery: true }, ev, (r, label) => {
    assert.equal(r.action, 2633, `${label}: off action`);
    assert.deepEqual(tactical(r).refuted, [4419, 4437], `${label}: off refuted`);
  });
  forBothBodies(makeS, { discovery: true, dropMateDefence: true }, ev, (r, label) => {
    assert.equal(r.action, 5230, `${label}: on action`);
    assert.deepEqual(tactical(r).dropMateRefuted, [2614, 2616, 2623, 2625, 2633], `${label}: on dropMateRefuted`);
  });
});

test('own_mate_in_three_played_before_playouts', () => {
  const makeS = () => makeState(F_MOTIF, 'ligungi');
  const ev = boost();
  forBothBodies(makeS, { discovery: true }, ev, (r, label) => {
    assert.equal(r.action, 2679, `${label}: off action`);
    assert.equal(r.playoutsUsed, 100, `${label}: off playoutsUsed`);
  });
  forBothBodies(makeS, { discovery: true, dropMateDefence: true }, ev, (r, label) => {
    const t = tactical(r);
    assert.equal(r.action, 34280, `${label}: on action`);
    assert.equal(r.playoutsUsed, 0, `${label}: on playoutsUsed`);
    assert.equal(t.dropMateWitness, 34280, `${label}: on dropMateWitness`);
    assert.deepEqual(t.dropMateRefuted, [], `${label}: on dropMateRefuted`);
  });
});

// At the 0.3.0 depth (3 plies). KOM-1413: at depth 5, s5p50 h=0's 2779 is
// struck (mated in 5); drop_mate_depth5.test.ts pins that root at depth 5
// (a1_roots) and the others (a3_depth5_non_interference).
test('a2_non_interference', () => {
  const BY_H: Record<number, Record<string, number>> = {
    0: { s2p30: 3353, s3p30: 4494, s5p30: 4109, s5p50: 2779, s6p30: 3262, s6p50: 2961 },
    1: { s2p30: 3352, s3p30: 4500, s5p30: 5083, s5p50: 3599, s6p30: 3263, s6p50: 3016 },
  };
  for (const h of [0, 1]) {
    const expected = BY_H[h]!;
    const ev = (): WdlEval => ({ policyLogits: fakeLogits(h, NUM_ACTIONS), wdl: fakeWdl(h) });
    for (const [posLabel, fen] of Object.entries(A2_ROOTS)) {
      const makeS = () => makeState(fen, 'ligungi');
      const action = expected[posLabel]!;
      forBothBodies(makeS, { discovery: true }, ev, (r, label) => {
        assert.equal(r.action, action, `${label}: h=${h} ${posLabel} off action`);
      });
      forBothBodies(makeS, { discovery: true, dropMateDefence: true, dropMateDepth: 3 }, ev, (r, label) => {
        const t = tactical(r);
        assert.equal(r.action, action, `${label}: h=${h} ${posLabel} on action`);
        assert.deepEqual(t.dropMateRefuted, [], `${label}: h=${h} ${posLabel} dropMateRefuted`);
        assert.equal(t.dropMateWitness, null, `${label}: h=${h} ${posLabel} dropMateWitness`);
      });
    }
  }
});

test('legacy_self_exposure_refuted', () => {
  const makeS = () => makeState(R_MOTIF, 'komugi');
  const ev = boost(665);
  forBothBodies(makeS, { discovery: true, tacticalTransitionCap: 1 }, ev, (r, label) => {
    assert.equal(r.action, 665, `${label}: off action`);
  });
  forBothBodies(makeS, { discovery: true, dropMateDefence: true, tacticalTransitionCap: 1 }, ev, (r, label) => {
    const t = tactical(r);
    assert.equal(r.action, 1321, `${label}: on action`);
    assert.deepEqual(t.dropMateRefuted, [665], `${label}: on dropMateRefuted`);
    assert.equal(t.truncated, true, `${label}: on truncated`);
  });
});

test('legacy_motif_defended', () => {
  const makeS = () => makeState(R_MOTIF, 'komugi');
  const ev = boost(3927);
  forBothBodies(makeS, { discovery: true }, ev, (r, label) => {
    assert.equal(r.action, 3927, `${label}: off action`);
    assert.deepEqual(tactical(r).refuted, [665, 2123, 2141], `${label}: off refuted`);
  });
  forBothBodies(makeS, { discovery: true, dropMateDefence: true }, ev, (r, label) => {
    const t = tactical(r);
    assert.equal(r.action, 1321, `${label}: on action`);
    assert.deepEqual(t.dropMateRefuted, [3927], `${label}: on dropMateRefuted`);
  });
});

test('draft_skips_check', () => {
  const makeS = () => makeState(ADVANCED_POSITION, 'ligungi');
  const ev = boost();
  forBothBodies(makeS, { discovery: true, dropMateDefence: true, clock: counterClock() }, ev, (r, label) => {
    const t = tactical(r);
    assert.equal(r.action, 32859, `${label}: action`);
    assert.deepEqual(t.dropMateRefuted, [], `${label}: dropMateRefuted`);
    assert.equal(t.dropMateWitness, null, `${label}: dropMateWitness`);
    assert.equal(t.dropMateSkipped, 'draft', `${label}: dropMateSkipped`);
    assert.equal(t.skippedReason, 'draft', `${label}: skippedReason`);
    assert.equal(r.phases!.dropMateMs, 0, `${label}: dropMateMs`);
  });
});

test('all_refuted_no_raise', () => {
  const makeS = () => makeState(ALL_REF, 'komugi');
  const ev = boost();
  forBothBodies(makeS, { discovery: true, dropMateDefence: true }, ev, (r, label) => {
    const t = tactical(r);
    assert.equal(r.action, 6550, `${label}: action`);
    assert.deepEqual(t.refuted, [6550, 6551, 6559], `${label}: refuted`);
    assert.deepEqual(t.dropMateRefuted, [6550, 6551, 6559], `${label}: dropMateRefuted`);
  });
});

test('hook_skips_check', () => {
  const makeS = () => {
    const state = makeState(R_MOTIF, 'ligungi');
    state.game.scoreTerminal = () => null;
    return state;
  };
  const ev = boost(3927);
  forBothBodies(makeS, { discovery: true, dropMateDefence: true, clock: counterClock() }, ev, (r, label) => {
    const t = tactical(r);
    assert.equal(r.action, 3927, `${label}: action`);
    assert.equal(t.dropMateSkipped, 'hook', `${label}: dropMateSkipped`);
    assert.deepEqual(t.dropMateRefuted, [], `${label}: dropMateRefuted`);
    assert.equal(t.dropMateWitness, null, `${label}: dropMateWitness`);
    assert.equal(r.phases!.dropMateMs, 0, `${label}: dropMateMs`);
  });
});

test('discovery_off_never_checks', () => {
  const state = makeState(R_MOTIF, 'ligungi');
  const ev = boost(3927);
  const r = search(makeTree(ev), state, CONFIG, { discovery: false, dropMateDefence: true, clock: counterClock() });
  assert.equal(r.tactical, null, 'tactical stays null with discovery off');
  assert.equal(r.action, 3927, 'action');
  assert.ok(r.phases !== null, 'phases present (clock given)');
  assert.ok(!('dropMateMs' in r.phases!), 'no dropMateMs key');
});

test('off_reply_shape_unchanged', () => {
  const LEGACY_KEYS = [
    'providerId',
    'rootWitness',
    'refuted',
    'overridden',
    'providerCalls',
    'candidateTransitions',
    'skippedReason',
    'truncated',
  ];
  const ON_KEYS = [...LEGACY_KEYS, 'dropMateRefuted', 'dropMateWitness', 'dropMateSkipped'];
  const makeS = () => makeState(R_MOTIF, 'ligungi');
  const ev = boost(3927);

  const offVariants: SearchOptions[] = [
    { discovery: true, clock: counterClock() },
    { discovery: true, dropMateDefence: false, clock: counterClock() },
  ];
  for (const opts of offVariants) {
    forBothBodies(makeS, opts, ev, (r, label) => {
      assert.deepEqual(Object.keys(tactical(r)), LEGACY_KEYS, `${label}: legacy keys`);
      assert.ok(!('dropMateMs' in r.phases!), `${label}: no dropMateMs key`);
    });
  }

  forBothBodies(makeS, { discovery: true, dropMateDefence: true, clock: counterClock() }, ev, (r, label) => {
    assert.deepEqual(Object.keys(tactical(r)), ON_KEYS, `${label}: on keys`);
  });
});

// The loop fixture (section's "selection_loop_budget_and_all_refuted" setup):
// a sequential search() with the check off, over R_MOTIF/'ligungi'/boost(3927),
// whose root.actions/filtered index the two loop tests below drive directly
// through dropMateSelect.
function buildLoopFixture(): { root: MatchNode; tree: MatchTree; config: SearchConfig } {
  const tree = makeTree(boost(3927));
  const state = makeState(R_MOTIF, 'ligungi');
  search(tree, state, CONFIG, { discovery: true });
  const root = tree.root;
  assert.ok(root !== null, 'search must populate the root');
  return { root: root!, tree, config: CONFIG };
}

// Both search bodies check a replacement the stopped survey never reached.
// drop_mate_review.test.ts's position: 33658 and the nine after it allow a
// forced mate, and 25410, 25104 and 25087 come next.
test('stopped_survey_still_checks_replacements', () => {
  const fen =
    '1|f:d|2dw|s:i|2/2atmw|f:a|2/2|G:r|1|g:k|s1|j:r|1/c7j/4nM3/1W7/2J|F:J||F:I|A2|A:T|/1N3S2|R:D|/C2|S:K|5 ' +
    'W1N2R1D3/n2d2 w 3 - 31';
  const logits = new Float32Array(NUM_ACTIONS);
  [33658, 33496, 33503, 33665, 33827, 34313, 34315, 33829, 33667, 33505, 25410, 25104, 25087].forEach((id, i) => {
    logits[id] = 20 - i / 2;
  });
  const ev = (): WdlEval => ({ policyLogits: logits, wdl: Float64Array.from([1 / 3, 1 / 3, 1 / 3]) });
  const config = { ...CONFIG, playouts: 1 };
  const opts: SearchOptions = { discovery: true, dropMateDefence: true, surveyShouldStop: () => true };
  const one = search(makeTree(ev), makeState(fen, 'ligungi'), config, opts);
  const two = searchFast(makeTree(ev), makeState(fen, 'ligungi'), config, { ...opts, shouldStop: () => false }, 1);
  for (const [label, r] of [['search', one], ['searchFast', two]] as const) {
    assert.equal(tactical(r).truncated, true, `${label}: the survey stopped early`);
    assert.equal(r.action, 3372, `${label}: action`);
  }
});

// The one-reply check of a replacement (search.py's loop has none): it runs on
// the candidate about to be played, never on `filtered` and never on one the
// mate search struck.
test('selection_loop_surveys_replacements', () => {
  const { root, tree, config } = buildLoopFixture();
  const base = new Uint8Array(root.width).fill(1);
  const FILTERED = 4;
  const run = (verify: DropMateVerify, answers: ReadonlyMap<number, boolean | null>): [number, number[], number[]] => {
    const asked: number[] = [];
    const surveyed = (i: number): boolean | null => {
      asked.push(root.actions[i]!);
      return answers.get(root.actions[i]!) ?? (answers.has(root.actions[i]!) ? null : true);
    };
    const [played, refuted] = dropMateSelect(root, config, tree, FILTERED, root.actions, base, verify, 2000, surveyed);
    return [root.actions[played]!, refuted, asked];
  };
  const only3927: DropMateVerify = (i) => [root.actions[i] === 3927 ? 'MATE' : 'NO_MATE', 1];
  assert.deepEqual(run(() => ['NO_MATE', 1], new Map()), [3927, [], []], '(a) the survivor is not surveyed again');
  assert.deepEqual(run(only3927, new Map()), [1321, [3927], [1321]], '(b) a passed replacement is played');
  assert.deepEqual(run(only3927, new Map([[1321, false]])), [1330, [1321, 3927], [1321, 1330]], '(c) a failed one is struck');
  assert.deepEqual(run(only3927, new Map([[1321, null]])), [3927, [3927], [1321]], '(d) no budget: filtered stands');
  // (e) the node budget ends on the fourth strike; the untested fifth
  // candidate is surveyed, fails, and the next one passes.
  const spend: DropMateVerify = (_i, budget) => ['MATE', budget];
  assert.deepEqual(run(spend, new Map([[2141, false]])), [3935, [1321, 1330, 2123, 2141, 3927], [2141, 3935]], '(e)');
});

test('selection_loop_budget_and_all_refuted', () => {
  const { root, tree, config } = buildLoopFixture();
  assert.deepEqual(
    Array.from(root.actions),
    [1321, 1330, 2123, 2141, 3927, 3935, 3937, 3944, 3946, 8845, 11752],
    'root.actions',
  );
  const FILTERED = 4;
  assert.equal(root.actions[FILTERED], 3927, 'filtered index is action 3927');
  const base = new Uint8Array(root.width).fill(1);

  {
    const [played, refuted] = dropMateSelect(root, config, tree, FILTERED, root.actions, base, () => ['MATE', 1], 2000);
    assert.equal(root.actions[played], 3927, '(a) played action');
    assert.deepEqual(
      refuted,
      [1321, 1330, 2123, 2141, 3927, 3935, 3937, 3944, 3946, 8845, 11752],
      '(a) refuted',
    );
  }

  {
    const calls: Array<[number, number]> = [];
    const verify: DropMateVerify = (i, budget) => {
      calls.push([root.actions[i]!, budget]);
      return ['MATE', budget];
    };
    const [played, refuted] = dropMateSelect(root, config, tree, FILTERED, root.actions, base, verify, 2000);
    assert.deepEqual(
      calls,
      [
        [3927, 500],
        [1321, 500],
        [1330, 500],
        [2123, 500],
      ],
      '(b) calls',
    );
    assert.equal(root.actions[played], 2141, '(b) played action');
    assert.deepEqual(refuted, [1321, 1330, 2123, 3927], '(b) refuted');
  }

  {
    const [played, refuted] = dropMateSelect(root, config, tree, FILTERED, root.actions, base, () => ['NO_MATE', 7], 2000);
    assert.equal(root.actions[played], 3927, '(c) played action');
    assert.deepEqual(refuted, [], '(c) refuted');
  }

  {
    const schedule: Array<[string, number]> = [
      ['MATE', 195],
      ['MATE', 195],
      ['MATE', 195],
      ['NO_MATE', 300],
    ];
    const calls: Array<[number, number]> = [];
    let k = 0;
    const verify: DropMateVerify = (i, budget) => {
      calls.push([root.actions[i]!, budget]);
      const next = schedule[k++]!;
      return [next[0], next[1]];
    };
    const [played, refuted] = dropMateSelect(root, config, tree, FILTERED, root.actions, base, verify, 2000);
    assert.deepEqual(
      calls,
      [
        [3927, 500],
        [1321, 500],
        [1330, 500],
        [2123, 500],
      ],
      '(d) calls',
    );
    assert.equal(root.actions[played], 2123, '(d) played action');
    assert.deepEqual(refuted, [1321, 1330, 3927], '(d) refuted');
  }
});

test('next_candidate_is_masked_select_action', () => {
  const { root, tree, config } = buildLoopFixture();
  const base = new Uint8Array(root.width).fill(1);
  const struck = new Uint8Array(root.width);
  const calls: number[] = [];
  let expected: number | null = null;
  const verify: DropMateVerify = (i, _budget) => {
    if (expected !== null) {
      assert.equal(i, expected, `candidate ${root.actions[i]} must equal the masked selectAction`);
    }
    calls.push(root.actions[i]!);
    struck[i] = 1;
    const mask = new Uint8Array(root.width);
    let any = false;
    for (let k = 0; k < root.width; k++) {
      mask[k] = base[k] && !struck[k] ? 1 : 0;
      if (mask[k]) any = true;
    }
    expected = any ? selectAction(root, config, { bias: tree.bias, allowed: mask }) : null;
    return ['MATE', 1];
  };
  dropMateSelect(root, config, tree, 4, root.actions, base, verify, 2000);
  assert.deepEqual(calls, [3927, 1321, 1330, 2123, 2141, 3935, 3937, 3944, 3946, 8845, 11752], 'call order');
});

// KOM-1397 (KOM-1375 review findings F1-F4): twins of the TS binding
// decisions the review found untested, each reproducing on the merged
// code and failing under its named mutant.

test('drop_mate_overridden_ignores_loop', () => {
  const makeS = () => makeState(R_MOTIF, 'ligungi');
  const ev = boost(3927);
  forBothBodies(makeS, { discovery: true, dropMateDefence: true }, ev, (r, label) => {
    assert.equal(r.action, 1321, `${label}: action`);
    assert.equal(tactical(r).overridden, null, `${label}: overridden`);
  });
});

test('drop_mate_loop_starts_from_filtered', () => {
  const makeS = () => makeState(R_MOTIF, 'ligungi');
  const ev = boost(2123);
  forBothBodies(makeS, { discovery: true, dropMateDefence: true }, ev, (r, label) => {
    const t = tactical(r);
    assert.equal(r.action, 1321, `${label}: action`);
    assert.deepEqual(t.refuted, [2123, 2141], `${label}: refuted`);
    assert.equal(t.overridden, 2123, `${label}: overridden`);
    assert.deepEqual(t.dropMateRefuted, [], `${label}: dropMateRefuted`);
  });
});

test('drop_mate_candidate_budget_capped_by_remaining', () => {
  const tree = makeTree(boost(3927));
  const state = makeState(R_MOTIF, 'ligungi');
  search(tree, state, CONFIG, { discovery: true });
  const root = tree.root;
  assert.ok(root !== null, 'search must populate the root');
  const base = new Uint8Array(root!.width).fill(1);
  const budgets: number[] = [];
  const verify: DropMateVerify = (_i, budget) => {
    budgets.push(budget);
    return ['MATE', 450];
  };
  dropMateSelect(root!, CONFIG, tree, 4, root!.actions, base, verify, 2000);
  assert.deepEqual(budgets, [500, 500, 500, 500, 200], 'recorded budgets');
});

test('drop_mate_d4_fixture_records', () => {
  const D4_FEN =
    '1j7/6g2/2m1|k:i|r2w/9/9/8M/9/1C|A:I|2|J:F|3/5A3 G1J1W2N3R2S2F1D4K1T1/j1w1n3r1s2f2d4c1a2t1 b 3 - 8';
  const makeS = () => makeState(D4_FEN, 'ligungi');
  const ev = boost();
  forBothBodies(makeS, { discovery: true, dropMateDefence: true }, ev, (r, label) => {
    const t = tactical(r);
    assert.equal(r.action, 1266, `${label}: action`);
    assert.equal(r.playoutsUsed, 0, `${label}: playoutsUsed`);
    assert.equal(t.dropMateWitness, 1266, `${label}: dropMateWitness`);
    assert.equal(t.rootWitness, null, `${label}: rootWitness`);
    assert.equal(t.dropMateSkipped, null, `${label}: dropMateSkipped`);
  });
  assert.deepEqual(ownMateWitness(boardFromFen(D4_FEN), 'ligungi', 500), [1266, 176], 'ownMateWitness at 500');
  assert.deepEqual(ownMateWitness(boardFromFen(D4_FEN), 'ligungi', 100), [null, 100], 'ownMateWitness at 100');
});

test('drop_mate_budget_constants', () => {
  assert.equal(DROP_MATE_CANDIDATE_NODE_BUDGET, 500);
  assert.equal(DROP_MATE_MOVE_NODE_BUDGET, 2000);
  assert.equal(DROP_MATE_OWN_NODE_BUDGET, 500);
});

test('drop_mate_survey_ms_split', () => {
  const makeS = () => makeState(R_MOTIF, 'ligungi');
  const ev = boost(3927);
  forBothBodies(makeS, { discovery: true, dropMateDefence: true, clock: counterClock() }, ev, (r, label) => {
    assert.equal(r.phases!.surveyMs, 2, `${label}: surveyMs`);
    assert.equal(r.phases!.dropMateMs, 2, `${label}: dropMateMs`);
  });
});

test('drop_mate_root_win_record_with_check_on', () => {
  const makeS = () => makeState('m8/G8/9/9/9/9/9/9/8M -/- w 3 - 60', 'ligungi');
  const ev = boost();
  forBothBodies(makeS, { discovery: true, dropMateDefence: true, clock: counterClock() }, ev, (r, label) => {
    const t = tactical(r);
    assert.equal(r.action, 729, `${label}: action`);
    assert.equal(r.playoutsUsed, 0, `${label}: playoutsUsed`);
    assert.equal(t.rootWitness, 729, `${label}: rootWitness`);
    assert.deepEqual(
      Object.keys(t),
      [
        'providerId',
        'rootWitness',
        'refuted',
        'overridden',
        'providerCalls',
        'candidateTransitions',
        'skippedReason',
        'truncated',
        'dropMateRefuted',
        'dropMateWitness',
        'dropMateSkipped',
      ],
      `${label}: tactical keys`,
    );
    assert.deepEqual(t.dropMateRefuted, [], `${label}: dropMateRefuted`);
    assert.equal(t.dropMateWitness, null, `${label}: dropMateWitness`);
    assert.equal(t.dropMateSkipped, null, `${label}: dropMateSkipped`);
    assert.equal(r.phases!.dropMateMs, 0, `${label}: dropMateMs`);
  });
});

test('drop_mate_terminal_child_is_not_struck', () => {
  const F9 = '8M/9/9/9/4|d:a|4/9/2|D:D:D|6/3m1I3/1d7 J1/- w 3 - 40';
  const PLIES = [655, 5421, 575, 6141, 655, 5421, 575, 6141, 655, 5421, 575];
  const makeS = () => {
    const game = new Game(boardFromFen(F9), RepetitionRule.FULL, 1, 'ligungi');
    for (const action of PLIES) game.play(action);
    return new MatchGameState(game, { minPlacements: 10, isRoot: true });
  };
  const ev = boost(6141);
  forBothBodies(makeS, { discovery: true, dropMateDefence: false }, ev, (r, label) => {
    assert.equal(r.action, 6141, `${label}: off action`);
  });
  forBothBodies(makeS, { discovery: true, dropMateDefence: true }, ev, (r, label) => {
    assert.equal(r.action, 6141, `${label}: on action`);
    assert.deepEqual(tactical(r).dropMateRefuted, [], `${label}: on dropMateRefuted`);
  });
});

test('drop_mate_verdict_node_counts', () => {
  const cases: Array<[string, 'ligungi' | 'komugi', number, [string, number]]> = [
    [R_MOTIF, 'ligungi', 3927, ['MATE', 8]],
    [R_MOTIF_ROT, 'ligungi', 2633, ['MATE', 8]],
    [R_MOTIF, 'ligungi', 1321, ['NO_MATE', 4]],
    [R_MOTIF, 'komugi', 665, ['MATE', 0]],
  ];
  for (const [fen, rules, action, expected] of cases) {
    const state = makeState(fen, rules);
    const fenBefore = boardToFen(state.game.board);
    const result = dropMateVerdict(state, action, 500);
    assert.deepEqual(result, expected, `${fen} ${rules} ${action}`);
    assert.equal(boardToFen(state.game.board), fenBefore, `${fen} ${rules} ${action}: board unchanged`);
    assert.equal(state.game.turns, 0, `${fen} ${rules} ${action}: turns unchanged`);
  }
});

test('drop_mate_own_mate_witness_at_ply_cap_is_refused', () => {
  const makeS = (turns: number) => () => {
    const game = new Game(boardFromFen(F_MOTIF), RepetitionRule.FULL, 1, 'komugi');
    game.turns = turns;
    return new MatchGameState(game, { minPlacements: 10, isRoot: true });
  };
  const ev = boost();
  forBothBodies(makeS(511), { discovery: true, dropMateDefence: true }, ev, (r, label) => {
    const t = tactical(r);
    assert.equal(r.action, 2679, `${label}: 511 action`);
    assert.equal(r.playoutsUsed, 100, `${label}: 511 playoutsUsed`);
    assert.equal(t.dropMateWitness, null, `${label}: 511 dropMateWitness`);
    assert.deepEqual(t.dropMateRefuted, [], `${label}: 511 dropMateRefuted`);
  });
  forBothBodies(makeS(510), { discovery: true, dropMateDefence: true }, ev, (r, label) => {
    const t = tactical(r);
    assert.equal(r.action, 34280, `${label}: 510 action`);
    assert.equal(r.playoutsUsed, 0, `${label}: 510 playoutsUsed`);
    assert.equal(t.dropMateWitness, 34280, `${label}: 510 dropMateWitness`);
  });
});
