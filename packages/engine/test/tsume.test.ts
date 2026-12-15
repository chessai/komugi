// KOM-1384 (KOM-1355 Unit 5b-i): port of tests/search/tsume/test_core_synthetic.py
// onto packages/engine/src/tsume.ts. Same hand-built AND/OR trees, same
// assertions; each solve additionally deepEquals Python's logged
// {verdict, nodes, line} for that tree (2026-12-13, see tickets/KOM-1384.md).
//
// KOM-1372 (KOM-1355 Unit 5b): below KOM-1384's 13 tests, the Gungi-binding
// tests -- parity against Python's own logged {verdict, nodes, line} over
// KOM-1381's fixture (parity_with_python), the four named tests, and
// own_mate_witness_f_motif (W5).

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { applyMove } from '../src/apply.ts';
import { colorOf, makeCode, typeIndex } from '../src/board.ts';
import { MARSHAL } from '../src/constants.ts';
import { boardFromFen } from '../src/fen.ts';
import { generateRecords } from '../src/movegen.ts';
import { fullKey } from '../src/repetition.ts';
import { RULES_PRESETS } from '../src/rules_config.ts';
import { rulesConfigKey, toRulesConfig } from '../src/rules_config.ts';
import { buildSan } from '../src/san.ts';
import { inCheck, isCheckmate, isStalemate } from '../src/terminal.ts';
import {
  DfPn,
  GungiTsumeProblem,
  INF,
  ownMateWitness,
  solveProblem,
  tableKey,
  TsumeTable,
  verifyOpponentMate,
  type Outcome,
  type TsumeProblem,
  type TsumeResult,
  type Verdict,
} from '../src/tsume.ts';

type Edges = Record<string, ReadonlyArray<readonly [string, string]>>;
type Terminals = Record<string, Outcome>;
type Digests = Record<string, string>;

class TreeProblem implements TsumeProblem<string> {
  edges: Map<string, ReadonlyArray<readonly [string, string]>>;
  terminals: Map<string, Outcome>;
  digests: Map<string, string>;
  expanded: string[] = [];

  constructor(edges: Edges, terminals: Terminals = {}, digests: Digests = {}) {
    this.edges = new Map(Object.entries(edges));
    this.terminals = new Map(Object.entries(terminals));
    this.digests = new Map(Object.entries(digests));
  }

  children(node: string): ReadonlyArray<readonly [string, string]> {
    this.expanded.push(node);
    return this.edges.get(node) ?? [];
  }

  terminal(node: string): Outcome | null {
    return this.terminals.get(node) ?? null;
  }

  digest(node: string): string {
    return this.digests.get(node) ?? node;
  }
}

function fullWidthExpansions(tree: TreeProblem, root: string, maxPlies: number): number {
  let total = 0;
  const stack: Array<[string, number]> = [[root, 0]];
  while (stack.length > 0) {
    const [node, depth] = stack.pop()!;
    if (depth % 2 === 0 && depth >= maxPlies) {
      continue;
    }
    if (tree.terminals.has(node)) {
      continue;
    }
    total += 1;
    for (const [, child] of tree.edges.get(node) ?? []) {
      stack.push([child, depth + 1]);
    }
  }
  return total;
}

function solve(tree: TreeProblem, root: string, maxPlies: number): TsumeResult {
  return solveProblem(tree, root, maxPlies);
}

// ---------------------------------------------------------------------------
// Verdicts and lines
// ---------------------------------------------------------------------------

test('an_and_node_with_no_reply_is_mate', () => {
  const tree = new TreeProblem({
    r: [
      ['a', 'A'],
      ['b', 'B'],
    ],
    B: [['x', 'X']],
  });
  const result = solve(tree, 'r', 1);
  assert.equal(result.verdict, 'MATE');
  assert.deepEqual(result.line, ['a']);
  assert.ok(result.nodes >= 2);
  assert.deepEqual(result, { verdict: 'MATE', line: ['a'], nodes: 4 });
});

test('an_or_node_with_no_move_is_no_mate', () => {
  const tree = new TreeProblem({});
  const result = solve(tree, 'r', 1);
  assert.equal(result.verdict, 'NO_MATE');
  assert.deepEqual(result.line, []);
  assert.ok(result.nodes >= 1);
  assert.deepEqual(result, { verdict: 'NO_MATE', line: [], nodes: 1 });
});

test('a_surviving_reply_refutes_the_attack', () => {
  const tree = new TreeProblem({
    r: [['a', 'A']],
    A: [['escape', 'E']],
    E: [],
  });
  const result = solve(tree, 'r', 1);
  assert.equal(result.verdict, 'NO_MATE');
  assert.deepEqual(result, { verdict: 'NO_MATE', line: [], nodes: 2 });
});

test('the_depth_cap_refuses_a_mate_that_is_one_move_too_deep', () => {
  const tree = new TreeProblem({
    r: [['a', 'A']],
    A: [['p', 'P']],
    P: [['m', 'M']],
  });
  const shallow = solve(tree, 'r', 1);
  assert.equal(shallow.verdict, 'NO_MATE');
  assert.deepEqual(shallow, { verdict: 'NO_MATE', line: [], nodes: 2 });

  const deeper = solve(tree, 'r', 3);
  assert.equal(deeper.verdict, 'MATE');
  assert.deepEqual(deeper.line, ['a', 'p', 'm']);
  assert.deepEqual(deeper, { verdict: 'MATE', line: ['a', 'p', 'm'], nodes: 8 });
});

test('the_defender_takes_the_longest_defence', () => {
  const tree = new TreeProblem({
    r: [['a', 'A']],
    A: [
      ['short', 'S'],
      ['long', 'L'],
    ],
    S: [['m1', 'M1']],
    L: [['m2', 'L2']],
    L2: [['defend', 'L3']],
    L3: [['m3', 'M3']],
  });
  const result = solve(tree, 'r', 5);
  assert.equal(result.verdict, 'MATE');
  assert.deepEqual(result.line, ['a', 'long', 'm2', 'defend', 'm3']);
  assert.equal(result.line.length % 2, 1);
  assert.deepEqual(result, { verdict: 'MATE', line: ['a', 'long', 'm2', 'defend', 'm3'], nodes: 16 });
});

test('the_attacker_takes_the_shortest_mate', () => {
  const tree = new TreeProblem({
    r: [
      ['slow', 'SLOW'],
      ['fast', 'FAST'],
    ],
    SLOW: [['d', 'D']],
    D: [['m', 'M']],
  });
  const result = solve(tree, 'r', 3);
  assert.equal(result.verdict, 'MATE');
  assert.deepEqual(result, { verdict: 'MATE', line: ['fast'], nodes: 9 });
});

test('terminal_outcomes_end_the_search_before_expansion', () => {
  const tree = new TreeProblem(
    {
      r: [
        ['a', 'A'],
        ['b', 'B'],
      ],
      A: [['x', 'X']],
      B: [['y', 'Y']],
    },
    { A: 'DISPROVED', B: 'PROVED' },
  );
  const result = solve(tree, 'r', 1);
  assert.equal(result.verdict, 'MATE');
  assert.deepEqual(result.line, ['b']);
  assert.ok(!tree.expanded.includes('A'));
  assert.ok(!tree.expanded.includes('B'));
  assert.deepEqual(result, { verdict: 'MATE', line: ['b'], nodes: 2 });
});

test('max_plies_must_be_odd_and_positive', () => {
  const tree = new TreeProblem({});
  for (const bad of [0, -3, 2, 8]) {
    assert.throws(() => solve(tree, 'r', bad), RangeError);
  }
});

// ---------------------------------------------------------------------------
// Repetition, and the transposition-table taint rule
// ---------------------------------------------------------------------------

// A tree with one position ("K") reachable two ways at the same depth: once
// below an ancestor that shares its digest -- a repetition, where the rule
// says the attack fails -- and once on a sibling branch where it is a clean
// mate. The two are the same transposition-table key, so a disproof stored
// from the first would be read back as fact on the second.
const CYCLE_EDGES: Edges = {
  r: [
    ['a', 'A'],
    ['b', 'B'],
  ],
  A: [['p', 'P']],
  P: [['q', 'Q']],
  Q: [],
  B: [['s', 'S']],
  S: [['t', 'T']],
  T: [],
};
const CYCLE_DIGESTS: Digests = { A: 'K', Q: 'K', T: 'K' };
// ("digest", plies remaining) -- the key both Q and T hash to at depth 3.
const CYCLE_KEY = tableKey('K', 2);

test('a_repetition_cut_does_not_poison_a_sibling_branch', () => {
  const tree = new TreeProblem(CYCLE_EDGES, {}, CYCLE_DIGESTS);
  const result = solve(tree, 'r', 5);
  assert.equal(result.verdict, 'MATE');
  assert.deepEqual(result.line, ['b', 's', 't']);
  assert.deepEqual(result, { verdict: 'MATE', line: ['b', 's', 't'], nodes: 12 });
});

test('the_repetition_result_is_tainted_and_never_stored', () => {
  const tree = new TreeProblem(CYCLE_EDGES, {}, CYCLE_DIGESTS);
  const table = new TsumeTable();
  const search = new DfPn<string>(tree, 5, 10_000, table);
  const [pn, dn] = search.searchRoot('r');
  assert.deepEqual([pn, dn], [0, INF]);
  // The cut was recorded as tainted...
  assert.ok(table.tainted.has(CYCLE_KEY));
  // ...and the table never learned the disproof from it. The key is in the
  // table, but holding T's own honest proof: the clean branch stored what it
  // actually searched, which is the whole point of not poisoning it.
  assert.notDeepEqual(table.entries.get(CYCLE_KEY), [INF, 0]);
  assert.deepEqual(table.entries.get(CYCLE_KEY), [0, INF]);
  // And the taint travelled up: nothing computed from the cut was stored.
  assert.ok(!table.entries.has(tableKey('A', 4)));
  assert.ok(!table.entries.has(tableKey('P', 3)));
});

test('a_stored_repetition_disproof_would_flip_the_verdict', () => {
  const tree = new TreeProblem(CYCLE_EDGES, {}, CYCLE_DIGESTS);
  const table = new TsumeTable();
  table.entries.set(CYCLE_KEY, [INF, 0]);
  const search = new DfPn<string>(tree, 5, 10_000, table);
  const [pn, dn] = search.searchRoot('r');
  assert.deepEqual([pn, dn], [INF, 0], 'the poisoned table should disprove the root');
  assert.ok(!tree.expanded.includes('T'), 'T was answered from the poisoned entry');
});

// ---------------------------------------------------------------------------
// Node counts
// ---------------------------------------------------------------------------

// One instant mate at the first branch, and eleven expensive siblings.
function wideTree(): TreeProblem {
  const edges: Edges = {
    r: Array.from({ length: 12 }, (_, i) => [`m${i}`, `C${i}`] as [string, string]),
  };
  edges['C0'] = [];
  for (let i = 1; i < 12; i++) {
    edges[`C${i}`] = Array.from({ length: 5 }, (_, j) => [`d${j}`, `D${i}${j}`] as [string, string]);
    for (let j = 0; j < 5; j++) {
      edges[`D${i}${j}`] = Array.from({ length: 3 }, (_, k) => [`e${k}`, `E${i}${j}${k}`] as [string, string]);
    }
  }
  return new TreeProblem(edges);
}

test('df_pn_expands_far_fewer_nodes_than_a_full_width_search', () => {
  const tree = wideTree();
  const result = solve(tree, 'r', 3);
  assert.equal(result.verdict, 'MATE');
  assert.deepEqual(result.line, ['m0']);
  assert.ok(result.nodes <= 6, `${result.nodes}`);
  const baseline = fullWidthExpansions(wideTree(), 'r', 3);
  assert.ok(baseline >= 200);
  assert.ok(result.nodes < baseline);
  assert.deepEqual(result, { verdict: 'MATE', line: ['m0'], nodes: 4 });
});

test('the_budget_counts_expansions_of_this_problem', () => {
  const tree = wideTree();
  const result = solveProblem(tree, 'r', 3, 4);
  assert.ok(result.nodes <= 4);
  assert.equal(tree.expanded.length, result.nodes);
  assert.deepEqual(result, { verdict: 'MATE', line: ['m0'], nodes: 4 });
});

// ---------------------------------------------------------------------------
// KOM-1372: the Gungi binding
// ---------------------------------------------------------------------------

// docs/design/kom1355-drop-mate-defence.md section 8's F-MOTIF (also
// kom1355_tsume_parity.json's row 0): a corner marshal, black drops a
// soldier adjacent for check, white's drop/stack/stack motif mates in 3.
const F_MOTIF_FEN = '7|G:D|M/7|G:D|1/8W/6|d:g|2/9/9/9/9/m8 -/d1 b 3 - 40';

type ParityRow = {
  fen: string;
  rules: 0 | 1;
  plies: number;
  budget: number;
  verdict: 'MATE' | 'NO_MATE' | 'UNKNOWN';
  nodes: number;
  line: string[];
};

const PARITY_FIXTURE_PATH = fileURLToPath(new URL('./fixtures/kom1355_tsume_parity.json', import.meta.url));

test('parity_with_python', () => {
  const { rows } = JSON.parse(readFileSync(PARITY_FIXTURE_PATH, 'utf8')) as { rows: ParityRow[] };
  assert.equal(rows.length, 338);
  for (const row of rows) {
    const board = boardFromFen(row.fen);
    const result = verifyOpponentMate(board, row.rules === 0 ? 'komugi' : 'ligungi', row.budget, {
      maxPlies: row.plies,
    });
    assert.deepEqual(
      { verdict: result.verdict, nodes: result.nodes, line: result.line },
      { verdict: row.verdict, nodes: row.nodes, line: row.line },
      `mismatch on ${row.fen} (rules=${row.rules}, plies=${row.plies})`,
    );
  }
});

test('own_mate_witness_f_motif', () => {
  const board = boardFromFen(F_MOTIF_FEN);
  assert.deepEqual(ownMateWitness(board, 'komugi', 500), [34280, 13]);
  assert.deepEqual(ownMateWitness(boardFromFen(F_MOTIF_FEN), 'ligungi', 500), [34280, 13]);
});

const ENDERS_FEN =
  '|a:n|s4j1c/jw|r:w|1|k:m|1|f:f|2/2|r:i|4d|g:a|/1Nt2d3/5J3/4|W:M|1A2/2N3I2/W|F:S|2|K:S|1N2/A|R:C:G|1F2R2 D4T1/n2s1d2 b 3 - 31';

test('rules0_reply_order_enders_last', () => {
  // W1's root without the white J (rule 6): the one
  // rules-0 AND node, among the 2,495 scanned, where the in-place reply
  // order (tsume.py:274) and the enders-last split disagree.
  const fen = ENDERS_FEN;
  const komugi = verifyOpponentMate(boardFromFen(fen), 'komugi', 500);
  assert.deepEqual(komugi, { verdict: 'NO_MATE', line: [], nodes: 30 });
  const ligungi = verifyOpponentMate(boardFromFen(fen), 'ligungi', 500);
  assert.deepEqual(ligungi, { verdict: 'NO_MATE', line: [], nodes: 10 });
});

test('w6_refusal_uses_profile_in_check', () => {
  // The defender is in check under 'ligungi' archer rules but not under
  // 'komugi' legacy ones -- the root W6 separates the two in-check
  // predicates (KOM-1367 review F3).
  const fen = '9/2m6/2|d:d:d|6/9/4|D:A|4/9/9/9/8M -/- w 3 - 40';
  assert.throws(
    () => verifyOpponentMate(boardFromFen(fen), 'komugi', 500),
    /not a tsume position \(the defender is already in check\)/,
  );
  const ligungi = verifyOpponentMate(boardFromFen(fen), 'ligungi', 500);
  assert.deepEqual(ligungi, { verdict: 'NO_MATE', line: [], nodes: 1 });
});

test('custom_config_matches_preset', () => {
  const board = boardFromFen(F_MOTIF_FEN);
  const komugiByProfile = verifyOpponentMate(boardFromFen(F_MOTIF_FEN), 'komugi', 500);
  const komugiByConfig = verifyOpponentMate(board, { ...RULES_PRESETS.komugi }, 500);
  assert.deepEqual(komugiByConfig, komugiByProfile);

  const ligungiByProfile = verifyOpponentMate(boardFromFen(F_MOTIF_FEN), 'ligungi', 500);
  const ligungiByConfig = verifyOpponentMate(boardFromFen(F_MOTIF_FEN), { ...RULES_PRESETS.ligungi }, 500);
  assert.deepEqual(ligungiByConfig, ligungiByProfile);
});

test('gungijs_reaches_the_kernel', () => {
  const board = boardFromFen(F_MOTIF_FEN);
  const result = verifyOpponentMate(board, 'gungijs', 500);
  assert.ok(['MATE', 'NO_MATE', 'UNKNOWN'].includes(result.verdict));
});

// False mates under 'gungijs', where capturing the marshal is no escape:
// a reply that leaves the defender's own marshal in check still wins if it
// mates, and an attacker that is mated has no move left to check with.
test('gungijs_mating_replies_refute', () => {
  for (const fen of [
    't3|n:r|2m1/1|d:n|1d1j|f:n:w|2/2kaj4/1cDJ3|f:W||A:K|/2Nw|R:I|2dW/d2S4S/3JaD2N/1M|D:C|R1|T:G|3/r1|F:D|Asi|N:F|2 -/s1 b 3 - 53',
    'sf1c1|r:d|s1m/1d4gr1/5nWk1/2Ct2|n:w|G1/2|n:I|6/5M2S/T1|D:R|d|A:N|1A2/|F:D|2K1J3/2JR2F1i N2S1D2/j1f1d1a2 w 3 - 42',
    '|r:m|4n1d1/1d3jt2/|G:D||r:w|2|a:W|f3/N1ak2Ns1/|N:w|8/2|F:i|dd2J1/KD2s|S:c||n:F|1n/M1A1DR3/1J|T:R|DAS2W -/f1 b 3 - 51',
  ]) {
    assert.equal(verifyOpponentMate(boardFromFen(fen), 'gungijs', 500).verdict, 'NO_MATE', fen);
  }
  // 1548 comes first, but a reply to it mates; 1576 is the mate.
  const witness = '3|c:f|3ms/1|t:j||j:s|2f1r|d:n|/1|r:w:g|a2i1WR/5|d:N||G:d|W1/M8/2|J:w|d4R/1D1A2FF1/2DN1C1AT/|S:S|DN3K1D -/- b 3 - 54';
  assert.deepEqual(ownMateWitness(boardFromFen(witness), 'gungijs', 500), [1576, 5]);
});

// The rules-0 profiles find their replies through the rule-(1) filter. This
// is the plain definition it must reproduce, order included: every move,
// tried on a board of its own.
test('rules0_replies_match_the_plain_definition', () => {
  const corpus = readFileSync(fileURLToPath(new URL('./fixtures/kom1355_checking_corpus.jsonl', import.meta.url)), 'utf8')
    .trim()
    .split('\n')
    .map((line) => (JSON.parse(line) as { fen: string }).fen);
  // Roots whose every check is compared: ENDERS_FEN has captures that leave
  // the defender in check, the next two a reply that betrays only part of a
  // tower (which 'all-or-nothing' would forbid), and the last a legal reply
  // that mates.
  const WHOLE = [
    ENDERS_FEN,
    '|g:r:a|w2nf1dn/|a:f|3|k:t|2wm/6s2/5AT2/1c1n|R:G|D|C:S|2/dK1WA2D1/2MD2dN1/2|J:D|1|R:i||I:F|3/3W4F N2S1/j1s1d1 w 3 - 42',
    'd3d|k:a|d|f:w|1/1d7/1|s:c|1|s:n|1r1f1/DaK|I:m|w|N:t|3/5Jn2/C2R|D:T|2|j:A|1/1WR2|g:j|i2/A4J|S:W|2/1SM2|F:G|1|N:F|1 D2/n1r1 w 3 - 41',
    '1wn1gsa1|w:k|/4jnast/i5A2/9/1G1dC1|J:m|2/4I1n1W/3F4N/WSDM4A/1|D:R:K|R|F:N|1J1S1 N1D2T1/j1r1f2d3 b 3 - 30',
  ];
  const seen = { nodes: 0, mates: 0, enders: 0, exposedWins: 0 };
  for (const rules of ['komugi', 'gungijs'] as const) {
    for (const fen of [...WHOLE, ...corpus.filter((_, i) => i % 30 === 0)]) {
      const root = boardFromFen(fen);
      const defender = 1 - root.turn;
      if (inCheck(root, defender, rules)) continue;
      const problem = new GungiTsumeProblem(root, rules);
      for (const [label, node] of problem.children(root).slice(0, WHOLE.includes(fen) ? undefined : 4)) {
        const escapes: string[] = [];
        const captures: string[] = [];
        const exposedWins: string[] = [];
        let captured = false;
        for (const rec of generateRecords(node, rules)) {
          const child = node.copy();
          applyMove(child, rec.struct);
          const san = buildSan(node, rec.struct);
          const ends = child.cells.filter((code) => code !== 0 && typeIndex(code) === MARSHAL).length < 2;
          captured ||= ends;
          if (!inCheck(child, defender, rules)) escapes.push(san);
          else if (ends) captures.push(san);
          else if (rules === 'gungijs' && isCheckmate(child, rules)) exposedWins.push(san);
        }
        const replies = problem.children(node).map(([san]) => san);
        const where = `${rules} ${fen} ${label}`;
        seen.nodes += 1;
        if (isCheckmate(node, rules)) {
          seen.mates += 1;
          assert.deepEqual(replies, [], where);
          continue;
        }
        // One winning reply refutes the check, so the exposed mates are left
        // out when some reply captures the marshal.
        const wins = captured ? [] : exposedWins;
        assert.deepEqual(replies, [...escapes, ...captures, ...wins], where);
        seen.enders += captures.length;
        seen.exposedWins += wins.length;
      }
    }
  }
  console.log(`rules0 replies: ${JSON.stringify(seen)}`);
  assert.ok(seen.nodes > 100 && seen.mates > 0 && seen.enders > 0 && seen.exposedWins > 0, JSON.stringify(seen));
});

// The filter throws on a tower with a buried marshal, which no real game has;
// the solver must answer there the plain way instead.
test('a_buried_marshal_takes_the_plain_path', () => {
  const root = boardFromFen(F_MOTIF_FEN);
  const problem = new GungiTsumeProblem(root, 'komugi');
  const node = problem.children(root)[0]![1];
  const marshal = node.cells.findIndex((code) => code !== 0 && typeIndex(code) === MARSHAL && colorOf(code) === node.turn);
  node.cells[marshal + 1] = makeCode(typeIndex(node.cells.find((code) => code !== 0 && typeIndex(code) !== MARSHAL)!), node.turn);
  assert.throws(() => generateRecords(node, 'ligungi'), /buried marshal/);
  const plain = generateRecords(node, 'komugi')
    .filter((rec) => {
      const child = node.copy();
      applyMove(child, rec.struct);
      return !inCheck(child, node.turn, 'komugi');
    })
    .map((rec) => buildSan(node, rec.struct));
  assert.ok(plain.length > 0);
  assert.deepEqual(problem.children(node).map(([san]) => san), plain);
});

// Stalemate ends the game, so a stalemated attacker has no mate, although
// 'gungijs' still generates its moves into check.
test('gungijs_a_stalemated_attacker_has_no_mate', () => {
  const board = boardFromFen('M8/9/1g4c2/6r2/9/9/m8/9/9 -/- w 3 - 30');
  assert.ok(isStalemate(board, 'gungijs') && generateRecords(board, 'gungijs').length > 0);
  assert.equal(new GungiTsumeProblem(board, 'gungijs').terminal(board), 'DISPROVED');
  assert.equal(new GungiTsumeProblem(board, 'komugi').terminal(board), null);
});

// KOM-1374 (KOM-1355 Unit 6b, U8): per_check_p95 -- the work
// TS df-pn does over s5p50's 250 children at the 500-candidate budget: exact
// verdict and node counts. The wall time is printed, not asserted, since it
// depends on the machine; bench/drop_mate.ts is the speed readout.
const REALISTIC_PATH = fileURLToPath(new URL('./fixtures/kom1355_realistic.json', import.meta.url));

test('per_check_p95', () => {
  const realistic = JSON.parse(readFileSync(REALISTIC_PATH, 'utf8')) as Record<string, string>;
  const root = boardFromFen(realistic.s5p50!);

  const children = [];
  for (const rec of generateRecords(root, 'ligungi')) {
    const child = root.copy();
    applyMove(child, rec.struct);
    children.push(child);
  }
  assert.equal(children.length, 250);

  const counts: Record<Verdict, number> = { MATE: 0, NO_MATE: 0, UNKNOWN: 0 };
  let totalNodes = 0;
  const timesMs: number[] = [];
  for (const child of children) {
    const t0 = performance.now();
    const result = verifyOpponentMate(child, 'ligungi', 500, { withLine: false });
    timesMs.push(performance.now() - t0);
    counts[result.verdict] += 1;
    totalNodes += result.nodes;
  }

  assert.deepEqual(counts, { MATE: 6, NO_MATE: 244, UNKNOWN: 0 });
  assert.equal(totalNodes, 50459);

  const sorted = [...timesMs].sort((a, b) => a - b);
  const n = sorted.length;
  const p95 = sorted[Math.ceil(0.95 * n) - 1]!;
  const median = n % 2 === 0 ? (sorted[n / 2 - 1]! + sorted[n / 2]!) / 2 : sorted[(n - 1) / 2]!;
  const max = sorted[n - 1]!;
  console.log(`per_check_p95: ${p95.toFixed(1)} ms (median ${median.toFixed(1)} ms, max ${max.toFixed(1)} ms)`);
});

// KOM-1390: the digest is exactly rulesConfigKey + CHECKS_MODE_TAG + the hex
// of fullKey(node), now that hexBytes
// is table-driven instead of per-byte string concatenation.
test('digest_is_the_hex_of_full_key', () => {
  const realistic = JSON.parse(readFileSync(REALISTIC_PATH, 'utf8')) as Record<string, string>;
  const root = boardFromFen(realistic.s5p50!);

  const children = [];
  for (const rec of generateRecords(root, 'ligungi')) {
    const child = root.copy();
    applyMove(child, rec.struct);
    children.push(child);
  }
  assert.equal(children.length, 250);

  for (const profile of ['komugi', 'ligungi'] as const) {
    const problem = new GungiTsumeProblem(root, profile);
    const expectedPrefix = rulesConfigKey(toRulesConfig(profile)) + '\u0000';
    for (const node of [root, ...children]) {
      const expectedHex = Array.from(fullKey(node), (b) => b.toString(16).padStart(2, '0')).join('');
      assert.equal(problem.digest(node), expectedPrefix + expectedHex);
    }
  }
});
