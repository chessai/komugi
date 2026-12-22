// KOM-1413 (T2): the mate check at 5 plies, against Python. Every row of
// kom1413_tsume5_parity.json (a byte copy of the Python reference's own
// fixture) is one position solved by tsume_check.py's verify_opponent_mate
// at the file's plies (5) and node budget (1000), under rules 0 (TS
// 'komugi') or 1 ('ligungi'). TS must reproduce each row exactly:
//
// - proof-only (`withLine: false`): verdict and nodes;
// - with line (`withLine: true`): verdict, nodes and line -- the line search
//   charges the same budget, so a proof-only MATE can be UNKNOWN here;
// - the tainted-key set's size of a fresh LeafDfPn at the same plies and
//   budget after searchRoot (Python: `len(search._tainted)` on a fresh
//   `search = _LeafDfPn(...)`), whose own (verdict, nodes) must equal the
//   proof-only pair.
//
// The rows: the 5-ply loop's roots' candidate children, the KOM-1355 F
// fixtures as roots, a child that reaches the repetition (taint) rule under
// both rule sets, a seeded sample of checking-corpus children, and two last
// rows: corpus[808]+3856, whose node and taint counts depend on taint
// propagating through the tainted set (DfPn's `childKeys.some(...)`), and
// corpus[138] as a root, UNKNOWN proof-only (it runs out of the budget).

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { boardFromFen } from '../src/fen.ts';
import type { RulesProfile } from '../src/rules_config.ts';
import {
  BudgetExhausted,
  GungiTsumeProblem,
  LeafDfPn,
  TsumeTable,
  verifyOpponentMate,
  type Verdict,
} from '../src/tsume.ts';

type Parity5Row = {
  kind: 'a1' | 'f' | 'taint' | 'seeded' | 'unknown';
  name: string;
  fen: string;
  rules: 0 | 1;
  proof_verdict: Verdict;
  proof_nodes: number;
  line_verdict: Verdict;
  line_nodes: number;
  line: string[];
  taint: number;
};

type Parity5Fixture = {
  schema: string;
  plies: number;
  budget: number;
  rows: Parity5Row[];
};

const PARITY5_FIXTURE_PATH = fileURLToPath(new URL('./fixtures/kom1413_tsume5_parity.json', import.meta.url));

// The corpus root a row's name gives, as in "corpus[808]+3856".
const CORPUS_ROOT = /corpus\[(\d+)\]/;

/** A fresh proof-only LeafDfPn on `fen`: its verdict, nodes and tainted-set size. */
function taintSearch(
  fen: string,
  rules: RulesProfile,
  plies: number,
  budget: number,
): { verdict: Verdict; nodes: number; taint: number } {
  const board = boardFromFen(fen);
  const table = new TsumeTable();
  const search = new LeafDfPn(new GungiTsumeProblem(board, rules), plies, budget, rules, table);
  let verdict: Verdict;
  try {
    const [pn, dn] = search.searchRoot(board);
    verdict = pn === 0 ? 'MATE' : dn === 0 ? 'NO_MATE' : 'UNKNOWN';
  } catch (err) {
    if (!(err instanceof BudgetExhausted)) throw err;
    verdict = 'UNKNOWN';
  }
  return { verdict, nodes: search.nodes, taint: table.tainted.size };
}

test('parity_with_python_5_plies', () => {
  const { schema, plies, budget, rows } = JSON.parse(readFileSync(PARITY5_FIXTURE_PATH, 'utf8')) as Parity5Fixture;
  assert.deepEqual([schema, plies, budget], ['kom1413-tsume5-parity/1', 5, 1000]);
  assert.equal(rows.length, 196);
  // The rows reach the taint rule, and a with-line solve that runs out of
  // budget where the proof-only one does not (the K657 child).
  assert.ok(rows.some((row) => row.taint > 0));
  assert.ok(rows.some((row) => row.proof_verdict === 'MATE' && row.line_verdict === 'UNKNOWN'));
  for (const rules of [0, 1] as const) {
    const ofRules = rows.filter((row) => row.rules === rules);
    // A proof-only solve that runs out of budget (corpus[138]).
    assert.ok(
      ofRules.some((row) => row.proof_verdict === 'UNKNOWN'),
      `no proof-only UNKNOWN row under rules ${rules}`,
    );
    // Tainted rows from at least two corpus roots; F9B, a constructed root,
    // does not count.
    const taintedRoots = new Set<number>();
    for (const row of ofRules) {
      const match = CORPUS_ROOT.exec(row.name);
      if (row.taint > 0 && match !== null) taintedRoots.add(Number(match[1]));
    }
    assert.ok(
      taintedRoots.size >= 2,
      `tainted rows under rules ${rules} come from corpus roots ${JSON.stringify([...taintedRoots])} only`,
    );
  }

  for (const row of rows) {
    assert.ok(row.rules === 0 || row.rules === 1, `unknown rules value ${String(row.rules)} on ${row.name}: ${row.fen}`);
    const rules: RulesProfile = row.rules === 0 ? 'komugi' : 'ligungi';
    const where = `mismatch on ${row.name} (rules=${row.rules}): ${row.fen}`;
    const proof = verifyOpponentMate(boardFromFen(row.fen), rules, budget, { maxPlies: plies, withLine: false });
    const withLine = verifyOpponentMate(boardFromFen(row.fen), rules, budget, { maxPlies: plies, withLine: true });
    const tainted = taintSearch(row.fen, rules, plies, budget);
    assert.deepEqual(
      [tainted.verdict, tainted.nodes],
      [proof.verdict, proof.nodes],
      `taint search != proof-only solve on ${row.name} (rules=${row.rules}): ${row.fen}`,
    );
    assert.deepEqual(
      {
        proof_verdict: proof.verdict,
        proof_nodes: proof.nodes,
        line_verdict: withLine.verdict,
        line_nodes: withLine.nodes,
        line: withLine.line,
        taint: tainted.taint,
      },
      {
        proof_verdict: row.proof_verdict,
        proof_nodes: row.proof_nodes,
        line_verdict: row.line_verdict,
        line_nodes: row.line_nodes,
        line: row.line,
        taint: row.taint,
      },
      where,
    );
  }
});
