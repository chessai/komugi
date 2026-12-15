// KOM-1373 (KOM-1355 Unit 6a): tests for check.ts's generateCheckingMoves.
// matches_filter_oracle_corpus cross-checks against an independent inline
// filter (never check.ts's own code) over Unit 2a's corpus, anchored to
// Python's cross-language total of 15300 (tickets/KOM-1373.md, advisor
// decision 2). The six literal tests below it pin exact SAN lists the
// advisor checked against Python on the base (decision 3).

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { applyMove } from '../src/apply.ts';
import { cellIndex, makeCode } from '../src/board.ts';
import type { Board } from '../src/board.ts';
import { MARSHAL } from '../src/constants.ts';
import { boardFromFen } from '../src/fen.ts';
import { generateRecords } from '../src/movegen.ts';
import { toRulesConfig } from '../src/rules_config.ts';
import type { RulesProfile } from '../src/rules_config.ts';
import { buildSan } from '../src/san.ts';
import { inCheck } from '../src/terminal.ts';
import { generateCheckingMoves } from '../src/check.ts';

const CORPUS_URL = new URL('./fixtures/kom1355_checking_corpus.jsonl', import.meta.url);
const REALISTIC_URL = new URL('./fixtures/kom1355_realistic.json', import.meta.url);

const PROFILES: readonly RulesProfile[] = ['komugi', 'ligungi'];

// The board of a FEN that validateFen rejects for its marshals (two of one
// colour, or one under another piece): parsed with a soldier in each
// marshal's place, then every marshal put back straight into its cell.
function uncheckedBoard(fen: string): Board {
  const [placement, ...rest] = fen.split(' ') as [string, ...string[]];
  const soldiers = placement.replaceAll('m', 'd').replaceAll('M', 'D');
  const board = boardFromFen([soldiers, ...rest].join(' '));
  placement.split('/').forEach((rank, r) => {
    let column = 0;
    for (const token of rank.match(/\|[^|]+\||[0-9]|[A-Za-z]/g) ?? []) {
      if (/^[0-9]$/.test(token)) {
        column += Number(token);
        continue;
      }
      token.replaceAll('|', '').split(':').forEach((letter, tier) => {
        if (letter.toLowerCase() !== 'm') return;
        board.cells[cellIndex(r, 8 - column, tier)] = makeCode(MARSHAL, letter === 'M' ? 0 : 1);
      });
      column += 1;
    }
  });
  return board;
}

// uncheckedBoard agrees with the real parser wherever the parser accepts.
test('unchecked_board_matches_parser', () => {
  for (const fen of ['4m4/4G4/9/9/9/9/9/9/8M -/- w 3 - 40', '8m/9/8|n:w|/7|K:M|C/9/9/9/9/9 -/- w 3 - 40']) {
    assert.deepEqual(uncheckedBoard(fen).cells, boardFromFen(fen).cells, fen);
  }
  assert.throws(() => boardFromFen('9/9/9/9/4|m:G|4/9/9/m8/8M -/- w 3 - 40'), /Invalid FEN/);
});

// Independent of check.ts: built straight from the three cited primitives,
// so a bug check.ts shares with this filter would not slip past both.
function independentCheckingIds(board: Board, defenderColor: number, profile: RulesProfile): number[] {
  const config = toRulesConfig(profile);
  const ids: number[] = [];
  for (const rec of generateRecords(board, config)) {
    const child = board.copy();
    applyMove(child, rec.struct);
    if (inCheck(child, defenderColor, config)) {
      ids.push(rec.id);
    }
  }
  return ids;
}

test('matches_filter_oracle_corpus', () => {
  const lines = readFileSync(CORPUS_URL, 'utf8').split('\n').filter((line) => line.trim().length > 0);
  assert.ok(lines.length >= 2000, `expected >= 2000 FENs, got ${lines.length}`);

  let total = 0;
  for (const line of lines) {
    const { fen } = JSON.parse(line) as { fen: string };
    for (const profile of PROFILES) {
      const board = boardFromFen(fen);
      const defenderColor = 1 - board.turn;
      const actual = generateCheckingMoves(board, defenderColor, profile).map((rec) => rec.id);
      const expected = independentCheckingIds(boardFromFen(fen), defenderColor, profile);
      assert.deepEqual(actual, expected, `mismatch on ${fen} (profile=${profile})`);
      total += actual.length;
    }
  }
  assert.equal(total, 15300);
});

function sansFor(fen: string, profile: RulesProfile): string[] {
  const board = boardFromFen(fen);
  return generateCheckingMoves(board, 1 - board.turn, profile).map((rec) => buildSan(board, rec.struct));
}

test('discovered_check', () => {
  const fen = '4m4/9/4I4/9/4G4/9/9/9/8M -/- w 3 - 40';
  const expected = [
    '中(3-5-1)(2-6-1)', '中(3-5-1)(1-7-1)', '中(3-5-1)(2-5-1)', '中(3-5-1)(2-4-1)',
    '中(3-5-1)(1-3-1)', '中(3-5-1)(3-6-1)', '中(3-5-1)(3-4-1)', '中(3-5-1)(4-6-1)',
    '中(3-5-1)(5-7-1)', '中(3-5-1)(6-8-1)', '中(3-5-1)(7-9-1)', '中(3-5-1)(4-4-1)',
    '中(3-5-1)(5-3-1)', '中(3-5-1)(6-2-1)', '中(3-5-1)(7-1-1)', '大(5-5-1)(3-5-2)付',
  ];
  assert.deepEqual(sansFor(fen, 'komugi'), expected);
  assert.deepEqual(sansFor(fen, 'ligungi'), expected);
});

test('uncovered_check', () => {
  const fen = '4m4/9/4|G:T|4/9/9/9/9/9/8M -/- w 3 - 40';
  const expected = [
    '謀(3-5-2)(2-6-1)', '謀(3-5-2)(1-7-1)', '謀(3-5-2)(2-4-1)',
    '謀(3-5-2)(1-3-1)', '謀(3-5-2)(4-5-1)', '謀(3-5-2)(5-5-1)',
  ];
  assert.deepEqual(sansFor(fen, 'komugi'), expected);
  assert.deepEqual(sansFor(fen, 'ligungi'), expected);
});

test('profile_divergent_in_check', () => {
  const fen = '9/2m6/2|d:d:d|6/9/4|D:A|4/9/9/9/8M -/- w 3 - 40';
  assert.deepEqual(sansFor(fen, 'komugi'), ['帥(9-1-1)(8-2-1)', '帥(9-1-1)(8-1-1)', '帥(9-1-1)(9-2-1)']);
  assert.deepEqual(sansFor(fen, 'ligungi'), []);
});

test('arata_betrayal_checking_drop', () => {
  const fen =
    '|g:m|d1k4|t:s|/1|j:A|d1swfrw/1d6i/3F3d1/5N3/9/RINS3W1/2DA3MF/1C1|R:G|S1DJD J1W1N1D1K1T1/j1n3r1f1c1a2 w 3 - 27';
  const expected = [
    '弓(2-8-2)(3-8-2)付', '新小(2-8-3)付', '新侍(2-8-3)付',
    '新槍(2-8-3)付', '新謀(2-8-3)付', '新謀(2-8-3)返小',
  ];
  assert.deepEqual(sansFor(fen, 'komugi'), expected);
  assert.deepEqual(sansFor(fen, 'ligungi'), expected);
});

test('jumper_blocker_discovered_check', () => {
  const whiteFen = '9/9/4m4/4S4/4|S:S|4/4C4/9/9/8M -/- w 3 - 40';
  const whiteExpected = [
    '忍(5-5-2)(4-6-1)', '忍(5-5-2)(3-7-1)', '忍(5-5-2)(2-8-1)', '忍(5-5-2)(4-4-1)',
    '忍(5-5-2)(3-3-1)', '忍(5-5-2)(2-2-1)', '忍(5-5-2)(6-6-1)', '忍(5-5-2)(7-7-1)',
    '忍(5-5-2)(8-8-1)', '忍(5-5-2)(6-4-1)', '忍(5-5-2)(7-3-1)', '忍(5-5-2)(8-2-1)',
  ];
  assert.deepEqual(sansFor(whiteFen, 'komugi'), whiteExpected);
  assert.deepEqual(sansFor(whiteFen, 'ligungi'), whiteExpected);

  const blackFen = 'm8/9/9/4c4/4|s:s|4/4s4/4M4/9/9 -/- b 3 - 40';
  const blackExpected = [
    '忍(5-5-2)(6-4-1)', '忍(5-5-2)(7-3-1)', '忍(5-5-2)(8-2-1)', '忍(5-5-2)(6-6-1)',
    '忍(5-5-2)(7-7-1)', '忍(5-5-2)(8-8-1)', '忍(5-5-2)(4-4-1)', '忍(5-5-2)(3-3-1)',
    '忍(5-5-2)(2-2-1)', '忍(5-5-2)(4-6-1)', '忍(5-5-2)(3-7-1)', '忍(5-5-2)(2-8-1)',
  ];
  assert.deepEqual(sansFor(blackFen, 'komugi'), blackExpected);
  assert.deepEqual(sansFor(blackFen, 'ligungi'), blackExpected);
});

test('archer_wing_discovered_check', () => {
  const whiteFen = '9/9/4m4/4|S:S|4/5A3/9/9/9/8M -/- w 3 - 40';
  const whiteExpected = [
    '忍(4-5-2)(3-6-1)', '忍(4-5-2)(2-7-1)', '忍(4-5-2)(1-8-1)', '忍(4-5-2)(3-4-1)',
    '忍(4-5-2)(2-3-1)', '忍(4-5-2)(1-2-1)', '忍(4-5-2)(5-6-1)', '忍(4-5-2)(6-7-1)', '忍(4-5-2)(7-8-1)',
  ];
  assert.deepEqual(sansFor(whiteFen, 'komugi'), whiteExpected);
  assert.deepEqual(sansFor(whiteFen, 'ligungi'), whiteExpected);

  const blackFen = 'm8/9/9/9/3a5/4|s:s|4/4M4/9/9 -/- b 3 - 40';
  const blackExpected = [
    '忍(6-5-2)(7-4-1)', '忍(6-5-2)(8-3-1)', '忍(6-5-2)(9-2-1)', '忍(6-5-2)(7-6-1)',
    '忍(6-5-2)(8-7-1)', '忍(6-5-2)(9-8-1)', '忍(6-5-2)(5-4-1)', '忍(6-5-2)(4-3-1)', '忍(6-5-2)(3-2-1)',
  ];
  assert.deepEqual(sansFor(blackFen, 'komugi'), blackExpected);
  assert.deepEqual(sansFor(blackFen, 'ligungi'), blackExpected);
});

// KOM-1374 (KOM-1355 Unit 6b): perf_ratio_children (S7) -- the fast path
// over s5p50's 250 children must beat the oracle by at least 4x.
test('perf_ratio_children', () => {
  const realistic = JSON.parse(readFileSync(REALISTIC_URL, 'utf8')) as Record<string, string>;
  const root = boardFromFen(realistic.s5p50!);

  const children: Board[] = [];
  for (const rec of generateRecords(root, 'ligungi')) {
    const child = root.copy();
    applyMove(child, rec.struct);
    children.push(child);
  }
  assert.equal(children.length, 250);

  for (const child of children) {
    const defenderColor = 1 - child.turn;
    const actual = generateCheckingMoves(child, defenderColor, 'ligungi').map((rec) => rec.id);
    const expected = independentCheckingIds(child, defenderColor, 'ligungi');
    assert.deepEqual(actual, expected);
  }

  let bestFast = Infinity;
  let bestOracle = Infinity;
  for (let round = 0; round < 5; round++) {
    const t0 = performance.now();
    for (const child of children) {
      generateCheckingMoves(child, 1 - child.turn, 'ligungi');
    }
    const t1 = performance.now();
    for (const child of children) {
      independentCheckingIds(child, 1 - child.turn, 'ligungi');
    }
    const t2 = performance.now();
    bestFast = Math.min(bestFast, t1 - t0);
    bestOracle = Math.min(bestOracle, t2 - t1);
  }

  const ratio = bestOracle / bestFast;
  console.log(`perf_ratio_children: ${ratio.toFixed(2)}x (oracle ${bestOracle.toFixed(1)} ms, fast ${bestFast.toFixed(1)} ms)`);
  assert.ok(ratio >= 4.0, `ratio ${ratio} < 4.0`);
});

// KOM-1374: matches_filter_oracle_children -- every 25th corpus root plus
// one applyMove child per generateRecords record, both profiles, against
// the cross-language anchors (Python generate_checking_moves under rules
// 0/1 gives the same numbers).
test('matches_filter_oracle_children', () => {
  const lines = readFileSync(CORPUS_URL, 'utf8').split('\n').filter((line) => line.trim().length > 0);
  const roots: string[] = [];
  for (let i = 0; i < lines.length; i++) {
    if (i % 25 === 0) {
      const { fen } = JSON.parse(lines[i]!) as { fen: string };
      roots.push(fen);
    }
  }
  assert.equal(roots.length, 84);

  for (const profile of PROFILES) {
    let positions = 0;
    let totalChecks = 0;
    for (const fen of roots) {
      const root = boardFromFen(fen);
      const boards: Board[] = [root];
      for (const rec of generateRecords(root, profile)) {
        const child = root.copy();
        applyMove(child, rec.struct);
        boards.push(child);
      }
      for (const board of boards) {
        const defenderColor = 1 - board.turn;
        const actual = generateCheckingMoves(board, defenderColor, profile).map((rec) => rec.id);
        const expected = independentCheckingIds(board, defenderColor, profile);
        assert.deepEqual(actual, expected, `mismatch on root=${fen} (profile=${profile})`);
        positions += 1;
        totalChecks += actual.length;
      }
    }
    if (profile === 'komugi') {
      assert.equal(positions, 14855);
      assert.equal(totalChecks, 81492);
    } else {
      assert.equal(positions, 14669);
      assert.equal(totalChecks, 50368);
    }
  }
});

// KOM-1374: fallback_paths_match_oracle -- every condition that sends
// generateCheckingMoves back to the 6a oracle (decision 2a), each checked
// against independentCheckingIds (or, for the P0/ligungi case, that both
// functions throw the same error).
test('fallback_paths_match_oracle', () => {
  function idsFor(fen: string, defenderColor: number, profile: RulesProfile): number[] {
    return generateCheckingMoves(uncheckedBoard(fen), defenderColor, profile).map((rec) => rec.id);
  }

  // P0, buried marshal, komugi.
  const p0Cases: ReadonlyArray<{ fen: string; defender: number; sans: string[] }> = [
    {
      fen: '9/9/9/9/4|m:G|4/9/9/m8/8M -/- w 3 - 40',
      defender: 1,
      sans: [
        '大(5-5-2)(4-6-1)', '大(5-5-2)(4-5-1)', '大(5-5-2)(3-5-1)', '大(5-5-2)(2-5-1)', '大(5-5-2)(1-5-1)',
        '大(5-5-2)(4-4-1)', '大(5-5-2)(5-6-1)', '大(5-5-2)(5-7-1)', '大(5-5-2)(5-8-1)', '大(5-5-2)(5-9-1)',
        '大(5-5-2)(5-4-1)', '大(5-5-2)(5-3-1)', '大(5-5-2)(5-2-1)', '大(5-5-2)(5-1-1)', '大(5-5-2)(6-6-1)',
        '大(5-5-2)(6-5-1)', '大(5-5-2)(7-5-1)', '大(5-5-2)(8-5-1)', '大(5-5-2)(9-5-1)', '大(5-5-2)(6-4-1)',
      ],
    },
    {
      fen: '9/9/9/9/4|M:g|4/9/9/M8/9 -/- b 3 - 40',
      defender: 0,
      sans: [
        '大(5-5-2)(6-4-1)', '大(5-5-2)(6-5-1)', '大(5-5-2)(7-5-1)', '大(5-5-2)(8-5-1)', '大(5-5-2)(9-5-1)',
        '大(5-5-2)(6-6-1)', '大(5-5-2)(5-4-1)', '大(5-5-2)(5-3-1)', '大(5-5-2)(5-2-1)', '大(5-5-2)(5-1-1)',
        '大(5-5-2)(5-6-1)', '大(5-5-2)(5-7-1)', '大(5-5-2)(5-8-1)', '大(5-5-2)(5-9-1)', '大(5-5-2)(4-4-1)',
        '大(5-5-2)(4-5-1)', '大(5-5-2)(3-5-1)', '大(5-5-2)(2-5-1)', '大(5-5-2)(1-5-1)', '大(5-5-2)(4-6-1)',
      ],
    },
  ];
  for (const { fen, defender, sans } of p0Cases) {
    const board = uncheckedBoard(fen);
    const actual = generateCheckingMoves(board, defender, 'komugi').map((rec) => buildSan(board, rec.struct));
    assert.deepEqual(actual, sans, `mismatch on ${fen}`);
    assert.deepEqual(
      idsFor(fen, defender, 'komugi'),
      independentCheckingIds(uncheckedBoard(fen), defender, 'komugi'),
      `oracle mismatch on ${fen}`,
    );

    // P0 under ligungi: both FENs throw, for both functions.
    const isBuriedMarshal = (err: unknown): boolean => err instanceof Error && err.message.startsWith('buried marshal');
    assert.throws(() => generateCheckingMoves(uncheckedBoard(fen), defender, 'ligungi'), isBuriedMarshal);
    assert.throws(() => independentCheckingIds(uncheckedBoard(fen), defender, 'ligungi'), isBuriedMarshal);
  }

  // Pre-check.
  const preCheckFen = '4m4/4G4/9/9/9/9/9/9/8M -/- w 3 - 40';
  const preCheckSans = [
    '大(2-5-1)(1-6-1)', '大(2-5-1)(1-4-1)', '大(2-5-1)(2-6-1)', '大(2-5-1)(2-4-1)', '大(2-5-1)(3-5-1)',
    '大(2-5-1)(4-5-1)', '大(2-5-1)(5-5-1)', '大(2-5-1)(6-5-1)', '大(2-5-1)(7-5-1)', '大(2-5-1)(8-5-1)',
    '大(2-5-1)(9-5-1)', '帥(9-1-1)(8-2-1)', '帥(9-1-1)(8-1-1)', '帥(9-1-1)(9-2-1)',
  ];
  for (const profile of PROFILES) {
    const board = boardFromFen(preCheckFen);
    const actual = generateCheckingMoves(board, 1, profile).map((rec) => buildSan(board, rec.struct));
    assert.deepEqual(actual, preCheckSans, `pre-check mismatch (profile=${profile})`);
    assert.deepEqual(
      idsFor(preCheckFen, 1, profile),
      independentCheckingIds(boardFromFen(preCheckFen), 1, profile),
      `pre-check oracle mismatch (profile=${profile})`,
    );
  }

  // Draft.
  const draftFen = '4m4/9/9/9/9/9/9/9/4M4 G1D1/g1 w 3 w 5';
  const draftSans = ['新大(7-5-1)', '新大(7-5-1)終', '新大(8-5-1)', '新大(8-5-1)終'];
  for (const profile of PROFILES) {
    const board = boardFromFen(draftFen);
    const actual = generateCheckingMoves(board, 1, profile).map((rec) => buildSan(board, rec.struct));
    assert.deepEqual(actual, draftSans, `draft mismatch (profile=${profile})`);
    assert.deepEqual(
      idsFor(draftFen, 1, profile),
      independentCheckingIds(boardFromFen(draftFen), 1, profile),
      `draft oracle mismatch (profile=${profile})`,
    );
  }

  // Defender = side to move.
  const defMoverFen = '4m4/9/9/9/4g4/9/9/4G4/4M4 -/- w 3 - 40';
  const defMoverKomugiSans = [
    '大(8-5-1)(7-6-1)', '大(8-5-1)(7-4-1)', '大(8-5-1)(8-6-1)', '大(8-5-1)(8-7-1)', '大(8-5-1)(8-8-1)',
    '大(8-5-1)(8-9-1)', '大(8-5-1)(8-4-1)', '大(8-5-1)(8-3-1)', '大(8-5-1)(8-2-1)', '大(8-5-1)(8-1-1)',
    '大(8-5-1)(9-6-1)', '大(8-5-1)(9-4-1)',
  ];
  {
    const board = boardFromFen(defMoverFen);
    const actual = generateCheckingMoves(board, 0, 'komugi').map((rec) => buildSan(board, rec.struct));
    assert.deepEqual(actual, defMoverKomugiSans, 'defender=side-to-move komugi mismatch');
    assert.deepEqual(
      idsFor(defMoverFen, 0, 'komugi'),
      independentCheckingIds(boardFromFen(defMoverFen), 0, 'komugi'),
      'defender=side-to-move komugi oracle mismatch',
    );

    const ligungiBoard = boardFromFen(defMoverFen);
    const ligungiActual = generateCheckingMoves(ligungiBoard, 0, 'ligungi').map((rec) => buildSan(ligungiBoard, rec.struct));
    assert.deepEqual(ligungiActual, [], 'defender=side-to-move ligungi mismatch');
    assert.deepEqual(
      idsFor(defMoverFen, 0, 'ligungi'),
      independentCheckingIds(boardFromFen(defMoverFen), 0, 'ligungi'),
      'defender=side-to-move ligungi oracle mismatch',
    );
  }
});

// KOM-1395 (KOM-1374 review follow-up): the duplicate-top-marshal fallback
// throws under ligungi for both generateCheckingMoves and the oracle.
test('fallback_duplicate_top_marshal', () => {
  const fen = '9/9/9/9/m7m/9/9/1G7/4M4 -/- w 3 - 40';
  const expected = [
    '大(8-8-1)(7-9-1)', '大(8-8-1)(6-8-1)', '大(8-8-1)(5-8-1)',
    '大(8-8-1)(4-8-1)', '大(8-8-1)(8-9-1)', '大(8-8-1)(9-9-1)',
  ];
  const sans = (profile: RulesProfile): string[] => {
    const board = uncheckedBoard(fen);
    return generateCheckingMoves(board, 1, profile).map((rec) => buildSan(board, rec.struct));
  };
  assert.deepEqual(sans('komugi'), expected);
  assert.deepEqual(
    generateCheckingMoves(uncheckedBoard(fen), 1, 'komugi').map((rec) => rec.id),
    independentCheckingIds(uncheckedBoard(fen), 1, 'komugi'),
  );

  assert.throws(() => sans('ligungi'), /duplicate top marshal/);
  assert.throws(
    () => generateCheckingMoves(uncheckedBoard(fen), 1, 'ligungi').map((rec) => rec.id),
    /duplicate top marshal/,
  );
  assert.throws(() => independentCheckingIds(uncheckedBoard(fen), 1, 'ligungi'), /duplicate top marshal/);
});

// KOM-1395 (KOM-1374 review follow-up): the R[to] candidate rule -- a
// capturing move lowers the destination tier, and dropping the rule (or
// checking the origin square in its place) loses the capture move.
test('candidate_rule_capture_lowers_destination', () => {
  const fen = '8m/9/8|n:w|/7|K:M|C/9/9/9/9/9 -/- w 3 - 40';
  const komugiExpected = ['帥(4-2-2)(2-2-1)', '帥(4-2-2)(3-1-3)付', '帥(4-2-2)取(3-1-1)'];
  const ligungiExpected = ['帥(4-2-2)(3-1-3)付', '帥(4-2-2)取(3-1-1)'];
  assert.deepEqual(sansFor(fen, 'komugi'), komugiExpected);
  assert.deepEqual(sansFor(fen, 'ligungi'), ligungiExpected);
  for (const profile of PROFILES) {
    assert.deepEqual(
      generateCheckingMoves(boardFromFen(fen), 1, profile).map((rec) => rec.id),
      independentCheckingIds(boardFromFen(fen), 1, profile),
    );
  }
});

// KOM-1395 (KOM-1374 review follow-up): the revealed tier-3 piece, not the
// bottom piece, generates all 15 checking moves (h-2 tier and bottom-piece
// mutants return []).
test('candidate_rule_revealed_tier', () => {
  const fen = '9/4m4/9/9/4|w:K:S|4/9/9/9/8M -/- w 3 - 40';
  const expected = [
    '忍(5-5-3)(4-6-1)', '忍(5-5-3)(3-7-1)', '忍(5-5-3)(2-8-1)', '忍(5-5-3)(1-9-1)',
    '忍(5-5-3)(4-4-1)', '忍(5-5-3)(3-3-1)', '忍(5-5-3)(2-2-1)', '忍(5-5-3)(1-1-1)',
    '忍(5-5-3)(6-6-1)', '忍(5-5-3)(7-7-1)', '忍(5-5-3)(8-8-1)', '忍(5-5-3)(9-9-1)',
    '忍(5-5-3)(6-4-1)', '忍(5-5-3)(7-3-1)', '忍(5-5-3)(8-2-1)',
  ];
  for (const profile of PROFILES) {
    assert.deepEqual(sansFor(fen, profile), expected);
    assert.deepEqual(
      generateCheckingMoves(boardFromFen(fen), 1, profile).map((rec) => rec.id),
      independentCheckingIds(boardFromFen(fen), 1, profile),
    );
  }
});
