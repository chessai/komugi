#!/usr/bin/env node
// KOM-1471: G2, the generator of the root own-mate tier's fixtures
// (test/fixtures/kom1471_tier.json). Every position comes from G1
// (test/support/kom1471_roots.ts), the seeded generator of synthetic games:
// nothing is taken from a recorded game. The lines and node counts are the
// solvers' own, called here directly, so the fixtures do not repeat what the
// tier (src/search/root_tier.ts) says; only tier5's last filter runs it.
//
// Usage: node tools/kom1471_tier_fixtures.mjs [--out FILE]
//   (default: test/fixtures/kom1471_tier.json; a few minutes)
//
// test/kom1471_root_tier.test.ts checks the committed file, and under
// KOM_FULL_REGRESSION=1 makes it again and compares.

import { writeFileSync } from 'node:fs';
import process from 'node:process';
import { fileURLToPath, pathToFileURL } from 'node:url';

import { decodeAction } from '../src/actions.ts';
import { colorOf, typeIndex } from '../src/board.ts';
import { ACTION_SIZE, ADVANCED_POSITION, MARSHAL, WHITE } from '../src/constants.ts';
import { makeFakeEvaluator } from '../src/fake_evaluator.ts';
import { boardFromFen, boardToFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { decodeMateWasm } from '../src/mate.ts';
import { RepetitionRule } from '../src/repetition.ts';
import { rootGame } from '../src/root.ts';
import { buildSan, resolveSan } from '../src/san.ts';
import { compileMateWasm, wasmMateSolver } from '../src/search/intree_mate.ts';
import { search } from '../src/search/search.ts';
import { MatchGameState } from '../src/search/state.ts';
import { MatchTree } from '../src/search/tree.ts';
import { inCheck } from '../src/terminal.ts';
import { ownMateWitness, verifyOpponentMate } from '../src/tsume.ts';
import { actionIds, G1 } from '../test/support/kom1471_roots.ts';

export const FIRST_SEED = 14710100;
export const SEEDS = 2000;
const POST = 60;
const TIER5_PER_PROFILE = 3;

// The tier's budgets, restated: the pre-check, then the 3-ply and the 5-ply
// line search.
const PRECHECK_NODES = 2000;
const LINE3_NODES = 1000;
const LINE5_NODES = 6000;

// engine.ts's match configuration, at the Casual level's 100 playouts.
export const SEARCH_CONFIG = {
  num_actions: ACTION_SIZE,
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

export const MATE_MODULE = compileMateWasm(decodeMateWasm());

const fakeEvaluator = makeFakeEvaluator(ACTION_SIZE);

// One product-like search at `game`: discovery, the drop-mate defence, and
// the in-tree check with the tier, over the fake evaluator.
export function tierSearch(game) {
  const tree = new MatchTree(SEARCH_CONFIG, fakeEvaluator);
  const state = new MatchGameState(game, { minPlacements: 10, isRoot: true });
  return search(tree, state, SEARCH_CONFIG, {
    discovery: true,
    dropMateDefence: true,
    inTreeMate: {
      plies: 5,
      budget: 500,
      solver: () => wasmMateSolver(MATE_MODULE),
      rootOwnMate: true,
      historyPresent: true,
    },
  });
}

// The side that has won, or null (the game goes on, or is drawn).
export function winnerOf(game) {
  const [white, black] = game.winState();
  return white === 1 ? 0 : black === 1 ? 1 : null;
}

export function isOver(game) {
  return game.winState().some((v) => v !== 0);
}

function bothMarshals(board) {
  let white = 0;
  let black = 0;
  for (const code of board.cells) {
    if (code === 0 || typeIndex(code) !== MARSHAL) continue;
    if (colorOf(code) === WHITE) white += 1;
    else black += 1;
  }
  return white === 1 && black === 1;
}

function winsAtOnce(game) {
  const mover = game.board.turn;
  return actionIds(game.validMoves()).some((action) => {
    game.play(action);
    const wins = winnerOf(game) === mover;
    game.undo();
    return wins;
  });
}

function solve(game, nodes, maxPlies) {
  return verifyOpponentMate(game.board.copy(), game.config, nodes, { maxPlies });
}

// The tier's steps by their definition: the line and each attempt's nodes.
function tierLine(game) {
  const three = solve(game, LINE3_NODES, 3);
  if (three.verdict === 'MATE' && three.line.length > 0) return { line: three.line, n3: three.nodes, n5: 0 };
  const five = solve(game, LINE5_NODES, 5);
  const line = five.verdict === 'MATE' && five.line.length > 0 ? five.line : null;
  return { line, n3: three.nodes, n5: five.nodes };
}

// The legal actions whose SAN is `san`.
function actionsWithSan(game, san) {
  return actionIds(game.validMoves()).filter(
    (action) => buildSan(game.board, decodeAction(game.board, action, game.config).struct) === san,
  );
}

// tier5's filter (f): after `action`, every legal reply meets an answer found
// before the playouts; and always taking the defender's lowest-id reply, the
// attacker wins within 5 plies of the game, `action` included.
function keepsTheDistance(game, action) {
  const attacker = game.board.turn;
  game.play(action);
  try {
    for (const reply of actionIds(game.validMoves())) {
      game.play(reply);
      const instant = !isOver(game) && tierSearch(game).playoutsUsed === 0;
      game.undo();
      if (!instant) return false;
    }
    let plies = 0;
    try {
      while (!isOver(game) && plies < 4) {
        const next = game.board.turn === attacker ? tierSearch(game).action : actionIds(game.validMoves())[0];
        game.play(next);
        plies += 1;
      }
      return winnerOf(game) === attacker;
    } finally {
      for (; plies > 0; plies--) game.undo();
    }
  } finally {
    game.undo();
  }
}

// The lowest-id checking move that mates within 5: the defender has a reply,
// and after every reply a 3-ply mate is proven. `within3`: a mate in one
// follows every reply. Null when no checking move does.
function lowestMatingCheck(game) {
  const verdictAt = (maxPlies) => {
    try {
      return isOver(game) ? 'OVER' : solve(game, 4000, maxPlies).verdict;
    } catch {
      return 'REFUSED'; // the attacker can take the marshal: not a mate search
    }
  };
  for (const action of actionIds(game.validMoves())) {
    game.play(action);
    let found = null;
    if (!isOver(game) && inCheck(game.board, game.board.turn, game.config)) {
      let within3 = true;
      const replies = actionIds(game.validMoves());
      const mates = replies.every((reply) => {
        game.play(reply);
        const ok = verdictAt(3) === 'MATE';
        if (ok && verdictAt(1) !== 'MATE') within3 = false;
        game.undo();
        return ok;
      });
      if (replies.length > 0 && mates) found = { action, within3 };
    }
    game.undo();
    if (found !== null) return found;
  }
  return null;
}

// What this position is a fixture of, given what is still wanted.
function classify(game, profile, precheck, wants) {
  const out = {};
  const board = game.board;
  if (board.draftW !== 0 || board.draftB !== 0 || !bothMarshals(board)) return out; // (a)
  if (inCheck(board, 1 - board.turn, game.config)) {
    if (profile === 'komugi' && wants.capture) out.capture = {};
    return out;
  }
  const pre = precheck(board, game.config, 5, PRECHECK_NODES, profile);
  if (pre.verdict !== 'MATE') return out; // (e)
  if (game.config.plyCap !== null && !(game.turns + 5 < game.config.plyCap)) return out; // (d)
  if (game.repeatedKeyWithin(10)) return out; // (d)
  if (winsAtOnce(game)) return out; // (b)
  const { line, n3, n5 } = tierLine(game);
  const nodes = { n0: pre.nodes, n3, n5 };
  if (line === null) {
    if (wants.giveUp) out.giveUp = nodes;
    return out;
  }
  const matches = actionsWithSan(game, line[0]);
  if (matches.length !== 1) return out;
  const tierAction = matches[0];
  const record = { line, tierAction, ...nodes };
  const own = ownMateWitness(board.copy(), game.config, 500)[0];
  if (line.length === 5 && own === null && wants.tier5 && keepsTheDistance(game, tierAction)) out.tier5 = record;
  if (line.length === 3 && profile === 'komugi' && own !== null && wants.tier3) out.tier3 = record;
  if (line.length === 3 && wants.trap3) {
    const lowest = lowestMatingCheck(game);
    if (lowest !== null && lowest.action !== tierAction && !lowest.within3) {
      out.trap3 = { ...record, lowestMatingCheck: lowest.action };
    }
  }
  return out;
}

// Runs G2 and returns the fixture file's content. Throws when the seeds do
// not give every kind.
export function buildTierFixtures({ seeds = SEEDS, log = () => {} } = {}) {
  const precheck = wasmMateSolver(MATE_MODULE);
  const tier5 = { komugi: [], ligungi: [] };
  const first = { tier3: null, trap3: null, capture: null, giveUp: null };
  const done = () =>
    Object.values(tier5).every((found) => found.length === TIER5_PER_PROFILE) &&
    Object.values(first).every((found) => found !== null);

  let used = 0;
  for (; used < seeds && !done(); used++) {
    const seed = FIRST_SEED + used;
    const profile = used % 2 === 0 ? 'komugi' : 'ligungi';
    const root = G1(seed, profile, POST, 'plain');
    // G1 gives its last position; the ones on the way are its history's
    // prefixes, replayed on one game.
    const rule = profile === 'ligungi' ? RepetitionRule.FULL : RepetitionRule.PLACEMENT;
    const game = new Game(boardFromFen(ADVANCED_POSITION), rule, 1, profile);
    let tier5Here = false;
    for (const [ply, san] of root.history.entries()) {
      const postDraft = !game.board.draftW && !game.board.draftB;
      game.play(resolveSan(game.board, san));
      if (!postDraft) continue;
      const wants = {
        tier5: !tier5Here && tier5[profile].length < TIER5_PER_PROFILE,
        tier3: first.tier3 === null,
        trap3: first.trap3 === null,
        capture: first.capture === null,
        giveUp: first.giveUp === null,
      };
      const found = classify(game, profile, precheck, wants);
      for (const [kind, extra] of Object.entries(found)) {
        const record = { seed, profile, fen: boardToFen(game.board), history: root.history.slice(0, ply + 1), ...extra };
        const { stamp } = rootGame(record.fen, record.history, undefined, profile);
        if (stamp !== 'present') throw new Error(`seed ${seed} ply ${ply}: the history does not replay (${stamp})`);
        if (kind === 'tier5') {
          tier5[profile].push(record);
          tier5Here = true;
        } else {
          first[kind] = record;
        }
        log(`${kind}: seed ${seed}, ${profile}, ${record.history.length} plies`);
      }
    }
    if (boardToFen(game.board) !== root.fen) throw new Error(`seed ${seed}: the replay does not reach G1's position`);
  }
  if (!done()) {
    const counts = { komugi: tier5.komugi.length, ligungi: tier5.ligungi.length };
    throw new Error(`${seeds} seeds do not give every fixture: tier5 ${JSON.stringify(counts)}, missing ${
      Object.keys(first).filter((kind) => first[kind] === null).join(', ') || 'none'}`);
  }
  log(`${used} seeds`);
  return {
    generator: 'kom1471_tier_fixtures v1',
    tier5: [...tier5.komugi, ...tier5.ligungi],
    tier3: first.tier3,
    trap3: first.trap3,
    captureRoots: [first.capture],
    giveUp: first.giveUp,
  };
}

// One record per line.
export function formatFixtures(fixtures) {
  const list = (records) => `[\n${records.map((record) => `    ${JSON.stringify(record)}`).join(',\n')}\n  ]`;
  const entries = Object.entries(fixtures).map(
    ([key, value]) => `  ${JSON.stringify(key)}: ${Array.isArray(value) ? list(value) : JSON.stringify(value)}`,
  );
  return `{\n${entries.join(',\n')}\n}\n`;
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = process.argv.slice(2);
  if (args.length !== 0 && !(args.length === 2 && args[0] === '--out')) {
    process.stderr.write('usage: kom1471_tier_fixtures.mjs [--out FILE]\n');
    process.exit(2);
  }
  const out = args[1] ?? fileURLToPath(new URL('../test/fixtures/kom1471_tier.json', import.meta.url));
  writeFileSync(out, formatFixtures(buildTierFixtures({ log: (line) => process.stderr.write(`${line}\n`) })));
}
