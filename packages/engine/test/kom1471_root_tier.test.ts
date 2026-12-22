// KOM-1471: the root own-mate tier (src/search/root_tier.ts). Before the
// playouts it plays the first move of a proven forced mate of at most 5 plies
// that rootWin and dropMateOwn did not already play, and otherwise leaves the
// search as it is without the tier. The fixtures are synthetic positions from
// seeded generators (tools/kom1471_tier_fixtures.mjs); each carries its whole
// history from the start position. A case marked "every body" runs through
// both search generators: search(), and searchFastAsync at batch 1 (with a
// shouldStop, which is what sends batch 1 to the batched generator) and 8.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { ACTION_SIZE, ADVANCED_POSITION } from '../src/constants.ts';
import { WorkerEngine } from '../src/engine.ts';
import { makeFakeEvaluator, makeFakeMlhEvaluator } from '../src/fake_evaluator.ts';
import { boardFromFen, boardToFen } from '../src/fen.ts';
import { Game } from '../src/game.ts';
import { keyFor, RepetitionRule, squaresChanged, type RepetitionCounts } from '../src/repetition.ts';
import { rootGame } from '../src/root.ts';
import { RULES_PRESETS, type RulesConfig, type RulesProfile } from '../src/rules_config.ts';
import {
  mateProfileOf,
  wasmMateSolver,
  type InTreeMateOptions,
  type InTreeMateStats,
  type MateSolver,
} from '../src/search/intree_mate.ts';
import { resolveTierAction, rootTierGuard } from '../src/search/root_tier.ts';
import { search, searchFastAsync, type MatchResult, type SearchConfig, type SearchOptions } from '../src/search/search.ts';
import { MatchGameState, type MatchState } from '../src/search/state.ts';
import { MatchTree } from '../src/search/tree.ts';
import { inCheck } from '../src/terminal.ts';
import { verifyOpponentMate } from '../src/tsume.ts';
import {
  buildTierFixtures,
  FIRST_SEED,
  isOver,
  MATE_MODULE,
  SEARCH_CONFIG,
  SEEDS,
  tierSearch,
  winnerOf,
} from '../tools/kom1471_tier_fixtures.mjs';
import { actionIds, B1_ROOT_COUNT, b1Root, G1, type G1Profile } from './support/kom1471_roots.ts';

const FULL = process.env.KOM_FULL_REGRESSION === '1';

interface Root {
  seed: number;
  profile: G1Profile;
  fen: string;
  history: string[];
}
interface GiveUp extends Root {
  // The pre-check's nodes, then those of the 3-ply and the 5-ply line search.
  n0: number;
  n3: number;
  n5: number;
}
interface TierRoot extends GiveUp {
  line: string[];
  tierAction: number;
}
interface Fixtures {
  tier5: TierRoot[];
  tier3: TierRoot;
  trap3: TierRoot & { lowestMatingCheck: number };
  captureRoots: Root[];
  giveUp: GiveUp;
}

const FIXTURES = JSON.parse(readFileSync(new URL('./fixtures/kom1471_tier.json', import.meta.url), 'utf8')) as Fixtures;
const { tier5, tier3, trap3, captureRoots, giveUp } = FIXTURES;
const KOMUGI5 = tier5.filter((root) => root.profile === 'komugi');
const LIGUNGI5 = tier5.filter((root) => root.profile === 'ligungi');
const LONGEST = tier5.reduce((a, b) => (b.n5 > a.n5 ? b : a));

// ---- helpers ------------------------------------------------------------------

const BODIES = ['search', 'fast1', 'fast8'] as const;
type Body = (typeof BODIES)[number];

// Enough playouts to choose a move; a search the tier ends uses none.
const CONFIG: SearchConfig = { ...(SEARCH_CONFIG as SearchConfig), playouts: 16 };
const evaluator = makeFakeEvaluator(ACTION_SIZE);
const solver = (): MateSolver => wasmMateSolver(MATE_MODULE);

function gameOf(root: Root, rules: RulesProfile | RulesConfig = root.profile): Game {
  const { game, stamp } = rootGame(root.fen, root.history, undefined, rules);
  assert.equal(stamp, 'present');
  return game;
}

function stateOf(game: Game): MatchGameState {
  return new MatchGameState(game, { minPlacements: 10, isRoot: true });
}

async function run(
  body: Body,
  game: Game,
  mate: Partial<InTreeMateOptions> = {},
  extra: Partial<SearchOptions> = {},
): Promise<MatchResult & { inTreeMate: InTreeMateStats }> {
  const tree = new MatchTree(CONFIG, evaluator);
  const opts: SearchOptions = {
    discovery: true,
    dropMateDefence: true,
    ...(body === 'fast1' ? { shouldStop: () => false } : {}),
    ...extra,
    inTreeMate: { plies: 5, budget: 500, solver, clock: () => 0, rootOwnMate: true, historyPresent: true, ...mate },
  };
  const state = stateOf(game);
  const standing = (): unknown[] => [boardToFen(game.board), game.turns, game.repetitionCount(), state.isRoot];
  const before = standing();
  const result =
    body === 'search'
      ? search(tree, state, CONFIG, opts)
      : await searchFastAsync(tree, state, CONFIG, opts, body === 'fast1' ? 1 : 8);
  // Whatever the tier did, the caller's root is as it was.
  assert.deepEqual(standing(), before);
  assert.ok(result.inTreeMate !== undefined);
  return result as MatchResult & { inTreeMate: InTreeMateStats };
}

// The result without what the tier alone writes.
function bare(result: MatchResult): unknown {
  const stats = Object.entries(result.inTreeMate!).filter(([key]) => !key.startsWith('rootTier'));
  return { ...result, inTreeMate: Object.fromEntries(stats) };
}

// The tier played nothing, for `rootTier`'s reason, and the search is then
// the search without the tier: its move and every other output.
async function leavesTheSearchAlone(
  body: Body,
  makeGame: () => Game,
  rootTier: InTreeMateStats['rootTier'],
  mate: Partial<InTreeMateOptions> = {},
  extra: Partial<SearchOptions> = {},
): Promise<InTreeMateStats> {
  const on = await run(body, makeGame(), mate, extra);
  const off = await run(body, makeGame(), { ...mate, rootOwnMate: false }, extra);
  assert.equal(on.inTreeMate.rootTier, rootTier);
  assert.equal(on.inTreeMate.rootTierAction, null);
  assert.equal(off.inTreeMate.rootTier, 'off');
  assert.ok(on.playoutsUsed > 0);
  assert.equal(makeGame().validMoves()[on.action], 1);
  assert.deepEqual(bare(on), bare(off));
  return on.inTreeMate;
}

async function skips(
  body: Body,
  makeGame: () => Game,
  reason: InTreeMateStats['rootTierSkip'],
  mate: Partial<InTreeMateOptions> = {},
  extra: Partial<SearchOptions> = {},
): Promise<InTreeMateStats> {
  const stats = await leavesTheSearchAlone(body, makeGame, 'skipped', mate, extra);
  assert.equal(stats.rootTierSkip, reason);
  return stats;
}

function played(result: MatchResult, action: number, plies: number, nodes: number): void {
  const stats = result.inTreeMate!;
  assert.equal(stats.rootTier, 'played');
  assert.equal(stats.rootTierSkip, null);
  assert.equal(stats.rootTierPlies, plies);
  assert.equal(stats.rootTierAction, action);
  assert.equal(stats.rootTierNodes, nodes);
  assert.equal(result.action, action);
  assert.equal(result.playoutsUsed, 0);
  assert.equal(result.evaluationsUsed, 1);
  assert.equal(result.deadlineHit, false);
  assert.equal(stats.checks, 0, 'a tree node was checked');
}

// The root's game with one more key at count 2, `distance` squares from the
// root's placement: that many empty squares get a piece.
function withRepeatedKey(root: Root, distance: number): Game {
  const game = gameOf(root);
  const key = keyFor(game.board, game.rule);
  let changed = 0;
  for (let s = 0; s < 81 && changed < distance; s++) {
    if (key[s * 3] !== 0) continue;
    key[s * 3] = 1;
    changed += 1;
  }
  assert.equal(squaresChanged(key, keyFor(game.board, game.rule)), distance);
  (game as unknown as { counts: RepetitionCounts }).counts.setCount(key, 2);
  return game;
}

function atTurn(root: Root, turns: number): Game {
  const game = gameOf(root);
  game.turns = turns;
  return game;
}

// By the rules engine alone (play, undo, validMoves, winState): whether
// `attacker`, to move, wins within `plies` against every legal defence. The
// line search only suggests which move to try first. Returns how many
// finished games it saw, or null.
function winsEveryDefence(game: Game, attacker: number, plies: number, wins: Set<number>): number | null {
  const legal = actionIds(game.validMoves());
  const isLegal = new Set(legal);
  // A move that won against another reply often wins here too.
  for (const action of [...[...wins].filter((a) => isLegal.has(a)), ...legal]) {
    game.play(action);
    const won = winnerOf(game) === attacker;
    game.undo();
    if (won) {
      wins.add(action);
      return 1;
    }
  }
  if (plies < 3) return null;
  const { line } = verifyOpponentMate(game.board.copy(), game.config, 400_000, { maxPlies: plies });
  if (line.length === 0) return null;
  const action = resolveTierAction(stateOf(game), line[0]!);
  return action === null ? null : winsAfter(game, action, plies);
}

function winsAfter(game: Game, action: number, plies: number): number | null {
  const attacker = game.board.turn;
  let lines = 0;
  const wins = new Set<number>();
  game.play(action);
  try {
    if (isOver(game)) return winnerOf(game) === attacker ? 1 : null;
    for (const reply of actionIds(game.validMoves())) {
      game.play(reply);
      const sub = isOver(game) ? null : winsEveryDefence(game, attacker, plies - 2, wins);
      game.undo();
      if (sub === null) return null;
      lines += sub;
    }
    return lines;
  } finally {
    game.undo();
  }
}

// ---- the fixtures ---------------------------------------------------------------

// With KOM_FULL_REGRESSION=1 the generator also runs over all its seeds (a few
// minutes), which shows that each fixture is the first of its kind.
test("G2: each committed fixture is its seed's position and what its kind says", () => {
  assert.equal(KOMUGI5.length, 3);
  assert.equal(LIGUNGI5.length, 3);
  assert.equal(new Set(tier5.map((root) => root.seed)).size, 6);
  assert.equal(captureRoots.length, 1);
  const all: Root[] = [...tier5, tier3, trap3, ...captureRoots, giveUp];
  for (const root of all) {
    assert.ok(root.seed >= FIRST_SEED && root.seed < FIRST_SEED + SEEDS);
    assert.equal(root.profile, (root.seed - FIRST_SEED) % 2 === 0 ? 'komugi' : 'ligungi');
    const start = new Game(boardFromFen(ADVANCED_POSITION), RepetitionRule.FULL, 1, root.profile);
    assert.ok(start.board.draftW && start.board.draftB);
    // G1 with fewer plies is a prefix of G1 with more.
    const draft = G1(root.seed, root.profile, 0, 'plain').history.length;
    const { fen, history } = G1(root.seed, root.profile, root.history.length - draft, 'plain');
    assert.deepEqual({ fen, history }, { fen: root.fen, history: root.history });
  }
  for (const root of [...tier5, tier3, trap3, giveUp]) {
    const { board, config } = gameOf(root);
    const pre = solver()(board, config, 5, 2000, root.profile);
    assert.deepEqual([pre.verdict, pre.nodes], ['MATE', root.n0]);
    const three = verifyOpponentMate(board.copy(), config, 1000, { maxPlies: 3 });
    assert.equal(three.nodes, root.n3);
    const five = root.n5 === 0 ? null : verifyOpponentMate(board.copy(), config, 6000, { maxPlies: 5 });
    assert.equal(five?.nodes ?? 0, root.n5);
    assert.deepEqual((five ?? three).line, 'line' in root ? root.line : []);
  }
  for (const root of tier5) assert.equal(root.line.length, 5);
  for (const root of [tier3, trap3]) assert.equal(root.line.length, 3);
  assert.equal(tier3.profile, 'komugi');
  assert.notEqual(trap3.lowestMatingCheck, trap3.tierAction);
  assert.equal(giveUp.n5, 6000);
  if (FULL) assert.deepEqual(buildTierFixtures(), FIXTURES);
});

// ---- what the tier plays ----------------------------------------------------------

test('T1: a 5-ply mate at the root is played before any playout (every body)', async () => {
  for (const root of tier5) {
    for (const body of BODIES) {
      const result = await run(body, gameOf(root));
      played(result, root.tierAction, 5, root.n0 + root.n3 + root.n5);
      const { rootWitness, dropMateWitness, dropMateSkipped, overridden } = result.tactical!;
      assert.deepEqual([rootWitness, dropMateWitness, dropMateSkipped, overridden], [null, null, null, null]);
    }
  }
});

test("T1: it plays the shortest line's first move, not another mating check (every body)", async () => {
  for (const body of BODIES) {
    const result = await run(body, gameOf(trap3), {}, { dropMateDefence: false });
    played(result, trap3.tierAction, 3, trap3.n0 + trap3.n3);
  }
});

test('T1b: a mate dropMateOwn finds is still its move, and the tier does not run (every body)', async () => {
  for (const body of BODIES) {
    const result = await run(body, gameOf(tier3));
    assert.equal(result.tactical!.dropMateWitness, result.action);
    assert.equal(result.playoutsUsed, 0);
    assert.equal(result.inTreeMate.rootTier, 'notRun');
    assert.equal(result.inTreeMate.rootTierNodes, 0);
  }
});

test('T2: with the tier off, or not asked for, the search plays on (every body)', async () => {
  for (const body of BODIES) {
    const off = await run(body, gameOf(tier5[0]!), { rootOwnMate: false });
    assert.equal(off.inTreeMate.rootTier, 'off');
    assert.ok(off.playoutsUsed > 0);
  }
  const { rootOwnMate: _tier, ...unasked } = { plies: 5, budget: 500, solver, clock: () => 0, rootOwnMate: true };
  const tree = new MatchTree(CONFIG, evaluator);
  const result = search(tree, stateOf(gameOf(tier5[0]!)), CONFIG, { discovery: true, dropMateDefence: true, inTreeMate: unasked });
  assert.equal(result.inTreeMate!.rootTier, 'off');
  assert.ok(result.playoutsUsed > 0);
});

test('T3: after the move every reply meets an instant answer, and the mate comes within 5 plies', () => {
  for (const root of tier5) {
    const game = gameOf(root);
    const attacker = game.board.turn;
    game.play(root.tierAction);
    const replies = actionIds(game.validMoves());
    assert.ok(!isOver(game) && replies.length > 0);
    for (const reply of replies) {
      game.play(reply);
      assert.ok(!isOver(game), `seed ${root.seed}: reply ${reply} ends the game`);
      const { playoutsUsed, inTreeMate } = tierSearch(game) as MatchResult;
      assert.equal(playoutsUsed, 0, `seed ${root.seed}: reply ${reply}`);
      assert.ok(inTreeMate!.rootTier === 'notRun' || inTreeMate!.rootTierPlies! <= 3);
      game.undo();
    }
    for (let ply = 2; ply <= 5 && !isOver(game); ply++) {
      game.play(game.board.turn === attacker ? (tierSearch(game) as MatchResult).action : actionIds(game.validMoves())[0]!);
    }
    assert.equal(winnerOf(game), attacker, `seed ${root.seed}: no win within 5 plies`);
  }
});

test('the rules engine: each move the tier plays wins against every legal defence', () => {
  for (const root of [...tier5, tier3, trap3]) {
    const game = gameOf(root);
    const lines = winsAfter(game, root.tierAction, root.line.length);
    assert.ok(lines !== null && lines > 0, `seed ${root.seed}: some defence does not lose`);
  }
  // And it can say no: the same roots' lowest-id other move does not win.
  for (const root of LIGUNGI5) {
    const game = gameOf(root);
    const other = actionIds(game.validMoves()).find((action) => action !== root.tierAction)!;
    assert.equal(winsAfter(game, other, 5), null);
  }
});

// ---- the guards --------------------------------------------------------------------

test('T4 (a)-(c), (g), (i): draft, hook, rules, discovery and history skip the tier (every body)', async () => {
  const komugi = KOMUGI5[0]!;
  const ligungi = LIGUNGI5[0]!;
  const draft = (): Game => new Game(boardFromFen(ADVANCED_POSITION), RepetitionRule.FULL, 1, 'komugi');
  const hooked = (): Game => {
    const game = gameOf(komugi);
    game.scoreTerminal = () => null;
    return game;
  };
  const capped: RulesConfig = { ...RULES_PRESETS.ligungi, plyCap: 512 };
  assert.equal(mateProfileOf(capped), null);
  for (const body of BODIES) {
    for (const [reason, makeGame, mate, extra] of [
      ['draft', draft, {}, {}],
      ['hook', hooked, {}, {}],
      ['rules', () => gameOf(ligungi, capped), {}, {}],
      ['discovery', () => gameOf(komugi), {}, { discovery: false }],
      ['history', () => gameOf(komugi), { historyPresent: false }, {}],
    ] as const) {
      const stats = await skips(body, makeGame, reason, mate, extra);
      assert.equal(stats.rootTierNodes, 0, `${reason}: solved`);
      assert.equal(stats.rootTierPlies, null);
    }
  }
});

test('T4 (d): a 5-ply mate the ply cap could cut off is not played (every body)', async () => {
  for (const root of KOMUGI5) {
    for (const body of BODIES) {
      const stats = await skips(body, () => atTurn(root, 507), 'plycap');
      assert.equal(stats.rootTierPlies, 5);
      played(await run(body, atTurn(root, 506)), root.tierAction, 5, root.n0 + root.n3 + root.n5);
    }
  }
});

test('T4 (e): a 5-ply mate a repeated position could cut off is not played (every body)', async () => {
  for (const root of [KOMUGI5[0]!, LIGUNGI5[0]!]) {
    for (const body of BODIES) {
      const stats = await skips(body, () => withRepeatedKey(root, 10), 'repetition');
      assert.equal(stats.rootTierPlies, 5);
      played(await run(body, withRepeatedKey(root, 11)), root.tierAction, 5, root.n0 + root.n3 + root.n5);
    }
  }
});

test("T4 (e'), (h): the guards use the length found: a 3-ply mate reaches 6 squares and 3 turns (every body)", async () => {
  const alone: Partial<SearchOptions> = { dropMateDefence: false };
  const nodes = tier3.n0 + tier3.n3;
  for (const body of BODIES) {
    const repeated = await skips(body, () => withRepeatedKey(tier3, 6), 'repetition', {}, alone);
    assert.equal(repeated.rootTierPlies, 3);
    played(await run(body, withRepeatedKey(tier3, 7), {}, alone), tier3.tierAction, 3, nodes);
    const late = await skips(body, () => atTurn(tier3, 512 - 3), 'plycap', {}, alone);
    assert.equal(late.rootTierPlies, 3);
    played(await run(body, atTurn(tier3, 512 - 4), {}, alone), tier3.tierAction, 3, nodes);
  }
});

test('T4 (f): rootTierGuard refuses a root where the marshal can be taken', () => {
  const game = gameOf(captureRoots[0]!);
  assert.ok(inCheck(game.board, 1 - game.board.turn, game.config));
  assert.equal(rootTierGuard(stateOf(game), { discovery: true }), 'check');
  assert.equal(rootTierGuard(stateOf(gameOf(tier5[0]!)), { discovery: true }), null);
});

// ---- the parts -----------------------------------------------------------------------

test('T5: at 2,000 nodes the wasm and the TS solver give the same verdict and nodes', () => {
  // The battery's four default roots; all 32 with KOM_FULL_REGRESSION=1.
  const battery = FULL ? Array.from({ length: B1_ROOT_COUNT }, (_, i) => i) : [0, 1, 8, 9];
  const wasm = solver();
  const verdicts = new Set<string>();
  let compared = 0;
  for (const root of [...tier5, tier3, trap3, ...captureRoots, giveUp, ...battery.map((i) => b1Root(i))] as Root[]) {
    const { board, config } = gameOf(root);
    if (inCheck(board, 1 - board.turn, config)) continue;
    const a = wasm(board, config, 5, 2000, root.profile);
    const b = verifyOpponentMate(board, config, 2000, { maxPlies: 5, withLine: false });
    assert.deepEqual([a.verdict, a.nodes, a.engine], [b.verdict, b.nodes, 'wasm'], root.fen);
    verdicts.add(a.verdict);
    compared += 1;
  }
  assert.ok(compared >= 11, `only ${compared} roots compared`);
  assert.ok(verdicts.has('MATE') && verdicts.size > 1, [...verdicts].join());
});

test('T6: a SAN names an action only when exactly one legal action has it', () => {
  for (const root of [...tier5, tier3, trap3]) {
    const state = stateOf(gameOf(root));
    assert.equal(resolveTierAction(state, 'Zz9-9'), null);
    assert.equal(resolveTierAction(state, root.line[0]!), root.tierAction);
  }
  // root.test.ts's hand-built position 2: two betrayal selections, 31332 and
  // 31413, are both legal under komugi and share this SAN.
  const board = boardFromFen('4m4/9/9/9/9/9/9/3|d:d|5/4|D:T|3M D2/- w 3 - 20');
  const state = stateOf(new Game(board, RepetitionRule.FULL, 1, 'komugi'));
  assert.deepEqual([state.legalMask()[31332], state.legalMask()[31413]], [1, 1]);
  assert.equal(resolveTierAction(state, '謀(9-5-2)(8-6-3)返兵'), null);
});

// ---- giving up --------------------------------------------------------------------------

test('T7: out of nodes, the tier plays nothing and the search is unchanged (every body)', async () => {
  const { n0, n3, n5, tierAction } = LONGEST;
  for (const body of BODIES) {
    const short = await leavesTheSearchAlone(body, () => gameOf(LONGEST), 'none', { rootLineBudgets: [1000, n5 - 1] });
    assert.equal(short.rootTierNodes, n0 + n3 + n5 - 1);
    assert.equal(short.rootTierPlies, null);
    played(await run(body, gameOf(LONGEST), { rootLineBudgets: [1000, n5] }), tierAction, 5, n0 + n3 + n5);
    // A root that needs more than the default budgets.
    const natural = await leavesTheSearchAlone(body, () => gameOf(giveUp), 'none');
    assert.equal(natural.rootTierNodes, giveUp.n0 + giveUp.n3 + giveUp.n5);
  }
});

test('T8: told to stop, the tier leaves the move to the search (every body)', async () => {
  const root = tier5[0]!;
  for (const body of BODIES) {
    const before = await leavesTheSearchAlone(body, () => gameOf(root), 'stopped', {}, { shouldStop: () => true });
    assert.equal(before.rootTierNodes, 0);
    // Between the two line searches: the second poll of the search says stop.
    let polls = 0;
    const result = await run(body, gameOf(root), {}, { shouldStop: () => ++polls >= 2 });
    assert.equal(result.inTreeMate.rootTier, 'stopped');
    assert.equal(result.inTreeMate.rootTierNodes, root.n0 + root.n3);
    assert.ok(result.playoutsUsed > 0);
    assert.equal(gameOf(root).validMoves()[result.action], 1);
  }
});

test('a throw in the pre-check or in the line search leaves the move to the search (every body)', async () => {
  const root = tier5[0]!;
  const inner = solver();
  for (const body of BODIES) {
    // The solver throws at its first call, which with the tier on is the
    // pre-check. The run without the tier gets a solver that does not.
    let calls = 0;
    const throwing = (): MateSolver => (...args) => {
      calls += 1;
      if (calls === 1) throw new Error('planted');
      return inner(...args);
    };
    const on = await run(body, gameOf(root), { solver: throwing });
    const off = await run(body, gameOf(root), { rootOwnMate: false });
    assert.equal(on.inTreeMate.rootTier, 'none');
    assert.deepEqual(bare(on), bare(off));

    // The pre-check answers, and then the copy of the board that the n-th
    // line search asks for throws.
    for (const attempt of [1, 2]) {
      const game = gameOf(root);
      const { board } = game;
      const armed: MateSolver = (...args) => {
        let copies = 0;
        board.copy = () => {
          copies += 1;
          if (copies < attempt) return Object.getPrototypeOf(board).copy.call(board);
          delete (board as Partial<typeof board>).copy;
          throw new Error('planted');
        };
        return inner(...args);
      };
      let armedOnce = false;
      const result = await run(body, game, {
        solver: () => (...args) => {
          if (armedOnce) return inner(...args);
          armedOnce = true;
          return armed(...args);
        },
      });
      assert.equal(result.inTreeMate.rootTier, 'none', `attempt ${attempt}`);
      assert.equal(result.inTreeMate.rootTierNodes, root.n0 + (attempt === 2 ? root.n3 : 0));
      assert.ok(!Object.hasOwn(board, 'copy'), 'the planted throw did not happen');
      assert.deepEqual(bare(result), bare(off));
    }
  }
});

// mate_check is `unreachable`: every call of the module traps
// (kom1471_trap.test.ts's TRAP_WASM_HEX).
const TRAP_WASM_HEX =
  '0061736d01000000010e0260017f017f60047f7f7f7f017f03030200010503010001072203086d6174655f62756600000a6d6174655f636865636b0001066d656d6f727902000a0b0205004180080b0300000b';

test('T9: a trap in the pre-check is counted, and the search plays its own move', async () => {
  const root = tier5[0]!;
  const trap = new WebAssembly.Module(Buffer.from(TRAP_WASM_HEX, 'hex'));
  const leaf = makeFakeMlhEvaluator(ACTION_SIZE);
  const batch = (states: MatchState[]) => states.map(leaf);
  const actions = new Set<number>();
  for (const rootOwnMate of [true, false]) {
    const engine = new WorkerEngine({
      inTreeMate: { plies: 5, budget: 500, solver: () => wasmMateSolver(trap, 'error'), rootOwnMate },
    });
    engine.handlePonderSettings({ id: 'p', type: 'ponderSettings', enabled: false });
    const request = { id: 1, fen: root.fen, history: root.history, rules: root.profile, sims: 50, batch: 8 };
    const reply = await engine.handleFast(request, batch);
    if ('err' in reply) assert.fail(reply.err);
    assert.equal(reply.stamp, 'present');
    assert.equal(gameOf(root).validMoves()[reply.action], 1);
    const stats = reply.stats.inTreeMate!;
    assert.equal(stats.rootTier, rootOwnMate ? 'none' : 'off');
    assert.ok(stats.checks > 0);
    assert.equal(stats.wasmFailures, 1);
    assert.equal(stats.errors, stats.checks);
    actions.add(reply.action);
  }
  assert.equal(actions.size, 1, 'the trap changed the move');
  // The same through the search API, where every output can be compared.
  for (const body of BODIES) {
    const stats = await leavesTheSearchAlone(body, () => gameOf(root), 'none', { solver: () => wasmMateSolver(trap, 'error') });
    assert.equal(stats.wasmFailures, 1);
  }
});
