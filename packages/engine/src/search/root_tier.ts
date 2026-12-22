// KOM-1471: the root own-mate tier of the in-tree mate check. rootWin plays a
// win in one and dropMateOwn a mate within 3 plies; a mate of 5 plies at the
// root was only ever found by the playouts, which back every proven win up as
// the same 1.0 and so have no reason to take the short way. Before the
// playouts, the tier looks for a checks-only forced mate of at most 5 plies
// and plays the first move of a shortest one.
//
// It plays a move only when that is a proven win. The solver sees neither the
// ply cap nor the game's history, so a mate that could run into either is not
// played (the guards after the solve, on the length found). Everything else
// -- a guard, a stop, a budget spent, a solver that trapped or threw, a line
// whose first move does not name one legal action -- leaves the search to
// choose as it does without the tier.

import { decodeAction } from '../actions.ts';
import { buildSan } from '../san.ts';
import { inCheck } from '../terminal.ts';
import { verifyOpponentMate } from '../tsume.ts';
import { marshalOffBoard, mateProfileOf, type InTreeMateRun, type InTreeMateStats } from './intree_mate.ts';
import type { SearchOptions } from './search.ts';
import type { MatchState } from './state.ts';

// The pre-check: one call of the run's solver, which answers a mate or not
// but gives no line.
export const ROOT_TIER_PLIES = 5;
export const ROOT_TIER_PRECHECK_BUDGET = 2000;
// The line, from the TS solver: a 3-ply search first, then a 5-ply one.
export const ROOT_TIER_LINE3_BUDGET = 1000;
export const ROOT_TIER_LINE5_BUDGET = 6000;

type RootTierSkip = NonNullable<InTreeMateStats['rootTierSkip']>;

// Why the tier must not solve at this root, or null.
export function rootTierGuard(state: MatchState, opts: Pick<SearchOptions, 'discovery' | 'inTreeMate'>): RootTierSkip | null {
  const game = state.game;
  const board = game.board;
  // Without discovery rootWin has not run, so a win in one could get here.
  if (!opts.discovery) return 'discovery';
  // Without the game's history its repetitions are unknown.
  if (opts.inTreeMate?.historyPresent === false) return 'history';
  if (board.draftW !== 0 || board.draftB !== 0) return 'draft';
  if (game.scoreTerminal !== undefined) return 'hook';
  if (mateProfileOf(game.config) === null) return 'rules';
  // The marshal can be taken: rootWin's move, and a root the solver refuses.
  if (marshalOffBoard(board) || inCheck(board, 1 - board.turn, game.config)) return 'check';
  return null;
}

// The one legal root action whose SAN is `san`, or null: two betrayal
// selections can share a SAN, and then it names neither.
export function resolveTierAction(state: MatchState, san: string): number | null {
  const { board, config } = state.game;
  const legal = state.legalMask();
  let found: number | null = null;
  for (let action = 0; action < legal.length; action++) {
    if (!legal[action] || buildSan(board, decodeAction(board, action, config).struct) !== san) continue;
    if (found !== null) return null;
    found = action;
  }
  return found;
}

// A shortest mating line of at most 5 plies by iterative deepening, 'stopped'
// when the search was told to stop between the two attempts, or null.
function findLine(run: InTreeMateRun, state: MatchState, opts: SearchOptions): readonly string[] | 'stopped' | null {
  const { board, config } = state.game;
  const [budget3, budget5] = run.rootLineBudgets ?? [ROOT_TIER_LINE3_BUDGET, ROOT_TIER_LINE5_BUDGET];
  const three = verifyOpponentMate(board.copy(), config, budget3, { maxPlies: 3, withLine: true });
  run.stats.rootTierNodes += three.nodes;
  if (three.verdict === 'MATE' && three.line.length > 0) return three.line;
  if (opts.shouldStop?.() === true) return 'stopped';
  const five = verifyOpponentMate(board.copy(), config, budget5, { maxPlies: ROOT_TIER_PLIES, withLine: true });
  run.stats.rootTierNodes += five.nodes;
  return five.verdict === 'MATE' && five.line.length > 0 ? five.line : null;
}

function solveTier(run: InTreeMateRun, state: MatchState, opts: SearchOptions): number | null {
  const stats = run.stats;
  const game = state.game;
  const skip = rootTierGuard(state, opts);
  if (skip !== null) {
    stats.rootTier = 'skipped';
    stats.rootTierSkip = skip;
    return null;
  }
  if (opts.shouldStop?.() === true) {
    stats.rootTier = 'stopped';
    return null;
  }

  stats.rootTier = 'none';
  let action: number | null;
  let plies: number;
  try {
    const verdict = run.solveRoot(game.board, game.config, ROOT_TIER_PLIES, ROOT_TIER_PRECHECK_BUDGET);
    if (verdict !== 'MATE') return null;
    const line = findLine(run, state, opts);
    if (line === 'stopped') stats.rootTier = 'stopped';
    if (line === 'stopped' || line === null) return null;
    plies = line.length;
    // The mate lands on ply turns + plies, and winState scores the cap a draw
    // before it. A key at count >= 2 within 2 squares per ply could make a
    // fourfold repetition on the line (R13).
    const cap = game.config.plyCap;
    const lateSkip: RootTierSkip | null =
      cap !== null && !(game.turns + plies < cap) ? 'plycap' : game.repeatedKeyWithin(2 * plies) ? 'repetition' : null;
    if (lateSkip !== null) {
      stats.rootTier = 'skipped';
      stats.rootTierSkip = lateSkip;
      stats.rootTierPlies = plies;
      return null;
    }
    action = resolveTierAction(state, line[0]!);
  } catch {
    // The solver or the line search threw (its proof and its line disagree,
    // say): no move is known to win.
    stats.rootTier = 'none';
    return null;
  }
  if (action === null) return null;

  // As dropMateOwn: a move that ends the game here is not the mate's first
  // move. Under the guards above no root is known to reach this.
  state.play(action);
  const terminal = state.isTerminal();
  state.undo();
  if (terminal) return null;

  stats.rootTier = 'played';
  stats.rootTierAction = action;
  stats.rootTierPlies = plies;
  return action;
}

// Runs the tier for a search whose run has it on, after rootWin and
// dropMateOwn found nothing: the action to play, or null for the playouts.
// It writes only the run's rootTier fields, and wasmFailures when the
// pre-check finds the solver broken (InTreeMateRun.solveRoot).
export function rootOwnMate(run: InTreeMateRun, state: MatchState, opts: SearchOptions): number | null {
  const start = run.clock();
  const action = solveTier(run, state, opts);
  run.stats.rootTierMs = run.clock() - start;
  return action;
}
