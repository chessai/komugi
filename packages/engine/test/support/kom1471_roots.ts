// KOM-1471: G1, the seeded generator of synthetic game positions the mate
// check's tests share, and the 32 roots of battery B1 built from it. Nothing
// here comes from a recorded game: every position is reached from the advanced
// start by legal moves a seeded generator picks. It always runs on this tree's
// own modules. G1(seed, profile, k, mode) is the first k post-draft plies of
// G1(seed, profile, n, mode) for k < n, so a caller that needs the positions
// on the way replays prefixes of `history`.

import { decodeAction } from '../../src/actions.ts';
import { ADVANCED_POSITION } from '../../src/constants.ts';
import { boardFromFen, boardToFen } from '../../src/fen.ts';
import { draftRootMask, Game } from '../../src/game.ts';
import { RepetitionRule } from '../../src/repetition.ts';
import { buildSan } from '../../src/san.ts';
import { inCheck } from '../../src/terminal.ts';
import { ownMateWitness } from '../../src/tsume.ts';

export type G1Profile = 'komugi' | 'ligungi';
export type G1Mode = 'plain' | 'rep';

export interface G1Root {
  fen: string;
  history: string[];
  profile: G1Profile;
}

// mulberry32, as in tools/fast_match.mjs.
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function rng() {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// The action ids set in a legal mask, ascending.
export function actionIds(mask: Uint8Array): number[] {
  const ids: number[] = [];
  for (let id = 0; id < mask.length; id++) if (mask[id]) ids.push(id);
  return ids;
}

const DRAFT_GUARD_PLIES = 400;
const MIN_DRAFT_PLACEMENTS = 10;

// Whether `mover`'s own pieces stand on the same cells, at the same tiers, in
// both boards; every other cell counts as empty.
function sameMoverCells(a: Int8Array, b: Int8Array, mover: number): boolean {
  const own = (code: number): number => (code !== 0 && ((code - 1) & 1) === mover ? code : 0);
  return a.every((code, cell) => own(code) === own(b[cell]!));
}

// A random draft, then `post` random plies (fewer if every legal move would
// end the game) from a post-draft policy that prefers checks half of the time.
// Mode 'rep' also prefers, 85% of the time, a move that undoes the mover's last
// one or repeats a position, so that its histories hold repeated positions.
export function G1(seed: number, profile: G1Profile, post: number, mode: G1Mode): G1Root {
  const rng = mulberry32(seed);
  const rule = profile === 'ligungi' ? RepetitionRule.FULL : RepetitionRule.PLACEMENT;
  const game = new Game(boardFromFen(ADVANCED_POSITION), rule, 1, profile);
  const history: string[] = [];
  const pick = (pool: number[]): number => pool[Math.floor(rng() * pool.length)]!;
  const play = (action: number): void => {
    history.push(buildSan(game.board, decodeAction(game.board, action, profile).struct));
    game.play(action);
  };

  while (game.board.draftW || game.board.draftB) {
    if (history.length >= DRAFT_GUARD_PLIES) throw new Error(`G1: the draft did not close in ${DRAFT_GUARD_PLIES} plies`);
    play(pick(actionIds(draftRootMask(game.board, game.validMoves(), MIN_DRAFT_PLACEMENTS))));
  }

  const cells: Int8Array[] = []; // the board's cells before each post-draft ply
  for (let k = 0; k < post; k++) {
    const nonTerminal: number[] = [];
    const checks: number[] = [];
    const undoes: number[] = [];
    for (const action of actionIds(game.validMoves())) {
      const mover = game.board.turn;
      game.play(action);
      if (game.winState().every((v) => v === 0)) {
        nonTerminal.push(action);
        if (inCheck(game.board, game.board.turn, game.config)) checks.push(action);
        if ((k >= 2 && sameMoverCells(game.board.cells, cells[k - 2]!, mover)) || game.repetitionCount() >= 2) {
          undoes.push(action);
        }
      }
      game.undo();
    }
    if (nonTerminal.length === 0) break;
    const r = rng();
    const pool =
      mode === 'rep' && undoes.length > 0 && r < 0.85 ? undoes : checks.length > 0 && r < 0.5 ? checks : nonTerminal;
    const action = pick(pool);
    cells.push(game.board.cells.slice());
    play(action);
  }
  return { fen: boardToFen(game.board), history, profile };
}

// Whether the root still has something to search: at least two legal actions,
// none that wins at once, and no own mate within three plies that the root's
// own check would play.
export function isUndecided(game: Game): boolean {
  const legal = actionIds(game.validMoves());
  if (legal.length < 2) return false;
  const mover = game.board.turn;
  for (const action of legal) {
    game.play(action);
    const wins = game.winState()[mover] === 1;
    game.undo();
    if (wins) return false;
  }
  return ownMateWitness(game.board.copy(), game.config, 500)[0] === null;
}

// Battery B1's roots 0-31. Root i's seed is 14710000 + i + 32 t, with t the
// smallest that gives an undecided root: these values, and 0 for the rest.
export const B1_ROOT_COUNT = 32;
export const B1_SEED_STEPS: Readonly<Record<number, number>> = {
  0: 4,
  2: 5,
  3: 1,
  4: 1,
  14: 3,
  19: 1,
  20: 1,
  22: 3,
  28: 1,
  30: 6,
};

export interface B1Params {
  i: number;
  seed: number;
  profile: G1Profile;
  post: number;
  mode: G1Mode;
}

export function b1Params(i: number, t: number = B1_SEED_STEPS[i] ?? 0): B1Params {
  return {
    i,
    seed: 14710000 + i + 32 * t,
    profile: i % 2 === 0 ? 'komugi' : 'ligungi',
    post: 8 + 16 * ((i >> 1) % 4),
    mode: ((i >> 3) & 1) === 1 ? 'rep' : 'plain',
  };
}

export function b1Root(i: number, t?: number): B1Params & G1Root {
  const params = b1Params(i, t);
  return { ...params, ...G1(params.seed, params.profile, params.post, params.mode) };
}
