// Ports src/komugi/search/match/search.py: the playout loop, the KOM-233
// root-win / refutation-survey filter and its three-way rule
// (docs/design/clientside-engine-port.md section 2.6, section 6 U7b2).
//
// Deliberately NOT a MatchSearch *class*: Python's class exists to hold a
// retained tree across moves for tree_reuse, and reuse is off by default and
// unused by this worker (tree.ts's own note on descend/checkConsistency).
// This module is the one call tree_reuse=False always makes: a fresh search
// over a tree the caller owns. There is also no TacticalProvider seam here
// -- the Python protocol exists so the match package need not import the
// engine (design §M2); this port has exactly one engine, so "who won this
// already-terminal position" is answered directly from MatchState's own
// terminalWdl()/toPlay(), the mover-frame one-hot search.py already expects
// (the GameMarshalCaptureProvider's terminal_winner reads the same absolute
// outcome by a different route, in the Python tactical-eval helper).
//
// One deliberate divergence: the refutation survey checks the move it is
// about to play first, not every edge in ascending order, and can stop at a
// deadline. It matches search.py only when the survey completes; see
// TacticalSurvey.refutationMask.

import { playLegal, type Game } from '../game.ts';
import type { MatchNode } from './node.ts';
import {
  lcbScores,
  nodeUtility,
  selectAction,
  type BiasReader,
  type MatchConfig as SelectConfig,
} from './select.ts';
import type { MatchState, WdlEval } from './state.ts';
import {
  runBatchGenAsync,
  runBatchGenSync,
  runGenAsync,
  runGenSync,
  type BatchWdlEvaluator,
  type MatchConfig as TreeConfig,
  type MatchTree,
  type MaybeAsyncWdlEvaluator,
} from './tree.ts';
import type { Overlay } from './virtual.ts';
import { colorOf, typeIndex, type Board } from '../board.ts';
import { MARSHAL, WHITE } from '../constants.ts';
import { inCheck } from '../terminal.ts';
import { ownMateWitness, verifyOpponentMate } from '../tsume.ts';
import { InTreeMateRun, type InTreeMateOptions, type InTreeMateStats } from './intree_mate.ts';
import { rootOwnMate } from './root_tier.ts';

const WDL = 3;

// Reply-survey transitions one move may spend before the scan stops
// (search.py's MatchSearch.DEFAULT_TRANSITION_CAP).
export const DEFAULT_TRANSITION_CAP = 20000;

// Reply-survey transitions between two polls of SearchOptions.surveyShouldStop.
export const SURVEY_POLL_INTERVAL = 32;

// TacticalSurvey.checkEdge's three answers.
const EDGE_SAFE = 0;
const EDGE_REFUTED = 1;
const EDGE_OUT_OF_BUDGET = 2;
type EdgeOutcome = typeof EDGE_SAFE | typeof EDGE_REFUTED | typeof EDGE_OUT_OF_BUDGET;

// MatchTactical.skipped_reason's only value (search.py's _SKIPPED_DRAFT).
const SKIPPED_DRAFT = 'draft';

// GameMarshalCaptureProvider.provider_id (tactical.py:65): recorded on every
// tactical record this module produces, matching what the server's
// discovery provider identifies itself as. Not a comparison-rule field
// (design 4.3 lists witness/refuted/overridden/calls/transitions/
// skipped_reason/truncated, not provider_id), kept only for diagnostic
// parity with the shape MatchTactical has.
const PROVIDER_ID = 'game-marshal-capture-v1';

export interface SearchConfig extends TreeConfig {
  playouts: number;
}

export interface MatchTactical {
  providerId: string;
  rootWitness: number | null;
  refuted: number[];
  overridden: number | null;
  providerCalls: number;
  candidateTransitions: number;
  skippedReason: string | null;
  // The refutation survey stopped before checking every root edge: its
  // transition cap, or SearchOptions.surveyShouldStop (a deadline, a stop,
  // a ponder search).
  truncated: boolean;
  // KOM-1355 (Unit 7a): present only when SearchOptions.dropMateDefence is
  // true, so a reply with the check off stays byte-identical.
  dropMateRefuted?: number[];
  dropMateWitness?: number | null;
  dropMateSkipped?: 'hook' | 'draft' | null;
}

export interface MatchResult {
  action: number;
  evaluationsUsed: number;
  playoutsUsed: number;
  nodesAtEntry: number;
  rootWdl: Float64Array;
  rootUtility: number;
  actions: Int32Array;
  visits: Int32Array;
  weights: Float64Array;
  lcbScores: Float64Array;
  tactical: MatchTactical | null;
  // KOM-1081: per-phase wall time, present only when SearchOptions.clock was
  // given (null otherwise, so the default search reads no clock at all).
  phases: SearchPhases | null;
  // Fast-mode U3 (design 1.7 C3): true only when SearchOptions.shouldStop
  // fired before config.playouts was reached, in which case playoutsUsed is
  // the real (partial) count. Always false through search()/searchAsync(),
  // which never see a deadline. Deliberately not named `truncated` --
  // MatchTactical.truncated already means "the survey hit its transition
  // cap", an unrelated condition.
  deadlineHit: boolean;
  // KOM-1448 D7: present only when SearchOptions.inTreeMate was set.
  inTreeMate?: InTreeMateStats;
}

// KOM-1081: where one search's wall time went, in the clock's units
// (milliseconds for performance.now()). setup + rootEval + rootWin +
// playouts + select + survey + result == searchMs; evaluateMs is the
// evaluator's share of rootEval + playouts (a subset, not an extra phase).
export interface SearchPhases {
  setupMs: number; // tree.clear, consistency check, legal/terminal guards
  rootEvalMs: number; // ensureRoot: the root's one evaluation and expansion
  rootWinMs: number; // root-win scan (0 when skipped)
  playoutsMs: number; // every playout, evaluator time included
  selectMs: number; // the unfiltered selectAction
  surveyMs: number; // refutation survey + the filtered selectAction (0 when skipped)
  // KOM-1355: D4 + the drop-mate selection loop. Present iff the check is
  // effective (dropMateDefence && discovery), so timing with it off is unchanged.
  dropMateMs?: number;
  resultMs: number; // buildResult (LCB scores, root WDL)
  searchMs: number; // entry to return
  evaluateMs: number; // inside the evaluator, summed over every call
  evaluatorCalls: number;
}

export interface SearchOptions {
  // KOM-233's root decisive/anti-decisive filter (discovery=false constructs
  // no survey at all, es.EngineServer's own "no provider" reading).
  discovery: boolean;
  tacticalTransitionCap?: number;
  // KOM-1355 (Unit 7a): the drop-mate defence (design section 4). Effective
  // only together with `discovery` (section 6, V6). Default false.
  dropMateDefence?: boolean;
  // KOM-1413 (design section 3): how many plies the drop-mate check looks
  // ahead for the opponent's mate. 5 (the default) runs a 5-ply tier before
  // the 3-ply call on each candidate; 3 is the 0.3.0 loop, call for call.
  // Internal: no request field sets it.
  dropMateDepth?: 3 | 5;
  // KOM-1413: a test seam. Given, every verify call of the drop-mate loop is
  // appended as [action, nodeBudget, plies, verdict, nodesSpent]; nothing
  // else changes.
  dropMateLog?: Array<[number, number, number, string, number]>;
  ply?: number;
  // KOM-1081: a monotonic clock (e.g. () => performance.now()). Given, the
  // result carries `phases`; absent, nothing is timed. Instrumentation only:
  // it never changes what is computed or in which order.
  clock?: () => number;
  // Fast-mode U3 (design 1.7 C3, 4.3): checked once per completed batch
  // (once per completed descent when the deadline forces batch=1) -- never
  // mid-batch, since an in-flight evaluation cannot be cancelled (design
  // 5.3). Present => searchFast/searchFastAsync route through
  // searchBatchedGen regardless of the requested batch (the deadline has
  // exactly one implementation). Unread by search()/searchAsync(), except
  // that the root own-mate tier (root_tier.ts) polls it in every body.
  shouldStop?: () => boolean;
  // KOM-1195 U3 (design section 4): called at every chunk boundary of the
  // chunked loop, the last included, right after playoutsUsed is updated and
  // before the yield and the shouldStop poll. A pure counter callback --
  // this module has no SAN encoder and no knowledge of protocol.ts. Unread
  // by the continuous branch (no opts.shouldStop) and by search()/searchAsync().
  onProgress?: (playoutsUsed: number) => void;
  // KOM-1195 U3 (design section 3): yields one macrotask per chunk boundary
  // where playouts remain, before that boundary's shouldStop poll, so a
  // `stop` message dispatched during a wasm/microtask-only evaluation is
  // seen by the next poll. Only the async chunked loop sets this; the
  // generator ignores the resumption value.
  yieldToHost?: () => Promise<WdlEval[]>;
  // Polled by the refutation survey's ascending sweep every
  // SURVEY_POLL_INTERVAL transitions; true ends the survey
  // (tactical.truncated). Never polled while the survey checks the move the
  // search would play and each replacement for a refuted one: only
  // tacticalTransitionCap bounds those. Must have no side effects. Absent,
  // only the cap bounds the survey and it reads no clock.
  surveyShouldStop?: () => boolean;
  // KOM-1448 (D1): the in-tree mate check. Null or absent: off,
  // and every search output is what it was without this option.
  inTreeMate?: InTreeMateOptions | null;
}

function isPromiseLike<T>(value: T | Promise<T>): value is Promise<T> {
  return typeof value === 'object' && value !== null && typeof (value as Promise<T>).then === 'function';
}

type LapPhase = 'setupMs' | 'rootEvalMs' | 'rootWinMs' | 'playoutsMs' | 'selectMs' | 'surveyMs' | 'dropMateMs' | 'resultMs';

// KOM-1081: accumulates one search's phase times. `lap(name)` charges the
// time since the previous lap to `name`.
class PhaseTimer {
  private readonly clock: () => number;
  private readonly start: number;
  private last: number;
  private readonly phases: SearchPhases = {
    setupMs: 0,
    rootEvalMs: 0,
    rootWinMs: 0,
    playoutsMs: 0,
    selectMs: 0,
    surveyMs: 0,
    resultMs: 0,
    searchMs: 0,
    evaluateMs: 0,
    evaluatorCalls: 0,
  };

  constructor(clock: () => number, dropMate = false) {
    this.clock = clock;
    if (dropMate) this.phases.dropMateMs = 0;
    this.start = clock();
    this.last = this.start;
  }

  lap(name: LapPhase): void {
    const now = this.clock();
    this.phases[name] = (this.phases[name] ?? 0) + (now - this.last);
    this.last = now;
  }

  finish(): SearchPhases {
    this.lap('resultMs');
    this.phases.searchMs = this.last - this.start;
    return { ...this.phases };
  }

  // The same evaluator, timed: a sync answer is charged on return, an async
  // one when its promise settles. The value passes through untouched.
  wrap(inner: MaybeAsyncWdlEvaluator): MaybeAsyncWdlEvaluator {
    return (state: MatchState, legal?: Int32Array) => {
      const t0 = this.clock();
      this.phases.evaluatorCalls += 1;
      const out = inner(state, legal);
      if (isPromiseLike(out)) {
        return out.then((value) => {
          this.phases.evaluateMs += this.clock() - t0;
          return value;
        });
      }
      this.phases.evaluateMs += this.clock() - t0;
      return out;
    };
  }

  // Fast-mode U3 (design 6.3 N-4): the batch seam, timed the same way but
  // charging one `evaluatorCalls` per BATCH (not per row) -- a batch of `k`
  // rows is one evaluator call, whatever `k` is. Callers that want the root
  // call counted too must also `wrap` `tree.evaluator` with the same timer
  // (startBatchTimer does both), and must give the batched seam its OWN
  // evaluator that does not itself call through the wrapped single-leaf
  // seam, or the root's one call would be charged twice.
  wrapBatch(inner: BatchWdlEvaluator): BatchWdlEvaluator {
    return (states: MatchState[], legal?: Int32Array[]) => {
      const t0 = this.clock();
      this.phases.evaluatorCalls += 1;
      const out = inner(states, legal);
      if (isPromiseLike(out)) {
        return out.then((value) => {
          this.phases.evaluateMs += this.clock() - t0;
          return value;
        });
      }
      this.phases.evaluateMs += this.clock() - t0;
      return out;
    };
  }
}

// Ascending action ids where `mask` is truthy (np.flatnonzero's own order).
function actionsFromMask(mask: Uint8Array): Int32Array {
  let count = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i]) count++;
  const out = new Int32Array(count);
  let k = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i]) out[k++] = i;
  return out;
}

// _legal_actions (search.py:461-469): `state`'s legal action ids, ascending
// (np.flatnonzero's own order).
function legalActionsOf(state: MatchState): Int32Array {
  return actionsFromMask(state.legalMask());
}

// KOM-1219 design section 2.1: the sole legal action, or null when there is
// more than one -- a plain `legalMask()` read, with no drafting branch
// (unlike `draftIsOpen` below). Exported so `engine.ts`'s `tryForced` can
// certify a forced move off the legal mask alone, before any evaluator call.
export function soleLegalAction(state: MatchState): number | null {
  const legal = legalActionsOf(state);
  return legal.length === 1 ? legal[0]! : null;
}

// KOM-1193a: the survey's probes are never the root view (every probe is at
// least one ply below it), so MatchGameState.legalMask()'s isRoot/threshold
// branch never fires for them -- `game.validMoves()` (its non-root "else")
// is the exact same mask a clone-and-play of the probe would have produced.
// Playing straight on `state.game` and reading it this way is what lets the
// survey below skip a MatchGameState allocation per probe.
function gameLegalActions(game: Game): Int32Array {
  return actionsFromMask(game.validMoves());
}

// KOM-1193a: terminal_wdl/winnerOf folded onto a bare Game (no MatchState
// wrapper to allocate), for the same reason as gameLegalActions above --
// winState() and player are absolute/mover-frame facts that never depend on
// MatchGameState's depth/isRoot bookkeeping.
function gameIsTerminal(game: Game): boolean {
  const w = game.winState();
  return w[0] !== 0 || w[1] !== 0 || w[2] !== 0;
}

function gameWinner(game: Game): number | null {
  const outcome = game.winState();
  const mover = game.player;
  if (outcome[mover] === 1) return mover;
  if (outcome[1 - mover] === 1) return 1 - mover;
  return null;
}

// _draft_is_open (search.py:430-458): whether EITHER side still holds
// drafting rights. Python duck-types across three state shapes because the
// match package may not import the engine; this port has exactly one state
// implementation (state.ts's MatchGameState), so the equivalent read is
// straight to its public `game.board` fields rather than a getattr chain --
// still "False -- scan, do not skip" for anything that does not look like
// that shape, the same quiet default Python's fallback ends on.
function draftIsOpen(state: MatchState): boolean {
  const board = (state as unknown as { game?: { board?: { draftW?: number; draftB?: number } } }).game
    ?.board;
  if (board === undefined) return false;
  return Boolean(board.draftW) || Boolean(board.draftB);
}

// _winner, folded into "ask who won an already-terminal state" (search.py's
// _TacticalSurvey._winner, tactical.py's terminal_winner): terminalWdl() is
// already the mover-frame one-hot a terminal MatchState carries, so the
// absolute winner is read off it and `toPlay()` with no provider call at
// all. Only ever called on a state that `isTerminal()` has already said yes
// to, exactly like the Python call sites.
function winnerOf(state: MatchState): number | null {
  const wdl = state.terminalWdl();
  if (wdl[0] === 1.0) return state.toPlay();
  if (wdl[2] === 1.0) return 1 - state.toPlay();
  return null;
}

// KOM-1355 section 6 / V6: the defence runs only together with the survey.
function dropMateEffective(opts: SearchOptions): boolean {
  return opts.discovery && opts.dropMateDefence === true;
}

// KOM-1355 (design section 4): the drop-mate defence's budgets, in df-pn
// nodes (search.py's DROP_MATE_* constants). The Python functions and
// constants this section names are the reference it was ported from; they
// are not in this repository yet.
export const DROP_MATE_CANDIDATE_NODE_BUDGET = 500;
export const DROP_MATE_MOVE_NODE_BUDGET = 2000;
export const DROP_MATE_OWN_NODE_BUDGET = 500;
// KOM-1413 (design sections 2 E2 and 3): the 5-ply tier. Each candidate gets
// a 5-ply solve of at most DROP_MATE_DEEP_CANDIDATE_NODE_BUDGET nodes, out of
// a move budget of its own (DROP_MATE_MOVE_NODE_BUDGET, the same value as the
// 3-ply tier's).
export const DROP_MATE_DEEP_PLIES = 5;
export const DROP_MATE_DEEP_CANDIDATE_NODE_BUDGET = 2000;

type DropMateRecord = { refuted: number[]; witness: number | null; skipped: 'hook' | 'draft' | null };
export type DropMateVerify = (index: number, nodeBudget: number, maxPlies?: number) => [string, number];
// Whether the one-reply survey passes the edge at `index`; null: no budget
// left to find out.
export type ReplacementCheck = (index: number) => boolean | null;

// The survey's budget for the drop-mate replacements of one move, in
// transitions, on top of the refutation pass's own.
export const REPLACEMENT_TRANSITION_CAP = 3000;

const NO_DROP_MATE: DropMateRecord = { refuted: [], witness: null, skipped: null };

// tsume.ts's marshalMissing (module-private there): a marshal not on the
// board in exactly one copy per colour.
function marshalOffBoard(board: Board): boolean {
  let white = 0;
  let black = 0;
  for (const code of board.cells) {
    if (code === 0 || typeIndex(code) !== MARSHAL) continue;
    if (colorOf(code) === WHITE) white += 1;
    else black += 1;
  }
  return white !== 1 || black !== 1;
}

// GameMarshalCaptureProvider.drop_mate_verdict (tactical.py): whether `action`,
// played from `state`, exposes the mover to a checks-only forced mate.
// make/undo on the one state, like the KOM-233 survey; `state` is unchanged
// on return. `maxPlies` is the solver's depth (3 or 5, odd).
export function dropMateVerdict(state: MatchState, action: number, nodeBudget: number, maxPlies = 3): [string, number] {
  const mover = state.toPlay();
  state.play(action);
  try {
    if (state.isTerminal()) return ['NO_MATE', 0];
    const child = state.game.board.copy();
    if (marshalOffBoard(child)) return ['NO_MATE', 0];
    const config = state.game.config;
    // S4 guard 2: a candidate that leaves the mover's own marshal in check
    // (rules without the self-exposure filter) is lost at 0 nodes.
    if (inCheck(child, mover, config)) return ['MATE', 0];
    const result = verifyOpponentMate(child, config, nodeBudget, { maxPlies, withLine: false });
    return [result.verdict, result.nodes];
  } finally {
    state.undo();
  }
}

// GameMarshalCaptureProvider.own_mate (tactical.py) / D4: our own
// checks-only forced mate at the root, or null.
function dropMateOwn(state: MatchState, nodeBudget: number): number | null {
  const board = state.game.board;
  const config = state.game.config;
  if (marshalOffBoard(board) || inCheck(board, 1 - board.turn, config)) return null;
  const [witness] = ownMateWitness(board.copy(), config, nodeBudget);
  if (witness === null) return null;
  state.play(witness);
  const terminal = state.isTerminal();
  state.undo();
  return terminal ? null : witness;
}

// search.py's _drop_mate_select (design section 4, U12): walk candidates
// under `base` from `filtered`, striking each proven self-mate, until one
// survives, the mask runs out, or `moveBudget` is spent. Returns [played
// index, refuted action ids ascending].
//
// Given `surveyed`, a replacement is played only once the one-reply survey
// passes it: a truncated survey (the cap, a deadline, a stop, any ponder
// search) has not looked at most edges, and the mate search does not decide
// a candidate it had too few nodes for, or none. One that fails is struck
// like a self-mate; with no budget left to check it, `filtered` stands,
// which is the move played without this loop. Without `surveyed`, or after
// a complete survey that left some move standing, this is search.py's loop.
//
// KOM-1413 (design section 3): with `deepMoveBudget` > 0 each candidate first
// gets a 5-ply solve, at most DROP_MATE_DEEP_CANDIDATE_NODE_BUDGET nodes out
// of `deepMoveBudget`, and the 0.3.0 3-ply call only when that solve did not
// prove MATE. Either MATE strikes the candidate. The 3-ply call keeps its own
// budget, so no candidate 0.3.0 strikes goes unstruck; with `deepMoveBudget`
// 0 this is the 0.3.0 loop, call for call.
export function dropMateSelect(
  root: MatchNode,
  config: SelectConfig,
  tree: MatchTree,
  filtered: number,
  actions: ArrayLike<number>,
  base: Uint8Array,
  verify: DropMateVerify,
  moveBudget: number,
  surveyed?: ReplacementCheck,
  deepMoveBudget = 0,
): [number, number[]] {
  let i = filtered;
  const refuted: number[] = [];
  const struck = new Uint8Array(root.width);
  let remaining = moveBudget;
  let deepRemaining = deepMoveBudget;
  const sorted = (): number[] => [...refuted].sort((a, b) => a - b);
  for (;;) {
    let mated = false;
    if (deepRemaining > 0) {
      const [verdict, nodes] = verify(
        i,
        Math.min(DROP_MATE_DEEP_CANDIDATE_NODE_BUDGET, deepRemaining),
        DROP_MATE_DEEP_PLIES,
      );
      deepRemaining -= nodes;
      mated = verdict === 'MATE';
    }
    if (!mated && remaining > 0) {
      const [verdict, nodes] = verify(i, Math.min(DROP_MATE_CANDIDATE_NODE_BUDGET, remaining));
      remaining -= nodes;
      mated = verdict === 'MATE';
    }
    if (!mated) {
      const passed = i === filtered || surveyed === undefined ? true : surveyed(i);
      if (passed === null) return [filtered, sorted()];
      if (passed) return [i, sorted()];
    }
    refuted.push(actions[i]!);
    struck[i] = 1;
    const mask = new Uint8Array(root.width);
    for (let k = 0; k < root.width; k++) mask[k] = base[k] && !struck[k] ? 1 : 0;
    if (!anyTrue(mask)) return [filtered, sorted()];
    i = selectAction(root, config, { bias: tree.bias, allowed: mask });
  }
}

// KOM-1413 (design 2 E6): the solver does not see the ply cap. A 5-ply mate
// lands on the game's ply turns + 6, and winState scores a position at the
// cap a draw before any mate, so the 5-ply tier runs only while that ply is
// below the cap. The 3-ply tier is unchanged.
function deepTierAllowed(state: MatchState): boolean {
  const cap = state.game.config.plyCap;
  return cap === null || state.game.turns + 6 < cap;
}

// The section 4 block after KOM-233's filter: `base` is KOM-233's mask when
// it refuted something and not everything, else all-true (S5).
function runDropMateLoop(
  state: MatchState,
  root: MatchNode,
  config: SelectConfig,
  tree: MatchTree,
  filtered: number,
  allowed: Uint8Array,
  survey: TacticalSurvey,
  opts: SearchOptions,
  provenLost: Uint8Array | null = null,
): [number, number[]] {
  let base = anyTrue(allowed) && !allTrue(allowed) ? allowed : new Uint8Array(root.width).fill(1);
  // KOM-1448 R3: no replacement the in-tree check proved lost.
  if (provenLost !== null) {
    base = Uint8Array.from(base);
    for (let i = 0; i < root.width; i++) if (provenLost[i]) base[i] = 0;
  }
  const log = opts.dropMateLog;
  const verify: DropMateVerify = (i, budget, plies = 3) => {
    const result = dropMateVerdict(state, root.actions[i]!, budget, plies);
    log?.push([root.actions[i]!, budget, plies, result[0], result[1]]);
    return result;
  };
  const surveyed: ReplacementCheck = (i) => survey.passesReplacement(state, root, i);
  const deep = (opts.dropMateDepth ?? 5) === 5 && deepTierAllowed(state);
  return dropMateSelect(
    root,
    config,
    tree,
    filtered,
    root.actions,
    base,
    verify,
    DROP_MATE_MOVE_NODE_BUDGET,
    surveyed,
    deep ? DROP_MATE_MOVE_NODE_BUDGET : 0,
  );
}

function allTrue(mask: Uint8Array): boolean {
  for (let i = 0; i < mask.length; i++) if (!mask[i]) return false;
  return true;
}

function anyTrue(mask: Uint8Array): boolean {
  for (let i = 0; i < mask.length; i++) if (mask[i]) return true;
  return false;
}

// The survey's three-way rule over an `allowed` mask; only the middle case
// is the filter doing anything. Nothing refuted: the unfiltered choice
// verbatim. Everything refuted: the unfiltered choice again -- a filter with
// nothing to offer must not invent a preference. Otherwise the best allowed
// edge.
function filteredChoice(
  root: MatchNode,
  config: SelectConfig,
  tree: MatchTree,
  unfiltered: number,
  allowed: Uint8Array,
): number {
  if (allTrue(allowed) || !anyTrue(allowed)) return unfiltered;
  return selectAction(root, config, { bias: tree.bias, allowed });
}

// _TacticalSurvey (search.py:260-423): one move's worth of rules-layer
// questions and what they cost. Created per `search` call, discarded with
// it -- nothing here survives a move and the tree never sees it.
// Exported for survey_undo.test.ts (KOM-1193a), which drives it directly
// against a clone-based reference; `search`/`searchBatchedGen` below are its
// only other callers.
export class TacticalSurvey {
  private readonly cap: number;
  private readonly shouldStop: (() => boolean) | null;
  private calls = 0;
  private transitions = 0;
  private refuted: number[] = [];
  private truncated = false;
  // The refutation pass's own budget: transitions spent, whether
  // `shouldStop` is polled (sweep only), the next poll, and whether it fired.
  private spent = 0;
  private limit = 0;
  private polling = false;
  private nextPoll = 0;
  private stopped = false;
  // What the refutation pass found, for `passesReplacement`: which edges it
  // checked, and which of them it allows.
  private checked: Uint8Array | null = null;
  private allowed: Uint8Array | null = null;

  constructor(transitionCap: number, shouldStop?: () => boolean) {
    this.cap = transitionCap;
    this.shouldStop = shouldStop ?? null;
  }

  private winner(state: MatchState): number | null {
    this.calls += 1;
    return winnerOf(state);
  }

  // root_win (search.py:306-333): every legal move, ascending, played on a
  // clone; the first the rules layer adjudicates a win for the mover.
  // KOM-1193a: `state.game` is make/undo'd in place instead -- one probe,
  // same order, same outcome, no MatchGameState allocation. A state with no
  // `game` (defensive only: the interface requires one) falls back to the
  // original clone-per-probe path.
  rootWin(state: MatchState): number | null {
    const mover = state.toPlay();
    const legal = legalActionsOf(state);
    const game = state.game;
    if (game === undefined) {
      for (let i = 0; i < legal.length; i++) {
        const action = legal[i]!;
        const probe = state.clone();
        probe.play(action);
        this.transitions += 1;
        if (!probe.isTerminal()) continue;
        if (this.winner(probe) === mover) return action;
      }
      return null;
    }
    for (let i = 0; i < legal.length; i++) {
      const action = legal[i]!;
      playLegal(game, action);
      this.transitions += 1;
      const terminal = gameIsTerminal(game);
      let winner: number | null = null;
      if (terminal) {
        this.calls += 1;
        winner = gameWinner(game);
      }
      game.undo();
      if (!terminal) continue;
      if (winner === mover) return action;
    }
    return null;
  }

  // refutation_mask (search.py:335-394): `(L,)` over `root`'s edges, false
  // where a reply ends the game in the opponent's favour; each edge's
  // replies ascending, stopping at the first winning reply. search.py walks
  // the edges in ascending action id. Here, given `pick` (the move the
  // search would make with the edges refuted so far), the pick chain comes
  // first: the pick is checked, and re-picked after every refutation until
  // it lands on a checked edge. Then the ascending sweep checks the other
  // edges, and a refutation in it that moves the pick runs the chain again.
  // Only the cap (checked before every transition, counting this pass only)
  // bounds the chain, so the move the search plays has been checked unless
  // the cap ran out first. `shouldStop` is polled only in the sweep, at its
  // first transition and every SURVEY_POLL_INTERVAL after. Either ending the
  // pass sets `truncated`, and an edge left unchecked stays allowed.
  // Parity with search.py holds for complete passes only (order-independent:
  // same mask, calls, transitions and ascending refuted list). A truncated
  // pass -- most post-draft positions exceed the cap -- checks other edges,
  // so its refuted list, calls, transitions and chosen move can differ.
  // Without `pick` or `shouldStop` it is exactly search.py's pass.
  refutationMask(state: MatchState, root: MatchNode, pick?: (allowed: Uint8Array) => number): Uint8Array {
    const allowed = new Uint8Array(root.width).fill(1);
    const checked = new Uint8Array(root.width);
    const opponent = 1 - state.toPlay();
    this.spent = 0;
    this.limit = this.cap;
    this.nextPoll = 0;
    this.stopped = false;
    // False once the pass is out of budget (the edge stays unchecked).
    const check = (index: number, sweep: boolean): boolean => {
      this.polling = sweep && this.shouldStop !== null;
      const outcome = this.checkEdge(state, root.actions[index]!, opponent);
      if (outcome === EDGE_OUT_OF_BUDGET) {
        this.truncated = true;
        return false;
      }
      checked[index] = 1;
      if (outcome === EDGE_REFUTED) allowed[index] = 0;
      return true;
    };
    const settle = (): boolean => {
      if (pick === undefined) return true;
      for (let index = pick(allowed); !checked[index]; index = pick(allowed)) {
        if (!check(index, false)) return false;
      }
      return true;
    };
    if (settle()) {
      for (let index = 0; index < root.width; index++) {
        if (checked[index]) continue;
        if (!check(index, true)) break;
        // A refutation can move the pick (the three-way rule's switch to the
        // filtered choice); check the new pick before going on.
        if (!allowed[index] && !settle()) break;
      }
    }
    const refuted: number[] = [];
    for (let index = 0; index < root.width; index++) if (!allowed[index]) refuted.push(root.actions[index]!);
    this.refuted = refuted;
    this.checked = checked;
    this.allowed = allowed.slice();
    // Any `passesReplacement` calls that follow share one fresh budget, and
    // like the pick chain they are never cut short by `shouldStop`.
    this.spent = 0;
    this.limit = REPLACEMENT_TRANSITION_CAP;
    this.polling = false;
    this.stopped = false;
    return allowed;
  }

  // After `refutationMask`: whether no reply to the edge at `index` wins for
  // the opponent, checking it now if the pass did not; null once
  // REPLACEMENT_TRANSITION_CAP runs out. `refuted` and `truncated` keep
  // describing the pass alone.
  passesReplacement(state: MatchState, root: MatchNode, index: number): boolean | null {
    const checked = this.checked!;
    const allowed = this.allowed!;
    if (!checked[index]) {
      const outcome = this.checkEdge(state, root.actions[index]!, 1 - state.toPlay());
      if (outcome === EDGE_OUT_OF_BUDGET) return null;
      checked[index] = 1;
      if (outcome === EDGE_REFUTED) allowed[index] = 0;
    }
    return allowed[index] === 1;
  }

  // Whether the refutation pass must stop before its next transition.
  private outOfBudget(): boolean {
    if (this.stopped || this.spent >= this.limit) return true;
    if (this.polling && this.spent >= this.nextPoll) {
      this.nextPoll = this.spent + SURVEY_POLL_INTERVAL;
      this.stopped = this.shouldStop!();
    }
    return this.stopped;
  }

  // One root edge: play it, then the opponent's replies ascending until one
  // wins for `opponent`. `state.game` comes back as it went in. A state with
  // no `game` (defensive only: the interface requires one) clones per probe.
  private checkEdge(state: MatchState, action: number, opponent: number): EdgeOutcome {
    if (this.outOfBudget()) return EDGE_OUT_OF_BUDGET;
    const game = state.game;
    if (game === undefined) {
      const answered = state.clone();
      answered.play(action);
      this.transitions += 1;
      this.spent += 1;
      if (answered.isTerminal()) return EDGE_SAFE;
      const replies = legalActionsOf(answered);
      for (let r = 0; r < replies.length; r++) {
        if (this.outOfBudget()) return EDGE_OUT_OF_BUDGET;
        const refutation = answered.clone();
        refutation.play(replies[r]!);
        this.transitions += 1;
        this.spent += 1;
        if (refutation.isTerminal() && this.winner(refutation) === opponent) return EDGE_REFUTED;
      }
      return EDGE_SAFE;
    }
    playLegal(game, action);
    this.transitions += 1;
    this.spent += 1;
    let outcome: EdgeOutcome = EDGE_SAFE;
    if (!gameIsTerminal(game)) {
      const replies = gameLegalActions(game);
      for (let r = 0; r < replies.length; r++) {
        if (this.outOfBudget()) {
          outcome = EDGE_OUT_OF_BUDGET;
          break;
        }
        playLegal(game, replies[r]!);
        this.transitions += 1;
        this.spent += 1;
        let isRefutation = false;
        if (gameIsTerminal(game)) {
          this.calls += 1;
          isRefutation = gameWinner(game) === opponent;
        }
        game.undo();
        if (isRefutation) {
          outcome = EDGE_REFUTED;
          break;
        }
      }
    }
    game.undo();
    return outcome;
  }

  record(opts: {
    rootWitness?: number | null;
    overridden?: number | null;
    skippedReason?: string | null;
    dropMate?: DropMateRecord | undefined;
  }): MatchTactical {
    const out: MatchTactical = {
      providerId: PROVIDER_ID,
      rootWitness: opts.rootWitness ?? null,
      refuted: this.refuted.slice(),
      overridden: opts.overridden ?? null,
      providerCalls: this.calls,
      candidateTransitions: this.transitions,
      skippedReason: opts.skippedReason ?? null,
      truncated: this.truncated,
    };
    if (opts.dropMate !== undefined) {
      out.dropMateRefuted = opts.dropMate.refuted.slice();
      out.dropMateWitness = opts.dropMate.witness;
      out.dropMateSkipped = opts.dropMate.skipped;
    }
    return out;
  }
}

// KOM-1448 D6 (R3): the root's children the in-tree check flagged, for the
// root's mover: PL (a proven win: the child is a proven loss for its side to
// move) and PW (a proven loss). Null when there are none.
export interface InTreeMateRootFlags {
  pl: Uint8Array;
  pw: Uint8Array;
  plCount: number;
  pwCount: number;
  run: InTreeMateRun;
}

export function inTreeMateRootFlags(root: MatchNode, run: InTreeMateRun): InTreeMateRootFlags | null {
  const pl = new Uint8Array(root.width);
  const pw = new Uint8Array(root.width);
  let plCount = 0;
  let pwCount = 0;
  for (let i = 0; i < root.width; i++) {
    const outcome = run.edgeOutcome(root, i);
    if (outcome > 0) {
      pl[i] = 1;
      plCount += 1;
    } else if (outcome < 0) {
      pw[i] = 1;
      pwCount += 1;
    }
  }
  run.stats.rootPL = plCount;
  run.stats.rootPW = pwCount;
  return plCount + pwCount === 0 ? null : { pl, pw, plCount, pwCount, run };
}

// R3's choice among the edges `mask` allows (null: all of them): the LCB
// best PL edge when there is one; else the LCB best edge that is not PW when
// that excludes something and leaves something; else every candidate is PW
// (or none is) and the choice is the one without the flags (`plain`, the
// caller's own choice over the same mask). `plain` is passed in, not
// recomputed, so a search whose flags change nothing chooses exactly as it
// would without them.
export function inTreeMateRootPick(
  root: MatchNode,
  config: SelectConfig,
  bias: BiasReader,
  flags: InTreeMateRootFlags,
  mask: Uint8Array | null,
  plain: number,
): number {
  const width = root.width;
  const win = new Uint8Array(width);
  const keep = new Uint8Array(width);
  let anyWin = false;
  let keepCount = 0;
  let candidates = 0;
  for (let i = 0; i < width; i++) {
    if (mask !== null && !mask[i]) continue;
    candidates += 1;
    if (flags.pl[i]) {
      win[i] = 1;
      anyWin = true;
    }
    if (!flags.pw[i]) {
      keep[i] = 1;
      keepCount += 1;
    }
  }
  let chosen = plain;
  if (anyWin) chosen = selectAction(root, config, { bias, allowed: win });
  else if (keepCount > 0 && keepCount < candidates) chosen = selectAction(root, config, { bias, allowed: keep });
  if (mask === null && chosen !== plain) flags.run.stats.rootFrom = root.actions[plain]!;
  return chosen;
}

// R3: a root filter (the survey's `allowed` mask, the drop-mate tiers'
// refuted action ids) struck a PL edge -- a soundness alarm; the filters'
// choice stands.
export function inTreeMateRootAlarms(
  flags: InTreeMateRootFlags,
  root: MatchNode,
  allowed: Uint8Array | null,
  refuted: readonly number[],
): void {
  if (allowed !== null && anyTrue(allowed) && !allTrue(allowed)) {
    for (let i = 0; i < root.width; i++) if (flags.pl[i] && !allowed[i]) flags.run.stats.rootAlarms += 1;
  }
  for (const action of refuted) {
    const i = root.childIndex(action);
    if (i !== null && flags.pl[i]) flags.run.stats.rootAlarms += 1;
  }
}

function inTreeMateRootPlayed(flags: InTreeMateRootFlags, index: number): void {
  flags.run.stats.rootPlayed = flags.pl[index] ? 'win' : flags.pw[index] ? 'loss' : null;
}

// KOM-1448: the result with the check's stats, when the check is on.
function withInTreeMate(result: MatchResult, tree: MatchTree, root: MatchNode, state: MatchState): MatchResult {
  const mate = tree.inTreeMate;
  if (mate !== null) result.inTreeMate = mate.finish(root, state.game);
  return result;
}

function buildResult(
  tree: MatchTree,
  config: SelectConfig,
  root: MatchNode,
  args: {
    action: number;
    playoutsUsed: number;
    nodesAtEntry: number;
    evaluationsBefore: number;
    tactical: MatchTactical | null;
    deadlineHit: boolean;
  },
  timer: PhaseTimer | null,
): MatchResult {
  const total = root.totalWeight();
  let rootWdl: Float64Array;
  if (total > 0.0) {
    const subtreeSum = root.subtreeWdlSum();
    rootWdl = new Float64Array(WDL);
    for (let i = 0; i < WDL; i++) rootWdl[i] = subtreeSum[i]! / total;
  } else {
    rootWdl = Float64Array.from(root.wdlNet);
  }
  const result: MatchResult = {
    action: args.action,
    evaluationsUsed: tree.evaluations - args.evaluationsBefore,
    playoutsUsed: args.playoutsUsed,
    nodesAtEntry: args.nodesAtEntry,
    rootWdl,
    rootUtility: nodeUtility(root, config),
    actions: Int32Array.from(root.actions),
    visits: Int32Array.from(root.visits),
    weights: Float64Array.from(root.weight),
    lcbScores: lcbScores(root, config, tree.bias),
    tactical: args.tactical,
    phases: null,
    deadlineHit: args.deadlineHit,
  };
  if (timer !== null) result.phases = timer.finish();
  return result;
}

// MatchSearch.search (search.py:552-681): run one move's search from `state`
// over `tree` and return what it decided. `state` is never mutated -- every
// playout and every survey transition walks a clone. `tree` is always
// cleared first: this port never models tree_reuse=True (tree.ts's own
// note), so "nodes_at_entry == 0" is this function's constant answer rather
// than a regime it has to prove.
//
// KOM-1078: written once as a generator so both the sync `search()` (fake
// evaluator, tests, the frozen o12 torch-fed control) and the async
// `searchAsync()` (a real per-leaf-async evaluator, e.g. onnxruntime-web)
// run the exact same statements in the exact same order -- the two differ
// only in how `tree.ensureRootGen`/`tree.playoutGen`'s suspension points (if
// any) are driven, never in what gets computed.
function* searchGen(
  tree: MatchTree,
  state: MatchState,
  config: SearchConfig,
  opts: SearchOptions,
  timer: PhaseTimer | null,
): Generator<Promise<WdlEval>, MatchResult, WdlEval> {
  tree.clear();
  // KOM-1448 D1/D3: this search's in-tree check (its own solver instance), or
  // none.
  tree.inTreeMate = opts.inTreeMate ? new InTreeMateRun(opts.inTreeMate, state.game) : null;
  const nodesAtEntry = tree.nodeCount;
  const evaluationsBefore = tree.evaluations;

  tree.checkConsistency(state, opts.ply ?? -1);

  const legal = legalActionsOf(state);
  if (legal.length === 0) {
    throw new Error('match search on a state with no legal actions: there is no move to return');
  }
  if (state.isTerminal()) {
    throw new Error(
      `match search on a terminal state that reports ${legal.length} legal actions`,
    );
  }

  timer?.lap('setupMs');
  yield* tree.ensureRootGen(state);
  timer?.lap('rootEvalMs');
  const root = tree.root;
  if (root === null) {
    throw new Error('the root vanished between expansion and search');
  }

  const survey = opts.discovery
    ? new TacticalSurvey(opts.tacticalTransitionCap ?? DEFAULT_TRANSITION_CAP, opts.surveyShouldStop)
    : null;
  // Both passes are skipped wholesale inside the draft: the engine suppresses
  // every terminal while either side still has pieces to place (game.ts's
  // winState), so both scans are guaranteed to find nothing and the scan is
  // the most expensive thing the move would do.
  const drafting = survey !== null && draftIsOpen(state);
  // KOM-1355: the drop-mate defence runs only with the survey (section 6,
  // V6), is skipped in the draft (S4) and under a scoreTerminal hook (R13),
  // and records its fields only when requested (U7).
  const dropMate = survey !== null && dropMateEffective(opts);
  const dropMateHook = dropMate && state.game.scoreTerminal !== undefined;
  const dropMateIdle: DropMateRecord | undefined = !dropMate
    ? undefined
    : drafting
      ? { ...NO_DROP_MATE, skipped: 'draft' }
      : dropMateHook
        ? { ...NO_DROP_MATE, skipped: 'hook' }
        : NO_DROP_MATE;
  if (survey !== null && !drafting) {
    const witness = survey.rootWin(state);
    timer?.lap('rootWinMs');
    if (witness !== null) {
      // A proven win, played without spending a playout on deciding whether
      // to. The record is the root's statistics as they stand -- one
      // evaluation, no descent.
      return withInTreeMate(buildResult(tree, config, root, {
        action: witness,
        playoutsUsed: 0,
        nodesAtEntry,
        evaluationsBefore,
        tactical: survey.record({ rootWitness: witness, dropMate: dropMateIdle }),
        deadlineHit: false,
      }, timer), tree, root, state);
    }
    if (dropMate && !dropMateHook) {
      // D4: our own proven mate is played outright, like the 1-ply win.
      const own = dropMateOwn(state, DROP_MATE_OWN_NODE_BUDGET);
      timer?.lap('dropMateMs');
      if (own !== null) {
        return withInTreeMate(buildResult(tree, config, root, {
          action: own,
          playoutsUsed: 0,
          nodesAtEntry,
          evaluationsBefore,
          tactical: survey.record({ dropMate: { refuted: [], witness: own, skipped: null } }),
          deadlineHit: false,
        }, timer), tree, root, state);
      }
    }
  }

  // KOM-1471: the root own-mate tier, when the check has it on: a proven mate
  // of at most 5 plies that nothing above played is played outright too.
  if (tree.inTreeMate?.rootOwnMate === true) {
    const own = rootOwnMate(tree.inTreeMate, state, opts);
    timer?.lap('rootWinMs');
    if (own !== null) {
      return withInTreeMate(buildResult(tree, config, root, {
        action: own,
        playoutsUsed: 0,
        nodesAtEntry,
        evaluationsBefore,
        // The tier plays only with the survey on (its 'discovery' guard).
        tactical: survey!.record({ dropMate: dropMateIdle }),
        deadlineHit: false,
      }, timer), tree, root, state);
    }
  }

  let playoutsUsed = 0;
  if (root.width > 1) {
    for (let i = 0; i < config.playouts; i++) {
      yield* tree.playoutGen(state);
      playoutsUsed += 1;
    }
  }
  timer?.lap('playoutsMs');

  // The move choice reads the same design §A2-corrected child utilities the
  // descent does.
  let index = selectAction(root, config, { bias: tree.bias });
  // KOM-1448 D6 (R3): the root's flagged children go in front of the root
  // filters, as allowed masks (none with the check off or nothing flagged).
  const mate = tree.inTreeMate;
  const flags = mate === null ? null : inTreeMateRootFlags(root, mate);
  if (flags !== null) index = inTreeMateRootPick(root, config, tree.bias, flags, null, index);
  timer?.lap('selectMs');
  let tactical: MatchTactical | null = null;
  if (survey !== null && drafting) {
    tactical = survey.record({ skippedReason: SKIPPED_DRAFT, dropMate: dropMateIdle });
  } else if (survey !== null) {
    const unfiltered = index;
    const pick =
      flags === null
        ? (allowed: Uint8Array): number => filteredChoice(root, config, tree, unfiltered, allowed)
        : (allowed: Uint8Array): number =>
            allTrue(allowed) || !anyTrue(allowed)
              ? unfiltered
              : inTreeMateRootPick(root, config, tree.bias, flags, allowed, filteredChoice(root, config, tree, unfiltered, allowed));
    const allowed = survey.refutationMask(state, root, pick);
    if (flags !== null) inTreeMateRootAlarms(flags, root, allowed, []);
    const filtered = pick(allowed);
    // `overridden` keeps its survey-only meaning (filtered vs unfiltered),
    // computed before the drop-mate loop runs.
    let played = filtered;
    let dropMateRecord = dropMateIdle;
    if (dropMate && !dropMateHook) {
      timer?.lap('surveyMs');
      const [loopIndex, refuted] = runDropMateLoop(
        state, root, config, tree, filtered, allowed, survey, opts, flags === null ? null : flags.pw,
      );
      if (flags !== null) inTreeMateRootAlarms(flags, root, null, refuted);
      played = loopIndex;
      dropMateRecord = { refuted, witness: null, skipped: null };
      timer?.lap('dropMateMs');
    }
    tactical = survey.record({
      overridden: filtered !== index ? root.actions[index]! : null,
      dropMate: dropMateRecord,
    });
    index = played;
    timer?.lap('surveyMs');
  }
  if (flags !== null) inTreeMateRootPlayed(flags, index);

  return withInTreeMate(buildResult(tree, config, root, {
    action: root.actions[index]!,
    playoutsUsed,
    nodesAtEntry,
    evaluationsBefore,
    tactical,
    deadlineHit: false,
  }, timer), tree, root, state);
}

// KOM-1103: `ensureRootGen` is always single-leaf (the root is one
// evaluation, never a batch -- tree.ts has no batched root-ensure), so its
// generator protocol is `Generator<Promise<WdlEval>, void, WdlEval>`, one
// WdlEval at a time. `searchBatchedGen` below is `Generator<Promise<WdlEval[]>,
// ..., WdlEval[]>` throughout (its other suspension point, `playoutBatchGen`,
// is genuinely batched), so `yield* tree.ensureRootGen(state)` cannot be
// delegated directly -- the two generators disagree on what a yield/resume
// value even is. This relays the exact same promise/value through a
// length-1 array, never touching the WdlEval itself: for a synchronous
// evaluator `ensureRootGen` never actually suspends (isPromiseLike is
// false), so the loop body below never runs at all, byte-for-byte the same
// as before; for an async evaluator it adds one `.then` on the root's own
// evaluation only, never on a playout.
function* ensureRootForBatch(tree: MatchTree, state: MatchState): Generator<Promise<WdlEval[]>, void, WdlEval[]> {
  const gen = tree.ensureRootGen(state);
  let step = gen.next();
  while (!step.done) {
    const row = yield step.value.then((wdl) => [wdl]);
    step = gen.next(row[0]!);
  }
}

// Fast-mode U3 (design 1.3-1.8): searchGen's statement sequence around a
// batched playout loop. The root-win scan, refutation survey, three-way rule
// and DRAFTMIN are untouched -- only the `root.width > 1` playout loop is
// replaced, by `tree.playoutBatchGen` (U2).
//
// Deadline support (design 1.7 C3, 4.3, KOM-1220): with no `opts.shouldStop`,
// the whole budget is handed to ONE `playoutBatchGen` call (U2's own tested
// continuous semantics: a batch closes only at `batch` held leaves or the
// first collision, never on an artificial boundary). With `opts.shouldStop`
// set, the budget is walked in the SAME `batch`-sized chunks via repeated
// `playoutBatchGen(state, n, batch, ...)` calls (n = min(batch, playouts
// remaining), so the final chunk never overruns `config.playouts`).
// `shouldStop` is polled between chunks, never mid-evaluation (an in-flight
// evaluation cannot be cancelled, design 5.3), and only when playouts still
// remain -- so a clock that trips exactly as the budget is exhausted never
// sets `deadlineHit`.
// Exported (re-review F7): pondering (design 5.2-5.3, U7) drives this
// generator directly over its own scratch tree/bias copy, needing its own
// abortable driver rather than runBatchGenSync/Async.
export function* searchBatchedGen(
  tree: MatchTree,
  state: MatchState,
  config: SearchConfig,
  opts: SearchOptions,
  timer: PhaseTimer | null,
  batch: number,
): Generator<Promise<WdlEval[]>, MatchResult, WdlEval[]> {
  tree.clear();
  // KOM-1448 D1/D3: this search's in-tree check (its own solver instance), or
  // none.
  tree.inTreeMate = opts.inTreeMate ? new InTreeMateRun(opts.inTreeMate, state.game) : null;
  const nodesAtEntry = tree.nodeCount;
  const evaluationsBefore = tree.evaluations;

  tree.checkConsistency(state, opts.ply ?? -1);

  const legal = legalActionsOf(state);
  if (legal.length === 0) {
    throw new Error('match search on a state with no legal actions: there is no move to return');
  }
  if (state.isTerminal()) {
    throw new Error(
      `match search on a terminal state that reports ${legal.length} legal actions`,
    );
  }

  timer?.lap('setupMs');
  yield* ensureRootForBatch(tree, state);
  timer?.lap('rootEvalMs');
  const root = tree.root;
  if (root === null) {
    throw new Error('the root vanished between expansion and search');
  }

  const survey = opts.discovery
    ? new TacticalSurvey(opts.tacticalTransitionCap ?? DEFAULT_TRANSITION_CAP, opts.surveyShouldStop)
    : null;
  const drafting = survey !== null && draftIsOpen(state);
  // KOM-1355: the drop-mate defence runs only with the survey (section 6,
  // V6), is skipped in the draft (S4) and under a scoreTerminal hook (R13),
  // and records its fields only when requested (U7).
  const dropMate = survey !== null && dropMateEffective(opts);
  const dropMateHook = dropMate && state.game.scoreTerminal !== undefined;
  const dropMateIdle: DropMateRecord | undefined = !dropMate
    ? undefined
    : drafting
      ? { ...NO_DROP_MATE, skipped: 'draft' }
      : dropMateHook
        ? { ...NO_DROP_MATE, skipped: 'hook' }
        : NO_DROP_MATE;
  if (survey !== null && !drafting) {
    const witness = survey.rootWin(state);
    timer?.lap('rootWinMs');
    if (witness !== null) {
      return withInTreeMate(buildResult(tree, config, root, {
        action: witness,
        playoutsUsed: 0,
        nodesAtEntry,
        evaluationsBefore,
        tactical: survey.record({ rootWitness: witness, dropMate: dropMateIdle }),
        deadlineHit: false,
      }, timer), tree, root, state);
    }
    if (dropMate && !dropMateHook) {
      // D4: our own proven mate is played outright, like the 1-ply win.
      const own = dropMateOwn(state, DROP_MATE_OWN_NODE_BUDGET);
      timer?.lap('dropMateMs');
      if (own !== null) {
        return withInTreeMate(buildResult(tree, config, root, {
          action: own,
          playoutsUsed: 0,
          nodesAtEntry,
          evaluationsBefore,
          tactical: survey.record({ dropMate: { refuted: [], witness: own, skipped: null } }),
          deadlineHit: false,
        }, timer), tree, root, state);
      }
    }
  }

  // KOM-1471: the root own-mate tier, when the check has it on: a proven mate
  // of at most 5 plies that nothing above played is played outright too.
  if (tree.inTreeMate?.rootOwnMate === true) {
    const own = rootOwnMate(tree.inTreeMate, state, opts);
    timer?.lap('rootWinMs');
    if (own !== null) {
      return withInTreeMate(buildResult(tree, config, root, {
        action: own,
        playoutsUsed: 0,
        nodesAtEntry,
        evaluationsBefore,
        // The tier plays only with the survey on (its 'discovery' guard).
        tactical: survey!.record({ dropMate: dropMateIdle }),
        deadlineHit: false,
      }, timer), tree, root, state);
    }
  }

  let playoutsUsed = 0;
  let deadlineHit = false;
  if (root.width > 1) {
    const overlay: Overlay = new Map();
    if (opts.shouldStop === undefined) {
      const stats = yield* tree.playoutBatchGen(state, config.playouts, batch, { overlay });
      playoutsUsed = stats.playouts;
    } else {
      while (playoutsUsed < config.playouts) {
        const n = Math.min(batch, config.playouts - playoutsUsed);
        const stats = yield* tree.playoutBatchGen(state, n, batch, { overlay });
        playoutsUsed += stats.playouts;
        opts.onProgress?.(playoutsUsed);
        if (playoutsUsed < config.playouts) {
          if (opts.yieldToHost) yield opts.yieldToHost();
          if (opts.shouldStop()) {
            deadlineHit = true;
            break;
          }
        }
      }
    }
  }
  timer?.lap('playoutsMs');

  let index = selectAction(root, config, { bias: tree.bias });
  // KOM-1448 D6 (R3): the root's flagged children go in front of the root
  // filters, as allowed masks (none with the check off or nothing flagged).
  const mate = tree.inTreeMate;
  const flags = mate === null ? null : inTreeMateRootFlags(root, mate);
  if (flags !== null) index = inTreeMateRootPick(root, config, tree.bias, flags, null, index);
  timer?.lap('selectMs');
  let tactical: MatchTactical | null = null;
  if (survey !== null && drafting) {
    tactical = survey.record({ skippedReason: SKIPPED_DRAFT, dropMate: dropMateIdle });
  } else if (survey !== null) {
    const unfiltered = index;
    const pick =
      flags === null
        ? (allowed: Uint8Array): number => filteredChoice(root, config, tree, unfiltered, allowed)
        : (allowed: Uint8Array): number =>
            allTrue(allowed) || !anyTrue(allowed)
              ? unfiltered
              : inTreeMateRootPick(root, config, tree.bias, flags, allowed, filteredChoice(root, config, tree, unfiltered, allowed));
    const allowed = survey.refutationMask(state, root, pick);
    if (flags !== null) inTreeMateRootAlarms(flags, root, allowed, []);
    const filtered = pick(allowed);
    // `overridden` keeps its survey-only meaning (filtered vs unfiltered),
    // computed before the drop-mate loop runs.
    let played = filtered;
    let dropMateRecord = dropMateIdle;
    if (dropMate && !dropMateHook) {
      timer?.lap('surveyMs');
      const [loopIndex, refuted] = runDropMateLoop(
        state, root, config, tree, filtered, allowed, survey, opts, flags === null ? null : flags.pw,
      );
      if (flags !== null) inTreeMateRootAlarms(flags, root, null, refuted);
      played = loopIndex;
      dropMateRecord = { refuted, witness: null, skipped: null };
      timer?.lap('dropMateMs');
    }
    tactical = survey.record({
      overridden: filtered !== index ? root.actions[index]! : null,
      dropMate: dropMateRecord,
    });
    index = played;
    timer?.lap('surveyMs');
  }
  if (flags !== null) inTreeMateRootPlayed(flags, index);

  return withInTreeMate(buildResult(tree, config, root, {
    action: root.actions[index]!,
    playoutsUsed,
    nodesAtEntry,
    evaluationsBefore,
    tactical,
    deadlineHit,
  }, timer), tree, root, state);
}

// KOM-1081: with a clock, the tree's evaluator is swapped for a timed
// wrapper for the duration of the call and always restored, error or not.
function startTimer(tree: MatchTree, opts: SearchOptions): { timer: PhaseTimer; inner: MaybeAsyncWdlEvaluator } | null {
  if (opts.clock === undefined) return null;
  const timer = new PhaseTimer(opts.clock, dropMateEffective(opts));
  const inner = tree.evaluator;
  tree.evaluator = timer.wrap(inner);
  return { timer, inner };
}

// Fast-mode U3 (design 6.3 N-4): like startTimer, but also times the batch
// seam searchBatchedGen's playouts use. Each row of a DEFAULT batchEvaluator
// (tree.ts's `mapEvaluatorOverRows`, built from `evaluator` at construction
// time) reads `tree.evaluator` live at call time, so once this wraps BOTH
// seams a default batchEvaluator's rows would also re-enter the wrapped
// single-leaf seam and be charged twice. Callers that want a clock on the
// batched path must give the tree its own standalone `batchEvaluator` (as
// U6/U7 do, design 6.3 S-1) rather than relying on the default.
function startBatchTimer(
  tree: MatchTree,
  opts: SearchOptions,
): { timer: PhaseTimer; innerEvaluator: MaybeAsyncWdlEvaluator; innerBatchEvaluator: BatchWdlEvaluator } | null {
  if (opts.clock === undefined) return null;
  const timer = new PhaseTimer(opts.clock, dropMateEffective(opts));
  const innerEvaluator = tree.evaluator;
  const innerBatchEvaluator = tree.batchEvaluator;
  tree.evaluator = timer.wrap(innerEvaluator);
  tree.batchEvaluator = timer.wrapBatch(innerBatchEvaluator);
  return { timer, innerEvaluator, innerBatchEvaluator };
}

export function search(tree: MatchTree, state: MatchState, config: SearchConfig, opts: SearchOptions): MatchResult {
  const timed = startTimer(tree, opts);
  try {
    return runGenSync(searchGen(tree, state, config, opts, timed === null ? null : timed.timer));
  } finally {
    if (timed !== null) tree.evaluator = timed.inner;
  }
}

// KOM-1078: the resumable entry point. Identical to `search()` apart from
// awaiting each evaluation as it is produced (runGenAsync), so a real
// per-leaf-async evaluator (onnxruntime-web) can be driven leaf by leaf
// without blocking and without redoing any earlier work.
export async function searchAsync(
  tree: MatchTree,
  state: MatchState,
  config: SearchConfig,
  opts: SearchOptions,
): Promise<MatchResult> {
  const timed = startTimer(tree, opts);
  try {
    return await runGenAsync(searchGen(tree, state, config, opts, timed === null ? null : timed.timer));
  } finally {
    if (timed !== null) tree.evaluator = timed.inner;
  }
}

// Fast-mode U3 (design 1.7): the dispatch. `batch === 1` with no deadline
// routes to the existing `search()` untouched; every other case (batch > 1,
// or any batch with a deadline, design 1.7 C3) runs `searchBatchedGen`.
export function searchFast(
  tree: MatchTree,
  state: MatchState,
  config: SearchConfig,
  opts: SearchOptions,
  batch: number,
): MatchResult {
  if (batch === 1 && opts.shouldStop === undefined) {
    return search(tree, state, config, opts);
  }
  const timed = startBatchTimer(tree, opts);
  try {
    return runBatchGenSync(searchBatchedGen(tree, state, config, opts, timed === null ? null : timed.timer, batch));
  } finally {
    if (timed !== null) {
      tree.evaluator = timed.innerEvaluator;
      tree.batchEvaluator = timed.innerBatchEvaluator;
    }
  }
}

// KOM-1078-style async counterpart of searchFast: identical dispatch, awaits
// each yielded batch instead of requiring a synchronous one.
export async function searchFastAsync(
  tree: MatchTree,
  state: MatchState,
  config: SearchConfig,
  opts: SearchOptions,
  batch: number,
): Promise<MatchResult> {
  if (batch === 1 && opts.shouldStop === undefined) {
    return searchAsync(tree, state, config, opts);
  }
  const timed = startBatchTimer(tree, opts);
  try {
    return await runBatchGenAsync(
      searchBatchedGen(tree, state, config, opts, timed === null ? null : timed.timer, batch),
    );
  } finally {
    if (timed !== null) {
      tree.evaluator = timed.innerEvaluator;
      tree.batchEvaluator = timed.innerBatchEvaluator;
    }
  }
}
