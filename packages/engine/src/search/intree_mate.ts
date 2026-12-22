// KOM-1448: the dlshogi-style in-tree mate check and its MCTS-solver flags
// (ticket design D1-D7 as amended by DESIGN REVISION 1, R1-R10). A search runs
// it only when its options have `inTreeMate`; engine.ts's `inTreeMateFor`
// decides that for each request. It is on by default for play at a level, on
// the backends levels.ts's IN_TREE_MATE_BACKENDS turns on, once the worker
// file has registered the solver (src/mate.ts).
//
// D2/D3 (R1, R5, R9): every node a playout creates -- never the root, which is
// always evaluated by the network -- that is not terminal is handed, before
// the network sees it, to a checks-only mate solver for its side to move:
// tsume.ts's verifyOpponentMate(board, config, budget, { maxPlies: plies,
// withLine: false }), with CAPTURE (the side to move can take the marshal)
// counted as proven, as search.ts's dropMateVerdict counts it. Skipped: the
// draft, a scoreTerminal hook, any RulesConfig that is not exactly the komugi
// or ligungi preset, and a node too close to the ply cap (turns + plies < cap
// at the node for the solver; turns + 1 < cap for CAPTURE alone). The solver
// is the KOM-1446 Rust core built for wasm32 (crates/gungi-mate,
// `mate_check`): one instance per search, made on the first check, holding no
// state between calls.
//
// R2 (as refined by R13): the solver sees no game history. A MATE or CAPTURE
// verdict at a node whose repetition counter (game history plus the tree
// path) holds a key at count >= 2 whose placement differs from the node's in
// at most 2 x plies squares is downgraded to UNKNOWN and counted. One ply
// changes at most two squares (from and to; a drop one), so no line of at
// most `plies` plies from the node reaches a placement farther away, and a
// key it cannot reach cannot make a fourfold repetition on that line. The
// same test withholds R4's exposure flags.
//
// D4: a proven node is a PROVEN_WIN for its side to move. tree.ts builds it
// terminal-shaped (no evaluation, no children) with the exact win as its
// value.
//
// D5 (R4, R9): MatchNode.proven holds each node's flag for its own side to
// move; edges are classified by colour (the child's side to move against the
// parent's). A decisive real terminal is flagged too; a terminal draw is
// not, so it blocks a proven loss. At a checked komugi node that was not
// proven, every legal edge that leaves the mover's marshal capturable (the
// complement of the self-exposure-filtered legal set) is flagged lost. On
// backup a child flagged a win for the parent's mover makes the parent
// PROVEN_WIN; once every edge of the parent is flagged lost or leads to a
// child flagged a win for the other colour, the parent is PROVEN_LOSS.
// Selection takes a winning edge when there is one and never a losing edge
// while some edge is not losing. A playout stops at a flagged node other than
// the root and backs up its exact value (tree.ts). D6/R3 (the root's move
// choice) is in search.ts.
//
// D7: proven nodes keep their visits; nothing is removed from any parent.

import type { Board } from '../board.ts';
import { colorOf, typeIndex } from '../board.ts';
import { MARSHAL, WHITE } from '../constants.ts';
import { boardToFen } from '../fen.ts';
import type { Game } from '../game.ts';
import { RULES_PRESETS, rulesConfigKey, type RulesConfig } from '../rules_config.ts';
import { inCheck } from '../terminal.ts';
import { nonExposingMoveIds, verifyOpponentMate } from '../tsume.ts';
import type { MatchNode } from './node.ts';
import { puctScores, selectChild, type BiasReader, type MatchConfig } from './select.ts';
import type { MatchState } from './state.ts';
import { puctScoresVirtual, selectChildVirtual, type Overlay, type VirtualConfig } from './virtual.ts';

// D1: the switch's shape (null or absent: off).
export interface InTreeMateConfig {
  readonly plies: number;
  readonly budget: number;
}

// The settings the check was measured with.
export const IN_TREE_MATE_PLIES = 5;
export const IN_TREE_MATE_BUDGET = 500;

// What one call answers for the side to move. ERROR: the solver refused the
// position (a marshal off the board, a generation refusal, a FEN the wasm
// build cannot parse); it proves nothing.
export type MateVerdict = 'MATE' | 'NO_MATE' | 'UNKNOWN' | 'CAPTURE' | 'ERROR';

export interface MateCheckResult {
  verdict: MateVerdict;
  nodes: number;
  // Which solver answered: the wasm build, the TS reference (every call
  // after a wasm failure, unless wasmMateSolver was told 'error'), or a
  // test's script.
  engine: 'wasm' | 'ts' | 'scripted';
  // Set when this call found the wasm instance broken (a trap); the answer
  // is then the TS solver's, or ERROR (wasmMateSolver's `onTrap`).
  wasmFailure?: boolean;
}

export type MateProfile = 'komugi' | 'ligungi';

// Synchronous, one call per checked node; `profile` is the preset the
// config matched.
export type MateSolver = (
  board: Board,
  config: RulesConfig,
  plies: number,
  budget: number,
  profile: MateProfile,
) => MateCheckResult;

// For tests and audits: every check and every set of
// exposure flags, with the node's live Game (the callback copies what it
// keeps and must not change it).
export type InTreeMateEvent =
  | {
      kind: 'check';
      game: Game;
      legal: Uint8Array;
      verdict: MateVerdict;
      nodes: number;
      engine: MateCheckResult['engine'];
      // CAPTURE tested alone (the node is too close to the ply cap for the
      // solver).
      captureOnly: boolean;
      // Whether the node was proven (after R2's downgrade).
      proven: boolean;
      downgraded: boolean;
    }
  | { kind: 'exposing'; game: Game; actions: number[] }
  // The search's end (R17's audit of propagated flags and of a uniform
  // sample of exposure flags): the tree as it stands, its root's Game, and
  // this run (read-only accessors: losingEdges, isExposingEdge,
  // isProvenLeaf).
  | { kind: 'final'; root: MatchNode; game: Game; run: InTreeMateRun };

// The search option: D1's switch plus where its solver comes from. `solver`
// is called at most once per search, at its first check (the per-search
// instance, loaded lazily). `clock` times the solver calls for the stats
// (default performance.now).
export interface InTreeMateOptions extends InTreeMateConfig {
  readonly solver: () => MateSolver;
  readonly clock?: () => number;
  readonly observe?: (event: InTreeMateEvent) => void;
  // The root own-mate tier (before the playouts, play the first move of a
  // proven forced mate of at most 5 plies): whether it runs, whether the
  // request's history replayed to its position (the tier needs it), and the
  // node budgets of its two line searches (3 plies, then 5; for tests). See
  // root_tier.ts.
  readonly rootOwnMate?: boolean;
  readonly historyPresent?: boolean;
  readonly rootLineBudgets?: readonly [number, number];
}

// D7: what one search's check did.
export interface InTreeMateStats {
  plies: number;
  budget: number;
  profile: MateProfile | null;
  // Solver calls, by verdict (before R2's downgrade).
  checks: number;
  mates: number;
  captures: number;
  noMate: number;
  unknown: number;
  errors: number;
  // CAPTURE tested alone near the ply cap, and how many found one.
  captureOnly: number;
  captureOnlyHits: number;
  // R2: proofs dropped because the node's repetition counter holds a key at
  // count >= 2 within reach (R13).
  downgraded: number;
  // R13: keys at count >= 2 in the root's repetition counter when the search
  // started, and whether there was any ("R2 active at root": R2 can then
  // downgrade a proof somewhere in this search).
  rootRepeatedKeys: number;
  r2ActiveAtRoot: boolean;
  // Calls the TS solver answered, and wasm failures (after one, the rest of
  // the search uses the TS solver or none: wasmMateSolver's `onTrap`). A
  // failure the root tier's pre-check meets is counted here too.
  tsCalls: number;
  wasmFailures: number;
  solverNodes: number;
  solverMs: number;
  // Nodes not checked, by reason.
  skippedDraft: number;
  skippedPlyCap: number;
  skippedHook: number;
  skippedRules: number;
  // Nodes proven at creation: each was created without a network evaluation.
  provenLeaves: number;
  // Playouts that ended at a flagged node (a proven leaf as it was created,
  // or any flagged node revisited) other than a real terminal: each is a
  // network evaluation the search did not ask for.
  provenStops: number;
  // Decisive real terminals flagged, and flags set by propagation.
  terminalFlags: number;
  propagatedWin: number;
  propagatedLoss: number;
  // R4: komugi edges flagged lost for leaving the marshal capturable, and
  // proven losses that needed at least one of them.
  exposingFlags: number;
  exposingLosses: number;
  // Proven edges whose two nodes have the same side to move (post-draft
  // edges always alternate; this should stay 0).
  nonAlternating: number;
  // The root at the end of the search: its own flag, its children flagged
  // a win (PL) and a loss (PW) for its mover, the played move's class, the
  // move the plain choice would have made when the flags changed it (an
  // action id), and R3's soundness alarms (a root filter struck a PL child).
  rootStatus: 'win' | 'loss' | null;
  rootPL: number;
  rootPW: number;
  rootPlayed: 'win' | 'loss' | null;
  rootFrom: number | null;
  rootAlarms: number;
  // The root own-mate tier (root_tier.ts): what it did ('off': it was not on;
  // 'notRun': an earlier root check had already found the move; 'none': no
  // mate it could play), the guard that skipped it, the nodes of its solver
  // calls, the length in plies of the mate it played or skipped for its
  // length, the move it played (an action id), and its milliseconds.
  rootTier: 'off' | 'notRun' | 'skipped' | 'stopped' | 'none' | 'played';
  rootTierSkip: 'discovery' | 'history' | 'draft' | 'hook' | 'rules' | 'check' | 'plycap' | 'repetition' | null;
  rootTierNodes: number;
  rootTierPlies: number | null;
  rootTierAction: number | null;
  rootTierMs: number;
}

export const PROVEN_WIN = 1;
export const PROVEN_LOSS = -1;

const PRESET_KEYS: ReadonlyMap<string, MateProfile> = new Map([
  [rulesConfigKey(RULES_PRESETS.komugi), 'komugi'],
  [rulesConfigKey(RULES_PRESETS.ligungi), 'ligungi'],
]);

// R9: the preset `config` is exactly, or null.
export function mateProfileOf(config: RulesConfig): MateProfile | null {
  return PRESET_KEYS.get(rulesConfigKey(config)) ?? null;
}

// tsume.ts's marshalMissing: a marshal not on the board in exactly one copy
// per colour (verifyOpponentMate refuses such a board).
export function marshalOffBoard(board: Board): boolean {
  let white = 0;
  let black = 0;
  for (const code of board.cells) {
    if (code === 0 || typeIndex(code) !== MARSHAL) continue;
    if (colorOf(code) === WHITE) white += 1;
    else black += 1;
  }
  return white !== 1 || black !== 1;
}

// CAPTURE: the side to move can take the other marshal (dropMateVerdict's
// guard 2).
function canCaptureMarshal(board: Board, config: RulesConfig): boolean {
  return !marshalOffBoard(board) && inCheck(board, 1 - board.turn, config);
}

// The TS reference solver: CAPTURE first, then verifyOpponentMate
// proof-only. Its throws on a refused position (a generation refusal; the
// draft and a missing marshal never reach it) are ERROR, as the wasm build
// reports them.
export function tsMateSolver(): MateSolver {
  return (board, config, plies, budget) => {
    if (marshalOffBoard(board)) return { verdict: 'ERROR', nodes: 0, engine: 'ts' };
    if (inCheck(board, 1 - board.turn, config)) return { verdict: 'CAPTURE', nodes: 0, engine: 'ts' };
    try {
      const result = verifyOpponentMate(board, config, budget, { maxPlies: plies, withLine: false });
      return { verdict: result.verdict, nodes: result.nodes, engine: 'ts' };
    } catch {
      return { verdict: 'ERROR', nodes: 0, engine: 'ts' };
    }
  };
}

interface MateWasmExports {
  memory: WebAssembly.Memory;
  mate_buf(len: number): number;
  mate_check(len: number, rules: number, plies: number, budget: number): number;
}

const WASM_VERDICTS: readonly MateVerdict[] = ['MATE', 'NO_MATE', 'UNKNOWN', 'CAPTURE', 'ERROR', 'ERROR', 'ERROR', 'ERROR'];

// Compiles the wasm build of crates/gungi-mate, whose bytes
// src/mate/wasm_bytes.ts holds. Synchronous, and each call compiles again. For
// tests and tools: mate.ts compiles the module that searches use.
export function compileMateWasm(bytes: BufferSource): WebAssembly.Module {
  return new WebAssembly.Module(bytes);
}

// One instance of the wasm build (its own memory), answering D3's call for
// the board's side to move. The position crosses as its FEN (fen.ts, which
// the Rust parser was checked against in KOM-1446); the instance keeps
// nothing between calls but its FEN buffer. A trap ends this instance's use.
// `onTrap` says what answers that call and every later one: the TS solver
// ('ts'), or nothing ('error': ERROR, which proves nothing, without calling
// the module again). Only 'error' also covers an instance that cannot start:
// its first call reports the failure. With 'ts' that throws here.
export function wasmMateSolver(module: WebAssembly.Module, onTrap: 'ts' | 'error' = 'ts'): MateSolver {
  let ex: MateWasmExports | null = null;
  try {
    ex = new WebAssembly.Instance(module, {}).exports as unknown as MateWasmExports;
  } catch (error) {
    if (onTrap === 'ts') throw error;
  }
  const encoder = new TextEncoder();
  const fallback: MateSolver = onTrap === 'ts' ? tsMateSolver() : () => ({ verdict: 'ERROR', nodes: 0, engine: 'wasm' });
  let broken = false;
  return (board, config, plies, budget, profile) => {
    if (broken) return fallback(board, config, plies, budget, profile);
    if (ex === null) {
      broken = true;
      return { ...fallback(board, config, plies, budget, profile), wasmFailure: true };
    }
    const bytes = encoder.encode(boardToFen(board));
    let raw: number;
    try {
      const ptr = ex.mate_buf(bytes.length);
      new Uint8Array(ex.memory.buffer, ptr, bytes.length).set(bytes);
      raw = ex.mate_check(bytes.length, profile === 'komugi' ? 0 : 1, plies, budget);
    } catch {
      broken = true;
      return { ...fallback(board, config, plies, budget, profile), wasmFailure: true };
    }
    if (raw < 0) return { verdict: 'ERROR', nodes: 0, engine: 'wasm' };
    const code = raw % 8;
    return { verdict: WASM_VERDICTS[code]!, nodes: (raw - code) / 8, engine: 'wasm' };
  };
}

// What check() tells tree.ts.
export const CHECK_NONE = 0;
export const CHECK_PROVEN = 1;
// Not proven, at a komugi node R4 flags: flag the exposing edges once the
// node is built (flagExposing).
export const CHECK_FLAG_EXPOSING = 2;
export type CheckOutcome = typeof CHECK_NONE | typeof CHECK_PROVEN | typeof CHECK_FLAG_EXPOSING;

interface EdgeInfo {
  // The lowest index of an edge that wins for the node's mover, or -1.
  win: number;
  // Edges that lose for the node's mover, how many, and how many of them
  // R4 flagged (and which: null until one is).
  lose: Uint8Array;
  losing: number;
  exposing: number;
  r4: Uint8Array | null;
}

const DEFAULT_CLOCK = (): number => performance.now();

function freshStats(plies: number, budget: number): InTreeMateStats {
  return {
    plies,
    budget,
    profile: null,
    checks: 0,
    mates: 0,
    captures: 0,
    noMate: 0,
    unknown: 0,
    errors: 0,
    captureOnly: 0,
    captureOnlyHits: 0,
    downgraded: 0,
    rootRepeatedKeys: 0,
    r2ActiveAtRoot: false,
    tsCalls: 0,
    wasmFailures: 0,
    solverNodes: 0,
    solverMs: 0,
    skippedDraft: 0,
    skippedPlyCap: 0,
    skippedHook: 0,
    skippedRules: 0,
    provenLeaves: 0,
    provenStops: 0,
    terminalFlags: 0,
    propagatedWin: 0,
    propagatedLoss: 0,
    exposingFlags: 0,
    exposingLosses: 0,
    nonAlternating: 0,
    rootStatus: null,
    rootPL: 0,
    rootPW: 0,
    rootPlayed: null,
    rootFrom: null,
    rootAlarms: 0,
    rootTier: 'off',
    rootTierSkip: null,
    rootTierNodes: 0,
    rootTierPlies: null,
    rootTierAction: null,
    rootTierMs: 0,
  };
}

// One search's check: its solver, the edge flags and the stats. Built when
// the search starts, dropped with it.
export class InTreeMateRun {
  readonly plies: number;
  readonly budget: number;
  readonly stats: InTreeMateStats;
  // Whether the root own-mate tier runs in this search, and its line budgets
  // when the caller set them.
  readonly rootOwnMate: boolean;
  readonly rootLineBudgets: readonly [number, number] | undefined;
  readonly clock: () => number;
  private readonly makeSolver: () => MateSolver;
  private solve: MateSolver | null = null;
  private readonly observe: ((event: InTreeMateEvent) => void) | undefined;
  private readonly edges = new Map<MatchNode, EdgeInfo>();
  // The nodes the solver proved (built terminal-shaped by tree.ts).
  private readonly leaves = new Set<MatchNode>();

  // `rootGame`: the search's root Game, read once for R13's root stats.
  constructor(opts: InTreeMateOptions, rootGame?: Game) {
    if (!Number.isInteger(opts.plies) || opts.plies < 1 || opts.plies % 2 !== 1) {
      throw new Error(`inTreeMate.plies must be a positive odd integer, got ${opts.plies}`);
    }
    if (!Number.isInteger(opts.budget) || opts.budget < 1) {
      throw new Error(`inTreeMate.budget must be a positive integer, got ${opts.budget}`);
    }
    this.plies = opts.plies;
    this.budget = opts.budget;
    this.stats = freshStats(opts.plies, opts.budget);
    this.makeSolver = opts.solver;
    this.clock = opts.clock ?? DEFAULT_CLOCK;
    this.observe = opts.observe;
    this.rootOwnMate = opts.rootOwnMate === true;
    this.rootLineBudgets = opts.rootLineBudgets;
    // Until the tier runs: a root check before it may end the search.
    if (this.rootOwnMate) this.stats.rootTier = 'notRun';
    if (rootGame !== undefined) {
      this.stats.rootRepeatedKeys = rootGame.repeatedKeyCount();
      this.stats.r2ActiveAtRoot = this.stats.rootRepeatedKeys > 0;
    }
  }

  // D4/D5: a playout stops at a flagged node other than the root.
  stopsAt(node: MatchNode, root: MatchNode): boolean {
    return node.proven !== 0 && node !== root;
  }

  // A flagged node's exact value, in its own mover's frame.
  static exactValue(node: MatchNode): Float64Array<ArrayBuffer> {
    return node.proven > 0 ? Float64Array.of(1, 0, 0) : Float64Array.of(0, 0, 1);
  }

  // A playout ended at `node` without an evaluation: counted when `node` is
  // a proven leaf or a flagged node that is not a real terminal.
  noteStop(node: MatchNode): void {
    if (this.leaves.has(node) || (!node.isTerminal && node.proven !== 0)) this.stats.provenStops += 1;
  }

  // The root own-mate tier's pre-check: one call, on the solver instance the
  // tree's checks then use. It is not one of `checks`; a wasm failure is
  // counted, because the instance reports it only once.
  solveRoot(board: Board, config: RulesConfig, plies: number, budget: number): MateVerdict {
    if (this.solve === null) this.solve = this.makeSolver();
    const result = this.solve(board, config, plies, budget, mateProfileOf(config)!);
    this.stats.rootTierNodes += result.nodes;
    if (result.wasmFailure === true) this.stats.wasmFailures += 1;
    return result.verdict;
  }

  // D2 + D3: whether the side to move at `state` (a new, non-terminal,
  // non-root node) has a proven checks-only mate or can take the marshal.
  check(state: MatchState): CheckOutcome {
    const game = state.game;
    const stats = this.stats;
    if (game.scoreTerminal !== undefined) {
      stats.skippedHook += 1;
      return CHECK_NONE;
    }
    const config = game.config;
    const profile = mateProfileOf(config);
    if (profile === null) {
      stats.skippedRules += 1;
      return CHECK_NONE;
    }
    stats.profile = profile;
    const board = game.board;
    if (board.draftW !== 0 || board.draftB !== 0) {
      stats.skippedDraft += 1;
      return CHECK_NONE;
    }
    // R9: a mate in `plies` lands on ply turns + plies, a capture on
    // turns + 1, and winState scores the cap a draw before either.
    const cap = config.plyCap;
    const turns = game.turns;
    if (cap !== null && turns + this.plies >= cap) {
      if (turns + 1 >= cap) {
        stats.skippedPlyCap += 1;
        return CHECK_NONE;
      }
      stats.captureOnly += 1;
      const hit = canCaptureMarshal(board, config);
      if (hit) stats.captureOnlyHits += 1;
      return this.conclude(state, hit ? 'CAPTURE' : 'NO_MATE', 0, 'ts', true, false);
    }
    if (this.solve === null) this.solve = this.makeSolver();
    const t0 = this.clock();
    const result = this.solve(board, config, this.plies, this.budget, profile);
    stats.solverMs += this.clock() - t0;
    stats.checks += 1;
    stats.solverNodes += result.nodes;
    if (result.engine === 'ts') stats.tsCalls += 1;
    if (result.wasmFailure === true) stats.wasmFailures += 1;
    switch (result.verdict) {
      case 'MATE':
        stats.mates += 1;
        break;
      case 'CAPTURE':
        stats.captures += 1;
        break;
      case 'NO_MATE':
        stats.noMate += 1;
        break;
      case 'UNKNOWN':
        stats.unknown += 1;
        break;
      default:
        stats.errors += 1;
    }
    // R28: R4 also needs plies >= 3. Its capture lands on ply turns + 2,
    // which `turns + plies < cap` above keeps below the cap only from
    // plies 3 on; at plies 1 a flag could stand for a capture the cap scores
    // a draw.
    const flag = profile === 'komugi' && this.plies >= 3 && (cap === null || turns + 2 < cap);
    return this.conclude(state, result.verdict, result.nodes, result.engine, false, flag);
  }

  private conclude(
    state: MatchState,
    verdict: MateVerdict,
    nodes: number,
    engine: MateCheckResult['engine'],
    captureOnly: boolean,
    flag: boolean,
  ): CheckOutcome {
    const game = state.game;
    const proof = verdict === 'MATE' || verdict === 'CAPTURE';
    // R2: one key at count >= 2 is enough for a 6-position line to reach a
    // fourfold repetition the solver never sees; the exposure flags (a
    // capture after one reply) need a key at count 3, which this covers.
    // R13: only a key the line can reach counts -- within 2 squares per ply.
    const repeated = game.repeatedKeyWithin(2 * this.plies);
    const downgraded = proof && repeated;
    if (downgraded) this.stats.downgraded += 1;
    const proven = proof && !repeated;
    if (this.observe !== undefined) {
      this.observe({ kind: 'check', game, legal: state.legalMask(), verdict, nodes, engine, captureOnly, proven, downgraded });
    }
    if (proven) return CHECK_PROVEN;
    return flag && !repeated && !proof ? CHECK_FLAG_EXPOSING : CHECK_NONE;
  }

  // D4: the node tree.ts built for a state `check` proved.
  noteProvenLeaf(node: MatchNode): void {
    node.proven = PROVEN_WIN;
    this.leaves.add(node);
    this.stats.provenLeaves += 1;
  }

  // R9: a real terminal node is flagged when its result is decisive (never
  // under a scoreTerminal hook, whose results the check does not model).
  noteTerminal(node: MatchNode, state: MatchState): void {
    if (state.game.scoreTerminal !== undefined) return;
    const wdl = node.wdlNet;
    if (wdl[0] === 1) node.proven = PROVEN_WIN;
    else if (wdl[2] === 1) node.proven = PROVEN_LOSS;
    else return;
    this.stats.terminalFlags += 1;
  }

  private infoOf(node: MatchNode): EdgeInfo {
    let info = this.edges.get(node);
    if (info === undefined) {
      info = { win: -1, lose: new Uint8Array(node.width), losing: 0, exposing: 0, r4: null };
      this.edges.set(node, info);
    }
    return info;
  }

  // Read-only accessors (for tests and audits, and the progress events). How
  // many of `node`'s edges are counted losing for its mover.
  losingEdges(node: MatchNode): number {
    return this.edges.get(node)?.losing ?? 0;
  }

  // Whether R4 flagged `node`'s edge `index` lost.
  isExposingEdge(node: MatchNode, index: number): boolean {
    const r4 = this.edges.get(node)?.r4;
    return r4 !== null && r4 !== undefined && r4[index] === 1;
  }

  // Whether the solver proved `node` (as opposed to a flag set on a real
  // terminal or by propagation).
  isProvenLeaf(node: MatchNode): boolean {
    return this.leaves.has(node);
  }

  // R20: `node`'s edges selection avoids -- each one losing for its mover
  // (R4-flagged, or to a child proven a win for the other colour) -- masked
  // out, or null when there is none or every edge is one (selection's own
  // fallback).
  lostMask(node: MatchNode): Uint8Array | null {
    const mask = new Uint8Array(node.width).fill(1);
    let lost = 0;
    for (let i = 0; i < node.width; i++) {
      if (this.edgeOutcome(node, i) < 0) {
        mask[i] = 0;
        lost += 1;
      }
    }
    return lost === 0 || lost === node.width ? null : mask;
  }

  // The other half of the root's rule: `node`'s edges proven won for its
  // mover, or null when there is none.
  wonMask(node: MatchNode): Uint8Array | null {
    let mask: Uint8Array | null = null;
    for (let i = 0; i < node.width; i++) {
      if (this.edgeOutcome(node, i) > 0) (mask ??= new Uint8Array(node.width))[i] = 1;
    }
    return mask;
  }

  private markLosing(node: MatchNode, info: EdgeInfo): void {
    if (info.losing === node.width && node.proven === 0) {
      node.proven = PROVEN_LOSS;
      this.stats.propagatedLoss += 1;
      if (info.exposing > 0) this.stats.exposingLosses += 1;
    }
  }

  // R4: `node` was just built for `state`, a komugi node check() returned
  // CHECK_FLAG_EXPOSING for: each legal edge that leaves the mover's marshal
  // capturable is flagged lost.
  flagExposing(node: MatchNode, state: MatchState): void {
    const game = state.game;
    const safe = nonExposingMoveIds(game.board, game.config);
    let info: EdgeInfo | null = null;
    const flagged: number[] = [];
    for (let i = 0; i < node.width; i++) {
      if (safe.has(node.actions[i]!)) continue;
      info ??= this.infoOf(node);
      if (info.lose[i] === 1) continue;
      info.lose[i] = 1;
      info.losing += 1;
      info.exposing += 1;
      (info.r4 ??= new Uint8Array(node.width))[i] = 1;
      flagged.push(node.actions[i]!);
    }
    if (info === null) return;
    this.stats.exposingFlags += flagged.length;
    if (this.observe !== undefined && flagged.length > 0) this.observe({ kind: 'exposing', game, actions: flagged });
    this.markLosing(node, info);
  }

  // D5 propagation: the backup just added a visit to `parent`'s edge `index`,
  // whose child is `child`.
  propagate(parent: MatchNode, index: number, child: MatchNode): void {
    const s = child.proven;
    if (s === 0) return;
    const alternates = child.toPlay !== parent.toPlay;
    const edge = alternates ? -s : s;
    const info = this.infoOf(parent);
    if (edge > 0) {
      if (info.win < 0) {
        if (!alternates) this.stats.nonAlternating += 1;
        info.win = index;
      } else if (index < info.win) {
        info.win = index;
      }
      if (parent.proven === 0) {
        parent.proven = PROVEN_WIN;
        this.stats.propagatedWin += 1;
      }
      return;
    }
    if (info.lose[index] === 1) return;
    if (!alternates) this.stats.nonAlternating += 1;
    info.lose[index] = 1;
    info.losing += 1;
    this.markLosing(parent, info);
  }

  // The edge at `index` of `parent`: +1 a proven win for the parent's mover,
  // -1 a proven loss, 0 neither (or not created yet).
  edgeOutcome(parent: MatchNode, index: number): number {
    const info = this.edges.get(parent);
    if (info !== undefined && info.lose[index] === 1) return -1;
    const child = parent.children.get(index) as MatchNode | undefined;
    if (child === undefined || child.proven === 0) return 0;
    return child.toPlay === parent.toPlay ? child.proven : -child.proven;
  }

  // D5 selection (playoutGen's descent): selectChild unless the node has a
  // flagged edge.
  select(node: MatchNode, config: MatchConfig, bias?: BiasReader): number {
    const info = this.edges.get(node);
    if (info === undefined) return selectChild(node, config, bias);
    return pickFlagged(node, info, () => puctScores(node, config, bias), () => selectChild(node, config, bias));
  }

  // The same over the virtual-loss scorer (beginPlayout's descent).
  selectVirtual(node: MatchNode, config: VirtualConfig, overlay: Overlay, bias?: BiasReader): number {
    const info = this.edges.get(node);
    if (info === undefined) return selectChildVirtual(node, config, overlay, bias);
    return pickFlagged(
      node,
      info,
      () => puctScoresVirtual(node, config, overlay, bias),
      () => selectChildVirtual(node, config, overlay, bias),
    );
  }

  // The stats as the search reports them (the root's flag read now); with an
  // observer and the root's Game, the 'final' event first.
  finish(root: MatchNode | null, game?: Game): InTreeMateStats {
    if (this.observe !== undefined && root !== null && game !== undefined) this.observe({ kind: 'final', root, game, run: this });
    const s = root === null ? 0 : root.proven;
    this.stats.rootStatus = s > 0 ? 'win' : s < 0 ? 'loss' : null;
    return { ...this.stats };
  }
}

// R9: the edges of `node` whose child is proven a win for the other colour
// masked out, or null when there is none or every edge is one (never
// anything but null with the check off).
export function provenLostMask(node: MatchNode): Uint8Array | null {
  let mask: Uint8Array | null = null;
  let lost = 0;
  for (const [i, c] of node.children) {
    const proven = c.proven ?? 0;
    if (proven === 0) continue;
    const child = c as MatchNode;
    if ((child.toPlay === node.toPlay ? proven : -proven) >= 0) continue;
    mask ??= new Uint8Array(node.width).fill(1);
    mask[i] = 0;
    lost += 1;
  }
  return mask === null || lost === node.width ? null : mask;
}

// D5's rule over one node's scores: the lowest winning edge when there is
// one; with no edge losing or every edge losing, the plain choice; else the
// best-scoring edge that is not losing (the lowest index on a tie).
function pickFlagged(node: MatchNode, info: EdgeInfo, scores: () => Float64Array, plain: () => number): number {
  if (info.win >= 0) return info.win;
  if (info.losing === 0 || info.losing === node.width) return plain();
  const s = scores();
  let best = -1;
  for (let i = 0; i < node.width; i++) {
    if (info.lose[i] === 1) continue;
    if (best < 0 || s[i]! > s[best]!) best = i;
  }
  return best;
}
