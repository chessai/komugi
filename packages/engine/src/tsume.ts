// KOM-1384 (KOM-1355 Unit 5b-i): exact TypeScript port of
// src/komugi/search/tsume_core.py -- the generic df-pn (Nagai 2002) AND/OR
// mate search. It knows nothing about Gungi; everything it needs about a
// position arrives through TsumeProblem. See tsume_core.py's module
// docstring for the pn/dn algebra, the depth cap and the repetition/taint
// rule this is a line-for-line port of.
//
// KOM-1372 (KOM-1355 Unit 5b): the Gungi binding below -- GungiTsumeProblem
// (a port of tsume.py's CyTsumeProblem, checks-only), LeafDfPn (a port of
// tsume_check.py's _LeafDfPn, the S7 leaf), verifyOpponentMate and
// ownMateWitness (tsume_check.py's two entry points) -- is the TypeScript
// half of that port, over this module's generic df-pn core.
//
// The Python reference this is a port of (named below by file and function)
// is partly outside this repository: tsume_core.py and tsume.py are here;
// tsume_check.py, tsume.py's rules-profile argument, and cymovegen's
// generate_checking_moves and _p0_holds are not yet.

import { Board, colorOf, typeIndex } from './board.ts';
import { applyMove } from './apply.ts';
import { generateCheckingMoves, p0Holds } from './check.ts';
import { MARSHAL, WHITE } from './constants.ts';
import { generateRecords, type MoveRecord } from './movegen.ts';
import { forEachArataMove } from './movegen_arata.ts';
import { forEachBoardMove } from './movegen_board.ts';
import { fullKey } from './repetition.ts';
import { toRulesConfig, rulesConfigKey } from './rules_config.ts';
import type { RulesConfig, RulesProfile } from './rules_config.ts';
import { buildSan } from './san.ts';
import { inCheck, isCheckmate, isStalemate } from './terminal.ts';

/** The "infinite" proof/disproof number. */
export const INF = 1 << 30;

/** The two ways a node can be terminal *before* its children are looked at. */
export type Outcome = 'PROVED' | 'DISPROVED';

/** A solver verdict. UNKNOWN means the budget ran out, not a claim about the position. */
export type Verdict = 'MATE' | 'NO_MATE' | 'UNKNOWN';

/** The whole of what the search may learn about a position. */
export interface TsumeProblem<N> {
  children(node: N): ReadonlyArray<readonly [string, N]>;
  terminal(node: N): Outcome | null;
  digest(node: N): string;
}

/** What a solve returns. `line` is non-empty exactly when MATE. */
export interface TsumeResult {
  readonly verdict: Verdict;
  readonly line: readonly string[];
  readonly nodes: number;
}

/** Python's `(digest, max_plies - depth)` transposition-table key. */
export function tableKey(digest: string, remaining: number): string {
  return `${digest}#${remaining}`;
}

/** Transposition state that may outlive one `solveProblem` call. */
export class TsumeTable {
  entries: Map<string, [number, number]> = new Map();
  tainted: Set<string> = new Set();
  lines: Map<string, [number, string[]] | null> = new Map();
}

/** Raised inside the recursion the moment the node budget is spent. */
export class BudgetExhausted extends Error {}

/** Proof/disproof pair for a child that has never been looked at. */
const UNVISITED: readonly [number, number] = [1, 1];

export class DfPn<N> {
  nodes = 0;

  protected problem: TsumeProblem<N>;
  protected maxPlies: number;
  protected budget: number;
  protected tt: Map<string, [number, number]>;
  protected tainted: Set<string>;
  // Digest -> depth of the occurrence on the path currently being searched.
  // Membership is the repetition test. Path-local by definition, so it is
  // never shared and never comes from the table.
  protected path: Map<string, number> = new Map();
  protected lineMemo: Map<string, [number, string[]] | null>;

  constructor(problem: TsumeProblem<N>, maxPlies: number, nodeBudget: number, table?: TsumeTable) {
    this.problem = problem;
    this.maxPlies = maxPlies;
    this.budget = nodeBudget;
    const t = table ?? new TsumeTable();
    this.tt = t.entries;
    this.tainted = t.tainted;
    this.lineMemo = t.lines;
  }

  // -- small helpers --------------------------------------------------

  /** OR nodes (attacker to move) sit at even depth; the root is depth 0. */
  protected isOr(depth: number): boolean {
    return depth % 2 === 0;
  }

  protected key(digest: string, depth: number): string {
    return tableKey(digest, this.maxPlies - depth);
  }

  /** Charge one node to the budget and generate *node*'s children. */
  protected expand(node: N): ReadonlyArray<readonly [string, N]> {
    if (this.nodes >= this.budget) {
      throw new BudgetExhausted();
    }
    this.nodes += 1;
    return this.problem.children(node);
  }

  /**
   * `[pn, dn, tainted]` if *node* resolves without generating moves.
   *
   * Three ways that happens, in this order: the problem calls the node
   * terminal; the node repeats an ancestor on this path (tainted); or the
   * attacker is out of plies.
   */
  protected preExpansionValue(node: N, depth: number, digest: string): [number, number, boolean] | null {
    const outcome = this.problem.terminal(node);
    if (outcome === 'PROVED') {
      if (this.isOr(depth)) {
        throw new RangeError(
          'terminal() returned PROVED at an OR-parity node: a win with the attacker still to move is not a tsume mate',
        );
      }
      return [0, INF, false];
    }
    if (outcome === 'DISPROVED') {
      return [INF, 0, false];
    }
    if (this.path.has(digest)) {
      return [INF, 0, true];
    }
    if (this.isOr(depth) && depth >= this.maxPlies) {
      return [INF, 0, false];
    }
    return null;
  }

  protected record(key: string, pn: number, dn: number, tainted: boolean): void {
    if (tainted) {
      this.tainted.add(key);
    } else {
      this.tt.set(key, [pn, dn]);
    }
  }

  // -- the search -------------------------------------------------------

  searchRoot(root: N): [number, number] {
    const [pn, dn] = this.mid(root, 0, INF, INF);
    return [pn, dn];
  }

  /** Nagai's MID: search *node* until pn or dn crosses its threshold. */
  protected mid(node: N, depth: number, thPn: number, thDn: number): [number, number, boolean] {
    const digest = this.problem.digest(node);
    const key = this.key(digest, depth);

    const resolved = this.preExpansionValue(node, depth, digest);
    if (resolved !== null) {
      const [pn, dn, tainted] = resolved;
      this.record(key, pn, dn, tainted);
      return resolved;
    }

    const stored = this.tt.get(key);
    if (stored !== undefined) {
      const [storedPn, storedDn] = stored;
      if (storedPn >= thPn || storedDn >= thDn) {
        return [storedPn, storedDn, false];
      }
    }

    const orNode = this.isOr(depth);
    const children = this.expand(node);
    if (children.length === 0) {
      // No checking move for the attacker (disproof), or no reply at all for
      // the defender -- which is checkmate, and the whole point of the search.
      const [pn, dn]: [number, number] = orNode ? [INF, 0] : [0, INF];
      this.record(key, pn, dn, false);
      return [pn, dn, false];
    }

    const childKeys = children.map(([, c]) => this.key(this.problem.digest(c), depth + 1));
    // Values learned during *this* expansion. They must be kept locally as
    // well as in the TT, because a tainted child result is deliberately not
    // stored -- without this the loop below would re-read (1, 1) for it
    // forever and never make progress.
    const local = new Map<number, readonly [number, number]>();
    let tainted = false;

    this.path.set(digest, depth);
    let pn = 0;
    let dn = 0;
    // KOM-1390: values is allocated once per expansion (not rebuilt each
    // iteration), and minPn/minDn/sumPn/sumDn are accumulated in the same
    // index-order pass instead of a spread Math.min + a separate reduce.
    const values: Array<readonly [number, number]> = new Array(children.length);
    try {
      for (;;) {
        let minPn = Infinity;
        let minDn = Infinity;
        let sumPn = 0;
        let sumDn = 0;
        for (let i = 0; i < children.length; i++) {
          const v = local.get(i) ?? this.tt.get(childKeys[i]!) ?? UNVISITED;
          values[i] = v;
          if (v[0] < minPn) minPn = v[0];
          if (v[1] < minDn) minDn = v[1];
          sumPn += v[0];
          sumDn += v[1];
        }
        if (orNode) {
          pn = minPn;
          dn = Math.min(INF, sumDn);
        } else {
          pn = Math.min(INF, sumPn);
          dn = minDn;
        }
        if (pn >= thPn || dn >= thDn) {
          break;
        }
        const [index, childThPn, childThDn] = selectChild(values, orNode, pn, dn, thPn, thDn);
        const child = children[index]!;
        const [childPn, childDn, childTainted] = this.mid(child[1], depth + 1, childThPn, childThDn);
        local.set(index, [childPn, childDn]);
        tainted = tainted || childTainted;
      }
    } finally {
      this.path.delete(digest);
    }

    tainted = tainted || childKeys.some((k) => this.tainted.has(k));
    this.record(key, pn, dn, tainted);
    return [pn, dn, tainted];
  }

  // -- line extraction ----------------------------------------------------

  /** The optimal line from *node*, or `null` if the attack fails there. */
  bestLine(node: N, depth: number): [number, string[]] | null {
    const [result] = this.bestLineInner(node, depth, this.maxPlies - depth);
    return result;
  }

  /** Shortest mate from *node* within *limit* further plies, and its taint. */
  protected bestLineInner(node: N, depth: number, limit: number): [[number, string[]] | null, boolean] {
    const digest = this.problem.digest(node);
    const key = tableKey(digest, limit);

    const outcome = this.problem.terminal(node);
    if (outcome === 'PROVED') {
      if (this.isOr(depth)) {
        throw new RangeError(
          'terminal() returned PROVED at an OR-parity node: a win with the attacker still to move is not a tsume mate',
        );
      }
      return [[0, []], false];
    }
    if (outcome === 'DISPROVED') {
      return [null, false];
    }
    if (this.path.has(digest)) {
      return [null, true];
    }
    const orNode = this.isOr(depth);
    if (orNode && limit < 1) {
      return [null, false];
    }
    const memoed = this.lineMemo.get(key);
    if (this.lineMemo.has(key)) {
      return [memoed ?? null, false];
    }

    const children = this.expand(node);
    let best: [number, string[]] | null = null;
    let tainted = false;
    this.path.set(digest, depth);
    try {
      if (children.length === 0) {
        // No reply at an AND node is checkmate: zero further plies.
        best = orNode ? null : [0, []];
      } else if (orNode) {
        let budget = limit;
        for (const [label, child] of children) {
          if (budget < 1) {
            break;
          }
          const [sub, subTainted] = this.bestLineInner(child, depth + 1, budget - 1);
          tainted = tainted || subTainted;
          if (sub === null) {
            continue;
          }
          best = [sub[0] + 1, [label, ...sub[1]]];
          budget = best[0] - 2;
        }
      } else {
        let longest: [number, string[]] | null = null;
        for (const [label, child] of children) {
          const [sub, subTainted] = this.bestLineInner(child, depth + 1, limit - 1);
          tainted = tainted || subTainted;
          if (sub === null) {
            // One reply survives, so the defender plays it and the attack
            // fails here, whatever the others do.
            longest = null;
            break;
          }
          const candidate: [number, string[]] = [sub[0] + 1, [label, ...sub[1]]];
          if (longest === null || candidate[0] > longest[0]) {
            longest = candidate;
          }
        }
        best = longest;
      }
    } finally {
      this.path.delete(digest);
    }

    if (!tainted) {
      this.lineMemo.set(key, best);
    }
    return [best, tainted];
  }
}

/**
 * Nagai's most-proving child and the thresholds to search it with.
 *
 * At an OR node the child with the smallest pn is the most-proving one, and
 * it is searched until its pn passes the *second* smallest (at which point
 * that sibling becomes more promising) or the node's own threshold. At an AND
 * node the same argument runs on dn. Ties go to the earliest child, so the
 * search -- and therefore the line it returns -- is deterministic.
 */
function selectChild(
  values: ReadonlyArray<readonly [number, number]>,
  orNode: boolean,
  pn: number,
  dn: number,
  thPn: number,
  thDn: number,
): [number, number, number] {
  if (orNode) {
    let bestIndex = 0;
    for (let i = 1; i < values.length; i++) {
      if (values[i]![0] < values[bestIndex]![0]) {
        bestIndex = i;
      }
    }
    let second = INF;
    for (let i = 0; i < values.length; i++) {
      if (i !== bestIndex) {
        second = Math.min(second, values[i]![0]);
      }
    }
    const childThPn = Math.min(thPn, second + 1);
    const childThDn = Math.min(INF, thDn - dn + values[bestIndex]![1]);
    return [bestIndex, childThPn, childThDn];
  }
  let bestIndex = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i]![1] < values[bestIndex]![1]) {
      bestIndex = i;
    }
  }
  let second = INF;
  for (let i = 0; i < values.length; i++) {
    if (i !== bestIndex) {
      second = Math.min(second, values[i]![1]);
    }
  }
  const childThDn = Math.min(thDn, second + 1);
  const childThPn = Math.min(INF, thPn - pn + values[bestIndex]![0]);
  return [bestIndex, childThPn, childThDn];
}

/**
 * Solve *problem* from *root* within *maxPlies* plies and *nodeBudget* nodes.
 *
 * `maxPlies` is the tsume depth and must be odd and at least 1: a mate is
 * delivered by the attacker, so an even cap would spend its last ply on the
 * defender and could never prove anything an odd cap did not.
 *
 * `opts.table` carries transposition state in and out; the default is a
 * fresh one per call, so a solve learns nothing from its predecessors.
 */
export function solveProblem<N>(
  problem: TsumeProblem<N>,
  root: N,
  maxPlies: number,
  nodeBudget = 100_000,
  opts: { table?: TsumeTable } = {},
): TsumeResult {
  if (maxPlies < 1) {
    throw new RangeError(`max_plies must be >= 1, got ${maxPlies}`);
  }
  if (maxPlies % 2 === 0) {
    throw new RangeError(`max_plies must be odd (a mate lands on an attacker ply), got ${maxPlies}`);
  }

  const search = new DfPn<N>(problem, maxPlies, nodeBudget, opts.table);
  try {
    const [pn, dn] = search.searchRoot(root);
    if (pn === 0) {
      const line = search.bestLine(root, 0);
      if (line === null) {
        throw new Error(
          'df-pn proved a mate the exact line search could not find; the two disagree about the same problem, which is a bug',
        );
      }
      return { verdict: 'MATE', line: line[1], nodes: search.nodes };
    }
    if (dn === 0) {
      return { verdict: 'NO_MATE', line: [], nodes: search.nodes };
    }
    return { verdict: 'UNKNOWN', line: [], nodes: search.nodes };
  } catch (err) {
    if (err instanceof BudgetExhausted) {
      return { verdict: 'UNKNOWN', line: [], nodes: search.nodes };
    }
    throw err;
  }
}

// ---------------------------------------------------------------------------
// KOM-1372: the Gungi binding
// ---------------------------------------------------------------------------

// One byte per mode, mixed into GungiTsumeProblem.digest (tsume.py's
// `_MODE_TAG`): GungiTsumeProblem only ever asks the checks-only question,
// so this is the one tag `"checks"` maps to there (`b"\x00"`) rather than a
// live selector.
const CHECKS_MODE_TAG = '\u0000';

// Port of tsume.py's `_marshal_missing`: true when either colour's marshal
// is not on the board in exactly one copy -- counted per colour, since a
// betrayal that converted a marshal would hold the total at two while ending
// the game just as surely.
function marshalMissing(board: Board): boolean {
  let white = 0;
  let black = 0;
  for (const code of board.cells) {
    if (code === 0 || typeIndex(code) !== MARSHAL) {
      continue;
    }
    if (colorOf(code) === WHITE) {
      white += 1;
    } else {
      black += 1;
    }
  }
  return white !== 1 || black !== 1;
}

// `config` with the emitters' own self-exposure filter (ligungi_filter.ts) on:
// they then yield exactly the moves that leave the mover's marshal out of
// check or capture the other one, in the same order, without a trial board
// per move. Under the profiles that play without the filter this is only a
// faster way to find those moves; it never decides which rules apply.
const FILTERED = new WeakMap<RulesConfig, RulesConfig>();

function filteredConfig(config: RulesConfig): RulesConfig {
  if (config.selfExposureFilter) return config;
  let filtered = FILTERED.get(config);
  if (filtered === undefined) {
    filtered = toRulesConfig({ ...config, selfExposureFilter: true, marshalCaptureIsEscape: true });
    FILTERED.set(config, filtered);
  }
  return filtered;
}

// The side to move's moves that leave its marshal out of check or capture the
// other one, in generateRecords' order.
function legalRecords(node: Board, config: RulesConfig): MoveRecord[] {
  if (config.selfExposureFilter) return generateRecords(node, config);
  // The filter refuses the boards p0Holds rejects (no real game has one).
  if (p0Holds(node)) return generateRecords(node, filteredConfig(config));
  const mover = node.turn;
  return generateRecords(node, config).filter((rec) => {
    const child = node.copy();
    applyMove(child, rec.struct);
    return !inCheck(child, mover, config) || marshalMissing(child);
  });
}

// KOM-1448 (experiment, R4): the ids of legalRecords' moves -- under a
// profile without the filter, every legal move not in this set leaves the
// mover's marshal capturable.
export function nonExposingMoveIds(node: Board, config: RulesConfig): Set<number> {
  return new Set(legalRecords(node, config).map((rec) => rec.id));
}

const ESCAPE_FOUND = Symbol('escape-found');

// Whether no move leaves the mover's marshal out of check (or, where that is
// an escape, captures the other one): mate when it is in check, stalemate
// when it is not.
function noEscape(node: Board, config: RulesConfig): boolean {
  if (config.selfExposureFilter || !p0Holds(node)) return isCheckmate(node, config) || isStalemate(node, config);
  const filtered = filteredConfig(config);
  if (isCheckmate(node, filtered) || isStalemate(node, filtered)) return true;
  // Some move escapes or captures the marshal. Only where a capture is no
  // escape, and only with a marshal to capture, can the answer still be yes.
  const mover = node.turn;
  if (config.marshalCaptureIsEscape || !inCheck(node, 1 - mover, config)) return false;
  const visit = (_id: number, struct: Int32Array): void => {
    const child = node.copy();
    applyMove(child, struct);
    if (!marshalMissing(child) || !inCheck(child, mover, config)) throw ESCAPE_FOUND;
  };
  try {
    forEachBoardMove(node, visit, filtered);
    forEachArataMove(node, visit, filtered);
  } catch (err) {
    if (err === ESCAPE_FOUND) return false;
    throw err;
  }
  return true;
}

// Where capturing the marshal is no escape (gungijs), a move that mates wins
// even if it leaves the mover's own marshal in check: those moves. One that
// stalemates instead would save the defender too and is not looked for: it
// takes an attacker who can capture the marshal but may not move at all.
function exposedMates(node: Board, config: RulesConfig): Array<[MoveRecord, Board]> {
  const out: Array<[MoveRecord, Board]> = [];
  for (const rec of generateCheckingMoves(node, 1 - node.turn, config)) {
    const child = node.copy();
    applyMove(child, rec.struct);
    if (inCheck(child, node.turn, config) && noEscape(child, config)) out.push([rec, child]);
  }
  return out;
}

// repetition.ts's fullKey is the engine's exact byte identity of a position
// (cyengine.repetition_key's TS port); hex-encoded the same way
// worker_host.ts's hexDigest is, so GungiTsumeProblem.digest's transposition
// key matches Python's byte-for-byte digest in content, not just in effect.
// KOM-1390: a 256-entry hex table plus one TextDecoder decode, instead of a
// per-byte toString(16).padStart string concatenation.
const HEX_DIGITS = '0123456789abcdef';
const HEX_HI = new Uint8Array(256);
const HEX_LO = new Uint8Array(256);
for (let i = 0; i < 256; i++) {
  HEX_HI[i] = HEX_DIGITS.charCodeAt(i >> 4);
  HEX_LO[i] = HEX_DIGITS.charCodeAt(i & 0xf);
}
const HEX_DECODER = new TextDecoder();

function hexBytes(bytes: Uint8Array): string {
  const out = new Uint8Array(bytes.length * 2);
  for (let i = 0; i < bytes.length; i++) {
    const byte = bytes[i]!;
    out[i * 2] = HEX_HI[byte]!;
    out[i * 2 + 1] = HEX_LO[byte]!;
  }
  return HEX_DECODER.decode(out);
}

/**
 * The production binding: {@link TsumeProblem} over the Gungi engine
 * (tsume.py's `CyTsumeProblem`, checks-only: the OR node is the attacker's
 * checking moves only, never the quiet-move `"all"` mode).
 *
 * Nodes are {@link Board}s, never mutated -- every child is a fresh
 * `board.copy()`. `digest` is {@link rulesConfigKey} plus the mode tag plus
 * the hex of `fullKey(node)`: exact matters twice over, since it is both the
 * transposition-table key and the repetition test.
 */
export class GungiTsumeProblem implements TsumeProblem<Board> {
  /** The side to move at the root, for the whole search. */
  readonly attacker: number;
  readonly defender: number;
  readonly config: RulesConfig;
  private readonly rulesKey: string;

  constructor(root: Board, rules: RulesProfile | RulesConfig) {
    this.config = toRulesConfig(rules);
    this.rulesKey = rulesConfigKey(this.config);
    this.attacker = root.turn;
    this.defender = 1 - root.turn;
  }

  digest(node: Board): string {
    return this.rulesKey + CHECKS_MODE_TAG + hexBytes(fullKey(node));
  }

  // A marshal off the board ends the game, never as a mate. Where capturing
  // the marshal is no escape, an attacker with no escape of its own has lost
  // or drawn already, though it may still have moves to generate; under the
  // other profiles the defender refutes any such move by capturing.
  terminal(node: Board): Outcome | null {
    if (marshalMissing(node)) return 'DISPROVED';
    if (this.config.marshalCaptureIsEscape || node.turn !== this.attacker) return null;
    return noEscape(node, this.config) ? 'DISPROVED' : null;
  }

  children(node: Board): ReadonlyArray<readonly [string, Board]> {
    return node.turn === this.attacker ? this.attackerMoves(node) : this.defenderReplies(node);
  }

  // The attacker's checking moves: every pseudo-legal move after which the
  // defender is in check (tsume.py's `_attacker_moves` under `"checks"`).
  private attackerMoves(node: Board): Array<[string, Board]> {
    const out: Array<[string, Board]> = [];
    for (const rec of generateCheckingMoves(node, this.defender, this.config)) {
      const child = node.copy();
      applyMove(child, rec.struct);
      out.push([buildSan(node, rec.struct), child]);
    }
    return out;
  }

  // The defender's replies at an AND node (a port of tsume.py's
  // `_defender_replies`): the replies that leave their marshal out of check,
  // then the ones that end the game in their favour although it is attacked.
  private defenderReplies(node: Board): Array<[string, Board]> {
    const records = legalRecords(node, this.config);
    if (this.config.selfExposureFilter) {
      // The rules-1 path: every generated move is already legal (R11), so
      // every one is a reply; only the marshal-capturing enders move to the
      // end.
      const withMarshal: Array<[string, Board]> = [];
      const enders: Array<[string, Board]> = [];
      for (const rec of records) {
        const child = node.copy();
        applyMove(child, rec.struct);
        const label = buildSan(node, rec.struct);
        (marshalMissing(child) ? enders : withMarshal).push([label, child]);
      }
      return [...withMarshal, ...enders];
    }
    // The rules-0 path: escapes (not left in check), then the enders.
    const escapes: Array<[string, Board]> = [];
    const enders: Array<[string, Board]> = [];
    let captures = false;
    for (const rec of records) {
      const child = node.copy();
      applyMove(child, rec.struct);
      const entry: [string, Board] = [buildSan(node, rec.struct), child];
      const capture = marshalMissing(child);
      captures ||= capture;
      if (capture && inCheck(child, this.defender, this.config)) enders.push(entry);
      else escapes.push(entry);
    }
    if (!this.config.marshalCaptureIsEscape) {
      // With no escape the check was mate and the game is over, whatever
      // else the defender could have played.
      if (escapes.length === 0) return [];
      // One winning reply is enough to refute the check.
      if (!captures) {
        for (const [rec, child] of exposedMates(node, this.config)) enders.push([buildSan(node, rec.struct), child]);
      }
    }
    return [...escapes, ...enders];
  }
}

/**
 * {@link DfPn} with the AND node at `depth === maxPlies` evaluated as one
 * node (tsume_check.py's `_LeafDfPn`, overriding `_mid` only; S7). The leaf
 * value is exactly `!isCheckmate(node, config)`: `PROVED` (mate, pn=0) when
 * the profile's own oracle calls it checkmate, `DISPROVED` otherwise.
 */
export class LeafDfPn extends DfPn<Board> {
  private readonly config: RulesConfig;

  constructor(
    problem: TsumeProblem<Board>,
    maxPlies: number,
    nodeBudget: number,
    rules: RulesProfile | RulesConfig,
    table?: TsumeTable,
  ) {
    super(problem, maxPlies, nodeBudget, table);
    this.config = toRulesConfig(rules);
  }

  protected override mid(node: Board, depth: number, thPn: number, thDn: number): [number, number, boolean] {
    if (!this.isOr(depth) && depth === this.maxPlies) {
      const digest = this.problem.digest(node);
      const key = this.key(digest, depth);

      const resolved = this.preExpansionValue(node, depth, digest);
      if (resolved !== null) {
        const [pn, dn, tainted] = resolved;
        this.record(key, pn, dn, tainted);
        return resolved;
      }

      const stored = this.tt.get(key);
      if (stored !== undefined && ((stored[0] === 0 && stored[1] === INF) || (stored[0] === INF && stored[1] === 0))) {
        return [stored[0], stored[1], false];
      }

      if (this.nodes >= this.budget) {
        throw new BudgetExhausted();
      }
      this.nodes += 1;
      // An AND node is always in check, so here no escape is mate.
      const mate = noEscape(node, this.config);
      const [pn, dn]: [number, number] = mate ? [0, INF] : [INF, 0];
      this.record(key, pn, dn, false);
      return [pn, dn, false];
    }
    return super.mid(node, depth, thPn, thDn);
  }
}

/** Options {@link verifyOpponentMate} takes beyond `(board, rules, nodeBudget)`. */
export interface VerifyOpponentMateOptions {
  readonly maxPlies?: number;
  readonly withLine?: boolean;
}

/**
 * Checks-only tsume at `board` under `rules`, via the leaf AND node above
 * (tsume_check.py's `verify_opponent_mate`).
 *
 * Throws on the same three roots `verify_opponent_mate` refuses: a marshal
 * off the board, the position still in the draft, or the defender already in
 * check -- tested with the profile's own `inCheck`. `withLine: false` (the
 * default is `true`) is a proof-only solve: `MATE` as soon as df-pn proves
 * it, nodes are df-pn nodes only, and the line is `[]`.
 */
export function verifyOpponentMate(
  board: Board,
  rules: RulesProfile | RulesConfig,
  nodeBudget: number,
  opts: VerifyOpponentMateOptions = {},
): TsumeResult {
  const { maxPlies = 3, withLine = true } = opts;
  const config = toRulesConfig(rules);
  if (marshalMissing(board)) {
    throw new Error('not a tsume position (a marshal is off the board)');
  }
  if (board.draftW !== 0 || board.draftB !== 0) {
    throw new Error('not a tsume position (the position is still in the draft)');
  }
  const defender = 1 - board.turn;
  if (inCheck(board, defender, config)) {
    throw new Error('not a tsume position (the defender is already in check)');
  }

  const problem = new GungiTsumeProblem(board, config);
  const search = new LeafDfPn(problem, maxPlies, nodeBudget, config);
  try {
    const [pn, dn] = search.searchRoot(board);
    if (pn === 0) {
      if (!withLine) {
        return { verdict: 'MATE', line: [], nodes: search.nodes };
      }
      const line = search.bestLine(board, 0);
      if (line === null) {
        throw new Error(
          'df-pn proved a mate the exact line search could not find; the two disagree about the same problem, which is a bug',
        );
      }
      return { verdict: 'MATE', line: line[1], nodes: search.nodes };
    }
    if (dn === 0) {
      return { verdict: 'NO_MATE', line: [], nodes: search.nodes };
    }
    return { verdict: 'UNKNOWN', line: [], nodes: search.nodes };
  } catch (err) {
    if (err instanceof BudgetExhausted) {
      return { verdict: 'UNKNOWN', line: [], nodes: search.nodes };
    }
    throw err;
  }
}

/**
 * The S10 algorithm: our own checks-only forced mate at the root, with its
 * node cost (tsume_check.py's `own_mate_witness`).
 *
 * Root-solves `board` (proof-only, since the line is never read). If
 * `MATE`, walks the root's checking moves in ascending action id; a move
 * passes iff every defender reply's child is `MATE` at `maxPlies: 1` within
 * the remaining budget. A marshal-capturing reply (a game ender for the
 * defender) fails the candidate, and so does, where capturing the marshal is
 * no escape, a reply that mates us. The first move that passes is the
 * witness; returns `[null, nodes spent]` if none passes within budget or the
 * root itself is not `MATE`.
 */
export function ownMateWitness(
  board: Board,
  rules: RulesProfile | RulesConfig,
  nodeBudget: number,
): [number | null, number] {
  const config = toRulesConfig(rules);
  const rootResult = verifyOpponentMate(board, config, nodeBudget, { withLine: false });
  let used = rootResult.nodes;
  if (rootResult.verdict !== 'MATE') {
    return [null, used];
  }

  const opponent = 1 - board.turn;
  const checks: Array<[number, Board]> = [];
  for (const rec of generateCheckingMoves(board, opponent, config)) {
    const child = board.copy();
    applyMove(child, rec.struct);
    checks.push([rec.id, child]);
  }
  checks.sort((a, b) => a[0] - b[0]);

  for (const [actionId, checkingChild] of checks) {
    if (!config.marshalCaptureIsEscape) {
      if (noEscape(checkingChild, config)) return [actionId, used];
      // A reply can capture our marshal: the loop below would find it too, but
      // exposedMates is slow on such a board.
      if (inCheck(checkingChild, 1 - opponent, config)) continue;
      if (exposedMates(checkingChild, config).length > 0) continue;
    }
    let passes = true;
    for (const reply of legalRecords(checkingChild, config)) {
      const replyChild = checkingChild.copy();
      applyMove(replyChild, reply.struct);
      if (marshalMissing(replyChild)) {
        passes = false;
        break;
      }
      if (used >= nodeBudget) {
        return [null, used];
      }
      const replyResult = verifyOpponentMate(replyChild, config, nodeBudget - used, {
        maxPlies: 1,
        withLine: false,
      });
      used += replyResult.nodes;
      if (replyResult.verdict !== 'MATE') {
        passes = false;
        break;
      }
    }
    if (passes) {
      return [actionId, used];
    }
  }
  return [null, used];
}
