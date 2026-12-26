// What the network answered lately, so that a search does not ask it the same
// question twice. A game asks many questions again: other move orders lead to
// the same position within a search, and part of the tree below the move that
// was played was already looked at in the search before.
//
// It wraps the evaluator of one search below the moves-left term (search/mlh.ts
// shifts an answer by the root of its own search, so only the raw answer can be
// used again) and changes nothing the search sees: a known answer keeps its
// place in the batch, and only the other rows are sent, in their order.

import type { MlhBatchEvaluator } from './batch_evaluator.ts';
import { ACTION_SIZE, HAND_SIZE, NUM_CELLS } from './constants.ts';
import { MaxTurns } from './game.ts';
import { RULE_FEATURES } from './rule_features.ts';
import type { MlhLeafEval, MlhLeafEvaluator, MlhLeafEvaluatorAsync } from './search/mlh.ts';
import type { MatchState } from './search/state.ts';

// What the memory may weigh; beyond it the least recently used answers go. It
// holds about 1,500 answers in the draft and more after it. More room finds
// next to nothing more, even at `awakened` with pondering, whose searches need
// this much; `focused` would do with a third.
export const ANSWER_MEMORY_BYTES = 6_000_000;

// An answer's weight with its key: six bytes a legal move, and the rest as
// measured in Node 24.
const ANSWER_BYTES = 750;
const ANSWER_BYTES_PER_MOVE = 6;

// The units of a key before the legal moves: 81 towers, 14 pairs of hand
// counts, flags, two clocks and the last move's two squares.
const POSITION_UNITS = NUM_CELLS / 3 + HAND_SIZE / 2 + 5;

// Everything the network's answer to `state` is made of, for one network:
// what observation.ts reads for its planes, value for value, and the legal
// moves, which say which logits an answer keeps. The legal moves are not a
// function of the planes: they depend on the rules too, and a search's root may
// not end its draft early. Two states have the same key exactly when they have
// the same encoded input and the same legal moves, so a plane added to
// observation.ts must be added here (test/answer_memory.test.ts compares).
//
// The key is a string because a Map finds a string by its hash and then
// compares all of it. It holds any 16-bit units, so never decode or encode it.
export function questionKey(state: MatchState, legal: ArrayLike<number>): string {
  const { game } = state;
  const { board, lastMove } = game;
  const { cells, hand } = board;
  const units = new Uint16Array(POSITION_UNITS + legal.length);
  let at = 0;
  // A cell is 0 or a code of at most 28: planes 0-83.
  for (let i = 0; i < NUM_CELLS; i += 3) units[at++] = cells[i]! | (cells[i + 1]! << 5) | (cells[i + 2]! << 10);
  // Planes 84-111.
  for (let i = 0; i < HAND_SIZE; i += 2) units[at++] = hand[i]! | (hand[i + 1]! << 8);
  // Planes 112-114, 116, 117 and, at plane map 4, 121-123.
  const repetitions = game.repetitionCount();
  const rules = state.planeMapVersion === 4 ? RULE_FEATURES.get(board.mode) : undefined;
  units[at++] =
    (board.draftW ? 1 : 0) |
    (board.draftB ? 2 : 0) |
    (board.turn === 1 ? 4 : 0) |
    (repetitions >= 2 ? 8 : 0) |
    (repetitions >= 3 ? 16 : 0) |
    (rules === undefined ? 0 : (rules[0] << 5) | (rules[1] << 6) | (rules[2] << 7));
  // Planes 115 and 120.
  units[at++] = Math.min(game.turns, MaxTurns);
  units[at++] = Math.min(game.progressPlies, MaxTurns);
  // Planes 118 and 119: a drop has no origin.
  units[at++] = lastMove !== null && lastMove.fromSq >= 0 ? 1 + lastMove.fromSq * 4 + lastMove.fromTier : 0;
  units[at++] = lastMove !== null ? 1 + lastMove.toSq * 4 + lastMove.toTier : 0;
  units.set(legal, at);
  return String.fromCharCode.apply(null, units as unknown as number[]);
}

// What a search takes from an answer: the logits of the legal moves, in the
// order of the key's, and the raw win/draw/loss and moves-left outputs.
interface Answer {
  logits: Float32Array;
  wdl: Float64Array;
  movesLeft: number;
}

function bytesOf(answer: Answer): number {
  return ANSWER_BYTES + ANSWER_BYTES_PER_MOVE * answer.logits.length;
}

// The answers by key, oldest use first, and what they weigh.
class Table {
  readonly answers = new Map<string, Answer>();
  bytes = 0;
  private closed = false;

  find(key: string): Answer | undefined {
    const answer = this.answers.get(key);
    if (answer !== undefined) {
      this.answers.delete(key);
      this.answers.set(key, answer);
    }
    return answer;
  }

  // An answer already there (two equal rows in one batch) stays.
  keep(key: string, answer: Answer, limit: number): void {
    if (this.closed || this.answers.has(key)) return;
    this.answers.set(key, answer);
    this.bytes += bytesOf(answer);
    for (const [oldest, old] of this.answers) {
      if (this.bytes <= limit) break;
      this.answers.delete(oldest);
      this.bytes -= bytesOf(old);
    }
  }

  // Frees the answers for good: a search still holding the table finds nothing
  // in it and adds nothing to it.
  close(): void {
    this.closed = true;
    this.answers.clear();
    this.bytes = 0;
  }
}

// Null for a row of a wrong length or with a number that is not finite, so that
// a fault of the backend is never repeated from memory.
function answerOf(row: MlhLeafEval, legal: Int32Array): Answer | null {
  if (row.policyLogits.length !== ACTION_SIZE || !Number.isFinite(row.movesLeft) || !row.wdl.every(Number.isFinite)) {
    return null;
  }
  const logits = new Float32Array(legal.length);
  for (let i = 0; i < legal.length; i++) {
    const logit = row.policyLogits[legal[i]!]!;
    if (!Number.isFinite(logit)) return null;
    logits[i] = logit;
  }
  return { logits, wdl: Float64Array.from(row.wdl), movesLeft: row.movesLeft };
}

// The row as an evaluator returns it. The search reads the legal moves only;
// any other logit was not kept and says so.
function rowOf(answer: Answer, legal: Int32Array): MlhLeafEval {
  const policyLogits = new Float32Array(ACTION_SIZE).fill(NaN);
  for (let i = 0; i < legal.length; i++) policyLogits[legal[i]!] = answer.logits[i]!;
  return { policyLogits, wdl: Float64Array.from(answer.wdl), movesLeft: answer.movesLeft };
}

function isPromise<T>(value: T | Promise<T>): value is Promise<T> {
  return typeof (value as Promise<T>).then === 'function';
}

// How many of one search's questions were answered from memory.
export interface AnswerTally {
  remembered: number;
}

// What the memory is asked: the states, and each one's legal action ids as the
// tree worked them out. The kept logits lie in the order of that list.
export type RememberingBatchEvaluator = (
  states: MatchState[],
  legal: readonly Int32Array[],
) => MlhLeafEval[] | Promise<MlhLeafEval[]>;
export type RememberingLeafEvaluator = (state: MatchState, legal: Int32Array) => MlhLeafEval | Promise<MlhLeafEval>;

export class AnswerMemory {
  private readonly limit: number;
  private table = new Table();
  private source: readonly unknown[] = [];

  constructor(limit: number = ANSWER_MEMORY_BYTES) {
    this.limit = limit;
  }

  get size(): number {
    return this.table.answers.size;
  }

  get bytes(): number {
    return this.table.bytes;
  }

  // A search begun before keeps the table it began with, so an answer still on
  // its way is dropped with it.
  forget(): void {
    this.table.close();
    this.table = new Table();
  }

  // `ask`, for one search, behind this memory. `source` lists everything
  // besides the question that an answer can depend on; the memory holds the
  // answers of one source only and forgets them when another one is named.
  // Answers at once when `ask` does, or when every row is known. `ask` gets the
  // states alone, so that nothing it does can touch the lists of legal moves.
  forSearch(ask: MlhBatchEvaluator, source: readonly unknown[], tally: AnswerTally): RememberingBatchEvaluator {
    if (source.length !== this.source.length || source.some((part, i) => part !== this.source[i])) {
      this.forget();
      this.source = source;
    }
    const table = this.table;
    return (states, legal) => {
      const keys = states.map((state, i) => questionKey(state, legal[i]!));
      const rows: MlhLeafEval[] = new Array(states.length);
      const unknown: number[] = [];
      for (let i = 0; i < states.length; i++) {
        const answer = table.find(keys[i]!);
        if (answer === undefined) unknown.push(i);
        else rows[i] = rowOf(answer, legal[i]!);
      }
      tally.remembered += states.length - unknown.length;
      if (unknown.length === 0) return rows;

      const take = (asked: MlhLeafEval[]): MlhLeafEval[] => {
        if (asked.length !== unknown.length) {
          throw new RangeError(`the evaluator returned ${asked.length} rows for ${unknown.length} states`);
        }
        for (let j = 0; j < asked.length; j++) {
          const i = unknown[j]!;
          rows[i] = asked[j]!;
          const answer = answerOf(asked[j]!, legal[i]!);
          if (answer !== null) table.keep(keys[i]!, answer, this.limit);
        }
        return rows;
      };
      const asked = ask(unknown.map((i) => states[i]!));
      return isPromise(asked) ? asked.then(take) : take(asked);
    };
  }

  // The same for an evaluator that takes one state at a time.
  forSearchByLeaf(
    ask: MlhLeafEvaluator | MlhLeafEvaluatorAsync,
    source: readonly unknown[],
    tally: AnswerTally,
  ): RememberingLeafEvaluator {
    const askRow: MlhBatchEvaluator = ([state]) => {
      const row = ask(state!);
      return isPromise(row) ? row.then((settled) => [settled]) : [row];
    };
    const evaluate = this.forSearch(askRow, source, tally);
    return (state, legal) => {
      const rows = evaluate([state], [legal]);
      return isPromise(rows) ? rows.then((settled) => settled[0]!) : rows[0]!;
    };
  }
}
