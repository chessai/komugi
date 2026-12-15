// KOM-1373 (KOM-1355 Unit 6a): TS mirror of Unit 2a's checking-move
// generator (src/komugi/engine/cymovegen.generate_checking_moves,
// src/komugi/engine/cymovegen.pyx). 6a is a correct generator: the oracle
// below IS the generator; 6b (KOM-1374, same signature) makes it fast with a
// reverse-probe fast path, falling back to the oracle verbatim whenever:
//   - defenderColor !== 1 - board.turn;
//   - the draft is open;
//   - P0 fails (a buried marshal, more than one top marshal of one colour,
//     or a marshal in either hand -- mirrors KOM-1389's cymovegen._p0_holds,
//     and never throws);
//   - the defender has no top marshal on the board;
//   - the defender is already in check before any move (every move would be
//     a candidate).
//
// The Python generator (cymovegen's generate_checking_moves and _p0_holds)
// is not in this repository yet.

import { applyMove } from './apply.ts';
import { Board, cellIndex, colorOf, typeIndex } from './board.ts';
import { capturedFromMask } from './actions.ts';
import { MARSHAL, MT_ARATA, MT_BETRAY, MT_CAPTURE } from './constants.ts';
import { geometricAdmit, walkForReadset } from './ligungi_filter.ts';
import { generateRecords, type MoveRecord } from './movegen.ts';
import { forEachArataMove } from './movegen_arata.ts';
import { forEachBoardMove } from './movegen_board.ts';
import { toRulesConfig } from './rules_config.ts';
import type { RulesConfig, RulesProfile } from './rules_config.ts';
import { inCheck } from './terminal.ts';

// 1-based (rank, file) -> a square id in [0, 80].
function sqId(rank: number, file: number): number {
  return (rank - 1) * 9 + (file - 1);
}

// Non-raising mirror of ligungi_filter.ts's buildFilterContext P0 checks
// (KOM-1389's cymovegen._p0_holds): false exactly where that context would
// throw -- a marshal below the top of its tower, more than one top marshal
// of one colour, or a marshal in hand once the draft is over.
export function p0Holds(board: Board): boolean {
  const marshalTopCount = [0, 0];
  for (let r = 0; r < 9; r++) {
    for (let f = 0; f < 9; f++) {
      const h = board.height(r, f);
      for (let t = 0; t < h; t++) {
        const code = board.cells[cellIndex(r, f, t)]!;
        if (code === 0 || typeIndex(code) !== MARSHAL) continue;
        if (t !== h - 1) return false;
        marshalTopCount[colorOf(code)]!++;
      }
    }
  }
  if (marshalTopCount[0]! > 1 || marshalTopCount[1]! > 1) return false;
  if (board.draftW === 0 && board.draftB === 0) {
    if (board.hand[MARSHAL * 2]! > 0 || board.hand[MARSHAL * 2 + 1]! > 0) return false;
  }
  return true;
}

// 6a's body, unchanged: the oracle, and the fallback for every case above.
function checkingMovesOracle(board: Board, defenderColor: number, config: RulesConfig): MoveRecord[] {
  const out: MoveRecord[] = [];
  for (const rec of generateRecords(board, config)) {
    const child = board.copy();
    applyMove(child, rec.struct);
    if (inCheck(child, defenderColor, config)) {
      out.push(rec);
    }
  }
  return out;
}

export function generateCheckingMoves(
  board: Board,
  defenderColor: number,
  rules: RulesProfile | RulesConfig,
): MoveRecord[] {
  const config = toRulesConfig(rules);

  if (
    defenderColor !== 1 - board.turn ||
    board.draftW !== 0 ||
    board.draftB !== 0 ||
    !p0Holds(board) ||
    inCheck(board, defenderColor, config)
  ) {
    return checkingMovesOracle(board, defenderColor, config);
  }

  let kr = -1;
  let kf = -1;
  outer: for (let r = 0; r < 9; r++) {
    for (let f = 0; f < 9; f++) {
      const top = board.top(r, f);
      if (top !== 0 && typeIndex(top) === MARSHAL && colorOf(top) === defenderColor) {
        kr = r + 1;
        kf = f + 1;
        break outer;
      }
    }
  }
  if (kr === -1) {
    return checkingMovesOracle(board, defenderColor, config);
  }

  const mover = board.turn;

  // R: every square from which a reverse-probe walk reaches the defender's
  // marshal, or a walk it blocks could, over the mover's own tops -- plus the
  // marshal square itself. uncovered: squares whose top, if it moved away,
  // would reveal a mover piece beneath it that reaches the marshal.
  const R = new Uint8Array(81);
  const uncovered = new Uint8Array(81);
  R[sqId(kr, kf)] = 1;
  const readset = new Set<number>();

  for (let r = 1; r <= 9; r++) {
    for (let f = 1; f <= 9; f++) {
      const top = board.top(r - 1, f - 1);
      const h = board.height(r - 1, f - 1);

      if (top !== 0 && colorOf(top) === mover) {
        const ti = typeIndex(top);
        const ray = geometricAdmit(ti, mover, h, r, f, kr, kf);
        if (ray !== null) {
          readset.clear();
          walkForReadset(board, ray.dy, ray.dx, ray.sy, ray.sx, r, f, ti, mover, h, ray.length, kr, kf, config, readset);
          const ownSq = sqId(r, f);
          for (const sq of readset) {
            if (sq !== ownSq) R[sq] = 1;
          }
        }
      }

      if (h >= 2) {
        const belowCode = board.cells[cellIndex(r - 1, f - 1, h - 2)]!;
        if (belowCode !== 0 && colorOf(belowCode) === mover) {
          const tiBelow = typeIndex(belowCode);
          if (geometricAdmit(tiBelow, mover, h - 1, r, f, kr, kf) !== null) {
            uncovered[sqId(r, f)] = 1;
          }
        }
      }
    }
  }

  const out: MoveRecord[] = [];

  function visit(id: number, struct: Int32Array): void {
    const moveType = struct[0];
    const pieceTi = struct[1]!;
    const fromR = struct[3]!;
    const fromF = struct[4]!;
    const toR = struct[6]!;
    const toF = struct[7]!;
    const toTier = struct[8]!;
    const mask = struct[10]!;

    let candidate = geometricAdmit(pieceTi, mover, toTier, toR + 1, toF + 1, kr, kf) !== null;

    if (!candidate && (moveType === MT_BETRAY || moveType === MT_ARATA) && mask !== 0) {
      for (const [capTi, capTier] of capturedFromMask(board, toR, toF, mask)) {
        if (geometricAdmit(capTi, mover, capTier, toR + 1, toF + 1, kr, kf) !== null) {
          candidate = true;
          break;
        }
      }
    }

    if (!candidate && moveType !== MT_ARATA) {
      const fromSq = sqId(fromR + 1, fromF + 1);
      candidate = R[fromSq] === 1 || uncovered[fromSq] === 1;
    }

    if (!candidate && (moveType === MT_CAPTURE || moveType === MT_BETRAY)) {
      candidate = R[sqId(toR + 1, toF + 1)] === 1;
    }

    if (!candidate) return;

    const child = board.copy();
    applyMove(child, struct);
    if (inCheck(child, defenderColor, config)) {
      out.push({ id, struct: struct.slice() });
    }
  }

  forEachBoardMove(board, visit, config);
  forEachArataMove(board, visit, config);

  return out;
}
