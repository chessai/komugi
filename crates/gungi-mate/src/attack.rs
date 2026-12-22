//! Probe walks, attacks and check (terminal.ts squareInAvailableSquares /
//! isSquareAttacked / inCheck, movegen_board.ts getAvailableSquares), plus the
//! incremental "attacked after this move" test the generators use.
//!
//! Every walk rule reads tower heights only, so a walk takes the occupancy
//! planes: a tier-k mover's walls are O(k+1) (`walls`), a forward square stops a
//! ray when it is in O1 unless the mover is a cannon, musketeer or archer
//! moving forward.

use crate::position::{tower_cell, tower_height, Position};
use crate::tables::{admit, probe};
use crate::types::*;

#[inline(always)]
pub fn bit(sq: usize) -> u128 {
    1u128 << sq
}

#[inline(always)]
fn bit_rf(r: i32, f: i32) -> u128 {
    1u128 << (r * 10 + f)
}

/// Squares strictly taller than `tier`: the walls of a mover on a tower that high.
#[inline(always)]
pub fn walls(occ: &[u128; 3], tier: u8) -> u128 {
    match tier {
        1 => occ[1],
        2 => occ[2],
        _ => 0,
    }
}

/// Visits, in order, the forward squares a (ty, color, tier) top on `sq` reaches
/// along probe direction `i` (getAvailableSquares). `visit` returns false to
/// stop; the walk then returns false.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn walk<F: FnMut(usize) -> bool>(
    occ: &[u128; 3],
    ty: u8,
    color: u8,
    tier: u8,
    sq: usize,
    i: usize,
    elbow: bool,
    mut visit: F,
) -> bool {
    let p = match probe(ty, color, tier, i) {
        Some(p) => p,
        None => return true,
    };
    let r = sq_r(sq);
    let f = sq_f(sq);
    let w = walls(occ, tier);
    let diag_archer = ty == ARCHER && p.dy.abs() == 1 && p.dx.abs() == 1;
    if diag_archer {
        let (wr, wf) = (r + p.dy, f + p.dx);
        if on_board(wr, wf) && w & bit_rf(wr, wf) != 0 {
            return true;
        }
    }
    let (sy, sx) = (r + p.sy, f + p.sx);
    // The reverse probe: from the first square back toward the piece.
    let side = if color == 1 { -1 } else { 1 };
    let (mut ry, mut rx) = (sy, sx);
    while ry != r || rx != f {
        ry -= p.dy;
        rx -= p.dx;
        if !on_board(ry, rx) {
            break;
        }
        if w & bit_rf(ry, rx) != 0 {
            return true;
        }
        if ry + side == r && rx == f {
            break;
        }
    }
    let jumper = (ty == CANNON || ty == MUSKETEER || ty == ARCHER) && (if color == 0 { p.dy < 0 } else { p.dy > 0 });
    let (mut fy, mut fx) = (sy, sx);
    let mut step = 0;
    while step < p.len {
        if !on_board(fy, fx) {
            break;
        }
        if elbow && step >= 1 && diag_archer {
            let k = step + 1;
            let (ey, ex) = (r + k * p.dy, f + k * p.dx);
            if on_board(ey, ex) && w & bit_rf(ey, ex) != 0 {
                break;
            }
        }
        let b = bit_rf(fy, fx);
        if w & b != 0 {
            break;
        }
        if !visit(sq_of(fy, fx)) {
            return false;
        }
        if occ[0] & b != 0 && !jumper {
            break;
        }
        fy += p.dy;
        fx += p.dx;
        step += 1;
    }
    true
}

/// Does the (ty, color, tier) top on `sq` reach `target` along direction `dir`?
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn reaches_dir(
    occ: &[u128; 3],
    ty: u8,
    color: u8,
    tier: u8,
    sq: usize,
    dir: usize,
    target: usize,
    elbow: bool,
) -> bool {
    let mut found = false;
    walk(occ, ty, color, tier, sq, dir, elbow, |s| {
        if s == target {
            found = true;
            false
        } else {
            true
        }
    });
    found
}

/// pieceAttacksSquare: does the (ty, color, tier) top on `sq` reach `target`?
#[inline(always)]
pub fn reaches(occ: &[u128; 3], ty: u8, color: u8, tier: u8, sq: usize, target: usize, elbow: bool) -> bool {
    match admit(ty, color, tier, sq_r(target) - sq_r(sq), sq_f(target) - sq_f(sq)) {
        None => false,
        Some((dir, _)) => reaches_dir(occ, ty, color, tier, sq, dir, target, elbow),
    }
}

/// Every square the walk toward the target at `step` along `dir` can read: the
/// piece's own square, the archer's wing, the reverse-probe squares, the
/// ligungi elbows and the forward squares through the target. A move that
/// changes none of them (and not the piece itself) cannot change the answer.
pub fn readset(ty: u8, color: u8, tier: u8, sq: usize, dir: usize, step: i32, elbow: bool) -> u128 {
    let p = probe(ty, color, tier, dir).expect("admitted direction is active");
    let r = sq_r(sq);
    let f = sq_f(sq);
    let mut m = bit(sq);
    let diag_archer = ty == ARCHER && p.dy.abs() == 1 && p.dx.abs() == 1;
    if diag_archer && on_board(r + p.dy, f + p.dx) {
        m |= bit_rf(r + p.dy, f + p.dx);
    }
    let (sy, sx) = (r + p.sy, f + p.sx);
    let side = if color == 1 { -1 } else { 1 };
    let (mut ry, mut rx) = (sy, sx);
    while ry != r || rx != f {
        ry -= p.dy;
        rx -= p.dx;
        if !on_board(ry, rx) {
            break;
        }
        m |= bit_rf(ry, rx);
        if ry + side == r && rx == f {
            break;
        }
    }
    for s in 0..=step {
        let (fy, fx) = (sy + s * p.dy, sx + s * p.dx);
        if on_board(fy, fx) {
            m |= bit_rf(fy, fx);
        }
        if elbow && s >= 1 && diag_archer {
            let k = s + 1;
            if on_board(r + k * p.dy, f + k * p.dx) {
                m |= bit_rf(r + k * p.dy, f + k * p.dx);
            }
        }
    }
    m
}

/// isSquareAttacked: is `target` reached by any top piece of colour `by`?
pub fn square_attacked(pos: &Position, target: usize, by: u8, elbow: bool) -> bool {
    let mut bb = pos.side[by as usize];
    let (kr, kf) = (sq_r(target), sq_f(target));
    while bb != 0 {
        let sq = bb.trailing_zeros() as usize;
        bb &= bb - 1;
        let w = pos.k.tower[sq];
        let h = tower_height(w);
        let ty = code_type(tower_cell(w, h - 1));
        if let Some((dir, _)) = admit(ty, by, h, kr - sq_r(sq), kf - sq_f(sq)) {
            if reaches_dir(&pos.occ, ty, by, h, sq, dir, target, elbow) {
                return true;
            }
        }
    }
    false
}

/// terminal.ts inCheck.
pub fn in_check(pos: &Position, color: u8, rules: &Rules) -> bool {
    match pos.marshal_square(color) {
        None => false,
        Some(k) => square_attacked(pos, k, 1 - color, rules.archer_elbow_blocking),
    }
}

#[inline(always)]
fn set_height(occ: &mut [u128; 3], sq: usize, h: u8) {
    let b = bit(sq);
    for (k, plane) in occ.iter_mut().enumerate() {
        if h > k as u8 {
            *plane |= b;
        } else {
            *plane &= !b;
        }
    }
}

/// The occupancy planes after `m` (only the origin and destination change height).
#[inline(always)]
pub fn occ_after(pos: &Position, m: &Move) -> [u128; 3] {
    let mut occ = pos.occ;
    if m.from != NO_SQ {
        set_height(&mut occ, m.from as usize, m.from_tier - 1);
    }
    set_height(&mut occ, m.to as usize, m.to_tier);
    occ
}

/// The piece `m` uncovers on its origin: (code, height), if any.
#[inline(always)]
pub fn revealed(pos: &Position, m: &Move) -> Option<(u8, u8)> {
    if m.from != NO_SQ && m.from_tier >= 2 {
        Some((pos.cell(m.from as usize, m.from_tier - 2), m.from_tier - 1))
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct Cand {
    sq: u8,
    reach: bool,
    readset: u128,
}

/// The tops of colour `by` that could reach `target`, with their readsets: the
/// per-node half of "is `target` attacked by `by` after this move?".
pub struct AttackCtx {
    pub target: usize,
    pub by: u8,
    pub elbow: bool,
    n: usize,
    cands: [Cand; 64],
    /// Union of the readsets.
    pub reads: u128,
    pub any_reach: bool,
    /// Intersection of the reaching candidates' readsets (all ones when none reaches).
    pub reach_all: u128,
}

impl AttackCtx {
    pub fn new(pos: &Position, target: usize, by: u8, elbow: bool) -> AttackCtx {
        let mut ctx = AttackCtx {
            target,
            by,
            elbow,
            n: 0,
            cands: [Cand {
                sq: 0,
                reach: false,
                readset: 0,
            }; 64],
            reads: 0,
            any_reach: false,
            reach_all: !0,
        };
        let mut bb = pos.side[by as usize];
        let (kr, kf) = (sq_r(target), sq_f(target));
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            let w = pos.k.tower[sq];
            let h = tower_height(w);
            let ty = code_type(tower_cell(w, h - 1));
            if let Some((dir, step)) = admit(ty, by, h, kr - sq_r(sq), kf - sq_f(sq)) {
                let reach = reaches_dir(&pos.occ, ty, by, h, sq, dir, target, elbow);
                let rs = readset(ty, by, h, sq, dir, step, elbow);
                ctx.reads |= rs;
                ctx.any_reach |= reach;
                if reach {
                    ctx.reach_all &= rs;
                }
                if ctx.n < ctx.cands.len() {
                    ctx.cands[ctx.n] = Cand {
                        sq: sq as u8,
                        reach,
                        readset: rs,
                    };
                    ctx.n += 1;
                } else {
                    panic!("more than 64 attack candidates");
                }
            }
        }
        ctx
    }

    /// Is `target` attacked by `by` after `m`? `m` must leave `target`'s tower
    /// alone (it is not the target's own piece moving, and it does not land on it).
    #[inline]
    pub fn attacked_after(&self, pos: &Position, m: &Move) -> bool {
        let o = m.from as usize;
        let d = m.to as usize;
        let touched = if m.from != NO_SQ { bit(o) | bit(d) } else { bit(d) };
        if m.color != self.by && self.any_reach && bit(d) & self.reach_all == 0 {
            // A reaching candidate whose walk never reads the destination keeps
            // reaching: lowering the origin can only open a ray, and the mover
            // cannot move a `by` piece.
            return true;
        }
        if touched & self.reads == 0 {
            // No candidate is touched (each one's own square is in its readset).
            return self.any_reach || self.new_tops_reach(pos, m, &mut None);
        }
        let mut occ_new: Option<[u128; 3]> = None;
        for c in &self.cands[..self.n] {
            let csq = c.sq as usize;
            if csq == d || (m.from != NO_SQ && csq == o) {
                continue;
            }
            if c.readset & touched == 0 {
                if c.reach {
                    return true;
                }
                continue;
            }
            let occ = occ_new.get_or_insert_with(|| occ_after(pos, m));
            let w = pos.k.tower[csq];
            let h = tower_height(w);
            let ty = code_type(tower_cell(w, h - 1));
            if reaches(occ, ty, self.by, h, csq, self.target, self.elbow) {
                return true;
            }
        }
        self.new_tops_reach(pos, m, &mut occ_new)
    }

    /// Does a piece that is a new top of colour `by` after `m` reach the target:
    /// the moved piece itself, or the piece it uncovers on its origin?
    #[inline(always)]
    fn new_tops_reach(&self, pos: &Position, m: &Move, occ_new: &mut Option<[u128; 3]>) -> bool {
        let (tr, tf) = (sq_r(self.target), sq_f(self.target));
        if m.color == self.by {
            let d = m.to as usize;
            if admit(m.piece, self.by, m.to_tier, tr - sq_r(d), tf - sq_f(d)).is_some() {
                let occ = occ_new.get_or_insert_with(|| occ_after(pos, m));
                if reaches(occ, m.piece, self.by, m.to_tier, d, self.target, self.elbow) {
                    return true;
                }
            }
        }
        if let Some((code, h)) = revealed(pos, m) {
            if code != 0 && code_color(code) == self.by {
                let o = m.from as usize;
                let ty = code_type(code);
                if admit(ty, self.by, h, tr - sq_r(o), tf - sq_f(o)).is_some() {
                    let occ = occ_new.get_or_insert_with(|| occ_after(pos, m));
                    if reaches(occ, ty, self.by, h, o, self.target, self.elbow) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Is `target` attacked by `by` after `m`, from scratch over every top of `by`
/// (the general case: `target` may be the square `m` lands on).
pub fn attacked_after_full(pos: &Position, m: &Move, target: usize, by: u8, elbow: bool) -> bool {
    let occ = occ_after(pos, m);
    let o = m.from as usize;
    let d = m.to as usize;
    let mut bb = pos.side[by as usize] & !bit(d);
    if m.from != NO_SQ {
        bb &= !bit(o);
    }
    let (kr, kf) = (sq_r(target), sq_f(target));
    while bb != 0 {
        let sq = bb.trailing_zeros() as usize;
        bb &= bb - 1;
        let w = pos.k.tower[sq];
        let h = tower_height(w);
        let ty = code_type(tower_cell(w, h - 1));
        if let Some((dir, _)) = admit(ty, by, h, kr - sq_r(sq), kf - sq_f(sq)) {
            if reaches_dir(&occ, ty, by, h, sq, dir, target, elbow) {
                return true;
            }
        }
    }
    if m.color == by && d != target && reaches(&occ, m.piece, by, m.to_tier, d, target, elbow) {
        return true;
    }
    if let Some((code, h)) = revealed(pos, m) {
        if code != 0 && code_color(code) == by && reaches(&occ, code_type(code), by, h, o, target, elbow) {
            return true;
        }
    }
    false
}
