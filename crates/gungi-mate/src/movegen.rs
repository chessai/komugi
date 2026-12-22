//! Move generation in generateRecords order (movegen_board.ts forEachBoardMove,
//! then movegen_arata.ts forEachArataMove), the rule-(1) self-exposure filter
//! (ligungi_filter.ts), and checking moves (check.ts generateCheckingMoves).
//!
//! The filter here is exact by construction rather than a port of the TS fast
//! paths: a move is kept iff it captures the opponent's top marshal, or the
//! mover has no marshal, or the mover's marshal is not attacked after it. The
//! TS filter claims the same set (its fast accept/reject lemmas only skip
//! work); the oracle dump checks that claim position by position.

use crate::attack::{attacked_after_full, in_check, walk, AttackCtx};
use crate::position::{tower_cell, tower_height, Position};
use crate::tables::admitters;
use crate::types::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GenError {
    /// buildFilterContext's P0 refusals: a buried marshal, two top marshals of a
    /// colour, or a marshal in hand after the draft.
    P0(&'static str),
}

/// Board moves, then arata, before any filter. `f` returns false to stop;
/// returns false if stopped.
#[inline]
pub fn for_each_pseudo<F: FnMut(&Move) -> bool>(pos: &Position, rules: &Rules, f: &mut F) -> bool {
    for_each_board(pos, rules, f) && for_each_arata(pos, &|_| !0u128, f)
}

/// cymovegen's betrayal combos for a board tactician onto `sq` (drop_ti = -1),
/// as tier masks in emission order; all-or-nothing keeps only the full one.
#[inline]
fn betrayal_sels(pos: &Position, sq: usize, color: u8, all_or_nothing: bool, out: &mut [u8; 3]) -> usize {
    let w = pos.tower(sq);
    let h = tower_height(w);
    // Enemies in ascending tier order (a tsuke target is at most 2 high).
    let mut enemies = [(0u8, 0u8); 3];
    let mut ne = 0;
    for t in 0..h {
        let c = tower_cell(w, t);
        if c != 0 && code_color(c) != color {
            enemies[ne] = (code_type(c), t);
            ne += 1;
        }
    }
    if ne == 0 {
        return 0;
    }
    // betrayalOptions: per enemy type in first-appearance order, all of that
    // type's enemies if the hand holds enough of the type.
    let mut opts = [0u8; 3];
    let mut no = 0;
    let mut seen = [false; 14];
    for i in 0..ne {
        let ti = enemies[i].0;
        if seen[ti as usize] {
            continue;
        }
        seen[ti as usize] = true;
        let count = enemies[..ne].iter().filter(|e| e.0 == ti).count();
        if pos.hand(ti, color) as usize >= count {
            for e in &enemies[..ne] {
                if e.0 == ti {
                    opts[no] = e.1;
                    no += 1;
                }
            }
        }
    }
    if no == 0 {
        return 0;
    }
    // Non-empty subsets in recursive pre-order.
    let mut combos = [0u8; 7];
    let mut lens = [0u8; 7];
    let mut nc = 0;
    fn rec(opts: &[u8], start: usize, cur: u8, len: u8, combos: &mut [u8; 7], lens: &mut [u8; 7], nc: &mut usize) {
        if len > 0 {
            combos[*nc] = cur;
            lens[*nc] = len;
            *nc += 1;
        }
        for i in start..opts.len() {
            rec(opts, i + 1, cur | (1 << opts[i]), len + 1, combos, lens, nc);
        }
    }
    rec(&opts[..no], 0, 0, 0, &mut combos, &mut lens, &mut nc);
    if all_or_nothing {
        let mut best = 0;
        for i in 1..nc {
            if lens[i] > lens[best] {
                best = i;
            }
        }
        if lens[best] as usize == ne {
            out[0] = combos[best];
            return 1;
        }
        return 0;
    }
    out[..nc].copy_from_slice(&combos[..nc]);
    nc
}

/// forEachBoardMove before the filter.
pub fn for_each_board<F: FnMut(&Move) -> bool>(pos: &Position, rules: &Rules, f: &mut F) -> bool {
    if pos.drafting() {
        return true;
    }
    let max_tier: u8 = if pos.mode == 3 { 3 } else { 2 };
    let marshal_can_stack = pos.mode >= 2;
    let turn = pos.turn();
    let mine = pos.side[turn as usize];
    let elbow = rules.archer_elbow_blocking;
    for r in 0..9usize {
        let mut row = ((mine >> (r * 10)) & 0x1ff) as u32;
        while row != 0 {
            let fl = 31 - row.leading_zeros();
            row ^= 1 << fl;
            let from = r * 10 + fl as usize;
            let w = pos.tower(from);
            let h = tower_height(w);
            let ti = code_type(tower_cell(w, h - 1));
            let base = Move {
                mt: MT_ROUTE,
                piece: ti,
                color: turn,
                from: from as u8,
                from_tier: h,
                to: 0,
                to_tier: 1,
                finish: 0,
                mask: 0,
            };
            for i in 0..8 {
                let cont = walk(&pos.occ, ti, turn, h, from, i, elbow, |to| {
                    let tw = pos.tower(to);
                    let th = tower_height(tw);
                    let mut m = base;
                    m.to = to as u8;
                    if th == 0 {
                        return f(&m);
                    }
                    let tcode = tower_cell(tw, th - 1);
                    let tti = code_type(tcode);
                    if th < max_tier && tti != MARSHAL && (ti != MARSHAL || marshal_can_stack) {
                        m.mt = MT_TSUKE;
                        m.to_tier = th + 1;
                        if !f(&m) {
                            return false;
                        }
                        if ti == TACTICIAN {
                            let mut sels = [0u8; 3];
                            let n = betrayal_sels(pos, to, turn, rules.betrayal_all_or_nothing, &mut sels);
                            for &sel in &sels[..n] {
                                m.mt = MT_BETRAY;
                                m.mask = sel;
                                if !f(&m) {
                                    return false;
                                }
                            }
                            m.mask = 0;
                        }
                    }
                    if code_color(tcode) != turn {
                        let mut own = 0;
                        let mut sel = 0;
                        for t in 0..th {
                            let c = tower_cell(tw, t);
                            if c != 0 {
                                if code_color(c) == turn {
                                    own += 1;
                                } else {
                                    sel |= 1 << t;
                                }
                            }
                        }
                        m.mt = MT_CAPTURE;
                        m.to_tier = own + 1;
                        m.mask = sel;
                        return f(&m);
                    }
                    true
                });
                if !cont {
                    return false;
                }
            }
        }
    }
    true
}

/// Eligible drop ranks (0-based), in cymovegen's order.
fn eligible_ranks(pos: &Position, color: u8, out: &mut [u8; 9]) -> usize {
    if pos.drafting() {
        let rs: [u8; 3] = if color == 0 { [6, 7, 8] } else { [0, 1, 2] };
        out[..3].copy_from_slice(&rs);
        return 3;
    }
    let mine = pos.side[color as usize];
    let has = |r: usize| (mine >> (r * 10)) & 0x1ff != 0;
    let mut n = 0;
    if color == 1 {
        let mut last = None;
        for r in 0..9 {
            if has(r) {
                last = Some(r);
            }
        }
        if let Some(l) = last {
            for r in 0..=l {
                out[n] = r as u8;
                n += 1;
            }
        }
    } else {
        let mut last = None;
        for r in (0..9).rev() {
            if has(r) {
                last = Some(r);
            }
        }
        if let Some(l) = last {
            for r in (l..9).rev() {
                out[n] = r as u8;
                n += 1;
            }
        }
    }
    n
}

/// forEachArataMove before the filter, skipping the squares outside `allowed(ti)`
/// (callers pass a superset of the squares their own predicate can accept, so
/// what survives is the same subsequence in the same order).
pub fn for_each_arata<M: Fn(u8) -> u128, F: FnMut(&Move) -> bool>(pos: &Position, allowed: &M, f: &mut F) -> bool {
    let turn = pos.turn();
    let max_tier: u8 = if pos.mode == 3 { 3 } else { 2 };
    let mut ranks = [0u8; 9];
    let mut nranks = usize::MAX;
    for &entry in pos.hand_order() {
        let ti = entry >> 1;
        let color = entry & 1;
        if color != turn {
            continue;
        }
        if pos.k.hand[entry as usize] == 0 {
            continue;
        }
        if pos.hand(MARSHAL, color) > 0 && ti != MARSHAL {
            continue;
        }
        if nranks == usize::MAX {
            nranks = eligible_ranks(pos, color, &mut ranks);
        }
        let mut hand_count = 0u32;
        for t in 0..14u8 {
            hand_count += pos.hand(t, color) as u32;
        }
        let is_last = hand_count == 1;
        let drafting = if color == 0 {
            pos.k.draft_w != 0
        } else {
            pos.k.draft_b != 0
        };
        let mut m = Move {
            mt: MT_ARATA,
            piece: ti,
            color,
            from: NO_SQ,
            from_tier: 0,
            to: 0,
            to_tier: 0,
            finish: 0,
            mask: 0,
        };
        let allow = allowed(ti);
        for &r in &ranks[..nranks] {
            for fl in 0..9usize {
                let sq = r as usize * 10 + fl;
                if allow & (1u128 << sq) == 0 {
                    continue;
                }
                let w = pos.tower(sq);
                let h = tower_height(w);
                let to_tier;
                if h == 0 {
                    to_tier = 1;
                } else {
                    let top = tower_cell(w, h - 1);
                    if code_color(top) == color && h < max_tier && code_type(top) != MARSHAL {
                        to_tier = h + 1;
                    } else {
                        continue;
                    }
                }
                let mut bsel = 0u8;
                if ti == TACTICIAN && h > 0 {
                    bsel = qualifying_tier_mask(pos, sq, color, ti as i32) & 1;
                }
                m.to = sq as u8;
                m.to_tier = to_tier;
                let emits: &[(u8, u8)] = if drafting {
                    if !is_last {
                        if bsel != 0 {
                            &[(0, 0), (1, 0), (0, 1), (1, 1)]
                        } else {
                            &[(0, 0), (0, 1)]
                        }
                    } else if bsel != 0 {
                        &[(0, 1), (1, 1)]
                    } else {
                        &[(0, 1)]
                    }
                } else if bsel != 0 {
                    &[(0, 0), (1, 0)]
                } else {
                    &[(0, 0)]
                };
                for &(b, fin) in emits {
                    m.mask = b;
                    m.finish = fin;
                    if !f(&m) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// cymovegen._qualifying_tier_mask.
fn qualifying_tier_mask(pos: &Position, sq: usize, color: u8, drop_ti: i32) -> u8 {
    let w = pos.tower(sq);
    let mut mask = 0;
    for t in 0..3u8 {
        let c = tower_cell(w, t);
        if c == 0 || code_color(c) == color {
            continue;
        }
        let ti = code_type(c);
        let mut count = 0;
        for u in 0..3u8 {
            let c2 = tower_cell(w, u);
            if c2 != 0 && code_color(c2) != color && code_type(c2) == ti {
                count += 1;
            }
        }
        if ti as i32 == drop_ti {
            count += 1;
        }
        if pos.hand(ti, color) >= count {
            mask |= 1 << t;
        }
    }
    mask
}

/// The rule-(1) filter for one position (buildFilterContext's role).
pub struct Filter {
    /// None: the mover has no marshal, so every move is kept.
    ctx: Option<AttackCtx>,
}

impl Filter {
    pub fn new(pos: &Position, rules: &Rules) -> Result<Filter, GenError> {
        // buildFilterContext's P0 checks.
        let tops_w = (pos.marshal_tops & pos.side[0]).count_ones();
        let tops_b = (pos.marshal_tops & pos.side[1]).count_ones();
        if tops_w + tops_b != pos.marshals[0] as u32 + pos.marshals[1] as u32 {
            return Err(GenError::P0("buried marshal"));
        }
        if tops_w > 1 || tops_b > 1 {
            return Err(GenError::P0("duplicate top marshal"));
        }
        if !pos.drafting() && (pos.k.hand[0] > 0 || pos.k.hand[1] > 0) {
            return Err(GenError::P0("marshal in hand outside the draft"));
        }
        let mover = pos.turn();
        let ctx = pos
            .marshal_square(mover)
            .map(|km| AttackCtx::new(pos, km, 1 - mover, rules.archer_elbow_blocking));
        Ok(Filter { ctx })
    }

    #[inline]
    pub fn legal(&self, pos: &Position, m: &Move) -> bool {
        if m.mt == MT_CAPTURE {
            let top = pos.top(m.to as usize);
            if top != 0 && code_type(top) == MARSHAL {
                return true;
            }
        }
        let ctx = match &self.ctx {
            None => return true,
            Some(c) => c,
        };
        if m.piece == MARSHAL {
            return !attacked_after_full(pos, m, m.to as usize, ctx.by, ctx.elbow);
        }
        !ctx.attacked_after(pos, m)
    }

    /// Is the mover in check now (the filter context's checkers are non-empty)?
    pub fn in_check(&self) -> bool {
        self.ctx.as_ref().is_some_and(|c| c.any_reach)
    }

    /// A superset of the squares a legal drop can land on: in check, only a
    /// square every checking walk reads can block them all.
    #[inline]
    pub fn drop_mask(&self) -> u128 {
        match &self.ctx {
            Some(c) if c.any_reach => c.reach_all,
            _ => !0,
        }
    }
}

/// generateRecords: every move in order, filtered under rule (1) when the rules say so.
pub fn for_each_move<F: FnMut(&Move) -> bool>(pos: &Position, rules: &Rules, mut f: F) -> Result<bool, GenError> {
    if rules.self_exposure_filter && !pos.drafting() {
        let filt = Filter::new(pos, rules)?;
        let mut g = |m: &Move| {
            if filt.legal(pos, m) {
                f(m)
            } else {
                true
            }
        };
        let drops = filt.drop_mask();
        Ok(for_each_board(pos, rules, &mut g) && for_each_arata(pos, &|_| drops, &mut g))
    } else {
        Ok(for_each_pseudo(pos, rules, &mut f))
    }
}

pub fn generate(pos: &Position, rules: &Rules, out: &mut Vec<Move>) -> Result<(), GenError> {
    out.clear();
    for_each_move(pos, rules, |m| {
        out.push(*m);
        true
    })?;
    Ok(())
}

/// check.ts generateCheckingMoves: the moves after which `defender` is in check, in order.
pub fn checking_moves(pos: &Position, defender: u8, rules: &Rules, out: &mut Vec<Move>) -> Result<(), GenError> {
    out.clear();
    let mover = pos.turn();
    let kd = if defender == 1 - mover && !pos.drafting() && pos.p0_holds() {
        pos.marshal_square(defender)
    } else {
        None
    };
    let kd = match kd {
        Some(k) if !in_check(pos, defender, rules) => k,
        _ => {
            // The oracle: apply every move and test.
            for_each_move(pos, rules, |m| {
                let mut child = *pos;
                child.apply(m);
                if in_check(&child, defender, rules) {
                    out.push(*m);
                }
                true
            })?;
            return Ok(());
        }
    };
    let ctx = AttackCtx::new(pos, kd, mover, rules.archer_elbow_blocking);
    let filt = if rules.self_exposure_filter {
        Some(Filter::new(pos, rules)?)
    } else {
        None
    };
    let mut g = |m: &Move| {
        // Capturing the marshal is no check: the defender has no marshal left.
        if m.to as usize != kd && ctx.attacked_after(pos, m) && filt.as_ref().is_none_or(|fl| fl.legal(pos, m)) {
            out.push(*m);
        }
        true
    };
    for_each_board(pos, rules, &mut g);
    // The defender is not in check, and a drop only raises one tower, so a drop
    // checks only through the dropped piece: from a square where it admits the
    // marshal at the tier it lands on.
    let empty = !pos.occ[0];
    let h1 = pos.occ[0] & !pos.occ[1];
    let h2 = pos.occ[1] & !pos.occ[2];
    let legal_drops = filt.as_ref().map_or(!0, |fl| fl.drop_mask());
    let allowed = |ti: u8| {
        legal_drops
            & ((admitters(ti, mover, 1, kd) & empty)
                | (admitters(ti, mover, 2, kd) & h1)
                | (admitters(ti, mover, 3, kd) & h2))
    };
    for_each_arata(pos, &allowed, &mut g);
    Ok(())
}
