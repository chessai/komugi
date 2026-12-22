//! The position: per-square tower words, nested occupancy planes, top-colour
//! planes, hands. FEN parse/encode (fen.ts boardFromFen / boardToFen) and move
//! application (apply.ts applyMove).

use crate::types::*;

/// The transposition identity of a position: exactly the bytes repetition.ts's
/// fullKey covers (cells, turn, draft flags, hand), in a different layout.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C)]
pub struct Key {
    /// Tower word per square `r*10+f`: bits 5t..5t+4 hold the code on tier t+1.
    /// Towers fill bottom-up, so the height is the number of non-zero fields.
    pub tower: [u16; 90],
    /// hand[ti*2 + color] = count.
    pub hand: [u8; 28],
    pub turn: u8,
    pub draft_w: u8,
    pub draft_b: u8,
    pub pad: u8,
}

/// Board plus derived bitboards. Planes are u128 over squares `r*10+f`; the
/// guard column f = 9 and bits >= 90 stay zero.
#[derive(Clone, Copy, Debug)]
pub struct Position {
    pub k: Key,
    /// occ[k] = squares whose tower is at least k+1 high (O1 >= O2 >= O3).
    pub occ: [u128; 3],
    /// side[c] = squares whose top piece is colour c.
    pub side: [u128; 2],
    /// Squares whose top piece is a marshal (either colour).
    pub marshal_tops: u128,
    /// Marshals of each colour anywhere on the board (any tier).
    pub marshals: [u8; 2],
    pub mode: u8,
    pub hand_order_len: u8,
    /// Hand entries (ti*2 + color) in the order the FEN listed them.
    pub hand_order: [u8; 28],
    pub move_number: u32,
    /// Hash of `k` (exact equality is always checked on `k` itself).
    pub hash: u64,
}

#[inline(always)]
pub const fn tower_height(w: u16) -> u8 {
    (w != 0) as u8 + (w >= 32) as u8 + (w >= 1024) as u8
}

#[inline(always)]
pub const fn tower_cell(w: u16, t: u8) -> u8 {
    ((w >> (5 * t as u32)) & 31) as u8
}

#[inline(always)]
pub const fn tower_top(w: u16) -> u8 {
    let h = tower_height(w);
    if h == 0 {
        0
    } else {
        tower_cell(w, h - 1)
    }
}

#[inline(always)]
const fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn tower_hash(sq: usize, w: u16) -> u64 {
    if w == 0 {
        0
    } else {
        mix(((sq as u64) << 16) | w as u64)
    }
}

#[inline(always)]
fn hand_hash(i: usize, c: u8) -> u64 {
    if c == 0 {
        0
    } else {
        mix(0x1_0000_0000 | ((i as u64) << 8) | c as u64)
    }
}

#[inline(always)]
fn flag_hash(turn: u8, dw: u8, db: u8) -> u64 {
    mix(0x2_0000_0000 | turn as u64 | ((dw as u64) << 8) | ((db as u64) << 16))
}

#[inline(always)]
fn marshal_counts(w: u16) -> (u8, u8) {
    let mut wc = 0;
    let mut bc = 0;
    let mut t = 0;
    while t < 3 {
        match tower_cell(w, t) {
            1 => wc += 1,
            2 => bc += 1,
            _ => {}
        }
        t += 1;
    }
    (wc, bc)
}

pub const BOARD_MASK: u128 = {
    let mut m = 0u128;
    let mut r = 0;
    while r < 9 {
        m |= 0x1ffu128 << (r * 10);
        r += 1;
    }
    m
};

impl Position {
    pub fn empty() -> Position {
        let k = Key {
            tower: [0; 90],
            hand: [0; 28],
            turn: 0,
            draft_w: 0,
            draft_b: 0,
            pad: 0,
        };
        Position {
            k,
            occ: [0; 3],
            side: [0; 2],
            marshal_tops: 0,
            marshals: [0; 2],
            mode: 0,
            hand_order_len: 0,
            hand_order: [0; 28],
            move_number: 1,
            hash: flag_hash(0, 0, 0),
        }
    }

    #[inline(always)]
    pub fn turn(&self) -> u8 {
        self.k.turn
    }
    #[inline(always)]
    pub fn drafting(&self) -> bool {
        self.k.draft_w != 0 || self.k.draft_b != 0
    }
    #[inline(always)]
    pub fn tower(&self, sq: usize) -> u16 {
        self.k.tower[sq]
    }
    #[inline(always)]
    pub fn height(&self, sq: usize) -> u8 {
        tower_height(self.k.tower[sq])
    }
    #[inline(always)]
    pub fn top(&self, sq: usize) -> u8 {
        tower_top(self.k.tower[sq])
    }
    #[inline(always)]
    pub fn cell(&self, sq: usize, t: u8) -> u8 {
        tower_cell(self.k.tower[sq], t)
    }
    #[inline(always)]
    pub fn hand(&self, ti: u8, color: u8) -> u8 {
        self.k.hand[(ti * 2 + color) as usize]
    }
    pub fn hand_order(&self) -> &[u8] {
        &self.hand_order[..self.hand_order_len as usize]
    }

    /// Hash of `k`, from scratch.
    pub fn compute_hash(&self) -> u64 {
        let mut h = flag_hash(self.k.turn, self.k.draft_w, self.k.draft_b);
        for sq in 0..90 {
            h ^= tower_hash(sq, self.k.tower[sq]);
        }
        for i in 0..28 {
            h ^= hand_hash(i, self.k.hand[i]);
        }
        h
    }

    /// Writes one square's tower and keeps every derived field in step.
    #[inline]
    pub fn set_tower(&mut self, sq: usize, w: u16) {
        let old = self.k.tower[sq];
        if old == w {
            return;
        }
        self.hash ^= tower_hash(sq, old) ^ tower_hash(sq, w);
        let (ow, ob) = marshal_counts(old);
        let (nw, nb) = marshal_counts(w);
        self.marshals[0] = self.marshals[0].wrapping_add(nw).wrapping_sub(ow);
        self.marshals[1] = self.marshals[1].wrapping_add(nb).wrapping_sub(ob);
        self.k.tower[sq] = w;
        let h = tower_height(w);
        let bit = 1u128 << sq;
        for k in 0..3 {
            if h > k as u8 {
                self.occ[k] |= bit;
            } else {
                self.occ[k] &= !bit;
            }
        }
        self.side[0] &= !bit;
        self.side[1] &= !bit;
        self.marshal_tops &= !bit;
        if h > 0 {
            let top = tower_cell(w, h - 1);
            self.side[code_color(top) as usize] |= bit;
            if code_type(top) == MARSHAL {
                self.marshal_tops |= bit;
            }
        }
    }

    #[inline]
    pub fn set_hand(&mut self, i: usize, c: u8) {
        let old = self.k.hand[i];
        self.hash ^= hand_hash(i, old) ^ hand_hash(i, c);
        self.k.hand[i] = c;
    }

    #[inline]
    fn set_flags(&mut self, turn: u8, dw: u8, db: u8) {
        self.hash ^= flag_hash(self.k.turn, self.k.draft_w, self.k.draft_b) ^ flag_hash(turn, dw, db);
        self.k.turn = turn;
        self.k.draft_w = dw;
        self.k.draft_b = db;
    }

    /// Port of apply.ts applyMove.
    pub fn apply(&mut self, m: &Move) {
        let mover = m.color;
        let to = m.to as usize;
        let code = make_code(m.piece, m.color);
        let draft_finished = m.finish != 0;
        match m.mt {
            MT_ROUTE | MT_TSUKE => self.remove_top(m.from as usize),
            MT_CAPTURE => {
                self.remove_top(m.from as usize);
                // removeCaptured: the mask's tiers are the destination's enemies.
                let w = self.k.tower[to];
                let h = tower_height(w);
                let mut nw: u16 = 0;
                let mut n = 0;
                for t in 0..h {
                    let c = tower_cell(w, t);
                    if c == 0 {
                        continue;
                    }
                    if m.mask & (1 << t) != 0 && code_color(c) != mover {
                        continue;
                    }
                    nw |= (c as u16) << (5 * n);
                    n += 1;
                }
                self.set_tower(to, nw);
            }
            MT_BETRAY => {
                self.remove_top(m.from as usize);
                self.convert(to, m.mask, mover, true);
            }
            _ => {
                let hi = (m.piece * 2 + m.color) as usize;
                self.set_hand(hi, self.k.hand[hi].wrapping_sub(1));
                if m.mask != 0 {
                    self.convert(to, m.mask, mover, true);
                }
                if draft_finished {
                    if m.color == 0 {
                        self.set_flags(self.k.turn, 0, self.k.draft_b);
                    } else {
                        self.set_flags(self.k.turn, 0, 0);
                    }
                }
            }
        }
        // put: on top of the current height (the record's to_tier is not read).
        let w = self.k.tower[to];
        let h = tower_height(w);
        self.set_tower(to, w | ((code as u16) << (5 * h as u32)));

        let turn = self.k.turn;
        let (dw, db) = (self.k.draft_w, self.k.draft_b);
        if turn == 1 && (dw != 0 || db == 0) {
            self.move_number += 1;
        }
        if turn == 0 && db == 0 && dw == 0 && draft_finished {
            self.move_number += 1;
        }
        let mut nt = turn;
        if dw == db {
            if !draft_finished || turn != 0 {
                nt = 1 - turn;
            }
        } else if db == 0 && turn == 1 {
            nt = 0;
        } else if dw == 0 && turn == 0 {
            nt = 1;
        }
        if nt != turn {
            self.set_flags(nt, dw, db);
        }
    }

    #[inline]
    fn remove_top(&mut self, sq: usize) {
        let w = self.k.tower[sq];
        let h = tower_height(w);
        if h > 0 {
            self.set_tower(sq, w & !(31u16 << (5 * (h - 1) as u32)));
        }
    }

    /// convertCaptured (+ the hand spend of each converted type).
    #[inline]
    fn convert(&mut self, sq: usize, mask: u8, mover: u8, spend: bool) {
        let w = self.k.tower[sq];
        let h = tower_height(w);
        let mut nw = w;
        for t in 0..3u8 {
            if mask & (1 << t) == 0 {
                continue;
            }
            let c = tower_cell(w, t);
            if spend {
                // capturedFromMask reads the type off the board before conversion.
                if c != 0 {
                    let i = (code_type(c) * 2 + mover) as usize;
                    self.set_hand(i, self.k.hand[i].wrapping_sub(1));
                }
            }
            if t < h && c != 0 && code_color(c) != mover {
                let nc = make_code(code_type(c), mover);
                nw = (nw & !(31u16 << (5 * t as u32))) | ((nc as u16) << (5 * t as u32));
            }
        }
        self.set_tower(sq, nw);
    }

    /// First top marshal of `color` in SQUARES order (rank 1->9, file 9->1).
    pub fn marshal_square(&self, color: u8) -> Option<usize> {
        let mut bb = self.marshal_tops & self.side[color as usize];
        if bb == 0 {
            return None;
        }
        if bb & (bb - 1) == 0 {
            return Some(bb.trailing_zeros() as usize);
        }
        // More than one: the lowest rank, then the highest file.
        let mut best: Option<usize> = None;
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            best = match best {
                None => Some(sq),
                Some(b) if sq_r(sq) < sq_r(b) || (sq_r(sq) == sq_r(b) && sq_f(sq) > sq_f(b)) => Some(sq),
                keep => keep,
            };
        }
        best
    }

    /// tsume.ts marshalMissing: either colour without exactly one marshal on board.
    #[inline(always)]
    pub fn marshal_missing(&self) -> bool {
        self.marshals[0] != 1 || self.marshals[1] != 1
    }

    /// terminal.ts isMarshalCaptured: the board does not hold exactly two marshals.
    #[inline(always)]
    pub fn marshal_captured(&self) -> bool {
        self.marshals[0] as u32 + self.marshals[1] as u32 != 2
    }

    /// check.ts p0Holds: no buried marshal, at most one top marshal a colour, and
    /// (after the draft) no marshal in hand.
    pub fn p0_holds(&self) -> bool {
        let tops_w = (self.marshal_tops & self.side[0]).count_ones();
        let tops_b = (self.marshal_tops & self.side[1]).count_ones();
        if tops_w + tops_b != self.marshals[0] as u32 + self.marshals[1] as u32 {
            return false; // a marshal below the top of its tower
        }
        if tops_w > 1 || tops_b > 1 {
            return false;
        }
        if !self.drafting() && (self.k.hand[0] > 0 || self.k.hand[1] > 0) {
            return false;
        }
        true
    }

    // ---- FEN --------------------------------------------------------------------

    /// fen.ts boardFromFen (the syntax checks only; the parser trusts the rest).
    pub fn from_fen(fen: &str) -> Result<Position, String> {
        let parts: Vec<&str> = fen.split(' ').collect();
        if parts.len() != 6 {
            return Err(format!("expected 6 fields, received {}", parts.len()));
        }
        let mut p = Position::empty();
        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 9 {
            return Err(format!("expected 9 ranks, received {}", ranks.len()));
        }
        for (r, rank) in ranks.iter().enumerate() {
            let mut col = 0usize;
            for partial in rank.split('|') {
                if partial.contains(':') {
                    let mut w: u16 = 0;
                    for (t, letter) in partial.split(':').enumerate() {
                        if t >= 3 || letter.len() != 1 {
                            return Err(format!("bad tower {partial:?}"));
                        }
                        let code = piece_code(letter.as_bytes()[0])?;
                        w |= (code as u16) << (5 * t);
                    }
                    if col >= 9 {
                        return Err(format!("rank {} too long", r + 1));
                    }
                    p.set_tower(sq_of(r as i32, 8 - col as i32), w);
                    col += 1;
                } else {
                    for ch in partial.bytes() {
                        if ch.is_ascii_digit() {
                            col += (ch - b'0') as usize;
                        } else {
                            let code = piece_code(ch)?;
                            if col >= 9 {
                                return Err(format!("rank {} too long", r + 1));
                            }
                            p.set_tower(sq_of(r as i32, 8 - col as i32), code as u16);
                            col += 1;
                        }
                    }
                }
            }
            if col != 9 {
                return Err(format!("rank {} has {} squares", r + 1, col));
            }
        }
        let hands: Vec<&str> = parts[1].split('/').collect();
        if hands.len() != 2 {
            return Err("expected 2 hands".into());
        }
        for hand in hands {
            if hand == "-" {
                continue;
            }
            let b = hand.as_bytes();
            if b.len() % 2 != 0 {
                return Err(format!("bad hand {hand:?}"));
            }
            for j in (0..b.len()).step_by(2) {
                let code = piece_code(b[j])?;
                if !b[j + 1].is_ascii_digit() {
                    return Err(format!("bad hand count in {hand:?}"));
                }
                let entry = (code_type(code) * 2 + code_color(code)) as usize;
                p.set_hand(entry, b[j + 1] - b'0');
                if p.hand_order_len as usize >= 28 {
                    return Err("hand lists more than 28 entries".into());
                }
                p.hand_order[p.hand_order_len as usize] = entry as u8;
                p.hand_order_len += 1;
            }
        }
        let turn = match parts[2] {
            "w" => 0,
            "b" => 1,
            t => return Err(format!("bad turn {t:?}")),
        };
        p.mode = match parts[3] {
            "0" => 0,
            "1" => 1,
            "2" => 2,
            "3" => 3,
            m => return Err(format!("bad mode {m:?}")),
        };
        let dw = parts[4].contains('w') as u8;
        let db = parts[4].contains('b') as u8;
        p.set_flags(turn, dw, db);
        p.move_number = parts[5]
            .trim()
            .parse::<u32>()
            .map_err(|e| format!("bad move number: {e}"))?;
        debug_assert_eq!(p.hash, p.compute_hash());
        Ok(p)
    }

    /// fen.ts boardToFen.
    pub fn to_fen(&self) -> String {
        let mut ranks = Vec::with_capacity(9);
        for r in 0..9 {
            let mut s = String::new();
            let mut empty = 0;
            for j in 0..9 {
                let sq = sq_of(r, 8 - j);
                let w = self.k.tower[sq];
                let h = tower_height(w);
                if h == 0 {
                    empty += 1;
                    continue;
                }
                if empty > 0 {
                    s.push_str(&empty.to_string());
                    empty = 0;
                }
                if h == 1 {
                    s.push(letter(tower_cell(w, 0)));
                } else {
                    s.push('|');
                    for t in 0..h {
                        if t > 0 {
                            s.push(':');
                        }
                        s.push(letter(tower_cell(w, t)));
                    }
                    s.push('|');
                }
            }
            if empty > 0 {
                s.push_str(&empty.to_string());
            }
            ranks.push(s);
        }
        let mut wh = String::new();
        let mut bh = String::new();
        if self.hand_order_len > 0 {
            for &e in self.hand_order() {
                let cnt = self.k.hand[e as usize];
                if cnt == 0 {
                    continue;
                }
                let l = letter(make_code(e >> 1, e & 1));
                let out = if e & 1 == 0 { &mut wh } else { &mut bh };
                out.push(l);
                out.push_str(&cnt.to_string());
            }
        } else {
            for ti in 0..14u8 {
                for c in 0..2u8 {
                    let cnt = self.k.hand[(ti * 2 + c) as usize];
                    if cnt > 0 {
                        let out = if c == 0 { &mut wh } else { &mut bh };
                        out.push(letter(make_code(ti, c)));
                        out.push_str(&cnt.to_string());
                    }
                }
            }
        }
        let hand = format!(
            "{}/{}",
            if wh.is_empty() { "-" } else { &wh },
            if bh.is_empty() { "-" } else { &bh }
        );
        let mut draft = String::new();
        if self.k.draft_w != 0 {
            draft.push('w');
        }
        if self.k.draft_b != 0 {
            draft.push('b');
        }
        if draft.is_empty() {
            draft.push('-');
        }
        format!(
            "{} {} {} {} {} {}",
            ranks.join("/"),
            hand,
            if self.k.turn == 0 { 'w' } else { 'b' },
            self.mode,
            draft,
            self.move_number
        )
    }
}

fn piece_code(ch: u8) -> Result<u8, String> {
    let lower = ch.to_ascii_lowercase();
    match FEN_LETTERS.iter().position(|&l| l == lower) {
        Some(ti) => Ok(make_code(ti as u8, if ch.is_ascii_lowercase() { 1 } else { 0 })),
        None => Err(format!("invalid FEN piece code {:?}", ch as char)),
    }
}

fn letter(code: u8) -> char {
    let l = FEN_LETTERS[code_type(code) as usize] as char;
    if code_color(code) == 0 {
        l.to_ascii_uppercase()
    } else {
        l
    }
}
