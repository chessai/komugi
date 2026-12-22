//! Constants, the move record and the rules knobs (packages/engine/src/constants.ts,
//! movegen_board.ts's struct layout, rules_config.ts).

pub const MARSHAL: u8 = 0;
pub const GENERAL: u8 = 1;
pub const LIEUTENANT_GENERAL: u8 = 2;
pub const MAJOR_GENERAL: u8 = 3;
pub const WARRIOR: u8 = 4;
pub const LANCER: u8 = 5;
pub const RIDER: u8 = 6;
pub const SPY: u8 = 7;
pub const FORTRESS: u8 = 8;
pub const SOLDIER: u8 = 9;
pub const CANNON: u8 = 10;
pub const ARCHER: u8 = 11;
pub const MUSKETEER: u8 = 12;
pub const TACTICIAN: u8 = 13;
pub const NUM_PIECE_TYPES: usize = 14;

pub const WHITE: u8 = 0;
pub const BLACK: u8 = 1;

pub const MT_ROUTE: u8 = 0;
pub const MT_TSUKE: u8 = 1;
pub const MT_CAPTURE: u8 = 2;
pub const MT_BETRAY: u8 = 3;
pub const MT_ARATA: u8 = 4;

pub const A0_START: u32 = 0;
pub const A1_START: u32 = 6561;
pub const B_START: u32 = 32805;
pub const C_START: u32 = 35073;

pub const PIECE_KANJI: [&str; 14] = [
    "帥", "大", "中", "小", "侍", "槍", "馬", "忍", "砦", "兵", "砲", "弓", "筒", "謀",
];
pub const FEN_LETTERS: [u8; 14] = *b"mgijwnrsfdcakt";

/// Piece code as the engine stores it: `ti*2 + color + 1`; 0 is empty.
#[inline(always)]
pub const fn make_code(ti: u8, color: u8) -> u8 {
    ti * 2 + color + 1
}
#[inline(always)]
pub const fn code_type(code: u8) -> u8 {
    (code - 1) >> 1
}
#[inline(always)]
pub const fn code_color(code: u8) -> u8 {
    (code - 1) & 1
}

/// Square index: `r*10 + f` (r = rank-1, f = file-1); column 9 is a guard.
#[inline(always)]
pub const fn sq_of(r: i32, f: i32) -> usize {
    (r * 10 + f) as usize
}
#[inline(always)]
pub const fn sq_r(sq: usize) -> i32 {
    (sq / 10) as i32
}
#[inline(always)]
pub const fn sq_f(sq: usize) -> i32 {
    (sq % 10) as i32
}
#[inline(always)]
pub const fn on_board(r: i32, f: i32) -> bool {
    (r as u32) < 9 && (f as u32) < 9
}

/// The engine's action-id square numbering: `r*9 + (8-f)` (movegen_board.ts sqIndex).
#[inline(always)]
pub const fn id_sq(sq: usize) -> u32 {
    (sq_r(sq) * 9 + (8 - sq_f(sq))) as u32
}

pub const NO_SQ: u8 = 255;

/// One move record: the fields of movegen_board.ts's Int32Array(16) struct.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Move {
    pub mt: u8,
    pub piece: u8,
    pub color: u8,
    /// Origin square (`r*10+f`), or NO_SQ for an arata.
    pub from: u8,
    pub from_tier: u8,
    pub to: u8,
    pub to_tier: u8,
    pub finish: u8,
    /// Captured / converted tier mask (bit t = tier t+1).
    pub mask: u8,
}

impl Move {
    /// The action id (cymovegen's id spaces A0/A1/B/C).
    pub fn id(&self) -> u32 {
        let to = id_sq(self.to as usize);
        match self.mt {
            MT_ROUTE | MT_CAPTURE => A0_START + id_sq(self.from as usize) * 81 + to,
            MT_TSUKE => A1_START + (id_sq(self.from as usize) * 4) * 81 + to,
            MT_BETRAY => A1_START + (id_sq(self.from as usize) * 4 + self.mask as u32) * 81 + to,
            _ => {
                let start = if self.finish != 0 { C_START } else { B_START };
                start + (self.piece as u32 * 2 + self.mask as u32) * 81 + to
            }
        }
    }

    /// (from_r, from_f) as the TS struct holds them (-1, -1 for an arata).
    pub fn from_rf(&self) -> (i32, i32) {
        if self.from == NO_SQ {
            (-1, -1)
        } else {
            (sq_r(self.from as usize), sq_f(self.from as usize))
        }
    }

    pub fn to_rf(&self) -> (i32, i32) {
        (sq_r(self.to as usize), sq_f(self.to as usize))
    }

    /// The TS struct's first eleven fields, in order.
    pub fn fields(&self) -> [i32; 11] {
        let (fr, ff) = self.from_rf();
        let (tr, tf) = self.to_rf();
        [
            self.mt as i32,
            self.piece as i32,
            self.color as i32,
            fr,
            ff,
            self.from_tier as i32,
            tr,
            tf,
            self.to_tier as i32,
            self.finish as i32,
            self.mask as i32,
        ]
    }
}

/// The rules knobs this core reads (rules_config.ts's RulesConfig, minus the
/// fields move generation and the mate check never consult).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rules {
    pub self_exposure_filter: bool,
    pub archer_elbow_blocking: bool,
    pub betrayal_all_or_nothing: bool,
    pub marshal_capture_is_escape: bool,
}

impl Rules {
    pub const KOMUGI: Rules = Rules {
        self_exposure_filter: false,
        archer_elbow_blocking: false,
        betrayal_all_or_nothing: false,
        marshal_capture_is_escape: true,
    };
    pub const LIGUNGI: Rules = Rules {
        self_exposure_filter: true,
        archer_elbow_blocking: true,
        betrayal_all_or_nothing: true,
        marshal_capture_is_escape: true,
    };

    /// tsume.ts's filteredConfig: the same rules with the self-exposure filter on.
    pub const fn filtered(self) -> Rules {
        Rules {
            self_exposure_filter: true,
            marshal_capture_is_escape: true,
            ..self
        }
    }

    /// The parity fixture's `rules` field: 0 = komugi, 1 = ligungi.
    pub fn from_index(i: u32) -> Option<Rules> {
        match i {
            0 => Some(Rules::KOMUGI),
            1 => Some(Rules::LIGUNGI),
            _ => None,
        }
    }

    pub fn from_name(name: &str) -> Option<Rules> {
        match name {
            "komugi" => Some(Rules::KOMUGI),
            "ligungi" => Some(Rules::LIGUNGI),
            "komugi-filtered" => Some(Rules::KOMUGI.filtered()),
            _ => None,
        }
    }
}
