//! san.ts buildSan: the move label the mate line is spelled in.

use crate::position::Position;
use crate::types::*;

/// `pos` is the position before `m`.
pub fn build_san(pos: &Position, m: &Move) -> String {
    let (tr, tf) = m.to_rf();
    let mut captured: Vec<u8> = Vec::new();
    for t in 0..3u8 {
        if m.mask & (1 << t) != 0 {
            captured.push(code_type(pos.cell(m.to as usize, t)));
        }
    }
    let mut s = String::new();
    if m.mt == MT_ARATA {
        s.push('新');
    }
    s.push_str(PIECE_KANJI[m.piece as usize]);
    if m.from_tier != 0 {
        let (fr, ff) = m.from_rf();
        s.push_str(&format!("({}-{}-{})", fr + 1, ff + 1, m.from_tier));
    }
    if m.mt == MT_CAPTURE {
        s.push('取');
    }
    s.push_str(&format!("({}-{}-{})", tr + 1, tf + 1, m.to_tier));
    let tsuke = m.mt == MT_TSUKE || (m.to_tier != 1 && m.to_tier as i32 - m.from_tier as i32 > 0);
    if m.mt == MT_BETRAY || (m.mt == MT_ARATA && !captured.is_empty()) {
        s.push('返');
        for &ti in &captured {
            s.push_str(PIECE_KANJI[ti as usize]);
        }
    } else if tsuke {
        s.push('付');
    }
    if m.finish != 0 {
        s.push('終');
    }
    if captured.contains(&MARSHAL) {
        s.push('#');
    }
    s
}
