//! Direction and probe tables (movegen_board.ts / terminal.ts / ligungi_filter.ts
//! each carry the same copy) and the compile-time geometric-admission table.

/// [NW, N, NE, E, W, SE, S, SW] as (dy, dx) in white's frame (dy on rank, dx on file).
pub const DIRS: [(i32, i32); 8] = [(-1, 1), (-1, 0), (-1, -1), (0, 1), (0, -1), (1, 1), (1, 0), (1, -1)];

/// probe_pval[type][dir]; 0 = inactive, 99 = slider.
pub const PVAL: [[u8; 8]; 14] = [
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 99, 1, 99, 99, 1, 99, 1],
    [99, 1, 99, 1, 1, 99, 1, 99],
    [1, 1, 1, 1, 1, 0, 1, 0],
    [1, 1, 1, 0, 0, 0, 1, 0],
    [1, 1, 1, 0, 0, 0, 1, 0],
    [0, 1, 0, 1, 1, 0, 1, 0],
    [1, 0, 1, 0, 0, 1, 0, 1],
    [0, 1, 0, 1, 1, 1, 0, 1],
    [0, 1, 0, 0, 0, 0, 1, 0],
    [0, 3, 0, 1, 1, 0, 1, 0],
    [2, 2, 2, 0, 0, 0, 1, 0],
    [0, 2, 0, 0, 0, 1, 0, 1],
    [1, 0, 1, 0, 0, 0, 1, 0],
];

/// probe_pcarry[type][dir].
pub const PCARRY: [[u8; 8]; 14] = [
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 2, 1, 1, 1, 1, 1, 1],
    [1, 2, 1, 1, 1, 1, 2, 1],
    [2, 1, 2, 1, 1, 2, 1, 2],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
];

/// One probe direction of a (type, colour, tier) piece, relative to its square.
#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub dy: i32,
    pub dx: i32,
    /// First forward square, relative to the piece.
    pub sy: i32,
    pub sx: i32,
    /// Forward steps allowed (99 = slider).
    pub len: i32,
}

/// The probe of direction `i` for `ty` of `color` on a tower of height `tier`,
/// or None when the direction is inactive (cymovegen's probe setup).
#[inline(always)]
pub const fn probe(ty: u8, color: u8, tier: u8, i: usize) -> Option<Probe> {
    let pval = PVAL[ty as usize][i];
    if pval == 0 {
        return None;
    }
    let pcarry = PCARRY[ty as usize][i];
    let (mut dy, mut dx) = DIRS[i];
    if color == 1 {
        dy = -dy;
        dx = -dx;
    }
    if pval == 99 {
        Some(Probe {
            dy,
            dx,
            sy: dy,
            sx: dx,
            len: 99,
        })
    } else {
        Some(Probe {
            dy,
            dx,
            sy: pval as i32 * dy,
            sx: dx,
            len: tier as i32 + pcarry as i32 - 1,
        })
    }
}

const ADMIT_SIDE: usize = 17;
const ADMIT_PLANE: usize = ADMIT_SIDE * ADMIT_SIDE;
pub const ADMIT_LEN: usize = 14 * 2 * 3 * ADMIT_PLANE;

/// ligungi_filter.ts's geometricAdmit as a table: for a (type, colour, tier) piece
/// and the target's offset (dr, df), `(dir + 1) | (step << 4)` of the one probe
/// ray holding the target within reach, or 0. At most one ray ever admits (the
/// probe rows are pairwise disjoint); the build panics if that ever failed.
pub static ADMIT: [u8; ADMIT_LEN] = build_admit();

const fn build_admit() -> [u8; ADMIT_LEN] {
    let mut t = [0u8; ADMIT_LEN];
    let mut ty = 0;
    while ty < 14 {
        let mut color = 0;
        while color < 2 {
            let mut tier = 1;
            while tier <= 3 {
                let base = ((ty * 2 + color) * 3 + (tier - 1)) * ADMIT_PLANE;
                let mut i = 0;
                while i < 8 {
                    if let Some(p) = probe(ty as u8, color as u8, tier as u8, i) {
                        // geometricAdmit's maxSteps: 16 for a slider, length - 1 otherwise.
                        let max_steps = if p.len == 99 { 16 } else { p.len - 1 };
                        let mut step = 0;
                        while step <= max_steps {
                            let dr = p.sy + step * p.dy;
                            let df = p.sx + step * p.dx;
                            if dr >= -8 && dr <= 8 && df >= -8 && df <= 8 {
                                let idx = base + ((dr + 8) as usize) * ADMIT_SIDE + (df + 8) as usize;
                                if t[idx] != 0 {
                                    panic!("two probe rays admit the same offset");
                                }
                                t[idx] = (i as u8 + 1) | ((step as u8) << 4);
                            }
                            step += 1;
                        }
                    }
                    i += 1;
                }
                tier += 1;
            }
            color += 1;
        }
        ty += 1;
    }
    t
}

/// (dir, step) of the ray of (ty, color, tier) at offset (dr, df), if any.
#[inline(always)]
pub fn admit(ty: u8, color: u8, tier: u8, dr: i32, df: i32) -> Option<(usize, i32)> {
    let base = ((ty as usize * 2 + color as usize) * 3 + (tier as usize - 1)) * ADMIT_PLANE;
    let v = ADMIT[base + ((dr + 8) as usize) * ADMIT_SIDE + (df + 8) as usize];
    if v == 0 {
        None
    } else {
        Some(((v & 15) as usize - 1, (v >> 4) as i32))
    }
}

/// The squares from which a (ty, color, tier) piece geometrically admits
/// `target` (the reverse of `admit`), as a u128 plane over `r*10+f`.
#[inline(always)]
pub fn admitters(ty: u8, color: u8, tier: u8, target: usize) -> u128 {
    let t = REV.get_or_init(build_rev);
    t[((ty as usize * 2 + color as usize) * 3 + (tier as usize - 1)) * 90 + target]
}

static REV: std::sync::OnceLock<Vec<u128>> = std::sync::OnceLock::new();

fn build_rev() -> Vec<u128> {
    let mut v = vec![0u128; 14 * 2 * 3 * 90];
    for ty in 0..14u8 {
        for color in 0..2u8 {
            for tier in 1..=3u8 {
                let base = ((ty as usize * 2 + color as usize) * 3 + (tier as usize - 1)) * 90;
                for tr in 0..9i32 {
                    for tf in 0..9i32 {
                        let mut m = 0u128;
                        for r in 0..9i32 {
                            for f in 0..9i32 {
                                if admit(ty, color, tier, tr - r, tf - f).is_some() {
                                    m |= 1u128 << (r * 10 + f);
                                }
                            }
                        }
                        v[base + (tr * 10 + tf) as usize] = m;
                    }
                }
            }
        }
    }
    v
}
