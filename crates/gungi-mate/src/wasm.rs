//! wasm32 entry points: the KOM-1448 in-tree mate check the TS match search
//! calls (packages/engine/src/search/intree_mate.ts: `mate_buf`,
//! `mate_check`), and, with `--features bench` only (KOM-1448 R20: the
//! shipped build leaves them out), timing the solver in Node (KOM-1446
//! stretch; driver oracle/wasm_bench.ts; KOM-1447 study/s2_wasm.ts). For
//! timing, the host copies a rows TSV (bench_rows.ts format) into a buffer
//! from `alloc`, calls `load`, then times `pass` with its own clock: there
//! is no clock in here, and no imports.

use std::cell::RefCell;

use crate::tsume::verify_opponent_mate;
use crate::{Position, Rules};

#[cfg(feature = "bench")]
struct Row {
    rules: Rules,
    pos: Position,
    budget: u64,
    plies: i64,
    verdict: String,
    nodes: u64,
}

#[cfg(feature = "bench")]
thread_local! {
    static ROWS: RefCell<Vec<Row>> = const { RefCell::new(Vec::new()) };
    static FENS: RefCell<Vec<(Rules, Position)>> = const { RefCell::new(Vec::new()) };
}

/// A buffer of `len` bytes for the host to fill; `load` takes it back.
#[cfg(feature = "bench")]
#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()) as *mut u8
}

/// Parse the `len` bytes at `ptr` (from `alloc`) as rows; returns the row count.
///
/// # Safety
/// `ptr` and `len` must come from one `alloc` call, and be passed here once.
#[cfg(feature = "bench")]
#[no_mangle]
pub unsafe extern "C" fn load(ptr: *mut u8, len: usize) -> u32 {
    let bytes = Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len));
    let text = std::str::from_utf8(&bytes).expect("utf-8 rows");
    let rows: Vec<Row> = text
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            Row {
                rules: Rules::from_index(f[1].parse().unwrap()).unwrap(),
                pos: Position::from_fen(f[2]).unwrap(),
                budget: f[3].parse().unwrap(),
                plies: f[4].parse().unwrap(),
                verdict: f[5].to_string(),
                nodes: f[6].parse().unwrap(),
            }
        })
        .collect();
    let n = rows.len() as u32;
    ROWS.with(|r| *r.borrow_mut() = rows);
    n
}

/// Solve every row once: kind 0 proof-only, 1 with line, 2 both (proof-only
/// then with line, per row). Returns the nodes searched, or -1 when `check` is
/// set and a proof-only result differs from its row.
#[cfg(feature = "bench")]
#[no_mangle]
pub extern "C" fn pass(kind: u32, check: u32) -> f64 {
    ROWS.with(|rows| {
        let mut nodes = 0u64;
        for r in rows.borrow().iter() {
            if kind != 1 {
                let res = verify_opponent_mate(&r.pos, r.rules, r.budget, r.plies, false).unwrap();
                if check != 0 && (res.verdict.as_str() != r.verdict || res.nodes != r.nodes) {
                    return -1.0;
                }
                nodes += res.nodes;
            }
            if kind != 0 {
                nodes += verify_opponent_mate(&r.pos, r.rules, r.budget, r.plies, true)
                    .unwrap()
                    .nodes;
            }
        }
        nodes as f64
    })
}

/// KOM-1447: parse the `len` bytes at `ptr` (from `alloc`) as positions, one
/// per line, `rules <TAB> fen` (rules 0 komugi, 1 ligungi); returns the count.
/// The host then times `solve` one call per position and configuration.
///
/// # Safety
/// `ptr` and `len` must come from one `alloc` call, and be passed here once.
#[cfg(feature = "bench")]
#[no_mangle]
pub unsafe extern "C" fn load_fens(ptr: *mut u8, len: usize) -> u32 {
    let bytes = Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len));
    let text = std::str::from_utf8(&bytes).expect("utf-8 positions");
    let rows: Vec<(Rules, Position)> = text
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            let (r, fen) = l.split_once('\t').expect("rules <TAB> fen");
            (
                Rules::from_index(r.parse().unwrap()).unwrap(),
                Position::from_fen(fen).unwrap(),
            )
        })
        .collect();
    let n = rows.len() as u32;
    FENS.with(|f| *f.borrow_mut() = rows);
    n
}

/// KOM-1447: verify_opponent_mate, proof-only, on position `i` of `load_fens`.
/// Returns `nodes * 8 + code`: code 0 MATE, 1 NO_MATE, 2 UNKNOWN, 3 CAPTURE
/// (refused: the side not to move is already in check), 4 ERR_MARSHAL,
/// 5 ERR_DRAFT, 6 ERR_GEN, 7 ERR_LINE (bin/intree.rs's labels).
#[cfg(feature = "bench")]
#[no_mangle]
pub extern "C" fn solve(i: u32, plies: u32, budget: f64) -> f64 {
    use crate::tsume::{SolveError, Verdict};
    FENS.with(|f| {
        let rows = f.borrow();
        let (rules, pos) = &rows[i as usize];
        match verify_opponent_mate(pos, *rules, budget as u64, plies as i64, false) {
            Ok(res) => {
                let code = match res.verdict {
                    Verdict::Mate => 0,
                    Verdict::NoMate => 1,
                    Verdict::Unknown => 2,
                };
                (res.nodes * 8 + code) as f64
            }
            Err(SolveError::NotTsume(why)) if why.contains("defender is already in check") => 3.0,
            Err(SolveError::NotTsume(why)) if why.contains("marshal") => 4.0,
            Err(SolveError::NotTsume(_)) => 5.0,
            Err(SolveError::Gen(_)) => 6.0,
            Err(SolveError::LineMissing) => 7.0,
        }
    })
}

// ---- KOM-1448: the in-tree mate check, one call per search-tree node -----------

thread_local! {
    static FEN_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// A buffer of at least `len` bytes for the host to write one FEN into before
/// `mate_check`. The buffer is reused; a call may move it, so the host takes
/// the pointer (and a fresh view of memory) after every call.
#[no_mangle]
pub extern "C" fn mate_buf(len: usize) -> *mut u8 {
    FEN_BUF.with(|b| {
        let mut b = b.borrow_mut();
        if b.len() < len {
            b.resize(len, 0);
        }
        b.as_mut_ptr()
    })
}

/// KOM-1448 D3: tsume.ts verifyOpponentMate(board, rules, budget, { maxPlies:
/// plies, withLine: false }) on the FEN in the first `len` bytes of
/// `mate_buf`, for its side to move. `rules` 0 komugi, 1 ligungi. Returns
/// `nodes * 8 + code`, codes as `solve` (0 MATE, 1 NO_MATE, 2 UNKNOWN,
/// 3 CAPTURE, 4 ERR_MARSHAL, 5 ERR_DRAFT, 6 ERR_GEN, 7 ERR_LINE), or -1 when
/// the FEN or the rules index does not parse.
#[no_mangle]
pub extern "C" fn mate_check(len: usize, rules: u32, plies: u32, budget: f64) -> f64 {
    use crate::tsume::{SolveError, Verdict};
    let Some(rules) = Rules::from_index(rules) else {
        return -1.0;
    };
    let pos = FEN_BUF.with(|b| {
        let b = b.borrow();
        if len > b.len() {
            return None;
        }
        let fen = std::str::from_utf8(&b[..len]).ok()?;
        Position::from_fen(fen).ok()
    });
    let Some(pos) = pos else {
        return -1.0;
    };
    match verify_opponent_mate(&pos, rules, budget as u64, plies as i64, false) {
        Ok(res) => {
            let code = match res.verdict {
                Verdict::Mate => 0,
                Verdict::NoMate => 1,
                Verdict::Unknown => 2,
            };
            (res.nodes * 8 + code) as f64
        }
        Err(SolveError::NotTsume(why)) if why.contains("defender is already in check") => 3.0,
        Err(SolveError::NotTsume(why)) if why.contains("marshal") => 4.0,
        Err(SolveError::NotTsume(_)) => 5.0,
        Err(SolveError::Gen(_)) => 6.0,
        Err(SolveError::LineMissing) => 7.0,
    }
}
