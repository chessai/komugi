//! The checks-only df-pn mate solver: tsume.ts's DfPn (Nagai's MID, the
//! repetition/taint rule, bestLine), GungiTsumeProblem (rules 0 and 1, where
//! capturing the marshal is an escape), LeafDfPn and verifyOpponentMate,
//! node for node.
//!
//! The TS transposition key is the hex of repetition.ts's fullKey (cells,
//! turn, draft flags, hand) plus the remaining plies. Here a position is
//! interned once by its exact `Key` (hash, then full equality) to a u32, and
//! the tables are keyed by (id, remaining): the same equality, cheaper.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hash, Hasher};

use crate::attack::in_check;
use crate::movegen::{checking_moves, for_each_move, for_each_pseudo, generate, GenError};
use crate::position::{Key, Position};
use crate::san::build_san;
use crate::types::{Move, Rules};

pub const INF: i64 = 1 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Mate,
    NoMate,
    Unknown,
}

impl Verdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Verdict::Mate => "MATE",
            Verdict::NoMate => "NO_MATE",
            Verdict::Unknown => "UNKNOWN",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SolveResult {
    pub verdict: Verdict,
    pub line: Vec<String>,
    pub nodes: u64,
    /// Size of the tainted-key set when the search stopped.
    pub tainted: usize,
}

#[derive(Debug)]
pub enum SolveError {
    NotTsume(&'static str),
    Gen(GenError),
    LineMissing,
}

enum Abort {
    Budget,
    Gen(GenError),
}

impl From<GenError> for Abort {
    fn from(e: GenError) -> Abort {
        Abort::Gen(e)
    }
}

// ---- hashing -------------------------------------------------------------------

#[derive(Default)]
struct PassHasher(u64);
impl Hasher for PassHasher {
    fn write(&mut self, _: &[u8]) {
        unreachable!("PassHasher hashes one u64")
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = x;
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

#[derive(Default)]
struct MixHasher(u64);
impl Hasher for MixHasher {
    fn write(&mut self, _: &[u8]) {
        unreachable!("MixHasher hashes one u64")
    }
    fn write_u64(&mut self, mut x: u64) {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = x ^ (x >> 31);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct HKey {
    hash: u64,
    key: Key,
}
impl Hash for HKey {
    fn hash<H: Hasher>(&self, h: &mut H) {
        h.write_u64(self.hash);
    }
}
impl PartialEq for HKey {
    fn eq(&self, o: &HKey) -> bool {
        self.hash == o.hash && self.key == o.key
    }
}
impl Eq for HKey {}

type InternMap = HashMap<HKey, u32, BuildHasherDefault<PassHasher>>;
type IdMap<V> = HashMap<u64, V, BuildHasherDefault<MixHasher>>;
type IdSet = HashSet<u64, BuildHasherDefault<MixHasher>>;

#[inline(always)]
fn tkey(id: u32, remaining: i64) -> u64 {
    ((id as u64) << 16) | ((remaining + 0x8000) as u64 & 0xffff)
}

struct Child {
    mv: Move,
    pos: Position,
    id: u32,
}

type Line = Option<(i64, Vec<String>)>;

/// LeafDfPn over GungiTsumeProblem, with its table (TsumeTable).
pub struct Solver {
    rules: Rules,
    attacker: u8,
    defender: u8,
    max_plies: i64,
    budget: u64,
    pub nodes: u64,
    intern: InternMap,
    tt: IdMap<(i64, i64)>,
    tainted: IdSet,
    line_memo: IdMap<Line>,
    path: Vec<u32>,
    moves: Vec<Move>,
    spare: Vec<Vec<Child>>,
}

impl Solver {
    pub fn new(root: &Position, rules: Rules, max_plies: i64, budget: u64) -> Solver {
        assert!(
            rules.marshal_capture_is_escape,
            "rules where capturing the marshal is no escape are out of scope"
        );
        Solver {
            rules,
            attacker: root.turn(),
            defender: 1 - root.turn(),
            max_plies,
            budget,
            nodes: 0,
            intern: InternMap::default(),
            tt: IdMap::default(),
            tainted: IdSet::default(),
            line_memo: IdMap::default(),
            path: Vec::with_capacity(16),
            moves: Vec::with_capacity(512),
            spare: Vec::new(),
        }
    }

    pub fn tainted_len(&self) -> usize {
        self.tainted.len()
    }

    #[inline]
    fn id_of(&mut self, pos: &Position) -> u32 {
        let next = self.intern.len() as u32;
        *self
            .intern
            .entry(HKey {
                hash: pos.hash,
                key: pos.k,
            })
            .or_insert(next)
    }

    #[inline(always)]
    fn is_or(depth: i64) -> bool {
        depth % 2 == 0
    }

    #[inline(always)]
    fn on_path(&self, id: u32) -> bool {
        self.path.contains(&id)
    }

    fn record(&mut self, key: u64, pn: i64, dn: i64, tainted: bool) {
        if tainted {
            self.tainted.insert(key);
        } else {
            self.tt.insert(key, (pn, dn));
        }
    }

    /// DfPn.preExpansionValue (GungiTsumeProblem.terminal: a missing marshal
    /// is DISPROVED; under rules 0 and 1 nothing else is terminal).
    #[inline]
    fn pre_expansion(&self, node: &Position, id: u32, depth: i64) -> Option<(i64, i64, bool)> {
        if node.marshal_missing() {
            return Some((INF, 0, false));
        }
        if self.on_path(id) {
            return Some((INF, 0, true));
        }
        if Self::is_or(depth) && depth >= self.max_plies {
            return Some((INF, 0, false));
        }
        None
    }

    // ---- the problem ------------------------------------------------------------

    /// tsume.ts legalRecords: the side to move's moves that leave its marshal
    /// out of check or capture the other one.
    fn legal_records(&mut self, node: &Position) -> Result<(), GenError> {
        let mut out = std::mem::take(&mut self.moves);
        let r = if self.rules.self_exposure_filter {
            generate(node, &self.rules, &mut out)
        } else if node.p0_holds() {
            generate(node, &self.rules.filtered(), &mut out)
        } else {
            let rules = self.rules;
            let mover = node.turn();
            let r = generate(node, &rules, &mut out);
            out.retain(|m| {
                let mut child = *node;
                child.apply(m);
                !in_check(&child, mover, &rules) || child.marshal_missing()
            });
            r
        };
        self.moves = out;
        r
    }

    /// tsume.ts noEscape (capturing the marshal is an escape under rules 0 and 1).
    fn no_escape(&self, node: &Position) -> Result<bool, GenError> {
        let cfg = if self.rules.self_exposure_filter || !node.p0_holds() {
            self.rules
        } else {
            self.rules.filtered()
        };
        // isCheckmate || isStalemate == no draft, both marshals, no escaping move.
        if node.drafting() || node.marshal_captured() {
            return Ok(false);
        }
        Ok(!has_escaping_move(node, &cfg)?)
    }

    fn take_children(&mut self) -> Vec<Child> {
        let mut v = self.spare.pop().unwrap_or_default();
        v.clear();
        v
    }

    /// DfPn.expand: charge one node, then GungiTsumeProblem.children.
    fn expand(&mut self, node: &Position) -> Result<Vec<Child>, Abort> {
        if self.nodes >= self.budget {
            return Err(Abort::Budget);
        }
        self.nodes += 1;
        let mut out = self.take_children();
        if node.turn() == self.attacker {
            let mut moves = std::mem::take(&mut self.moves);
            let r = checking_moves(node, self.defender, &self.rules, &mut moves);
            if let Err(e) = r {
                self.moves = moves;
                return Err(e.into());
            }
            for m in &moves {
                let mut pos = *node;
                pos.apply(m);
                let id = self.id_of(&pos);
                out.push(Child { mv: *m, pos, id });
            }
            self.moves = moves;
        } else {
            self.legal_records(node)?;
            let moves = std::mem::take(&mut self.moves);
            let mut enders: Vec<Child> = Vec::new();
            for m in &moves {
                let mut pos = *node;
                pos.apply(m);
                let ender = if self.rules.self_exposure_filter {
                    pos.marshal_missing()
                } else {
                    pos.marshal_missing() && in_check(&pos, self.defender, &self.rules)
                };
                let id = self.id_of(&pos);
                if ender {
                    enders.push(Child { mv: *m, pos, id });
                } else {
                    out.push(Child { mv: *m, pos, id });
                }
            }
            out.extend(enders);
            self.moves = moves;
        }
        Ok(out)
    }

    // ---- the search -------------------------------------------------------------

    fn mid(&mut self, node: &Position, id: u32, depth: i64, th_pn: i64, th_dn: i64) -> Result<(i64, i64, bool), Abort> {
        let key = tkey(id, self.max_plies - depth);
        if let Some(r) = self.pre_expansion(node, id, depth) {
            self.record(key, r.0, r.1, r.2);
            return Ok(r);
        }
        let stored = self.tt.get(&key).copied();
        if !Self::is_or(depth) && depth == self.max_plies {
            // LeafDfPn: the AND node at the depth cap is one node.
            if let Some((p, d)) = stored {
                if (p == 0 && d == INF) || (p == INF && d == 0) {
                    return Ok((p, d, false));
                }
            }
            if self.nodes >= self.budget {
                return Err(Abort::Budget);
            }
            self.nodes += 1;
            let (pn, dn) = if self.no_escape(node)? { (0, INF) } else { (INF, 0) };
            self.record(key, pn, dn, false);
            return Ok((pn, dn, false));
        }
        if let Some((sp, sd)) = stored {
            if sp >= th_pn || sd >= th_dn {
                return Ok((sp, sd, false));
            }
        }
        let or = Self::is_or(depth);
        let children = self.expand(node)?;
        if children.is_empty() {
            let (pn, dn) = if or { (INF, 0) } else { (0, INF) };
            self.record(key, pn, dn, false);
            self.spare.push(children);
            return Ok((pn, dn, false));
        }
        let crem = self.max_plies - depth - 1;
        let n = children.len();
        let mut local: Vec<Option<(i64, i64)>> = vec![None; n];
        let mut values: Vec<(i64, i64)> = vec![(1, 1); n];
        let mut tainted = false;
        self.path.push(id);
        let (mut pn, mut dn);
        loop {
            let mut min_pn = i64::MAX;
            let mut min_dn = i64::MAX;
            let mut sum_pn = 0i64;
            let mut sum_dn = 0i64;
            for i in 0..n {
                let v = match local[i] {
                    Some(v) => v,
                    None => self.tt.get(&tkey(children[i].id, crem)).copied().unwrap_or((1, 1)),
                };
                values[i] = v;
                min_pn = min_pn.min(v.0);
                min_dn = min_dn.min(v.1);
                sum_pn += v.0;
                sum_dn += v.1;
            }
            if or {
                pn = min_pn;
                dn = INF.min(sum_dn);
            } else {
                pn = INF.min(sum_pn);
                dn = min_dn;
            }
            if pn >= th_pn || dn >= th_dn {
                break;
            }
            let (index, cth_pn, cth_dn) = select_child(&values, or, pn, dn, th_pn, th_dn);
            let c = &children[index];
            let (cpos, cid) = (c.pos, c.id);
            match self.mid(&cpos, cid, depth + 1, cth_pn, cth_dn) {
                Ok((cp, cd, ct)) => {
                    local[index] = Some((cp, cd));
                    tainted = tainted || ct;
                }
                Err(e) => {
                    self.path.pop();
                    return Err(e);
                }
            }
        }
        self.path.pop();
        tainted = tainted || children.iter().any(|c| self.tainted.contains(&tkey(c.id, crem)));
        self.record(key, pn, dn, tainted);
        self.spare.push(children);
        Ok((pn, dn, tainted))
    }

    fn best_line_inner(&mut self, node: &Position, id: u32, depth: i64, limit: i64) -> Result<(Line, bool), Abort> {
        if node.marshal_missing() {
            return Ok((None, false));
        }
        if self.on_path(id) {
            return Ok((None, true));
        }
        let or = Self::is_or(depth);
        if or && limit < 1 {
            return Ok((None, false));
        }
        let key = tkey(id, limit);
        if let Some(v) = self.line_memo.get(&key) {
            return Ok((v.clone(), false));
        }
        let children = self.expand(node)?;
        let mut best: Line = None;
        let mut tainted = false;
        self.path.push(id);
        let res: Result<(), Abort> = (|| {
            if children.is_empty() {
                best = if or { None } else { Some((0, Vec::new())) };
            } else if or {
                let mut budget = limit;
                for c in &children {
                    if budget < 1 {
                        break;
                    }
                    let (sub, st) = self.best_line_inner(&c.pos, c.id, depth + 1, budget - 1)?;
                    tainted = tainted || st;
                    if let Some((len, rest)) = sub {
                        let mut line = Vec::with_capacity(rest.len() + 1);
                        line.push(build_san(node, &c.mv));
                        line.extend(rest);
                        best = Some((len + 1, line));
                        budget = len + 1 - 2;
                    }
                }
            } else {
                let mut longest: Line = None;
                for c in &children {
                    let (sub, st) = self.best_line_inner(&c.pos, c.id, depth + 1, limit - 1)?;
                    tainted = tainted || st;
                    match sub {
                        None => {
                            longest = None;
                            break;
                        }
                        Some((len, rest)) => {
                            if longest.as_ref().is_none_or(|l| len + 1 > l.0) {
                                let mut line = Vec::with_capacity(rest.len() + 1);
                                line.push(build_san(node, &c.mv));
                                line.extend(rest);
                                longest = Some((len + 1, line));
                            }
                        }
                    }
                }
                best = longest;
            }
            Ok(())
        })();
        self.path.pop();
        self.spare.push(children);
        res?;
        if !tainted {
            self.line_memo.insert(key, best.clone());
        }
        Ok((best, tainted))
    }
}

/// Nagai's most-proving child and its thresholds (tsume.ts selectChild).
#[inline]
fn select_child(values: &[(i64, i64)], or: bool, pn: i64, dn: i64, th_pn: i64, th_dn: i64) -> (usize, i64, i64) {
    if or {
        let mut best = 0;
        for i in 1..values.len() {
            if values[i].0 < values[best].0 {
                best = i;
            }
        }
        let mut second = INF;
        for (i, v) in values.iter().enumerate() {
            if i != best {
                second = second.min(v.0);
            }
        }
        (best, th_pn.min(second + 1), INF.min(th_dn - dn + values[best].1))
    } else {
        let mut best = 0;
        for i in 1..values.len() {
            if values[i].1 < values[best].1 {
                best = i;
            }
        }
        let mut second = INF;
        for (i, v) in values.iter().enumerate() {
            if i != best {
                second = second.min(v.1);
            }
        }
        (best, INF.min(th_pn - pn + values[best].0), th_dn.min(second + 1))
    }
}

/// terminal.ts hasEscapingMove under `cfg`.
pub fn has_escaping_move(node: &Position, cfg: &Rules) -> Result<bool, GenError> {
    if cfg.self_exposure_filter {
        // Every filtered move is an escape: stop at the first.
        let stopped = !for_each_move(node, cfg, |_| false)?;
        return Ok(stopped);
    }
    let mover = node.turn();
    let mut found = false;
    for_each_pseudo(node, cfg, &mut |m| {
        let mut child = *node;
        child.apply(m);
        if !in_check(&child, mover, cfg) || (cfg.marshal_capture_is_escape && child.marshal_captured()) {
            found = true;
            return false;
        }
        true
    });
    Ok(found)
}

/// tsume.ts verifyOpponentMate: checks-only tsume at `board`, `max_plies` deep.
pub fn verify_opponent_mate(
    board: &Position,
    rules: Rules,
    budget: u64,
    max_plies: i64,
    with_line: bool,
) -> Result<SolveResult, SolveError> {
    if board.marshal_missing() {
        return Err(SolveError::NotTsume("a marshal is off the board"));
    }
    if board.drafting() {
        return Err(SolveError::NotTsume("the position is still in the draft"));
    }
    if in_check(board, 1 - board.turn(), &rules) {
        return Err(SolveError::NotTsume("the defender is already in check"));
    }
    let mut s = Solver::new(board, rules, max_plies, budget);
    let root = s.id_of(board);
    let done = |s: &Solver, verdict: Verdict, line: Vec<String>| SolveResult {
        verdict,
        line,
        nodes: s.nodes,
        tainted: s.tainted.len(),
    };
    match s.mid(board, root, 0, INF, INF) {
        Err(Abort::Budget) => Ok(done(&s, Verdict::Unknown, Vec::new())),
        Err(Abort::Gen(e)) => Err(SolveError::Gen(e)),
        Ok((pn, dn, _)) => {
            if pn == 0 {
                if !with_line {
                    return Ok(done(&s, Verdict::Mate, Vec::new()));
                }
                let limit = s.max_plies;
                match s.best_line_inner(board, root, 0, limit) {
                    Err(Abort::Budget) => Ok(done(&s, Verdict::Unknown, Vec::new())),
                    Err(Abort::Gen(e)) => Err(SolveError::Gen(e)),
                    Ok((None, _)) => Err(SolveError::LineMissing),
                    Ok((Some((_, line)), _)) => Ok(done(&s, Verdict::Mate, line)),
                }
            } else if dn == 0 {
                Ok(done(&s, Verdict::NoMate, Vec::new()))
            } else {
                Ok(done(&s, Verdict::Unknown, Vec::new()))
            }
        }
    }
}
