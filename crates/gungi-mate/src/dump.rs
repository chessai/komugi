//! Reader for the oracle dump that oracle/dump.ts writes (line format there).

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

use crate::types::Move;

const WIDTHS: [u64; 11] = [8, 16, 2, 16, 16, 4, 16, 16, 4, 2, 8];

/// dump.ts pack(): (id, struct[0..10]) in mixed radix.
pub fn pack(m: &Move) -> u64 {
    let f = m.fields();
    let vals = [
        f[0],
        f[1],
        f[2],
        f[3] + 1,
        f[4] + 1,
        f[5],
        f[6],
        f[7],
        f[8],
        f[9],
        f[10],
    ];
    let mut v = m.id() as u64;
    for i in 0..11 {
        v = v * WIDTHS[i] + vals[i] as u64;
    }
    v
}

/// (id, the TS struct's fields 0..10).
pub fn unpack(mut v: u64) -> (u64, [i64; 11]) {
    let mut f = [0i64; 11];
    for i in (0..11).rev() {
        f[i] = (v % WIDTHS[i]) as i64;
        v /= WIDTHS[i];
    }
    f[3] -= 1;
    f[4] -= 1;
    (v, f)
}

pub struct DumpLine {
    pub tag: String,
    pub fen: String,
    pub profile: String,
    pub in_check: [bool; 2],
    pub records: Result<Vec<u64>, String>,
    pub checking: Result<Vec<u64>, String>,
}

fn parse_list(s: &str) -> Result<Result<Vec<u64>, String>, String> {
    if let Some(e) = s.strip_prefix("ERR:") {
        return Ok(Err(e.to_string()));
    }
    if s == "-" {
        return Ok(Ok(Vec::new()));
    }
    s.split(' ')
        .map(|t| u64::from_str_radix(t, 36).map_err(|e| format!("bad token {t:?}: {e}")))
        .collect::<Result<Vec<u64>, String>>()
        .map(Ok)
}

pub fn parse_line(line: &str) -> Result<DumpLine, String> {
    let f: Vec<&str> = line.split('\t').collect();
    if f.len() != 6 {
        return Err(format!("expected 6 fields, got {}", f.len()));
    }
    let ic = f[3].as_bytes();
    if ic.len() != 2 {
        return Err(format!("bad in-check field {:?}", f[3]));
    }
    Ok(DumpLine {
        tag: f[0].to_string(),
        fen: f[1].to_string(),
        profile: f[2].to_string(),
        in_check: [ic[0] == b'1', ic[1] == b'1'],
        records: parse_list(f[4])?,
        checking: parse_list(f[5])?,
    })
}

/// A dump file's lines (gzip read through `gzip -dc`).
pub fn open(path: &str) -> std::io::Result<Box<dyn BufRead>> {
    if path.ends_with(".gz") {
        let child = Command::new("gzip")
            .arg("-dc")
            .arg(path)
            .stdout(Stdio::piped())
            .spawn()?;
        Ok(Box::new(BufReader::with_capacity(
            1 << 20,
            child.stdout.expect("piped stdout"),
        )))
    } else {
        Ok(Box::new(BufReader::with_capacity(1 << 20, File::open(path)?)))
    }
}
