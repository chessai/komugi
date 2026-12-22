//! KOM-1446 prototype: a bitboard core for Gungi (towers, hands, move
//! generation after the draft, check, checking moves) and the checks-only
//! df-pn mate solver, written from packages/engine/src and checked against it
//! record for record (see oracle/ and tests/).
//!
//! Layout: squares are `r*10 + f` (r = rank-1, f = file-1) in u128 planes, so
//! the eight direction steps are single shifts (+-1, +-9, +-10, +-11) and the
//! guard column f = 9 stops a step from wrapping into the next rank. Towers
//! fill bottom-up, so the heights are three nested planes O1 >= O2 >= O3; each
//! square also has a 15-bit tower word (three 5-bit piece codes) for the
//! buried pieces, and the hands are a 28-byte count array.

pub mod attack;
pub mod dump;
pub mod movegen;
pub mod position;
pub mod san;
pub mod tables;
pub mod tsume;
pub mod types;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

pub use position::Position;
pub use types::{Move, Rules};
