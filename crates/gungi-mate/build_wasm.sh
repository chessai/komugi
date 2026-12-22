#!/usr/bin/env bash
# KOM-1471: rebuilds the in-tree mate solver (KOM-1448's build, sha256
# c74decb4...) and compares it with the bytes the engine ships. Run from
# anywhere, with the pinned toolchain and nothing downloaded but it:
#   nix shell --offline github:NixOS/nixpkgs/5657f95aa914c0f5997a591d2c77e313a8a4864d#{cargo,rustc,gcc,lld} \
#     -c bash crates/gungi-mate/build_wasm.sh <target-dir outside the repository> [expected-sha256]
# Writes only under <target-dir> (the cargo target, CARGO_HOME and TMPDIR).
# The expected sha256 defaults to MATE_WASM_SHA256 in
# packages/engine/src/mate/wasm_bytes.ts. Exits 0 iff the build matches it.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TARGET=${1:?usage: build_wasm.sh <target-dir> [expected-sha256]}
mkdir -p "$TARGET"
TARGET=$(cd "$TARGET" && pwd)
case "$TARGET/" in "$HERE"/*) echo "build_wasm.sh: the target dir must be outside $HERE" >&2; exit 2 ;; esac
BYTES="$HERE/../../packages/engine/src/mate/wasm_bytes.ts"
EXPECTED=${2:-$(sed -n "s/^export const MATE_WASM_SHA256 = '\([0-9a-f]\{64\}\)';\$/\1/p" "$BYTES")}
[ -n "$EXPECTED" ] || { echo "build_wasm.sh: no expected sha256" >&2; exit 2; }
mkdir -p "$TARGET/cargo-home" "$TARGET/tmp"
cd "$HERE"
rustc --version
cargo --version
CARGO_HOME="$TARGET/cargo-home" TMPDIR="$TARGET/tmp" \
CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_STRIP=true CARGO_TARGET_DIR="$TARGET" \
  cargo rustc --locked --offline --release --lib --crate-type cdylib --target wasm32-unknown-unknown
OUT="$TARGET/wasm32-unknown-unknown/release/gungi_core.wasm"
GOT=$(sha256sum "$OUT" | cut -d' ' -f1)
echo "built $OUT: $(stat -c %s "$OUT") bytes, sha256 $GOT"
echo "expected sha256 $EXPECTED"
if [ "$GOT" = "$EXPECTED" ]; then echo "MATCH"; else echo "MISMATCH"; exit 1; fi
