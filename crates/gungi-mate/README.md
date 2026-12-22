# gungi-mate

The in-tree mate solver of `@komugi-ai/engine`. Its WebAssembly build ships, as base64, in `packages/engine/src/mate/wasm_bytes.ts`. The engine calls two exports, `mate_buf` and `mate_check`: given a position, its rules and a ply and node budget, `mate_check` says whether the side to move has a forced mate in which every attacking move gives check.

The crate is a Rust port of the engine's own TypeScript rules and mate search, checked against them move for move. Its move generator therefore descends from gungi.js; see `packages/engine/NOTICE`.

These are the sources the shipped bytes were built from, kept byte for byte, so that the panic locations inside the binary stay the same. The package keeps the name `gungi-core`, which feeds the compiler's `-C metadata`. The `[workspace]` table at the end of `Cargo.toml` makes the crate its own workspace.

Because the files are kept as they were, some of their comments name files that are not in this repository: `oracle/` (`dump.ts`, `wasm_bench.ts`), `study/`, `tests/`, `bin/intree.rs`, `bench_rows.ts` and `c1_calibrate.ts`. Those were used to develop and time the crate; nothing here needs them. The other `.ts` files that the comments name are in `packages/engine/src`.

## Rebuild and compare

With the pinned toolchain (rustc 1.95.0 and cargo 1.95.0 from nixpkgs `5657f95aa914c0f5997a591d2c77e313a8a4864d`), from the repository root:

    nix shell github:NixOS/nixpkgs/5657f95aa914c0f5997a591d2c77e313a8a4864d#{cargo,rustc,gcc,lld} \
      -c bash crates/gungi-mate/build_wasm.sh <a directory outside the repository>

Add `--offline` after `nix shell` when that toolchain is already in the Nix store. The script writes only under the directory it is given. It prints `MATCH` and exits 0 when the build's sha256 equals `MATE_WASM_SHA256` in `wasm_bytes.ts`: `c74decb4232dab1147846f0dea3c1307e6ec4e8f329c2ac67b109a3e23f736d0`, 138,808 bytes.

The content hash of the build inputs, run in this directory:

    sha256sum .gitignore Cargo.lock Cargo.toml rustfmt.toml src/attack.rs src/dump.rs src/lib.rs src/movegen.rs src/position.rs src/san.rs src/tables.rs src/tsume.rs src/types.rs src/wasm.rs | sha256sum

prints `3a45fcac025c91f50faffb647e9724b135b6174c56d8334e94c8debc322f4852`.
