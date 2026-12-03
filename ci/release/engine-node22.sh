#!/usr/bin/env bash
# komugi CI: the engine package on Node 22, the oldest line package.json's
# `engines` admits (>=22.18.0 on it). Run from the repo root:
#   nix shell --inputs-from . nixpkgs-test#nodejs_22 nixpkgs-test#typescript -c bash ci/release/engine-node22.sh
#
# 1. Checks that this Node satisfies the engines range and is on the 22 line.
# 2. Runs komugi-assets from a copy of the checkout with no dist/, so it loads
#    src/model_registry.ts through Node's type stripping (the source
#    fallback), and checks that it got past that import.
# 3. Runs the default suite (npm test's files) except
#    no_python_regression.test.ts, which runs that same suite again in a child
#    (the engine job runs it on Node 24). typescript on PATH lets the two
#    type-check suites run.
set -euo pipefail

cd packages/engine

echo "==> engine-node22.sh: node $(node --version)"
# shellcheck disable=SC2016 # a JavaScript template literal, not shell
node -e '
  const [major, minor] = process.versions.node.split(".").map(Number);
  if (major !== 22 || minor < 18) {
    console.error(`engine-node22.sh: needs Node 22.18 or a later 22.x, got ${process.versions.node}`);
    process.exit(1);
  }
'

echo "==> engine-node22.sh: komugi-assets from the TypeScript sources"
WORK="$(mktemp -d)"
trap 'rm -rf -- "$WORK"' EXIT
mkdir -p "$WORK/engine/bin"
cp bin/komugi-assets.mjs "$WORK/engine/bin/"
ln -s "$PWD/src" "$WORK/engine/src"
# The registry is imported before the card is read: without type stripping
# this stops at `Unknown file extension ".ts"`, with it at the missing card.
set +e
out="$(node "$WORK/engine/bin/komugi-assets.mjs" assets "$WORK/public" --card "$WORK/missing.card.json" 2>&1)"
set -e
echo "$out"
case "$out" in
  *"card: cannot read $WORK/missing.card.json"*) ;;
  *)
    echo "==> engine-node22.sh: komugi-assets did not load src/model_registry.ts" >&2
    exit 1
    ;;
esac

echo "==> engine-node22.sh: npm test's files, without no_python_regression.test.ts"
files=()
for file in test/*.test.ts; do
  case "$file" in
    test/bench.test.ts | test/no_python_regression.test.ts) ;;
    *) files+=("$file") ;;
  esac
done
node --test "${files[@]}"
