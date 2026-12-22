#!/usr/bin/env bash
# Opens the example page (packages/engine/examples/vite) in a real browser, with
# the released model. Run from the repo root:
#   MODEL_DIR=... SMOKE_DIR=... nix develop .#ci -c bash ci/release/example-smoke.sh
#
# It shows that a host that bundles the package gets the in-tree mate check:
# the solver compiles in a browser's module worker, the bundled `/mate` and
# `/worker` entries share one registry, and the client forwards the request's
# field. It bundles with esbuild, as mock-site.sh does; Vite's own dev server
# and build are not covered.
#
# MODEL_DIR must already hold the files ci/release/released-model.json pins
# (fetch-model.py puts them there): nothing is downloaded. SMOKE_DIR is a new
# or empty directory outside the repository. The site is built in it, and it
# is removed at the end, whatever the outcome.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ci/release/lib.sh
source "$SCRIPT_DIR/lib.sh"

for var in MODEL_DIR SMOKE_DIR; do
  if [ -z "${!var:-}" ]; then
    echo "==> example-smoke.sh: $var is unset (expected from the caller's env)" >&2
    exit 1
  fi
done
SMOKE_DIR="$(realpath -m "$SMOKE_DIR")"
case "$SMOKE_DIR/" in
  "$(realpath .)"/*)
    echo "==> example-smoke.sh: SMOKE_DIR $SMOKE_DIR is inside the repository" >&2
    exit 1
    ;;
esac
# It is removed at the end, so it must hold nothing of the caller's.
mkdir -p "$SMOKE_DIR"
if [ -n "$(ls -A "$SMOKE_DIR")" ]; then
  echo "==> example-smoke.sh: SMOKE_DIR $SMOKE_DIR is not empty" >&2
  exit 1
fi
trap 'rm -rf "$SMOKE_DIR"' EXIT

ensure_ort_web_linked

echo "==> example-smoke.sh: building the engine"
(cd packages/engine && npm run build)

# esbuild drops the types unchecked, and no other job checks the example's.
echo "==> example-smoke.sh: type-checking the example"
tsc -p packages/engine/examples/vite/tsconfig.json

echo "==> example-smoke.sh: checking the model in $MODEL_DIR"
PIN="$SCRIPT_DIR/released-model.json"
if ! jq -r '.sha256 | to_entries[] | "\(.value)  \(.key)"' "$PIN" | (cd "$MODEL_DIR" && sha256sum --check --strict); then
  echo "==> example-smoke.sh: MODEL_DIR does not hold the model $PIN pins" >&2
  exit 1
fi

SITE="$SMOKE_DIR/site"
echo "==> example-smoke.sh: laying out the site in $SITE"
node packages/engine/bin/komugi-assets.mjs assets "$SITE" --release-dir "$MODEL_DIR"
cp ci/release/example-smoke/index.html "$SITE/index.html"

# The example imports the engine by its package name, as a host does, so the
# bundles go through the package's exports map. esbuild looks for packages
# above the importing file, and the link is not there: NODE_PATH names it.
mkdir -p "$SMOKE_DIR/node_modules/@komugi-ai"
ln -s "$PWD/packages/engine" "$SMOKE_DIR/node_modules/@komugi-ai/engine"
bundle() {
  NODE_PATH="$SMOKE_DIR/node_modules" esbuild "packages/engine/examples/vite/src/$1" \
    --bundle --format=esm --platform=browser \
    --conditions=onnxruntime-web-use-extern-wasm --outfile="$SITE/$2"
}
echo "==> example-smoke.sh: bundling the example's page and worker"
bundle main.ts main.js
# main.ts asks for './komugi.worker.ts' beside itself, so the name stays.
bundle komugi.worker.ts komugi.worker.ts

echo "==> example-smoke.sh: opening the page"
python -I "$SCRIPT_DIR/example_smoke.py" "$SITE"

echo "==> example-smoke.sh: ok"
