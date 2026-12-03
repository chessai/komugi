#!/usr/bin/env bash
# komugi release CI: the mock-site end-to-end test against the released
# model. Run from the repo root:
#   MODEL_DIR=... MOCK_PUBLIC_DIR=... nix develop .#ci -c bash ci/release/e2e.sh
#
# 1. Fetches the model named by ci/release/released-model.json into
#    MODEL_DIR and verifies it (fetch-model.py).
# 2. Builds the engine (dist/) and type-checks the mock site's sources.
# 3. Lays out the site in MOCK_PUBLIC_DIR: the onnxruntime-web files and the
#    model through the package's own `komugi-assets` CLI, then the page and
#    worker bundles (mock-site.sh).
# 4. Serves it twice with mock-site/server.mjs, with and without the
#    COOP/COEP headers, and runs e2e_driver.py against both.
#
# Optional: E2E_LOG (the JSON log, default MOCK_PUBLIC_DIR/../e2e.jsonl),
# E2E_LEVELS (default casual,focused), E2E_GAMES (per level, default 2),
# E2E_PLY_CAP (default 160). E2E_MEASURE_OVERRUN=N measures the driver's
# MARGIN_MS input instead of playing (see e2e_driver.py).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ci/release/lib.sh
source "$SCRIPT_DIR/lib.sh"

for var in MODEL_DIR MOCK_PUBLIC_DIR; do
  if [ -z "${!var:-}" ]; then
    echo "==> e2e.sh: $var is unset (expected from the caller's env)" >&2
    exit 1
  fi
done
export MOCK_PUBLIC_DIR
E2E_LOG="${E2E_LOG:-$(dirname "$MOCK_PUBLIC_DIR")/e2e.jsonl}"

ensure_ort_web_linked

echo "==> e2e.sh: fetching and verifying the released model"
python -I "$SCRIPT_DIR/fetch-model.py" "$SCRIPT_DIR/released-model.json" "$MODEL_DIR"

echo "==> e2e.sh: building the engine"
(cd packages/engine && npm run build)

echo "==> e2e.sh: type-checking the mock site"
tsc -p ci/release/mock-site/tsconfig.json

echo "==> e2e.sh: laying out the mock site in $MOCK_PUBLIC_DIR"
node packages/engine/bin/komugi-assets.mjs assets "$MOCK_PUBLIC_DIR" --release-dir "$MODEL_DIR"
bash "$SCRIPT_DIR/mock-site.sh"

PORT_DIR="$(mktemp -d)"
PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  rm -f "$PORT_DIR"/*.port "$PORT_DIR"/*.url
  rmdir "$PORT_DIR" 2>/dev/null || true
}
trap cleanup EXIT

# start_server NAME [server args...]: start server.mjs in the background and
# print its URL once it has written its port file. Called with stdout
# redirected (not in a $(...) subshell), so PIDS keeps the server's pid.
start_server() {
  local name="$1"
  shift
  local port_file="$PORT_DIR/$name.port"
  node ci/release/mock-site/server.mjs --root "$MOCK_PUBLIC_DIR" --port-file "$port_file" "$@" >&2 &
  PIDS+=("$!")
  for _ in $(seq 1 100); do
    if [ -s "$port_file" ]; then
      echo "http://127.0.0.1:$(cat "$port_file")/"
      return 0
    fi
    sleep 0.1
  done
  echo "==> e2e.sh: the $name server wrote no port file within 10 s" >&2
  return 1
}

echo "==> e2e.sh: starting the mock site servers"
start_server isolated > "$PORT_DIR/isolated.url"
start_server plain --no-isolation > "$PORT_DIR/plain.url"
ISOLATED_URL="$(cat "$PORT_DIR/isolated.url")"
PLAIN_URL="$(cat "$PORT_DIR/plain.url")"
echo "==> e2e.sh: isolated $ISOLATED_URL, plain $PLAIN_URL"

echo "==> e2e.sh: playing (log: $E2E_LOG)"
python -I "$SCRIPT_DIR/e2e_driver.py" \
  --isolated-url "$ISOLATED_URL" \
  --plain-url "$PLAIN_URL" \
  --log "$E2E_LOG" \
  --levels "${E2E_LEVELS:-casual,focused}" \
  --games "${E2E_GAMES:-2}" \
  --ply-cap "${E2E_PLY_CAP:-160}" \
  --measure-overrun "${E2E_MEASURE_OVERRUN:-0}"

echo "==> e2e.sh: ok"
