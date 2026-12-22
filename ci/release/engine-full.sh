#!/usr/bin/env bash
# komugi release CI: the engine package's full regression suite
# (`npm run test:full`) against the released model. Run from the repo root:
#   MODEL_DIR=... nix develop .#ci -c bash ci/release/engine-full.sh
#
# test:full sets KOM_FULL_REGRESSION=1, under which nothing skips and every
# fixture variable must be set:
# - KOM_MODEL: the released .onnx named by ci/release/released-model.json,
#   fetched into MODEL_DIR and checked against the committed sha256s by
#   fetch-model.py; verify-release.py then checks its card's planeMapVersion
#   against the model's own metadata.
# - KOM_ONNX_FIXTURE: positions and that model's outputs for them, written
#   here by make-onnx-fixture.py (the onnx package's reference evaluator, so
#   onnxruntime-web is compared against an independent implementation).
# - KOM_FIXTURE, KOM_MOVES, KOM_SEARCH, KOM_PAIRWISE, KOM_RULES: the golden
#   samples committed under packages/engine/test/fixtures/, the same data the
#   default suite reads (the generators of larger fixtures are not part of
#   this repository).
#
# It runs test:full's files with test:full's environment in two passes:
# every file but test/bench.test.ts in parallel, then bench.test.ts on its
# own, so the bench's transitions-per-second floor measures the machine and
# not the other test files running beside it (on a busy 4-core runner it
# would otherwise fail for that reason alone).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ci/release/lib.sh
source "$SCRIPT_DIR/lib.sh"

for var in MODEL_DIR KOM_ORT_WEB_DIR ORTWEB_DIR KOM_TSC; do
  if [ -z "${!var:-}" ]; then
    echo "==> engine-full.sh: $var is unset (expected from the caller's env or \`nix develop .#ci\`)" >&2
    exit 1
  fi
done

ensure_ext
ensure_ort_web_linked

echo "==> engine-full.sh: fetching and verifying the released model"
python -I "$SCRIPT_DIR/fetch-model.py" "$SCRIPT_DIR/released-model.json" "$MODEL_DIR"
RELEASE_ID="$(jq -r .id "$SCRIPT_DIR/released-model.json")"
CARD="$MODEL_DIR/$RELEASE_ID.card.json"
ONNX="$MODEL_DIR/$RELEASE_ID.onnx"
python "$SCRIPT_DIR/verify-release.py" "$CARD" "$ONNX"

echo "==> engine-full.sh: writing the ONNX fixture for $RELEASE_ID"
python "$SCRIPT_DIR/make-onnx-fixture.py" "$CARD" "$ONNX" "$MODEL_DIR/onnx-fixture.json"

cd packages/engine
FIXTURES="$PWD/test/fixtures"
export KOM_MODEL="$ONNX"
export KOM_ONNX_FIXTURE="$MODEL_DIR/onnx-fixture.json"
export KOM_FIXTURE="$FIXTURES/parity.jsonl.gz"
export KOM_MOVES="$FIXTURES/move_records.jsonl.gz"
export KOM_SEARCH="$FIXTURES/search.json.gz"
export KOM_PAIRWISE="$FIXTURES/pairwise.json.gz"
export KOM_RULES="$FIXTURES/rules_cases.json.gz"

export KOM_FULL_REGRESSION=1
export KOM_NO_PYTHON_TIMEOUT_MS="${KOM_NO_PYTHON_TIMEOUT_MS:-1800000}"
files=()
for file in test/*.test.ts; do
  [ "$file" = test/bench.test.ts ] || files+=("$file")
done
echo "==> engine-full.sh: test:full, every file but test/bench.test.ts"
node --test "${files[@]}"
echo "==> engine-full.sh: test:full, test/bench.test.ts on its own"
node --test test/bench.test.ts
