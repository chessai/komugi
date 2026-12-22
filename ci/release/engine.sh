#!/usr/bin/env bash
# komugi release CI: build and gate the TS engine package under `.#ci`
# (KOM-1221 section 9, unit 1b). Run as:
#   nix develop .#ci -c bash ci/release/engine.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ci/release/lib.sh
source "$SCRIPT_DIR/lib.sh"

for var in KOM_ORT_WEB_DIR ORTWEB_DIR KOM_TSC; do
  if [ -z "${!var:-}" ]; then
    echo "==> engine.sh: $var is unset (expected from \`nix develop .#ci\`)" >&2
    exit 1
  fi
done

ensure_ort_web_linked

# The model-release verifier's own tests (it decides what gets attested); no
# other job runs them.
node --test ci/release/verify-model-release.test.mjs

cd packages/engine
tsc -p tsconfig.json
npm run build
# The no-Python meta-test runs the suite again, nested, under this limit:
# 30 minutes, for a 4-vCPU runner (its own default, 600 s, fits a workstation).
export KOM_NO_PYTHON_TIMEOUT_MS="${KOM_NO_PYTHON_TIMEOUT_MS:-1800000}"
npm test
npm run test:pack
npm run typecheck:strict
