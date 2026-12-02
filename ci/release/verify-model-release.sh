#!/usr/bin/env bash
# Download one model release and verify its assets: the verify job of
# .github/workflows/attest-model-release.yml, and the same check run locally.
# From the repo root:
#   TAG=model-<id> WORK_DIR=<dir> [CARD_SHA256=<sha256>] [ATTEST=true] \
#     nix develop .#test -c nix shell --inputs-from . nixpkgs-test#gh \
#     -c bash ci/release/verify-model-release.sh
# (.#test supplies node and a python with torch, which the .pt check needs.)
# Downloads into $WORK_DIR/assets (which must not exist yet), then writes
# $WORK_DIR/release.json (the release as the GitHub API returns it),
# $WORK_DIR/summary.json and $WORK_DIR/checksums.txt (sha256sum format: every
# verified asset, plus the committed LICENSE when the release has none).
# REPO defaults to $GITHUB_REPOSITORY, else chessai/komugi. ATTEST=true (an
# attest run) requires CARD_SHA256: without it nothing ties the release to the
# local build but the 32-bit sha8 in the tag.
set -euo pipefail

: "${TAG:?}"
: "${WORK_DIR:?}"
REPO="${REPO:-${GITHUB_REPOSITORY:-chessai/komugi}}"
CARD_SHA256="${CARD_SHA256:-}"
LICENSE_FILE=ci/release/model-release/LICENSE

if [[ ! "$TAG" =~ ^model-komugi-[a-z0-9]+-s[0-9]+-[0-9a-f]{8}$ ]]; then
  echo "==> verify-model-release: tag $(printf '%q' "$TAG") is not model-komugi-<campaign>-s<step>-<sha8>" >&2
  exit 1
fi
if [ -n "$CARD_SHA256" ] && [[ ! "$CARD_SHA256" =~ ^[0-9a-f]{64}$ ]]; then
  echo "==> verify-model-release: CARD_SHA256 is not 64 lowercase hex digits" >&2
  exit 1
fi
if [ "${ATTEST:-false}" = true ] && [ -z "$CARD_SHA256" ]; then
  echo "==> verify-model-release: an attest run needs CARD_SHA256, the card's sha256 from the local release build" >&2
  exit 1
fi

mkdir -p "$WORK_DIR"
mkdir "$WORK_DIR/assets"

echo "==> verify-model-release: downloading $TAG from $REPO"
gh api "repos/$REPO/releases/tags/$TAG" > "$WORK_DIR/release.json"
gh release download "$TAG" --repo "$REPO" --dir "$WORK_DIR/assets"

args=(
  --tag "$TAG"
  --release-json "$WORK_DIR/release.json"
  --assets "$WORK_DIR/assets"
  --license "$LICENSE_FILE"
  --checksums "$WORK_DIR/checksums.txt"
)
if [ -n "$CARD_SHA256" ]; then
  args+=(--card-sha256 "$CARD_SHA256")
fi
node ci/release/verify-model-release.mjs "${args[@]}" > "$WORK_DIR/summary.json"

# The .pt is a pickle: check it, as zipfile and as torch's own reader read it,
# for nothing beyond tensors and plain data.
pt="$WORK_DIR/assets/${TAG#model-}.pt"
if [ -f "$pt" ]; then
  python3 -I tools/check_release_pt.py "$pt"
fi

echo "==> verify-model-release: ok, verified sha256s:"
cat "$WORK_DIR/checksums.txt"
