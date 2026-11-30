#!/usr/bin/env bash
# Release steps for @komugi-ai/engine. .github/workflows/publish-engine.yml runs them from the repository root.
#
#   build  inside `nix develop .#ci`: build and test (ci/release/engine.sh), pack, require the tarball's integrity to
#          equal EXPECTED_INTEGRITY, copy it to TARBALL_DIR, and run `npm publish --dry-run` on it.
#   stage  GitHub Actions only, on refs/tags/engine-v<version>: re-check the tarball in TARBALL_DIR, then
#          `npm stage publish --provenance` with the job's OIDC token (npm trusted publishing; no stored token).
#          The version stays private until a maintainer approves it on npmjs.com with 2FA.
#
# Local check:
#   EXPECTED_INTEGRITY=sha512-... TARBALL_DIR=$(mktemp -d) nix develop .#ci -c bash ci/release/publish-engine.sh build
set -euo pipefail

die() { echo "publish-engine: $*" >&2; exit 1; }

MODE="${1:-}"
case "$MODE" in build | stage) ;; *) die "usage: publish-engine.sh build|stage" ;; esac
: "${EXPECTED_INTEGRITY:?set EXPECTED_INTEGRITY to the tarball integrity from the local release dry run}"
: "${TARBALL_DIR:?set TARBALL_DIR to the directory that holds (stage) or receives (build) the tarball}"
[[ "$EXPECTED_INTEGRITY" =~ ^sha512-[A-Za-z0-9+/]{86}==$ ]] || die "EXPECTED_INTEGRITY is not a sha512-... integrity string"

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
NAME=$(node -p "require('./packages/engine/package.json').name")
VERSION=$(node -p "require('./packages/engine/package.json').version")
TAG="engine-v$VERSION"
COMMIT=$(git rev-parse HEAD)
echo "==> $MODE $NAME@$VERSION  ref=${GITHUB_REF:-<local>}  commit=$COMMIT"

# check_tarball <tgz>: print its size, sha1 shasum and integrity; die unless the integrity is EXPECTED_INTEGRITY
# and the tarball's own package.json is NAME@VERSION.
check_tarball() {
  local facts
  facts=$(node -e "
    const c = require('crypto'), f = require('fs'), b = f.readFileSync(process.argv[1]);
    const pkg = JSON.parse(require('child_process').execFileSync('tar', ['-xzOf', process.argv[1], 'package/package.json']));
    console.log([b.length, c.createHash('sha1').update(b).digest('hex'),
      'sha512-' + c.createHash('sha512').update(b).digest('base64'), pkg.name + '@' + pkg.version].join(' '));
  " "$1")
  read -r SIZE SHASUM ACTUAL IDENT <<< "$facts"
  echo "    $(basename "$1"): $IDENT, $SIZE bytes, shasum $SHASUM"
  echo "    integrity $ACTUAL"
  echo "    expected  $EXPECTED_INTEGRITY"
  [ "$IDENT" = "$NAME@$VERSION" ] || die "the tarball is $IDENT, expected $NAME@$VERSION"
  [ "$ACTUAL" = "$EXPECTED_INTEGRITY" ] || die "this tarball differs from the locally checked one; nothing was sent to npm"
}

published=$(npm view "$NAME@$VERSION" version 2> /dev/null || true)
[ -z "$published" ] || die "$NAME@$VERSION is already on npm"

if [ "$MODE" = build ]; then
  echo "==> build and test (ci/release/engine.sh)"
  bash ci/release/engine.sh
  echo "==> pack"
  OUT=$(mktemp -d)
  trap 'rm -rf "$OUT"' EXIT
  (cd packages/engine && npm pack --json --pack-destination "$OUT") > "$OUT/pack.json"
  FILE=$(node -p "JSON.parse(require('fs').readFileSync(process.argv[1], 'utf8'))[0].filename" "$OUT/pack.json")
  check_tarball "$OUT/$FILE"
  mkdir -p "$TARBALL_DIR"
  cp "$OUT/$FILE" "$TARBALL_DIR/"
  echo "==> npm publish --dry-run"
  npm publish "$TARBALL_DIR/$FILE" --dry-run --access public
  echo "==> build complete: $TARBALL_DIR/$FILE matches the expected integrity; nothing was sent to npm"
  exit 0
fi

[ "${GITHUB_ACTIONS:-}" = true ] || die "stage runs only in GitHub Actions (trusted publishing needs its OIDC token)"
[ "${GITHUB_REF:-}" = "refs/tags/$TAG" ] || die "stage must run on refs/tags/$TAG, not ${GITHUB_REF:-<unset>}"
shopt -s nullglob
tarballs=("$TARBALL_DIR"/*.tgz)
shopt -u nullglob
[ "${#tarballs[@]}" = 1 ] || die "expected exactly one tarball in $TARBALL_DIR, found ${#tarballs[@]}"
check_tarball "${tarballs[0]}"
echo "==> npm stage publish --provenance"
npm stage publish "${tarballs[0]}" --provenance --access public
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  cat >> "$GITHUB_STEP_SUMMARY" << SUMMARY
### $NAME@$VERSION staged on npm (not public yet)

- commit \`$COMMIT\` ($TAG)
- shasum \`$SHASUM\`
- integrity \`$ACTUAL\`

Approve it on npmjs.com (Staged Packages) with 2FA after checking the version and shasum above.
SUMMARY
fi
echo "==> staged $NAME@$VERSION with provenance; approve it on npmjs.com (Staged Packages) with 2FA"
