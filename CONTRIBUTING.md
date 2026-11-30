# Contributing to Komugi

## Setup

```sh
nix develop .#test
python src/komugi/build_ext.py build_ext --inplace
```

`nix develop .#test` provides Python, Cython, mypy, pytest, and Node/npm.
The build step compiles the Cython extensions in place; rebuild it after
pulling changes to `src/komugi/engine/`.

## Python tests

```sh
python -m pytest
```

[`pyproject.toml`](pyproject.toml)'s `[tool.pytest.ini_options]` sets
`testpaths = ["tests", "tools"]`. One marker is registered,
`sandbox_unsafe`, for tests that cannot pass in a sandbox with no CUDA,
single-threaded BLAS, and no room for the training bridge's subprocesses;
`bash ci/check.sh` deselects it only when `KOMUGI_GATE_SANDBOX=1` is set, and
runs the full suite otherwise. Run `bash ci/check.sh` before opening a PR —
it also runs `mypy --strict` and the stub-consistency check
(`mypy.stubtest`) against the compiled engine modules.

## TypeScript checks

From `packages/engine`:

```sh
npm test                 # default suite against committed fixtures
npm run typecheck:strict # stricter, consumer-parity typecheck
npm run test:pack        # checks what actually ships in the published tarball
```

`npm test` skips the handful of suites backed by a real ONNX model, since
no model is committed to the package.

## Code style

Python is `mypy --strict` (see `[tool.mypy]` in `pyproject.toml`); new code
must type-check cleanly. A few modules carry per-module overrides for
verbatim-ported legacy code (`komugi.engine.*` and its test suites) — new
code does not get that exemption. TypeScript is checked with `tsc` in
strict mode (`npm run typecheck:strict`).

## Pull requests

- Any behaviour change needs a test. Bug fixes should add a test that fails
  without the fix.
- Several suites compare output against recorded fixtures checked into the
  repository — for example `packages/engine/test/fixtures/` and the
  `tests/**/goldens` directories (`tests/engine/goldens/`,
  `tests/encoding/goldens/`, and similar). Keep these green; a PR that
  changes behaviour covered by a fixture should update the fixture in the
  same PR, with an explanation of why the old one no longer applies.
- Regenerating some fixtures needs tooling that is not part of this
  repository. If you need a fixture changed and cannot regenerate it
  yourself, open an issue describing what should change and why.

## Releasing @komugi-ai/engine

Releases go to npm from GitHub Actions with
[provenance](https://docs.npmjs.com/generating-provenance-statements/), so each
version on npm links back to the commit and workflow run that built it. The
workflow is [`.github/workflows/publish-engine.yml`](.github/workflows/publish-engine.yml)
and runs [`ci/release/publish-engine.sh`](ci/release/publish-engine.sh). It is
only ever started by hand, it authenticates with npm
[trusted publishing](https://docs.npmjs.com/trusted-publishers/) (no npm token
is stored anywhere), and it only *stages* the release: nothing is public until
a maintainer approves the staged version on npmjs.com with 2FA.

One-time setup:

- GitHub, repository settings -> Environments: create `npm`, and under
  "Deployment branches and tags" allow only tags matching `engine-v*`. Only
  the workflow's stage job uses this environment, and it is the only job that
  can obtain an npm token.
- GitHub, repository settings -> Rules -> Rulesets: a tag ruleset for
  `engine-v*` that lets only the maintainer create, update or delete those
  tags.
- npmjs.com, package settings -> Trusted publishing -> GitHub Actions: owner
  `chessai`, repository `komugi`, workflow `publish-engine.yml`,
  environment `npm`. Staged publishing is always allowed; direct publishing
  is not needed. A new trusted-publisher configuration expires unless a
  publish through it succeeds within 2 days, so add it right before the first
  release and approve that release within the same 2 days.
- npmjs.com, package settings -> Publishing access: "Require two-factor
  authentication and disallow tokens". Trusted publishing keeps working.

Each release (commands for a clone of `chessai/komugi`):

1. Bump `packages/engine/package.json`, add a `packages/engine/CHANGELOG.md`
   entry, and merge to `main`. The workflow must be on `main` to be started.
2. Run the maintainer's local release dry run and note the tarball integrity
   (`sha512-...`) and sha1 shasum it prints. These, not anything CI prints,
   are what the release is checked against.
3. Check from CI (builds, tests, packs and compares; nothing goes to npm):
   `gh workflow run publish-engine.yml --repo chessai/komugi --ref main -f integrity=sha512-...`
4. Tag the release commit on `main` and push the tag:
   `git tag engine-v<version> <commit> && git push origin engine-v<version>`
5. Stage the release from the tag:
   `gh workflow run publish-engine.yml --repo chessai/komugi --ref engine-v<version> -f integrity=sha512-... -f stage=true`
6. On npmjs.com, Staged Packages: check that the staged version's SHASUM is
   the shasum from step 2, then approve with 2FA. (The stage job's summary
   comes from the same run that staged the tarball, so it is no independent
   check.)
7. Confirm: `npm view @komugi-ai/engine@<version> dist.integrity` prints the
   integrity from step 2, and the version page on npmjs.com shows provenance
   (`npm view @komugi-ai/engine@<version> dist.attestations` is not empty).

The build job makes the tarball itself and stops if its integrity differs
from the one given, so npm receives exactly the tarball that was checked
locally.
