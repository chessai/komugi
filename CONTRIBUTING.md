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
`testpaths = ["tests", "tools"]`. Two markers are registered:
`sandbox_unsafe`, for tests that cannot pass in a sandbox with
single-threaded BLAS and no room for spawned subprocesses or whole played
games, and `timing_sensitive`, for a test that compares the wall time of
two runs on the same machine. `bash ci/check.sh` deselects the first only
when `KOMUGI_GATE_SANDBOX=1` is set and the second only when
`KOMUGI_SKIP_TIMING=1` is set (CI sets it), and runs the full suite
otherwise. Run `bash ci/check.sh` before opening a PR — it also runs
`mypy --strict` and the stub-consistency check (`mypy.stubtest`) against
the compiled engine modules.

## TypeScript checks

From `packages/engine`, inside `nix develop .#ci`, which adds the TypeScript
compiler (and `KOM_TSC`) and onnxruntime-web to Node and npm. In `.#test`
there is no `tsc`: the four tests that type-check a fixture project skip,
and the build and `typecheck:strict` cannot run.

```sh
npm test                 # default suite against committed fixtures
npm run typecheck:strict # stricter, consumer-parity typecheck
npm run test:pack        # checks what actually ships in the published tarball
```

`npm test` skips the handful of suites backed by a real ONNX model, since
no model is committed to the package. One of its tests runs nearly the whole
suite again, without Python, and fails if that takes more than 600 s. On a
small or busy machine that is too short: set `KOM_NO_PYTHON_TIMEOUT_MS` to a
longer time in milliseconds, as in
`KOM_NO_PYTHON_TIMEOUT_MS=1800000 npm test` (30 minutes, what
`ci/release/engine.sh` sets by itself).

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every pull
request and every push to `main`. Each job is one command (e2e two) you can
run locally from the repository root:

| Job | Command |
| --- | --- |
| engine | `nix develop .#ci -c bash ci/release/engine.sh` (build, `npm test`, `test:pack`, strict typecheck, and `ci/release/verify-model-release.test.mjs`) |
| python | `KOMUGI_SKIP_TIMING=1 nix develop .#test -c bash ci/check.sh` (leaves out the `timing_sensitive` tests, which depend on wall time a small shared runner cannot hold steady) |
| engine-full | `MODEL_DIR=<dir> nix develop .#ci -c bash ci/release/engine-full.sh` |
| e2e | `MODEL_DIR=<dir> MOCK_PUBLIC_DIR=<dir> nix develop .#ci -c bash ci/release/e2e.sh`, then `MODEL_DIR=<dir> SMOKE_DIR=<new dir> nix develop .#ci -c bash ci/release/example-smoke.sh` |
| engine-node22 | `nix shell --inputs-from . nixpkgs-test#nodejs_22 nixpkgs-test#typescript -c bash ci/release/engine-node22.sh` (the default suite without the no-Python meta-test, and `komugi-assets` from the TypeScript sources, on Node 22) |

engine-full and e2e test the released model, the one named in
[`ci/release/released-model.json`](ci/release/released-model.json). They
download its card, `models.json` and `.onnx` into `MODEL_DIR` and check each
against the sha256 committed there, and the three against each other, before
using them (`ci/release/fetch-model.py`).

- engine-full runs the files and environment of `npm run test:full`: the
  default suite plus the cases that need a real model, against
  onnxruntime-web 1.31.1 in Node (`test/bench.test.ts`, whose speed floor
  depends on the machine, runs on its own after the rest). Its ONNX
  fixture (positions, their observations from the Python encoder, and the
  model's outputs from the `onnx` package's reference evaluator) is written
  for the released model by `ci/release/make-onnx-fixture.py`; the other
  fixture variables point at the samples committed under
  `packages/engine/test/fixtures/`.
- e2e serves a small site (`ci/release/mock-site/`) laid out with the
  package's own `komugi-assets` command, once with the cross-origin
  isolation headers and once without, and plays games against the model in
  headless Chromium at the `casual` and `focused` levels
  (`ci/release/e2e_driver.py`): every reply must be legal, return within
  the level's time cap plus a margin, and name its backend. It also checks
  that a forced worker crash is latched and recovered by `retry()`, and that
  a wrong model sha256 fails `init`. Then `ci/release/example-smoke.sh`
  type-checks the example page (`packages/engine/examples/vite`), bundles it
  with esbuild and opens it twice in headless Chromium: once with the mate
  check on, which must have tested positions and answered at each, and once
  with it off. It downloads nothing, so `MODEL_DIR` must already hold the
  model, and it removes `SMOKE_DIR` when it ends.

When a new model release becomes the recommended one, update
`released-model.json`: its `id`, the release's download URL, and the sha256
of the three files.

## Code style

Python is `mypy --strict` (see `[tool.mypy]` in `pyproject.toml`); new code
must type-check cleanly. A few modules carry per-module overrides for
verbatim-ported legacy code (`komugi.engine.*` and its test suites) — new
code does not get that exemption. TypeScript is checked with `tsc` in
strict mode (`npm run typecheck:strict`).

## Pull requests

- Security problems are reported privately, not in an issue or pull
  request: see [SECURITY.md](SECURITY.md).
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

## Making a model release

A model release is a GitHub release on `chessai/komugi` tagged
`model-<id>`, where `<id>` is `komugi-<campaign>-s<step>-<sha8>` and
`<sha8>` is the first 8 hex digits of the `.onnx`'s sha256. It holds
`<id>.onnx`, `<id>.card.json`, `models.json`, `<id>.pt` and `LICENSE`; the
README's "Model releases" section says what each one is and who reads it.

The network is trained, and the release files are built, on the
maintainer's machine, not in GitHub Actions. After the release is
published,
[`.github/workflows/attest-model-release.yml`](.github/workflows/attest-model-release.yml)
downloads it, verifies every file, and attests the verified files with
[artifact attestations](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations).
It is only ever started by hand.

Each release (commands for a clone of `chessai/komugi`, in `nix develop .#test`
after the Cython build):

1. Build the files from an EMA checkpoint:
   `python tools/release_model.py --ema-checkpoint <checkpoint> --campaign <campaign> --rules-profile <profile> --modes-trained <modes...> --out <release-dir>`
   writes `<id>.pt`, `<id>.onnx`, `<id>.card.json` and `models.json`. Set
   `recommended` in `models.json` to the formats the model is recommended
   for (for example `{"advanced": "<id>"}`), and keep this model as the
   only entry in `models`: `komugi-assets --release-dir` refuses an index
   that lists several models unless it is given `--model`. Then check the
   card against the `.onnx`:
   `python ci/release/verify-release.py <release-dir>/<id>.card.json <release-dir>/<id>.onnx`.
   [`ci/release/build-release.sh`](ci/release/build-release.sh) runs these
   steps, and more checks, from a staged candidate.
2. Note the card's sha256, `sha256sum <release-dir>/<id>.card.json`. The
   card records the sha256 of the `.onnx` and the `.pt`, so giving this one
   value to the workflow ties the released card, `.onnx` and `.pt` to your
   local build.
3. Create the release with the four files and the committed
   [`ci/release/model-release/LICENSE`](ci/release/model-release/LICENSE)
   (asset names are file basenames, so it is uploaded as `LICENSE`):
   ```sh
   gh release create model-<id> --repo chessai/komugi --target <commit on main> \
     --title <id> --notes-file <notes.md> \
     <release-dir>/<id>.pt <release-dir>/<id>.onnx <release-dir>/<id>.card.json \
     <release-dir>/models.json ci/release/model-release/LICENSE
   ```
4. Verify from CI. This downloads and checks the release and changes
   nothing:
   `gh workflow run attest-model-release.yml --repo chessai/komugi --ref main -f tag=model-<id> -f card_sha256=<sha256>`
5. Attest. This repeats the checks, uploads the committed LICENSE if the
   release has none, and attests every file:
   `gh workflow run attest-model-release.yml --repo chessai/komugi --ref main -f tag=model-<id> -f card_sha256=<sha256> -f attest=true`
   Attestations are only made from `main`, and an attest run without
   `card_sha256` fails. Check that the sha256s in the run's summary are the
   ones from your local build.
6. Confirm with `gh attestation verify` on each file, as below.

The workflow refuses the release unless:

- it holds `models.json`, `<id>.card.json` and `<id>.onnx`, optionally
  `<id>.pt` and `LICENSE`, and nothing else, and each downloaded file
  hashes to the sha256 digest GitHub recorded for that asset;
- the card and `models.json` resolve through the engine's model registry
  (`packages/engine/src/model_registry.ts`), which checks the card's fields
  and license, binds the id, the card and the index entry together, and
  checks that the engine accepts the model's compatibility key; and
  `models.json` lists this model only;
- the `.onnx`, and the `.pt` when present, hash to the sha256 and size in
  the card, and the `.onnx`'s `komugi.plane_map_version` metadata equals
  the card's `planeMapVersion`;
- the `.pt` passes both layers of
  [`tools/check_release_pt.py`](tools/check_release_pt.py). The zip layer
  reads it with Python's zipfile and refuses the zip layouts known to make
  zip readers disagree (and any read error). The torch layer reads it with
  torch's own zip reader, the one `torch.load` uses: its members must be
  zipfile's, name for name and byte for byte, and `torch.load` with
  `weights_only=True` must succeed. In both layers the pickle in `data.pkl`
  may name nothing beyond tensors and plain data. This is defence in depth:
  what protects users is loading the `.pt` with
  `torch.load(path, weights_only=True)`, the default since torch 2.6;
- a `LICENSE` asset, if present, is byte-identical to
  `ci/release/model-release/LICENSE`;
- the card hashes to `card_sha256`. It may be left out of a verify-only
  run; an attest run without it fails, since otherwise only the 32-bit
  sha8 in the tag would tie the attested files to your local build.

The verification also runs locally, against any published release:

```sh
TAG=model-<id> WORK_DIR=<new directory> CARD_SHA256=<sha256> \
  nix develop .#test -c nix shell --inputs-from . nixpkgs-test#gh \
  -c bash ci/release/verify-model-release.sh
```

Its tests: `node --test ci/release/verify-model-release.test.mjs` and
`python -m pytest tools/test_check_release_pt.py`.

What an attestation proves: that this repository's workflow, on `main`,
in the run the attestation names, downloaded exactly these bytes from the
release, verified them as above, and signed a statement naming their
sha256. It is a "build provenance" statement by format, but for these files
the workflow is the verifier, not the builder: it does not prove that the
workflow trained the network or built the files, and it says nothing about
the training. What ties the files to their training is the card's
`sourceCheckpoint` (name and sha256 of the checkpoint they were built
from), which only the maintainer can check.

If the repository has [immutable
releases](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases)
enabled, a published release can no longer gain assets, so the LICENSE
must be included when the release is created (step 3); an attest run fails
rather than attest an immutable release that lacks one. GitHub also signs
its own attestation of an immutable release's tag and asset digests,
checked with `gh release verify` and `gh release verify-asset`; that one
says the files are the release's, not that they passed the checks above.

### Verifying a model release

With `gh` logged in:

```sh
gh release download model-<id> --repo chessai/komugi --dir <dir>
for f in <dir>/*; do
  gh attestation verify "$f" --repo chessai/komugi \
    --signer-workflow chessai/komugi/.github/workflows/attest-model-release.yml \
    --source-ref refs/heads/main
done
```

Each file passes if GitHub holds an attestation for its sha256 signed by
that workflow running on `main` of `chessai/komugi`. The engine itself
checks the `.onnx` against the sha256 in the card when it loads the model.
A released file that fails these checks or does not match its card, or a way
to get such a file past the release verification, is a security report:
send it privately as [SECURITY.md](SECURITY.md) describes, not as an issue.
