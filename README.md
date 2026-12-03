# Komugi (コムギ)

Komugi is an AlphaZero-style engine for Gungi, the board game from *Hunter ×
Hunter* (the name comes from a character in that story who plays it). The
rules engine follows [gungi.js](https://github.com/jwyce/gungi.js).

The project has two parts:

- **Training and search**, in Python, under [`src/komugi`](src/komugi):
  the board/move representation, the MCTS-based search, the self-play and
  training pipeline, and the ONNX export used to produce a release.
- **The client engine**, [`@komugi-ai/engine`](packages/engine), a
  TypeScript package that runs a trained network in the browser — board/move
  rules, search, and ONNX Runtime Web evaluation inside a dedicated worker.
  See [`packages/engine/README.md`](packages/engine/README.md) for its API
  and [`packages/engine/docs/integration.md`](packages/engine/docs/integration.md)
  for hosting a release (headers, bundler setup, a checklist).

## Development setup

```sh
nix develop .#test
python src/komugi/build_ext.py build_ext --inplace
python -m pytest
bash ci/check.sh
```

`nix develop .#test` provides Python, the Cython toolchain, and Node/npm.
`ci/check.sh` runs the full baseline: the Cython build, `mypy --strict`,
`pytest`, and a stub-consistency check (`mypy.stubtest`) against the
compiled engine modules.

The TypeScript package has its own checks, run from `packages/engine` inside
`nix develop .#ci`, which adds the TypeScript compiler and onnxruntime-web
(scripts defined in [`packages/engine/package.json`](packages/engine/package.json)):

```sh
npm test               # default suite against committed fixtures
npm run typecheck:strict
npm run test:pack      # checks what actually ships in the published tarball
```

## Layout

| Path | Contents |
| --- | --- |
| `src/komugi/` | Python training and search engine |
| `packages/engine/` | TypeScript client engine (`@komugi-ai/engine`) |
| `tests/` | Python test suite |
| `schemas/` | JSON Schemas for model releases (`model-card`, `models-index`) |
| `stubs/` | Hand-written type stubs for the compiled Cython modules |
| `scripts/analysis/` | Offline analysis tooling over recorded games |
| `scripts/goldens/` | Generators for committed test fixtures |
| `scripts/oracle/` | Regenerates the golden corpus under `tests/engine/goldens/` against gungi.js |
| `tools/release_model.py`, `tools/schema_check.py` | Turn a checkpoint into a model release, and validate its schemas |
| `tools/check_release_pt.py` | Check that a release's `.pt` pickle holds only tensors and plain data |
| `ci/release/`, `ci/check.sh` | Release packaging and the CI baseline above |

## Model releases

Trained networks are published as
[GitHub releases](https://github.com/chessai/komugi/releases) tagged
`model-<id>`, for example `model-komugi-c6-s716400-f5c5d1a7`. Each holds:

| File | Contents | Read by |
| --- | --- | --- |
| `<id>.onnx` | The network, exported to ONNX | `@komugi-ai/engine` |
| `<id>.card.json` | The model card: compatibility key, sha256 and size of the `.onnx` and `.pt`, license ([schema](schemas/model-card.schema.json)) | `@komugi-ai/engine`, `komugi-assets` |
| `models.json` | The index: the release's one model and the format it is recommended for ([schema](schemas/models-index.schema.json)) | `@komugi-ai/engine`, `komugi-assets` |
| `<id>.pt` | The same weights as a PyTorch file | Python code only |
| `LICENSE` | The license of the release's files: MIT | People |

A host serving the engine needs only the first three files to run it (the
command below also fetches the LICENSE):
`npx @komugi-ai/engine assets <public-dir> --release-dir <dir>` copies the
card, the `.onnx` and `models.json` and never reads the `.pt`, so the `.pt`
never reaches a browser.

```sh
gh release download model-<id> --repo chessai/komugi \
  --pattern '*.onnx' --pattern '*.card.json' --pattern models.json --pattern LICENSE
```

The `.pt` is a `torch.save` archive whose `data.pkl` member is a Python
pickle, and unpickling can run code. It is there because the `.onnx` is an
export: the `.pt` holds the weights in the form this repository's Python
code loads, for analysing, fine-tuning or re-exporting the network.
`load_release_weights` in [`tools/release_model.py`](tools/release_model.py)
reads it with `torch.load(path, weights_only=True)` and checks its metadata,
and `build_net` turns the result into a `KomugiNet`. It is not a training
checkpoint (it has no optimiser state), so training does not resume from it.

Load the `.pt` with `torch.load(path, weights_only=True)`, the default since
torch 2.6 (and use a current torch): that, not the release check, is what
stops a tampered file from running code. Before a release is attested,
[`tools/check_release_pt.py`](tools/check_release_pt.py) also checks the
file, as defence in depth rather than a guarantee, in two layers. The zip
layer reads it with Python's zipfile and refuses the zip layouts known to
make zip readers disagree. The torch layer reads it with torch's own zip
reader, the one `torch.load` uses, requires the same members and bytes as
zipfile, and requires `torch.load(path, weights_only=True)` to succeed. In
both, the pickle may name nothing but `OrderedDict`, torch's tensor rebuild
function and its float32 and int64 storage types.

A workflow in this repository verifies each release's files and attests
them. [CONTRIBUTING.md](CONTRIBUTING.md#verifying-a-model-release) shows how
to check a downloaded file with `gh attestation verify`, and
[what an attestation does and does not prove](CONTRIBUTING.md#making-a-model-release).
Report a released file that does not match its card, or a way past the
release verification, privately ([SECURITY.md](./SECURITY.md)).

## Comparing against an earlier engine

`komugi.eval.v1runner` can compare the current engine against an earlier one
that is not included in this repository. It reads that engine's location
from the `KOMUGI_V1_REFERENCE_ROOT` environment variable; without it (or
against a tree that does not look like that engine), it reports a specific
reason it cannot run rather than failing silently.

## Security

Report vulnerabilities privately, as described in [SECURITY.md](./SECURITY.md),
not in a public issue.

## License

MIT — see [LICENSE](./LICENSE). See [NOTICE](./NOTICE) for the MIT notices
of alphazero-general and gungi.js, which parts of Komugi derive from.
