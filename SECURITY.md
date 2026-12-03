# Security policy

## Reporting a vulnerability

Please report security issues privately, through GitHub's private
vulnerability reporting: open the repository's **Security** tab and choose
**Report a vulnerability**
(<https://github.com/chessai/komugi/security/advisories/new>). Do not open a
public issue or pull request for it.

Include the affected version (npm version or model id), what an attacker can
do, and the steps or a minimal page that shows it. The report stays private
between you and the maintainer until a fix is released; the advisory is then
published, with credit if you want it.

## Supported versions

| Component | Supported |
| --- | --- |
| `@komugi-ai/engine` on npm | the latest published version; fixes ship as a new patch release |
| Model releases (GitHub Releases, `model-*` tags) | every published release; a fix ships as a new release |

## Scope

In scope:

- The `@komugi-ai/engine` npm package: the code under `dist/` that runs in a
  page or its worker, and the `komugi-assets` command. For example, a way
  around the model's SHA-256 check, input (a FEN, a history, a message to
  the worker, a model card) that runs code, escapes the worker or exhausts
  memory, or a `komugi-assets` run that writes outside the target
  directory.
- The published model assets on GitHub Releases: the `.onnx` model, its
  `.card.json`, `models.json`, the `<id>.pt` PyTorch weights (a pickle; see
  the README's "Model releases") and the `LICENSE`. For example, an asset
  that does not match the hashes its card and the release state, or a `.pt`
  whose pickle names anything beyond tensors and plain data.
- The release verification: `tools/check_release_pt.py`,
  `ci/release/verify-model-release.sh` and `verify-model-release.mjs`, and
  the `attest-model-release` workflow. For example, a way to get a file
  past them, and attested, that does not match its card, or a `.pt` that
  passes `check_release_pt.py` yet runs code when loaded. A way past
  `torch.load(..., weights_only=True)` itself belongs with PyTorch: report
  it upstream, and tell us privately too if a published `.pt` is affected.

Out of scope: the rest of the Python training and search code in this
repository, which is not published as a package (report problems with it as
ordinary issues); vulnerabilities in `onnxruntime-web` or other dependencies
themselves (report them upstream, unless the problem is how this package uses
them); and sites that embed the engine (report those to the site).
