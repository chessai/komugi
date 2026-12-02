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
- The published model assets: the `.onnx` model, its `.card.json` and
  `models.json` on GitHub Releases. For example, an asset that does not
  match the hashes its card and the release state.

Out of scope: the Python training and search code in this repository, which
is not published as a package (report problems with it as ordinary issues);
vulnerabilities in `onnxruntime-web` or other dependencies themselves (report
them upstream, unless the problem is how this package uses them); and sites
that embed the engine (report those to the site).
