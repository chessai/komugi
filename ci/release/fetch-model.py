#!/usr/bin/env python3
"""fetch-model.py -- download the released model CI tests against, and verify it.

Usage: fetch-model.py PIN OUT_DIR

PIN (ci/release/released-model.json) names one model release: its id, the
release's download URL (under this repository's GitHub releases, and only
redirects to https are followed), and the sha256 of each file CI uses: the model card,
models.json and the .onnx (never the .pt). Each download is checked against
its committed sha256 before it is written to OUT_DIR. The files are then
checked against each other: the card's ``assets.onnx`` and models.json's entry
must name that .onnx and its sha256, the id must end in the sha256's first 8
hex digits, and models.json must recommend the id for Advanced (the mock site
picks its model that way). A file already in OUT_DIR with the pinned sha256 is
not downloaded again.

Exits 0 when every check passes, 1 naming the file and both values otherwise.
Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.request
from http.client import HTTPMessage
from pathlib import Path
from typing import IO, Any, Final

_NAME: Final = re.compile(r"^[A-Za-z0-9._-]+$")
_SHA256: Final = re.compile(r"^[0-9a-f]{64}$")
_MAX_BYTES: Final = 64 * 1024 * 1024
_ATTEMPTS: Final = 3
#: Every pinned release is downloaded from this repository's GitHub releases.
_BASE_PREFIX: Final = "https://github.com/chessai/komugi/releases/download/"


class FetchError(Exception):
    """A download failed or a file did not match what the pin says."""


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_pin(path: Path) -> tuple[str, str, dict[str, str]]:
    pin: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    model_id, base_url, hashes = pin.get("id"), pin.get("baseUrl"), pin.get("sha256")
    if not isinstance(model_id, str) or not _NAME.match(model_id):
        raise FetchError(f"{path}: id {model_id!r} is not a plain name")
    if not isinstance(base_url, str) or not base_url.startswith(_BASE_PREFIX) or not base_url.endswith("/"):
        raise FetchError(f"{path}: baseUrl {base_url!r} must start with {_BASE_PREFIX} and end in /")
    if not isinstance(hashes, dict):
        raise FetchError(f"{path}: sha256 must map file names to hashes")
    expected = {f"{model_id}.card.json", f"{model_id}.onnx", "models.json"}
    if set(hashes) != expected:
        raise FetchError(f"{path}: sha256 must list exactly {sorted(expected)}, got {sorted(hashes)}")
    for name, digest in hashes.items():
        if not isinstance(digest, str) or not _SHA256.match(digest):
            raise FetchError(f"{path}: sha256[{name!r}] is not a lowercase sha256")
    return model_id, base_url, hashes


class HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to another https URL (GitHub sends a release
    download on to its object storage)."""

    def redirect_request(
        self, req: urllib.request.Request, fp: IO[bytes], code: int, msg: str, headers: HTTPMessage, newurl: str
    ) -> urllib.request.Request | None:
        if not newurl.startswith("https://"):
            raise FetchError(f"{req.full_url}: refusing a redirect to {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER: Final = urllib.request.build_opener(HttpsOnlyRedirectHandler)


def download(url: str) -> bytes:
    last: Exception | None = None
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            with _OPENER.open(url, timeout=60) as response:
                data: bytes = response.read(_MAX_BYTES + 1)
            if len(data) > _MAX_BYTES:
                raise FetchError(f"{url}: larger than {_MAX_BYTES} bytes")
            return data
        except FetchError:
            raise
        except OSError as exc:  # URLError, HTTPError, timeouts
            last = exc
            if attempt < _ATTEMPTS:
                time.sleep(5 * attempt)
    raise FetchError(f"{url}: download failed after {_ATTEMPTS} attempts: {last}")


def dig(value: Any, *keys: str) -> Any:
    """`value[k1][k2]...`, or None as soon as a level is not an object."""
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def fetch(pin_path: Path, out_dir: Path) -> str:
    model_id, base_url, hashes = load_pin(pin_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    contents: dict[str, bytes] = {}
    for name, want in sorted(hashes.items()):
        target = out_dir / name
        if target.is_file() and sha256_hex(target.read_bytes()) == want:
            print(f"fetch-model: {name} already present", file=sys.stderr)
            contents[name] = target.read_bytes()
            continue
        data = download(base_url + name)
        got = sha256_hex(data)
        if got != want:
            raise FetchError(f"{name}: {pin_path.name} pins sha256 {want}, the download hashes to {got}")
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(data)
        partial.replace(target)
        contents[name] = data
        print(f"fetch-model: {name} ok ({len(data)} bytes)", file=sys.stderr)

    onnx_name = f"{model_id}.onnx"
    card_name = f"{model_id}.card.json"
    onnx_sha = hashes[onnx_name]
    card = json.loads(contents[card_name])
    index = json.loads(contents["models.json"])
    checks = [
        ("card id", dig(card, "id"), model_id),
        ("card assets.onnx.path", dig(card, "assets", "onnx", "path"), onnx_name),
        ("card assets.onnx.sha256", dig(card, "assets", "onnx", "sha256"), onnx_sha),
        (f"models.json models[{model_id!r}].card", dig(index, "models", model_id, "card"), card_name),
        (f"models.json models[{model_id!r}].onnxSha256", dig(index, "models", model_id, "onnxSha256"), onnx_sha),
        ("models.json recommended.advanced", dig(index, "recommended", "advanced"), model_id),
        ("id suffix", model_id[-8:], onnx_sha[:8]),
    ]
    for what, got_value, want_value in checks:
        if got_value != want_value:
            raise FetchError(f"{what}: expected {want_value!r}, got {got_value!r}")
    return model_id


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: fetch-model.py PIN OUT_DIR", file=sys.stderr)
        return 2
    try:
        model_id = fetch(Path(argv[0]), Path(argv[1]))
    except FetchError as exc:
        print(f"fetch-model: refused: {exc}", file=sys.stderr)
        return 1
    print(f"fetch-model: ok {model_id}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
