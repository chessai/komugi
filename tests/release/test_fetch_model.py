"""``ci/release/fetch-model.py``: where CI may download the released model from.

The script is loaded by path (``ci/`` is not a package and is outside
``[tool.mypy] files``); what the loader returns is ``Any``, so every value read
from it is bound to an annotated local. No network: the pin is checked as
parsed, and the redirect handler is called directly.
"""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import sys
import urllib.request
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import pytest

#: ``<repo>/ci/release`` -- this file is ``<repo>/tests/release/...``.
RELEASE_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "ci" / "release"
SCRIPT_NAME: Final[str] = "fetch_model_under_test"
MODEL_ID: Final[str] = "komugi-c6-s716400-f5c5d1a7"


def _load() -> ModuleType:
    if SCRIPT_NAME in sys.modules:
        return sys.modules[SCRIPT_NAME]
    spec = importlib.util.spec_from_file_location(SCRIPT_NAME, RELEASE_DIR / "fetch-model.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[SCRIPT_NAME] = module
    spec.loader.exec_module(module)
    return module


def _pin(tmp_path: Path, base_url: str) -> Path:
    pin = json.loads((RELEASE_DIR / "released-model.json").read_text(encoding="utf-8"))
    pin["baseUrl"] = base_url
    path = tmp_path / "pin.json"
    path.write_text(json.dumps(pin), encoding="utf-8")
    return path


def test_the_committed_pin_is_accepted() -> None:
    fetch_model = _load()
    loaded: tuple[str, str, dict[str, str]] = fetch_model.load_pin(RELEASE_DIR / "released-model.json")
    assert loaded[0] == loaded[1].rstrip("/").rsplit("/", 1)[1].removeprefix("model-")


@pytest.mark.parametrize(
    "base_url",
    [
        f"http://github.com/chessai/komugi/releases/download/model-{MODEL_ID}/",
        f"https://example.com/chessai/komugi/releases/download/model-{MODEL_ID}/",
        f"https://github.com/someone/komugi/releases/download/model-{MODEL_ID}/",
        f"https://github.com/chessai/komugi/raw/main/model-{MODEL_ID}/",
    ],
)
def test_a_base_url_outside_this_repositorys_releases_is_refused(tmp_path: Path, base_url: str) -> None:
    fetch_model = _load()
    error: Any = fetch_model.FetchError
    with pytest.raises(error, match="baseUrl"):
        fetch_model.load_pin(_pin(tmp_path, base_url))


def _redirect(newurl: str) -> object:
    fetch_model = _load()
    handler: urllib.request.HTTPRedirectHandler = fetch_model.HttpsOnlyRedirectHandler()
    request = urllib.request.Request(
        f"https://github.com/chessai/komugi/releases/download/model-{MODEL_ID}/models.json"
    )
    return handler.redirect_request(request, io.BytesIO(), 302, "Found", http.client.HTTPMessage(), newurl)


def test_a_redirect_to_plain_http_is_refused() -> None:
    fetch_model = _load()
    error: Any = fetch_model.FetchError
    with pytest.raises(error, match="redirect"):
        _redirect("http://objects.githubusercontent.com/models.json")


def test_a_redirect_to_https_is_followed() -> None:
    followed = _redirect("https://objects.githubusercontent.com/models.json")
    assert isinstance(followed, urllib.request.Request)
    assert followed.full_url == "https://objects.githubusercontent.com/models.json"
