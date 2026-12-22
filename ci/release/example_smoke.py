#!/usr/bin/env python3
"""example_smoke.py -- open the example page in headless Chromium and check the
line it ends with. Run by ci/release/example-smoke.sh, which builds the site.

Usage: example_smoke.py SITE_DIR

Serves SITE_DIR on 127.0.0.1, without the COOP/COEP headers (most hosts send
none), and opens it twice. Both loads play one move from the example's
position after the draft:

- ``/?mate=on`` must end with ``(mate check: on, N positions)``, N above 0.
  N counts the positions the solver was asked about, answered or not, so the
  reply's own counters must also say that it answered them all.
- ``/?mate=off`` must end with ``(mate check: off)``.

The page's log holds one line at a time. ``Loading model:`` lines are progress;
any other line is the page's last, and a load fails on one that is not the
expected one, or when there is none within TIMEOUT_S. Exits 1 on the first
failure, naming the line.
"""

from __future__ import annotations

import functools
import re
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Final

from playwright.sync_api import Browser, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

TIMEOUT_S: Final[int] = 120
LAST_LINE: Final = re.compile(r"Komugi \(\w+\) plays \S+ \(mate check: (?:on, (?P<positions>\d+) positions|off)\)")

#: Keeps every message the page's worker posts, for the reply behind the line.
RECORD_WORKER_MESSAGES: Final[str] = """
window.__workerMessages = [];
window.Worker = class extends Worker {
  constructor(...args) {
    super(...args);
    this.addEventListener('message', (event) => window.__workerMessages.push(event.data));
  }
};
"""
READ_LAST_LINE: Final[str] = """() => {
  const line = document.getElementById('log').textContent;
  return line !== '' && !line.startsWith('Loading model:') && line;
}"""


class SmokeFailed(Exception):
    pass


class SiteHandler(SimpleHTTPRequestHandler):
    extensions_map = {
        ".html": "text/html",
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".ts": "text/javascript",
        ".wasm": "application/wasm",
        ".json": "application/json",
        ".onnx": "application/octet-stream",
    }

    def log_message(self, format: str, *args: Any) -> None:
        pass


def last_line(page: Any, name: str) -> str:
    try:
        line: str = page.wait_for_function(READ_LAST_LINE, timeout=TIMEOUT_S * 1000).json_value()
    except PlaywrightTimeoutError:
        shown = page.evaluate("() => document.getElementById('log').textContent")
        raise SmokeFailed(f"{name}: no last line within {TIMEOUT_S} s; the page shows {shown!r}") from None
    return line


def check_load(browser: Browser, url: str, mate: str) -> None:
    name = f"/?mate={mate}"
    page = browser.new_context().new_page()
    page.on("pageerror", lambda error: print(f"  page error: {error}", file=sys.stderr))
    page.on(
        "console",
        lambda msg: print(f"  console.{msg.type}: {msg.text}", file=sys.stderr) if msg.type == "error" else None,
    )
    page.add_init_script(RECORD_WORKER_MESSAGES)
    started = time.monotonic()
    page.goto(f"{url}{name}")
    line = last_line(page, name)
    elapsed = time.monotonic() - started
    match = LAST_LINE.fullmatch(line)
    if match is None:
        raise SmokeFailed(f"{name}: the page ended with {line!r}")
    messages = page.evaluate("() => window.__workerMessages")
    page.context.close()
    ready = next(message for message in messages if "threads" in message)
    stats = next(message["stats"] for message in messages if "stats" in message)
    print(f"example-smoke: {name}: {line}", file=sys.stderr)
    print(
        f"example-smoke: {name}: backend {stats['backend']}, {ready['threads']} thread(s), "
        f"{stats['playouts']} playouts, {elapsed:.1f} s",
        file=sys.stderr,
    )

    positions = match["positions"]
    if mate == "off":
        if positions is not None:
            raise SmokeFailed(f"{name}: the page switches the mate check off, and it ran: {line!r}")
        return
    if positions is None:
        raise SmokeFailed(
            f"{name}: the page switches the mate check on, and it did not run: {line!r}. The worker file did not "
            "register the solver, the solver did not compile in the browser, or the request lost its inTreeMate"
        )
    if int(positions) == 0:
        raise SmokeFailed(f"{name}: the mate check ran, and its solver was never called: {line!r}")
    errors, failures = stats["inTreeMate"]["errors"], stats["inTreeMate"]["wasmFailures"]
    if errors != 0 or failures != 0:
        raise SmokeFailed(
            f"{name}: the solver's WebAssembly is broken in the browser: no answer at {errors} of {positions} "
            f"positions, {failures} trap(s) or failed start(s): {line!r}"
        )


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: example_smoke.py SITE_DIR", file=sys.stderr)
        return 2
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(SiteHandler, directory=argv[0]))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with sync_playwright() as playwright:
            # nixpkgs' Chromium has no separate headless shell; the full browser
            # runs headless with channel="chromium".
            browser = playwright.chromium.launch(headless=True, channel="chromium")
            try:
                for mate in ("on", "off"):
                    check_load(browser, url, mate)
            finally:
                browser.close()
    except SmokeFailed as exc:
        print(f"example-smoke: FAILED: {exc}", file=sys.stderr)
        return 1
    finally:
        server.shutdown()
    print("example-smoke: ok", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
