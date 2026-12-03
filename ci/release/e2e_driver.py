#!/usr/bin/env python3
"""e2e_driver.py -- play games against Komugi on the mock site, in headless
Chromium, and check every move. Run by ci/release/e2e.sh, which builds and
serves the site twice: once cross-origin isolated (multi-threaded wasm) and
once without the COOP/COEP headers (single-threaded wasm, like most hosts).

Usage: e2e_driver.py --isolated-url URL --plain-url URL --log FILE
                     [--levels casual,focused] [--games 2] [--ply-cap 160]
       e2e_driver.py --isolated-url URL --plain-url URL --log FILE --measure-overrun N

For each level, game g runs on the plain site when g is even and on the
isolated one when it is odd, with seed g + 1 (the page gives Komugi the
colour of the seed's parity, so the first two games cover both colours).
Komugi plays through ``KomugiClient``; the other side is the page's seeded
random mover. Each game is a fresh browser context and a fresh client.

Checks, per game: the page reports status ok; the init line reports the
expected isolation (and one thread without it); every Komugi play returned a
move, the page's own rules engine calls it legal, it names its backend, and
it took no longer than the level's cap plus MARGIN_MS; the number of moves
equals the number of Komugi plies applied; and the game ended in a terminal
position or at the ply cap. Then, on the plain site: a forced worker crash
latches the client and ``retry()`` recovers with a move; the card loads;
and a client given the model with a wrong sha256 fails init with
``sha-mismatch``. Every log line goes to --log as JSON. Exits 1 on the first
failed check, naming it.

--measure-overrun N instead runs N deadline-bound ``focused`` searches on
each site, cycling through the Advanced start and OVERRUN_FENS, and prints
how far past the cap each one returned: the input for MARGIN_MS.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from typing import Any, Final

from playwright.sync_api import Browser, sync_playwright

#: packages/engine/src/levels.ts: each level's time cap.
CAP_MS: Final[dict[str, int]] = {"casual": 2_000, "focused": 8_000, "sharp": 15_000, "awakened": 30_000}
#: How far past its cap a play may return; well below the client's own 5 s
#: grace (client.ts, DEFAULT_MOVE_TIMEOUT_GRACE_MS), past which a play times
#: out. --measure-overrun 12, run under `taskset -c 0-3` (four CPUs, as on a
#: 4-vCPU runner) on a workstation busy with other work (2026-12-02), gave at
#: most 43 ms single-threaded and 58 ms isolated (8 threads on those 4 CPUs),
#: the midgame positions included; in-game replies ran at most 75 ms past the
#: cap. The margin is about 17 times the worst of those.
MARGIN_MS: Final[int] = 1_000
#: Midgame positions (Komugi to move, from casual games against the random
#: mover, ligungi rules) for --measure-overrun: unlike the draft start, they
#: get the post-search tactical survey.
OVERRUN_FENS: Final[tuple[str, ...]] = (
    "|f:d||s:j:n|j|i:k|d|f:a|1|t:w|1/6m2/9/9/9/4|W:R:J|4/2S6/1|W:M|D6/|D:S|1|T:N|6 G1I1J1N2R1F2D2C1A2K1/g1w1n2r2s1d2c1a1 w 3 - 16",
    "f|s:j:n|j|i:k||d:r||f:a:r|1|t:w|1/|c:d|1s3m2/9/9/9/3|S:N:G||W:R:J|4/9/1|W:M||D:N:C|6/|D:S|1T6 I1J1N1R1F2D2A2K1/g1w1n2d2a1 w 3 - 21",
    "f|s:j:n|j|i:k:G||d:r||f:a:r|1|t:w|1/|c:d|gs2|w:m|n1a/9/9/2|C:N|6/3|S:N:J||W:R:J|4/9/1WD6/|D:S|1|T:M|6 I1N1R1F2D2A2K1/n1d2 w 3 - 26",
    "f|s:j:n|j|i:k:G||d:r||f:a:r|1t1/|c:d|g|s:d|2|w:m|nw|a:d|/7n1/9/2|C:N:R|6/3|S:N:J||W:R:J|4/9/D|W:S|D6/2|T:M|6 I1N1F2D2A2K1/- w 3 - 31",
    "5s1m1/|j:r|3t1fn1/9/9/9/9/|D:S:G|S7/M|D:N|7/9 I1J2W2N2R2F2D2C1A2K1T1/g1i1j1w2n2r1s1f1d4c1a2k1 w 3 - 8",
)
#: Reasons a game may end with besides the ply cap (the page's engineTerminalReason).
TERMINAL: Final[frozenset[str]] = frozenset(
    {"checkmate", "stalemate", "repetition", "insufficient", "marshal-captured", "ply-cap"}
)


class CheckFailed(Exception):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def open_page(browser: Browser, url: str) -> Any:
    context = browser.new_context()
    page = context.new_page()
    page.on("pageerror", lambda error: print(f"  page error: {error}", file=sys.stderr))
    page.on(
        "console",
        lambda msg: print(f"  console.{msg.type}: {msg.text}", file=sys.stderr) if msg.type == "error" else None,
    )
    page.goto(url)
    page.wait_for_function("() => window.__komugi !== undefined", timeout=60_000)
    return page


def evaluate(page: Any, expression: str, arg: Any, timeout_ms: int) -> Any:
    """page.evaluate with an in-page deadline, so a hung call fails the run."""
    wrapped = (
        "async ([arg, timeoutMs]) => {"
        "  let timer;"
        "  const deadline = new Promise((_, reject) => {"
        "    timer = setTimeout(() => reject(new Error(`no result after ${timeoutMs} ms`)), timeoutMs);"
        "  });"
        f"  try {{ return await Promise.race([({expression})(arg), deadline]); }}"
        "  finally { clearTimeout(timer); }"
        "}"
    )
    return page.evaluate(wrapped, [arg, timeout_ms])


def check_game(result: dict[str, Any], level: str, isolated: bool, ply_cap: int) -> dict[str, Any]:
    log = result["log"]
    tag = f"{level} game seed {log[-1].get('game') if log else '?'}"
    check(result["status"] == "ok", f"{tag}: page status {result['status']}, reason {result['reason']}")
    init = [line for line in log if line.get("event") == "init"]
    check(len(init) == 1, f"{tag}: expected one init line, got {len(init)}")
    check(init[0]["crossOriginIsolated"] is isolated, f"{tag}: crossOriginIsolated is {init[0]['crossOriginIsolated']}")
    if not isolated:
        check(init[0]["threads"] == 1, f"{tag}: {init[0]['threads']} threads without isolation")
    plays = [line for line in log if "event" not in line]
    cap = CAP_MS[level]
    for line in plays:
        where = f"{tag} ply {line['ply']}"
        check(line["status"] == "move", f"{where}: play returned {line['status']} ({line.get('failure')})")
        check(line["legal"] is True, f"{where}: reply {line['action']} ({line['san']}) is not legal at {line['preFen']}")
        check(isinstance(line.get("backend"), str) and line["backend"] != "", f"{where}: no backend in the reply")
        check(
            line["elapsedMs"] <= cap + MARGIN_MS,
            f"{where}: took {line['elapsedMs']:.0f} ms, over the {cap} ms cap plus {MARGIN_MS} ms",
        )
    komugi_plies = sum(1 for ply in result["plies"] if ply["side"] == "komugi")
    check(len(plays) == komugi_plies, f"{tag}: {len(plays)} moves returned, {komugi_plies} Komugi plies applied")
    check(komugi_plies > 0, f"{tag}: Komugi never moved")
    end = log[-1]
    check(end.get("event") == "end", f"{tag}: the log does not end with an end line")
    reason = end["reason"]
    check(
        reason in TERMINAL or (reason == "ply_cap" and end["plies"] == ply_cap),
        f"{tag}: ended with {reason} after {end['plies']} plies",
    )
    elapsed = [line["elapsedMs"] for line in plays]
    return {
        "level": level,
        "isolated": isolated,
        "backend": init[0].get("backend"),
        "threads": init[0].get("threads"),
        "plies": end["plies"],
        "komugiMoves": komugi_plies,
        "reason": reason,
        "maxElapsedMs": round(max(elapsed)),
        "meanElapsedMs": round(sum(elapsed) / len(elapsed)),
        "initMs": round(init[0]["elapsedMs"]),
    }


def measure_overrun(args: argparse.Namespace) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, channel="chromium")
        try:
            for name, url in (("plain", args.plain_url), ("isolated", args.isolated_url)):
                page = open_page(browser, url)
                timeout_ms = args.measure_overrun * (CAP_MS["focused"] + 6_000) + 120_000
                fens = [None, *OVERRUN_FENS]
                result = evaluate(
                    page,
                    "([n, fens]) => window.__komugi.measureOverrun(n, fens)",
                    [args.measure_overrun, fens],
                    timeout_ms,
                )
                page.context.close()
                overruns = [round(ms) for ms in result["overrunsMs"]]
                check(len(overruns) == args.measure_overrun, f"{name}: measureOverrun returned {overruns}")
                start = [ms for i, ms in enumerate(overruns) if i % len(fens) == 0]
                midgame = [ms for i, ms in enumerate(overruns) if i % len(fens) != 0]
                print(
                    f"e2e: overrun {name} max {max(overruns)} ms; start {start}; midgame {midgame}",
                    file=sys.stderr,
                )
        finally:
            browser.close()


def run(args: argparse.Namespace) -> None:
    levels = [level for level in args.levels.split(",") if level]
    for level in levels:
        check(level in CAP_MS, f"unknown level {level!r}")
    with open(args.log, "w", encoding="utf-8") as log_file, sync_playwright() as playwright:
        # nixpkgs' Chromium has no separate headless shell; the full browser
        # runs headless with channel="chromium".
        browser = playwright.chromium.launch(headless=True, channel="chromium")
        try:
            for level in levels:
                cap = CAP_MS[level]
                for game in range(args.games):
                    isolated = game % 2 == 1
                    seed = game + 1
                    page = open_page(browser, args.isolated_url if isolated else args.plain_url)
                    started = time.monotonic()
                    timeout_ms = (args.ply_cap // 2 + 1) * (cap + 6_000) + 120_000
                    result = evaluate(
                        page, "([l, s, c]) => window.__komugi.runGame(l, s, c)", [level, seed, args.ply_cap], timeout_ms
                    )
                    page.context.close()
                    for line in result["log"]:
                        log_file.write(json.dumps({"isolated": isolated, **line}) + "\n")
                    log_file.flush()
                    summary = check_game(result, level, isolated, args.ply_cap)
                    summary["wallS"] = round(time.monotonic() - started, 1)
                    print(f"e2e: game {json.dumps(summary)}", file=sys.stderr)

            page = open_page(browser, args.plain_url)
            crash = evaluate(page, "() => window.__komugi.crashSequence()", None, 300_000)
            print(f"e2e: crash sequence {json.dumps(crash)}", file=sys.stderr)
            check(crash["latched"] is True, "crash sequence: the forced crash did not latch the client")
            check(crash["retried"] is True, "crash sequence: retry() did not recover with a move")

            index = json.loads(urllib.request.urlopen(args.plain_url + "models.json", timeout=30).read())
            model_id = index["recommended"]["advanced"]
            card_url = f"{args.plain_url}{model_id}.card.json"
            card = json.loads(urllib.request.urlopen(card_url, timeout=30).read())
            loaded = evaluate(page, "(u) => window.__komugi.loadOnly(u)", card_url, 120_000)
            check(loaded["status"] == "ok", f"loadOnly({card_url}): {loaded}")
            sha = card["assets"]["onnx"]["sha256"]
            wrong = ("0" if sha[0] != "0" else "1") + sha[1:]
            onnx_url = args.plain_url + card["assets"]["onnx"]["path"]
            bad = evaluate(page, "([u, s]) => window.__komugi.rawClientInit(u, s)", [onnx_url, wrong], 120_000)
            print(f"e2e: wrong sha256 {json.dumps(bad)}", file=sys.stderr)
            check(
                bad["status"] == "failed" and bad["failure"]["code"] == "sha-mismatch" and bad["failure"]["stage"] == "init",
                f"a client given a wrong sha256 did not fail init with sha-mismatch: {bad}",
            )
            page.context.close()
        finally:
            browser.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isolated-url", required=True)
    parser.add_argument("--plain-url", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--levels", default="casual,focused")
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--ply-cap", type=int, default=160)
    parser.add_argument("--measure-overrun", type=int, default=0, metavar="N")
    args = parser.parse_args(argv)
    for name in ("isolated_url", "plain_url"):
        if not getattr(args, name).endswith("/"):
            parser.error(f"--{name.replace('_', '-')} must end in /")
    try:
        if args.measure_overrun > 0:
            measure_overrun(args)
            return 0
        run(args)
    except CheckFailed as exc:
        print(f"e2e: FAILED: {exc}", file=sys.stderr)
        return 1
    print("e2e: ok", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
