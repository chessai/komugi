# Changelog

## 0.1.3

Fixes for pages that keep one `KomugiClient` across games on single-threaded wasm. The page/worker messages are
unchanged; upgrade the page and the worker together, as always. Hosts should send `history` with every play.

- Pondering no longer blocks the worker on single-threaded wasm. A ponder search now yields to the worker's message
  loop before each batch, and checks only the move it would play (see the tactical check below), so a move request
  that arrives while the engine is pondering waits for about one batch of evaluator calls, not the whole ponder
  search, which could make the move time out. (#2)
- The ponder cache keeps only the current ponder session (at most `k` entries). It used to keep the search tree of
  every reply the engine did not predict for the life of the worker, tens of MB per move. (#1)
- The search's bias table is cleared when a new game starts: a play whose `history` is empty, whose `start` differs,
  or whose `history` does not extend the previous play's (so a takeback also counts as a new game). The first reply
  of a new game is now the same as from a fresh worker, and the table no longer grows across games. Plays without
  `history`, and analyses, behave as before. A play the engine rejects before searching (an invalid `fen`, `sims`,
  `batch` or `maxMs`, or a position with no move) changes nothing, and a waiting ponder result survives it. (#5)
- The tactical check after the search, which keeps the engine from playing a move that allows an immediate Marshal
  capture, now checks the move the search would play, and each replacement if that move is refuted, before anything
  else (only the existing 20,000-step limit can cut that short). The rest of the check stops at `maxMs`, at `moveNow()` or a stop, and is skipped by ponder searches.
  It used to run up to about 1.5 s past `maxMs` on a desktop and, in many middlegame positions, never reach the
  chosen move, so the engine could play a move that loses its Marshal. When the check is cut short, the reply and
  `stats.tactical` can differ from 0.1.2 (a pondered reply reports `truncated` with far fewer transitions); complete
  checks give the same result as before. (#3)
- WebGPU start-up is bounded. `requestAdapter()`, and starting the WebGPU session (creation, warm-up and the timing
  runs), each give up after 10 s and fall back to wasm. Importing the WebGPU module does not count toward the 10 s;
  the runtime's `.wasm` download during session creation does. The `probeRecord` written after such a timeout keeps
  the device on wasm for one day (it carries `webgpuTimedOut: true`), and so do any thread-failure marks written by
  the same start-up; other records still last 30 days. A rejecting
  `requestAdapter()` now falls back to wasm instead of failing init. Without `ortAssets.webgpu`, the worker no longer
  calls `requestAdapter()` at all. Custom hosts: `ProbeOptions.webgpuTimeoutMs`, `SessionFactory.loadWebgpu`,
  `BackendRecord.webgpuTimedOut`, and `release()` on `ProbeSession` and `OrtSession` are new, all optional. (#4)
- `KomugiClient.stop()` while a play is still waiting for the worker to start now settles only that play as
  `stopped`. The start-up, and its runtime and model downloads, carry on, and the next play uses them. `stop()` with
  no play pending does nothing. `stop()` during a search that was already sent still ends the worker, as before.
  After a `stop()` during start-up, `state` stays `'starting'`, and a start-up that later fails latches `failed`
  as usual. (#5)
- `KomugiClient` checks its timer values. The constructor throws a `RangeError` for `initTimeoutMs`,
  `moveTimeoutMs` or `stopGraceMs` outside 1 to 2147483647 ms, or `moveTimeoutGraceMs` outside 0 to 2147483647 ms,
  and `play()` rejects a `maxMs` that is not finite or is above 2147483647 (with `sims`, 0 is allowed). Such values
  used to time the move out at once and restart a healthy worker. (#5)
- A worker crash reported as a browser `ErrorEvent` now keeps its message, file and line in the failure instead of
  "worker error". `stop()` and `retry()` after `dispose()` do nothing instead of throwing. (#5)

## 0.1.2

- The page now hands the verified model to the engine worker as bytes instead of a `blob:` URL. `loadModel` returns
  the bytes as `model.bytes`, and `KomugiClient` posts a fresh copy to every worker it starts with `postMessage`,
  moving the copy's buffer in the transfer list. The worker checks the copy's SHA-256 and fetches nothing for the
  model, so a Content Security Policy no longer needs `blob:` in `connect-src` for it. Remove `blob:` only once the
  page and the worker both run 0.1.2.
- `model.url` is now the model's own asset URL, not a `blob:` URL. `model.release()`, which `dispose()` calls, empties
  `model.bytes` to free the page's copy. A worker started for a released model, or for a model without `bytes`,
  fetches `model.url` and checks its SHA-256, as before.
- The worker's `init` message takes an optional `modelBytes` (an `ArrayBuffer`). A worker still accepts an init that
  carries only `modelUrl`. A host with its own `makeInitEnv` should prefer `request.modelBytes` and check its SHA-256.
- `KomugiWorkerLike.postMessage` gains a two-argument overload for the transfer list. A custom `createWorker` wrapper
  should pass the list on; one that drops it still works, with the buffer copied instead of moved. A wrapper that
  relays messages as JSON cannot carry the bytes: give its client a model without `bytes`.

## 0.1.1

- The command-line tool is installed as `komugi-assets` (it was `engine`). `npx @komugi-ai/engine assets ...` works
  as before.

## 0.1.0

- First release.
