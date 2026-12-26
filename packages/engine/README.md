# @komugi-ai/engine

The Komugi Gungi engine for the browser: board/move rules, MCTS-based
search, and ONNX neural-network evaluation running inside a dedicated web
worker.

## Install

```sh
npm install @komugi-ai/engine
```

`onnxruntime-web` is an optional peer dependency, needed only if you use
the neural search (the worker entry or the ORT helpers on the core entry).
If you only need the rules entry, no peer dependency is required. The
supported range is `~1.31.1` (1.31.x from 1.31.1): that is the release the
package is tested with, `komugi-assets` copies its runtime files by name,
and the worker relies on its entry points and module shape.

```sh
npm install @komugi-ai/engine onnxruntime-web@~1.31.1
```

The engine itself runs in the browser. The `komugi-assets` command needs
Node 22.18 or later on Node 22, or 23.6 or later (the package's `engines`
range, `>=22.18.0 <23 || >=23.6.0`): run from a checkout with no build, it
loads the TypeScript sources, which needs Node's type stripping, on by
default from those versions. CI tests Node 22 and 24.

## Entry points

- **`@komugi-ai/engine`** — the core entry: the full public surface,
  including the worker-host builder (`installWorkerHost`), the
  `WorkerEngine` class, backend-selection and ORT wiring helpers, and
  everything the rules entry exports (re-exported wholesale, so importing
  the core entry alone is enough).
- **`@komugi-ai/engine/rules`** — a rules-only entry: board representation,
  FEN parsing, move generation, move application, SAN, and terminal/
  repetition checks, with no search or evaluator code reachable from it.
  Use this when you only need to validate or enumerate moves (e.g. a
  non-search UI, or a server that just wants the rules), with nothing to
  install and no peer dependency.
- **`@komugi-ai/engine/worker`** — a thin entry meant to be loaded as the
  body of a dedicated worker. Importing it installs the message handler
  automatically, but only inside a real dedicated-worker scope; it is a
  no-op anywhere else (including inside an Emscripten pthread worker).
- **`@komugi-ai/engine/mate`** — the solver of the mate check (see "Mate
  check"), its WebAssembly included: about 185 KB of script. Call its
  `registerMateSolver()` in your worker file. No other entry imports it, so
  a bundle without this import does not carry the solver. The search code
  that uses it is in every worker bundle: about 14 KB minified, 4.6 KB
  gzipped.

A rules-only import, with no worker and no model:

```ts
import { boardFromFen, Game, RepetitionRule } from '@komugi-ai/engine/rules';

const game = new Game(boardFromFen(fen), RepetitionRule.FULL);
const legal = game.validMoves(); // Uint8Array mask over action ids
```

`game.play(id)` accepts exactly the ids `game.validMoves()` returns, so it can
serve as a legality gate: an id outside the game's legal moves for its rules,
or any move once the game has ended by the rules (checkmate, stalemate,
fourfold repetition, insufficient material, a captured Marshal), throws
`No legal move for action <id>` and leaves the game unchanged. The 512-ply cap
of `komugi` and `gungijs` is not a rule here: like `validMoves()`, `play()`
ignores it, and only `game.winState()` reports a capped game as a draw. A play
request whose `history` goes on after the game ended by the rules is treated
like any other history the engine cannot replay: the engine searches the
`fen` without the history (the reply's `stamp` is `'mismatch'`), and answers
with an error if that position is itself over. Under `komugi` and `gungijs`, a
`history` that reaches the 512-ply cap gets `turn_cap`, even if the game ends
by the rules after the cap.

## Running in a worker

Point your bundler's worker constructor at a small host file of your own,
here `komugi.worker.ts`, that imports the worker entry — a side-effect
import, not a re-export — and registers the mate check's solver:

```ts
import { registerMateSolver } from '@komugi-ai/engine/mate';
import '@komugi-ai/engine/worker';
registerMateSolver();
```

```ts
// page.ts
const worker = new Worker(
  new URL('./komugi.worker.ts', import.meta.url),
  { type: 'module' },
);
```

The `@komugi-ai/engine/worker` entry installs itself as the sole side
effect of being imported — point your bundler's worker constructor at the
host file above and nothing else is required on the worker side. A host
composing its own worker module instead (for example, to add its own
message types alongside the engine's) can call `installWorkerHost(self,
options)` (from the core entry) directly; it has no side effects of its
own, so it can be combined with the host's own message types in the same
file. The engine takes any message with a string or number `id` as its
own, and answers one whose `type` is `'init'`, `'stop'`, `'ponderSettings'`
or `'ponderNow'` (see Failure codes); it leaves every other message to the
host's listeners. `options` lets a host inject its own
model fetcher, its own `onnxruntime-web` loader, or its own GPU adapter in
place of the defaults (used by this package's own tests to run without a
real network or a real browser).

The two `registerMateSolver` lines are optional: without them the engine
plays without the mate check (see "Mate check"). Call it in the worker file,
since it registers the solver only for the worker or page that calls it. It
compiles the solver before it returns, so the first search already has it, and
it answers `'registered'` (also when called again), `'unsupported'` (no
WebAssembly, or inside an Emscripten pthread worker, where it does nothing) or
`'failed'` (the solver did not compile, for example under a Content Security
Policy without `'wasm-unsafe-eval'`). It never throws. After `'unsupported'` or
`'failed'` nothing is registered, the engine plays without the check, and a
later call tries again.

Once the worker is running, initialize it with an `init` message carrying:

- `modelUrl` / `modelSha256` — the URL of the ONNX model, and the expected
  SHA-256 digest of its bytes. Without `modelBytes` the worker fetches the
  model itself and verifies the digest before building a session; a
  mismatch never reaches inference. That download stops as soon as it
  passes `MAX_UNSIZED_MODEL_BYTES` (128 MiB), or before it starts when
  `Content-Length` is already larger, and `init` fails `model-fetch` (see
  "Size limit" under Loading a model for an injected `fetch` whose `body`
  is not a stream).
- `modelBytes` (optional) — the model itself as an `ArrayBuffer`, best
  moved with the message's transfer list
  (`worker.postMessage(message, [message.modelBytes])`). The worker
  verifies it against `modelSha256` and fetches nothing; `modelUrl` is
  still required. A host with its own `makeInitEnv` should prefer
  `request.modelBytes` and check its SHA-256 the same way.
- `ortAssets` — the `onnxruntime-web` build files the host serves:
  `{ wasm: { mjs, wasm }, webgpu?: { mjs, wasm } }`. The `webgpu` build is
  loaded lazily, only when WebGPU is probed or selected. Without `webgpu`
  the worker never asks the browser for a WebGPU adapter.

After a successful `init`, send search requests as ordinary worker
messages; replies come back on the same channel.

A host with its own `makeInitEnv` can build the probe's `sessionFactory`
with `makeOrtSessionFactory(ort, model, obsShape, options)`, which creates
sessions only from verified bytes. Given a model URL it needs
`options.sha256` (it throws a `TypeError` without one): it fetches the
model once (with `options.fetch`, default `fetch`) and checks its SHA-256
before the first session, and a failed fetch or a mismatch rejects
`createWasm()`/`createWebgpu()` with `code: 'model-fetch'` or
`'sha-mismatch'`. That fetch has the worker's 128 MiB limit
(`MAX_UNSIZED_MODEL_BYTES`): a larger model rejects `model-fetch`. Given
bytes (such as `request.modelBytes`), it takes them as already verified,
and checks them as well when `options.sha256` is passed. It keeps its own
copy of the model and gives each session a fresh copy, so it works with
`env.wasm.proxy = true` (where onnxruntime-web transfers the model's buffer
to its proxy worker) and never empties your bytes.

`makeOrtBackend`, which the default worker uses, also takes bytes the
caller has verified, and gives both of its sessions those same bytes. It
relies on setting `env.wasm.proxy = false` on the module `loadOrt` returns,
before the first session: with the proxy on, onnxruntime-web would transfer
(and empty) the buffer.

## Using KomugiClient

`KomugiClient` (exported from the core entry, and from `@komugi-ai/engine/client`)
is the main-thread class most hosts should use instead of writing their own
worker glue: it owns one dedicated worker at a time, speaks the init/search
protocol above on the host's behalf, and gives back a promise API whose every
outcome is one of a move, a typed failure, or `{ status: 'stopped' }` (from
`stop()`).

```ts
import { KomugiClient } from '@komugi-ai/engine';

const client = new KomugiClient({
  createWorker: () => new Worker(new URL('./komugi.worker.ts', import.meta.url), { type: 'module' }),
  model: { url: modelUrl, sha256: modelSha256 },
  ortAssets: { wasm: { mjs: wasmMjsUrl, wasm: wasmUrl } },
});

const result = await client.play({ fen, sims: 400 });
if (result.status === 'move') {
  // result.reply.san / result.reply.action
} else if (result.status === 'failed') {
  // show result.failure.message and a "Try again" action: client.retry() then client.play(...)
}
```

To play at a strength level, wait for `init()` and spread `resolveLevel()` into
`play()`, with every move of the game so far as `history`:

```ts
import { resolveLevel } from '@komugi-ai/engine';

const ready = await client.init(); // resolves at once when the worker is ready
if (ready.status === 'ready') {
  const result = await client.play({ fen, history, ...resolveLevel('focused', ready.info) });
}
```

Send `history` with every play. The engine uses it for repetitions and to tell
games apart (see "One client, many games"), and the mate check stays off without
it. For a game that does not begin at the Advanced starting position, send its
first position as `start`. `start` and `history` together must be the whole game.
With a position from the middle of a game as `start`, the engine cannot know which
positions occurred before it, or how many plies were played.

Just like the worker protocol itself, `KomugiClient` never substitutes
another engine's move for Komugi's own: there is no option, callback, or
return value — on the client or anywhere else — through which a host asks,
or the client lets a host ask, a different engine to move in Komugi's place.
When Komugi cannot produce a real search result, `play()` resolves with a
typed failure instead of a silent fallback, and the host's only recourse is
to show that failure's `message` and offer Try again (`retry()` then
`play()` again); `retry()` is always safe, and no failure code is treated as
permanent by the client.

To load a released model, resolve its card (and optionally `models.json`)
first; both functions are synchronous and fetch nothing — the host fetches
and parses the JSON and maps asset file names to URLs:

```ts
import { resolveModelById } from '@komugi-ai/engine';

const resolved = resolveModelById(id, modelsJson, cardJson, (asset) => new URL(asset.path, releaseBase).href);
if (resolved.status === 'ok') {
  const client = new KomugiClient({ createWorker, model: resolved.model, ortAssets });
}
```

The resolved `model` carries the card's `planeMapVersion`: every search is
sent with it, and a `play()` asking for a different one fails
`incompatible-model`. The card's `rulesProfile` is recorded only; `play()`
uses the request's `rules` (or the engine default) exactly as before.

Under `rules: 'ligungi'` a game has no ply cap, but the network was trained
under a 512-ply cap, on positions up to ply 511. Its turn-clock input grows
toward 1 as the game nears ply 512 and stays at 1 past it, just beyond the
largest value it was trained on (511/512). Its no-progress input counts plies
since the last capture, betrayal or arata the same way: it reaches 1 only after
512 such plies and drops back to 0 at the next one. So a ligungi game nearing
ply 512 already looks to the network like a capped game about to be drawn, and
a longer one keeps looking that way. The moves-left term that nudges a winning
side toward shorter wins is scaled the same way, and stops steering once the
network's moves-left estimate bottoms out near 0. How well the engine plays
such positions has not been measured.

Two behaviours worth knowing before wiring up a host UI:

- **Threads-timeout recovery.** If a worker's threaded wasm startup does not
  finish within the client's `threadsTimeoutMs` option (default 10 s, sent
  with every init; it applies only with more than one thread, so only on a
  cross-origin isolated page; see "Hosting requirements" below), the
  client relays that reply's `probeRecord` to `onProbeRecord` exactly as it
  would on a normal init, then transparently starts one fresh worker capped
  at `maxThreads: 1` and retries the same `init` — a host sees this as a
  slightly slower `init()`/`play()`, not a failure, unless that retry itself
  fails. The init timer starts before the threads timer, so the restart
  needs `initTimeoutMs` to be well above the threads timeout. The
  constructor rejects a `threadsTimeoutMs` you set that is not below
  `initTimeoutMs`, but it does not reject a short `initTimeoutMs` alone: with
  more than one thread, an `initTimeoutMs` at or below the worker's default
  threads timeout (10 s) leaves no time for the restart, and `init` fails
  `timeout` instead.
- **Crash cap.** A search-stage timeout, crash, or malformed reply restarts
  the worker automatically and keeps the client usable for the next `play()`;
  the client only gives up after `maxConsecutiveCrashes` (default 3) such
  outcomes in a row, at which point the failure is latched into
  `client.state === 'failed'` / `client.lastFailure` so a deterministic
  crash cannot loop forever. Any successful move resets the count, and
  `retry()` clears the latch.

### Thinking: sims, time, or both

`play()`'s thinking budget is a `ThinkCap`: `{ sims }`, `{ sims, maxMs }`, or
`{ maxMs }` alone — whichever of `sims` and `maxMs` is hit first stops the
search. `{ fen }` with neither is a type error, and also a runtime rejection
(`play() needs sims, maxMs, or both`) if it somehow reaches `play()` unchecked.
`maxMs` must be a finite number of at most 2,147,483,647 (the largest timer
delay), and above 0 when it is the only budget; `play()` rejects anything
else. Likewise the constructor throws a `RangeError` for an `initTimeoutMs`,
`moveTimeoutMs`, `stopGraceMs` or `threadsTimeoutMs` outside 1 to
2,147,483,647, a `moveTimeoutGraceMs` outside 0 to 2,147,483,647, or a
`threadsTimeoutMs` that is not below `initTimeoutMs` (60,000 by default):
the init timer starts first, so the one-thread restart could never run.

A time-only request is resolved on the client to a node ceiling,
`TIME_ONLY_NODE_CEILING` (20,000): the real stop is still the `maxMs`
deadline, but a reply that the deadline cut off reports `stats.sims === 19999`
and `stats.deadlineHit === true`. The built-in `LEVELS` (see Strength levels,
below) always use both — `sims` for a strength that's consistent across
devices, `maxMs` as a time cap for slow ones.

### One client, many games

Within a game the engine carries a table of search corrections from one
move's search to the next, so a reply can depend on the moves searched
before it. When a new game starts, the engine clears that table and drops
any pondering built on it, so a client kept across games answers a new
game's first move exactly as a fresh one would. A `play()` starts a new game
when its `history` has fewer than two moves (the engine's first move of a
game, whether it plays first or second), or when its `start` or `history`
does not continue the previous `play()` that had a `history` (same `start`,
and the previous `history` as a prefix; a takeback counts as a new game).
Moves are compared as the engine replays them, so SAN spellings and move
descriptors can be mixed across plays. A `play()` without `history`, or
whose `history` does not lead to its `fen`, never starts a new game, and
`analyze()` neither starts one nor counts as the previous play. Neither
does a play the engine rejects before searching (an invalid field such as
`fen`, `sims`, `batch` or `maxMs`, or a position with no move to search):
it changes nothing, and
a ponder result waiting for the next move survives it. A play that fails
during its search (an evaluator error with no backend left to fall back
to) still counts: it may already have started a new game. Send `history`
with every play so the engine can tell games apart. Search messages sent
to the worker directly follow the same rule (an `analyze: true` message
counts as an analysis). A host that sends the worker a second `init` with
another model, or that lands on another backend, also clears the table:
its corrections were learned against the old network's outputs. So does
`stop()` with nothing pending (see below), which also forgets the previous
`history`: call it when a game ends, and the next game starts exactly as
on a fresh worker, whatever its first `history`.

Within a game the table is capped at 50,000 entries, about 17 MB. Before
each search (pondering included) the engine drops entries until the table
is back at the cap: first entries that were never updated, oldest first,
then the entries whose last update is oldest, however often they were
updated before. Dropping a never-updated entry changes nothing. Below
`awakened` a typical game never reaches the cap. Once the cap drops entries
that hold corrections, replies later in that game can differ from the
Python reference engine, which never drops any.

### Remembered network answers

While the engine thinks, the same positions come up again and again: another
order of moves leads to the same one, and part of what follows the move just
played was already looked at in the search before. So the worker keeps the
network's latest answers, and takes a known one from memory instead of asking
again. The search stays the same and ends sooner; a search that its time cap
ends gets more playouts done instead.

- **What is remembered.** Each position the network was asked about, with
  everything the network sees of it (pieces, hands, side to move, last move,
  repetition, ply counts) and its legal moves; and of the answer the numbers for
  those moves, the win, draw and loss estimate and the moves-left estimate.
- **For how long.** For one game, pondering included. A new game empties the
  memory, by the rules above, and so does `stop()` with nothing pending. A search
  under other `rules` or another `planeMapVersion`, or on another model, backend
  or number of threads, starts with an empty one too. `analyze()` has a memory of
  its own, emptied along with this one, so an analysis never changes a later
  move.
- **How much memory it takes.** At most about 6 MB in the worker, and up to
  another 6 MB once `analyze()` has been used. Beyond that, the answers that were
  not used for the longest time go first. What is emptied is freed at once.
- **How much it saves.** The time a move takes, compared with the engine before
  it had the memory:

  | | whole game | draft | after it |
  | --- | --- | --- | --- |
  | one-thread wasm, `focused` | 0.73 | 0.55 | 0.82 |
  | wasm on four threads, `focused` | 0.85 | 0.75 | 0.89 |
  | wasm on four threads, `casual` | 0.84 | 0.72 | 0.89 |
  | WebGPU (NVIDIA RTX 5070), `focused` | 0.97 | 0.96 | 0.98 |
  | WebGPU (NVIDIA RTX 5070), `casual` | 0.89 | 0.82 | 0.92 |

  This is from two whole games with the released network, without pondering, in
  headless Chromium on one computer, beside other work. About 23 to 30% of the
  answers came from memory. WebGPU gains little because a batch of one position
  takes nearly as long there as one of eight, so only a batch that is not needed
  at all saves time.
- **What the reply says.** `stats.evaluations` still counts every position whose
  network answer the search used. `stats.remembered` is how many of those came
  from memory: the network was asked for `evaluations - remembered`. It is absent
  when the memory was off and on a `forced` reply. On a `pondered` reply both
  are the ponder search's.
- **Turning it off.** `answerMemory: false` on a `play()` or `analyze()` request,
  or on a search message to the worker, leaves the memory out of that search and
  of the pondering after it. It is meant for tests and comparisons.
- **With an evaluator of your own.** A host that passes `WorkerEngine` an
  evaluator with each request must pass the same function every time. Another
  function counts as another network, so the memory starts empty and nothing is
  remembered from one request to the next. `defaultBatchEvaluator()` returns a new
  one at every call: call it once and keep the result. The evaluator must answer
  from the network's input (`encodeStatesBatch`) alone; if it looks at more, turn
  the memory off.

On one-thread wasm a reply is the same with the memory and without it. On more
threads and on WebGPU the last digits of a network's answer can depend on the
batch the position was in, and a remembered answer may come from another batch
than the search would have sent, so now and then another move may be played, as
between any two searches whose batches differ. On four threads that happened in
1 of 585 positions. In the two games above the move was the same in all of 190
positions on each backend.

## Analysis, stop, and progress

For an opted-in play (`stoppable: true`, a `topN`, or a `progressEvery*`
field) or an `analyze()` call, `KomugiClient` can ask the search for its
result early and can watch it while it runs.

- **`moveNow()`** asks the pending stoppable search for its best move so
  far instead of waiting out its full budget. It returns `false` (and does
  nothing) when no stoppable play or analysis is pending. The resolved
  reply carries `stats.stopReason === 'stop'`, unless the stop raced the
  last chunk, in which case it is a normal reply. Calling it before the
  search has reached the worker is fine — the stop is sent right after.
- **`analyze(request)`** runs a search with no `sims`/`maxMs`: it keeps
  going until `moveNow()`, its node ceiling, or `stop()`. `request` is an
  `AnalyzeRequest` — a `PlayRequest` without `sims`/`maxMs`/`stoppable`,
  plus `nodeCeiling`. `nodeCeiling` defaults to
  `ANALYSIS_DEFAULT_NODE_CEILING` (20,000 nodes) and cannot exceed
  `ANALYSIS_MAX_NODE_CEILING` (80,000); reaching it ends the search with
  `stats.stopReason === 'ceiling'`.
- **`stats.stopReason`** is `'stop'`, `'ceiling'`, or `'deadline'` — set
  only on an opted-in search, and only when it ended early or an analysis
  hit its ceiling, never on a search that ran to its full budget.
- **`onProgress`** (a `KomugiClient` constructor option) is called with
  each progress event while an opted-in search runs: `playouts`
  (cumulative, strictly increasing), `bestSan`/`bestAction` (the search's
  current pick), `rootWdl`, `pv` (the expected line, starting with that
  pick), and, when the request's `topN > 0`, `topMoves`.
- **`topN`** (on a play or an `analyze()` request) ranks the root's moves
  the way the engine itself chooses between them, without the post-search
  checks: when `stats.tactical.overridden` is set or
  `stats.tactical.dropMateRefuted` is not empty, the move played can be
  another one. So it can, rarely, when the mate check has proven a move at the
  root won or lost; a progress event's `bestSan` can then differ from its
  first `topMoves` entry as well. A win found before the search is listed
  first. The reply's (and any progress event's) `topMoves` holds up to
  `topN` entries, each with `action`, `san`, `descriptor`, `visits`,
  `wdlMean`, `prior`, `lcbEligible`, and `lcbScore`.
- **`stop()`** means *abandon*: it settles the pending play or analysis
  `{ status: 'stopped' }` immediately and never hands back a move, and it
  ends the worker's pondering. If the search has already reached the worker,
  the worker is terminated and the next `play()` starts a fresh one. A play
  still waiting for the worker's init is settled without touching the init:
  it keeps running (as does a warm-up `init()` with no play pending), and the
  next `play()` reuses that worker. If that init later fails, the client
  latches `failed` as for any failed init, and the next `play()` reports it;
  call `retry()` to start over. With the worker ready and no search sent
  (including with no play pending, as after a reply), the worker is kept and
  told the game is abandoned: the ponder session the last reply started ends
  within about one batch of evaluator calls, and its results are dropped, so
  the next move gets no pondered result even if it is the predicted reply.
  The game's search corrections and its recorded `history` are dropped too
  (see "One client, many games"), so the next `play()` is answered exactly as
  by a fresh worker. The model and the ponder settings stay, and the next
  `play()` needs no new init. Call `stop()` when the host abandons a game,
  not between the moves of a game it continues: there it costs the next
  move its pondered result and the corrections of the moves before.
  Use `moveNow()` when you want the search's current best move instead.

For time-only play (no `sims`), see "Thinking: sims, time, or both" above.

```ts
const client = new KomugiClient({
  createWorker,
  model,
  ortAssets,
  onProgress: (e) => console.log(e.playouts, e.bestSan),
});

const resultPromise = client.analyze({ fen, topN: 3, nodeCeiling: 5_000 });
// later, to take whatever move is best so far:
client.moveNow();
const result = await resultPromise;
if (result.status === 'move') {
  // result.reply.stats.stopReason, result.reply.topMoves
}
```

## Pondering

The engine ponders by default: while the host is idle between moves, the
worker keeps thinking on the opponent's time, using up to `k` predicted
replies. Turn it off (or back on), or change `k`, with a `ponder` option on
`KomugiClient` or the `setPonder()` method:

```ts
const client = new KomugiClient({
  createWorker,
  model,
  ortAssets,
  ponder: { enabled: false }, // off from the start; omit this to keep the default (on, k 1)
});

await client.setPonder({ enabled: true, k: 2 }); // turn it back on, with up to 2 predicted replies
```

`k` is the number of predicted replies pondered per move, from 1 to 3 — a
higher `k` covers more of the opponent's likely replies at the cost of
spreading the same thinking time across them. `setPonder()` resolves with
the worker's own `{ enabled, k, hidden, discharging }` once a worker is
ready to apply it, or `null` if none is (the setting is still stored, and
applied to the next worker the client starts).

If the opponent plays the predicted reply before the ponder search has ended, the
engine starts a search of its own, but finds what the ponder search has asked the
network so far in memory (see "Remembered network answers").

Pondering also pauses itself while the page is hidden or the battery is
discharging; relay that from the page with `setPonder()`'s `hidden`/
`discharging` fields:

```ts
document.addEventListener('visibilitychange', () => client.setPonder({ hidden: document.hidden }));
```

A host that talks to the worker directly can also send
`{ id, type: 'ponderNow', fen, history }`, with the position after the
engine's last move, to start pondering from it once gating clears instead
of waiting for the next reply (`KomugiClient` never sends it). The worker
answers `{ id, started }`, plus a `reason` when nothing started (see
`WorkerPonderNowReply`). It starts nothing while a search request is
queued or running (`search_pending`): that search supersedes the position,
and its own reply ponders as usual. It also starts nothing while a ponder
session is running (`already_pondering`). Once a session has ended,
`ponderNow` keeps the results it cached and searches only the predicted
replies still missing, or starts nothing when none is (`already_pondered`).
`{ id, type: 'ponderAbandon' }`, which `KomugiClient.stop()` sends, ends the
running ponder session and drops its results and the standing position
(`ponderNow` then answers `no_prior_reply`), and drops the game's search
corrections and recorded `history`, as a new game does. A search request
still pending when it arrives runs on the corrections it had; they are
dropped once it has replied. The worker answers `{ id, wasPondering }` (see
`WorkerPonderAbandonRequest`).

## Loading a model

`loadModel(locator, options?)` fetches a released model once on the main
thread, verifies its sha256, and hands back a `KomugiModel` ready for
`KomugiClient`. It never rejects: it resolves `{ status: 'ok', model, card }`
or `{ status: 'failed', failure }`.

```ts
import { KomugiClient, loadModel } from '@komugi-ai/engine';

const result = await loadModel({ manifestUrl: 'models/komugi.card.json' }, {
  onProgress: (loaded, total) => showProgress(loaded, total), // total is null when unknown
});
if (result.status === 'ok') {
  const client = new KomugiClient({ createWorker, model: result.model, ortAssets });
  await client.init();
  // ... play as usual ...
  client.dispose(); // also releases the loaded model
} else {
  // show result.failure.message and offer Try again (a fresh loadModel call)
}
```

The `ModelLocator` takes one of three forms:

- `{ manifestUrl, resolveUrl? }` — fetch the model card JSON from
  `manifestUrl`, then the model. Asset paths resolve against the card's own
  URL unless `resolveUrl` is given. A relative `manifestUrl` resolves
  against `options.baseUrl`, which defaults to the page's `location.href`;
  with no base at all the load fails with a typed failure.
- `{ card, resolveUrl }` — a card object the host already has.
- `{ id, index, card, resolveUrl }` — a card checked against `models.json`
  by ID, as with `resolveModelById`.

`resolveUrl` maps a card asset to the URL to fetch it from. The card's
compatibility check runs before anything is fetched, so an incompatible
card fails `incompatible-model` without downloading the model.

**Size limit.** A card's `assets.onnx.bytes` (released cards always carry
it) is the most `loadModel` reads: a longer body is cut at that size. For a
card without `bytes`, the download stops as soon as it passes
`MAX_UNSIZED_MODEL_BYTES` (128 MiB, about 28 times the released model), or
before it starts when `Content-Length` is already larger, and the load
fails `model-fetch`. Give a larger model's card its `bytes`. The worker's
own fetch of `model.url` (for a released model, or one without `bytes`)
has the same 128 MiB limit, so a larger model must reach the worker as
`model.bytes`.

The limit holds while the body arrives when the response's `body` is a
stream (a browser `ReadableStream`) or async-iterable (the Node `Readable`
that node-fetch v2 and some polyfills return): it is read chunk by chunk
and released (`cancel()`, or `destroy()` for a Node `Readable`) as soon as
it passes the limit. A custom `fetch` whose `body` is neither is read with
`arrayBuffer()`, which holds the whole body before its size can be
checked; the limit then applies only after reading.

**Ownership.** `model.bytes` holds the verified model bytes and `model.url`
is the model's own asset URL. `KomugiClient` posts a fresh copy of
`model.bytes` to every worker it starts with `postMessage`, moving the
copy's buffer in the transfer list, so the page keeps its own copy for
worker restarts after `stop()`, `retry()` or a crash. The worker checks the
copy's SHA-256 and fetches nothing. The page holds the model in memory,
briefly twice while a copy is posted. `dispose()` calls `model.release()`,
which empties `model.bytes` and every view of its buffer: copy the bytes
first if you need them, and never release a model while a client may still
start a worker. A worker started for a released model, or for a model
without `bytes`, fetches `model.url` and checks its SHA-256 instead, which
needs `connect-src` for that URL in the worker's policy. One loaded model
serves one client: to build another client, call `loadModel` again. A host
that never builds a client from an `'ok'` result calls
`result.model.release?.()` itself.

**Custom transports.** `JSON.stringify(model)` writes out every byte of
`model.bytes`; leave `bytes` out of anything you log. A `createWorker`
wrapper should pass the second `postMessage` argument (the transfer list)
on to the real worker; one that drops it still works, with the buffer
copied instead of moved. A wrapper that relays messages as JSON cannot
carry the bytes: give its client a model without them (`{ ...model, bytes:
undefined }`), and the worker fetches `model.url`.

**Cache Storage.** Unless `cache: false` is passed, verified model bytes
are stored in Cache Storage keyed by their sha256, and only bytes that
match the card's `sha256` are ever written or served. A repeat load is a
cache hit with no network fetch; a corrupted entry is evicted and fetched
again. The cache keeps at most two models: the one just loaded and the most
recently used other one. If Cache Storage is unavailable or full, the load
still succeeds from the network.

**Secure context.** Verification needs `crypto.subtle`. In a non-secure
context `loadModel` fails `init-failed` and never loads unverified bytes.

**Content Security Policy.** For a model from `loadModel` that has not
been released, the worker receives the model as bytes and fetches nothing
for it, so no policy needs `blob:` for the model. The worker still loads
onnxruntime-web: its `.mjs` (`script-src`), its `.wasm` (`connect-src`,
plus `'wasm-unsafe-eval'` in `script-src`) and, with more than one thread,
worker threads started from the `.mjs` URL (`worker-src`, or `script-src`
when neither `worker-src` nor `child-src` is set). Serve the
onnxruntime-web files from the page's own origin, as `komugi-assets` lays
them out: with more than one thread and a cross-origin `.mjs`,
onnxruntime-web loads it through a `blob:` URL of its own, which would
need `blob:` in `script-src` and `worker-src`. A worker loaded from a
non-blob URL gets its policy from its own script response, not from the
page. These rules are not yet verified in a browser; please confirm them
in yours before relying on them.

## Strength levels

Instead of computing `sims`/`batch`/`maxMs` yourself, a fast-search request
can carry a named level:

```ts
{ id, fen, history, level: 'focused' }
```

`LEVEL_NAMES` lists the four levels, weakest to strongest: `'casual'`,
`'focused'`, `'sharp'`, `'awakened'`. `DEFAULT_LEVEL` (`'focused'`) is a
product-level default for a level picker's starting position, not an
engine-level fallback — a request must give exactly one of `sims` or
`level`; giving neither (or both) is a request error.

`LEVELS[name]` holds each level's fixed playout count and time cap
(`capMs`), plus the per-backend batch size the engine resolves against
(`webgpu`/`wasmMt`/`wasm1t`). The table is frozen, including each entry's
`batch` object. `resolveLevel(name, { backend, threads })` is the pure
function behind level resolution, turning a level name and the already
backend/thread-selected session into the exact `{ sims, batch, maxMs,
inTreeMate }` a raw request would otherwise have to spell out; `backendCaseOf(backend,
threads)` is the three-way backend classification (`'webgpu' | 'wasm-mt' |
'wasm-1t'`) it resolves against.

`resolveLevel()` also returns `inTreeMate: 'auto'`, at every level: the engine
decides by its backend whether the mate check runs (see "Mate check"). Spread the
whole result into `play()`, so that this field goes with it. A `level` request
counts as `'auto'` unless it carries an `inTreeMate` of its own.

A `level` field is only accepted by the fast-search path; sending it
alongside `sims`, `batch`, or `maxMs` is a request error, and an unknown
level name fails with a message matching `/unknown level/` rather than a
generic type error.

**What `capMs` bounds.** `capMs` is a soft cap on the playout loop only,
checked between batches of evaluator calls — not a bound on the full
round-trip time of a reply. A reply's wall time can exceed `capMs` by:

- *before the cap starts:* time spent queued behind other work (including
  the one batch of evaluator calls a ponder search has in flight), replaying
  history, and — on a worker's first request — the one-time backend probe
  during `init`.
- *inside the capped window but never checked against the cap:* the root
  evaluation, and the batch of evaluator calls already in flight when the
  cap is reached (at most one evaluator call's worth of extra time). The mate
  check of the positions in that batch belongs to it.
- *inside the capped window but checked only between steps:* with the mate check
  on, the look for the engine's own mate of at most five plies, before the first
  playout. It takes up to 2,000 solver nodes and, only when those prove a mate,
  one or two searches for its first move, of up to 1,000 and 6,000 nodes, in
  TypeScript. The cap is checked before it starts and between those two
  searches. When it finds the move, there are no playouts. A ponder search
  looks for such a mate too and cannot be interrupted while it does, so a
  request that arrives then waits until the look ends.
- *after the last check:* the post-search refutation survey, then move
  notation and predicted-reply bookkeeping. The survey (can any reply
  capture the Marshal?) always finishes checking the move the search will
  play, even past the cap: the chosen move and, when that one allows a
  capture, each replacement in turn, bounded only by its 20,000-position
  budget. The rest of the survey stops at the cap (or at `moveNow()`),
  checked every 32 positions, so it usually adds one move's replies (a few
  hundred positions) rather than up to 20,000. A ponder search surveys only
  the move it would play, so a request that arrives while one is finishing
  waits at most for that and the forced-mate test below, and a pondered
  reply's `stats.tactical` reports that shorter survey.
- *also after the last check:* the forced-mate test (could the opponent
  answer the chosen move with a check so that every reply allows mate?).
  Like the survey of the chosen move, it runs past the cap, and at the end
  of a ponder search. It looks five plies ahead first, up to 2,000 search
  nodes per move tested and 2,000 in all, and then, unless that proved a
  mate, three plies ahead, up to 500 per move tested and 2,000 in all. Up to
  3,000 positions more, shared by every replacement, go to a survey of
  those for an immediate loss. Outside the draft, a three-ply test also runs
  once before the search (500 nodes), for the engine's own mate.
  `config.dropMateDefence: false` turns both off. Without the five-ply part,
  which 0.3.0 did not have, they usually take a few milliseconds: over 21,000
  moves in random positions on a desktop, under the `komugi` and `ligungi`
  rules, 95% took under 23 ms and the slowest 112 ms; the slowest cases we
  could construct took about 400 ms. Under `gungijs` those were 32, 260 and
  800 ms. The five-ply part adds to that. Expect a few times as much on a slow
  device.

A host picking a client-side request timeout should budget `capMs` plus
those terms, not `capMs` alone.

## Mate check

With the mate check on, the engine tests each new position its search reaches
after the draft for a forced mate by the side to move: at most five plies, every
attacking move a check, up to 500 solver nodes. A proven position counts as won
in the search, whatever the network thinks of it. Before the search, the engine
also looks for its own mate of at most five plies, and plays the first move at
once when it finds one.

It is on only when all of this holds:

- the worker file has registered the solver (see "Running in a worker");
- the request asks for it: `inTreeMate: 'auto'`, which `resolveLevel()` returns
  and a `level` request implies, or `inTreeMate: true`;
- with `'auto'`, the search runs on a backend where `IN_TREE_MATE_BACKENDS` has it
  on. That is every backend, at every level: `webgpu: true`, `wasm1t: true` (one
  thread) and `wasmMt: true` (more threads). `inTreeMateAutoOn({ backend, threads })`
  answers for one backend. `true` means on whatever the table says;
- the request's `history` leads to its `fen`;
- the rules are `komugi` or `ligungi`, and the game has no `scoreTerminal` hook;
- the request is not an analysis.

Otherwise the search is the one the engine runs without the check, and nothing is
reported as an error. What that means for a host whose worker has registered the
solver:

| The host | The mate check |
| --- | --- |
| spreads `resolveLevel(level, ready.info)` into `play()` | on, for WebGPU and for wasm on any number of threads |
| sends `{ level }` to the worker itself | the same |
| reads `LEVELS`, or passes on only `sims`, `batch` and `maxMs` | off: also pass on `inTreeMate` |
| sends its own `sims` or `maxMs` | off, unless the request has `inTreeMate: 'auto'` or `true` |
| sends no `history`, or one that does not lead to `fen` | off, even with `true` |
| adds `inTreeMate: false` | off |

A search that loses its backend and is retried on another one is decided again
there; `'auto'` stays on, since the table has every backend on. A ponder search runs
the check when the search before it did, and its result only answers a request that
would run it the same way. `config.dropMateDefence` is a separate switch, for the
forced-mate test of the move about to be played (see "What `capMs` bounds"). An
engine built with `new WorkerEngine({ inTreeMate: null })` never runs the check.

A reply whose search ran the check has `stats.inTreeMate`: how many positions were
tested, how many were proven, and what the look before the search did. It is for
diagnosis, and its fields may change in any minor release.

Strength was measured near 400 simulations per move, `focused`'s number, on WebGPU,
on one-thread wasm and on multi-threaded wasm (4 threads): the check gained in each
of the three matches (the CHANGELOG has the figures). Every match game began after a
draft played at random, the same for both colours, so the engine's own drafting is
not part of the result; the gain in a normal game was not measured and may be
smaller. Each match stopped when it accepted a gain, and such a match tends to
overstate the gain's size. Nothing was measured at `casual`, `sharp` or `awakened`.

The check misses mates that need a quiet move or more than five plies, and
positions the search does not reach, so the engine can still be mated.

## Failure codes

The worker never substitutes another engine's move for its own — if it
cannot produce a real search result, it replies with a typed error instead
of a silent fallback. A host should show the user the failure and offer a
retry, not paper over it with a different engine or a built-in heuristic.

- `not-initialized` — a search arrived before any `init` was sent.
- `model-fetch` — fetching `modelUrl` failed, returned a non-2xx status,
  or delivered more than `MAX_UNSIZED_MODEL_BYTES` (128 MiB).
  `loadModel` emits it too, for a failed manifest or model fetch, a body
  shorter than the card's declared size, a body larger than
  `MAX_UNSIZED_MODEL_BYTES` (128 MiB) when the card declares no size, or a
  relative `manifestUrl` with no base to resolve against. A body *longer* than the declared size is
  instead cut at that size and then fails `sha-mismatch`, below.
- `sha-mismatch` — the fetched model's bytes did not match `modelSha256`.
  `loadModel` emits it too, when verified bytes — including a body cut at
  the card's declared size — do not match the card's `sha256`. A cache
  hit that fails this re-check is evicted and refetched by `loadModel`
  itself, so a cached entry never surfaces this failure.
- `init-failed` — `init` itself failed for any other reason. `loadModel`
  emits it too, for example in a non-secure context with no `crypto.subtle`.

A search sent after a failed `init` gets that `init`'s own code back
(`model-fetch`, `sha-mismatch`, or `init-failed`), not a fresh
`not-initialized`.

`KomugiClient` adds its own codes on top of the worker's (`KomugiFailure.code`):

- `timeout` — `init` or a search did not answer within its time budget.
- `worker-crash` — the worker errored, could not be created, was stopped
  mid-`init`, or could not deserialize the client's `init` message (below).
- `illegal-reply` — the worker's reply was malformed.
- `backend-unavailable` — a search failed without a typed worker code.
- `incompatible-model` — a model card does not fit this engine build (wrong
  `actionEncodingVersion`, a `planeMapVersion` other than 3 or 4, a malformed
  card, or a card that disagrees with `models.json`), or a `play()` request's
  `planeMapVersion` contradicts the one its model was resolved with.
- `model-not-found` — `resolveModelById` was given an ID that is not in
  `models.json`, or a `models.json` that is malformed.

A failure reply carries both a human-readable message and its code:

```ts
{ id, err: 'no init was ever sent', code: 'not-initialized' }
```

A request with a string or number `id` never throws and never crashes the
worker — every failure, typed or not, comes back as a reply with that `id`
on the same channel.

Two kinds of message have no id to answer, and get `{ id: null, err }`
(`WorkerUnreadableReply`) instead: a message that arrives as a
`messageerror` because it could not be deserialized (an init whose
`modelBytes` failed to arrive, say), tagged `reason: 'messageerror'`; and,
untagged, a message whose `type` is `'init'`, `'stop'`, `'ponderSettings'`
or `'ponderNow'` but whose `id` is missing or not a string or number. Any
other message without a usable `id`, including a search (`{ fen, ... }`)
sent without one, gets no reply and is left to a host's own listeners.

`KomugiClient` always sends an `id`. It acts only on a `messageerror`
reply that arrives while its `init` is pending (the init is then the only
message it has sent that worker, and the only one with a transfer):
it fails that init at once with `worker-crash` instead of waiting out
`initTimeoutMs`. It ignores every other `{ id: null }` reply, since that
cannot be tied to one of its own messages. A `messageerror` carries no id,
so a host that posts its own transferable to the same worker cannot be told
apart from the init: if one of the host's messages fails to deserialize
while the client's `init` is pending, that `init` fails too.

## Hosting requirements

- The host serves the ONNX model file and the `onnxruntime-web` `.wasm`/
  `.mjs` build files referenced by `ortAssets`; this package never bundles
  or fetches them from anywhere else.
- Model verification uses `crypto.subtle`, which is only available in a
  secure context (`https:`, or `localhost` during development).
- Multi-threaded wasm execution needs cross-origin isolation on the page
  that creates the worker:

  ```
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
  ```

  Without these headers, `onnxruntime-web` still works, but falls back to
  a single-threaded backend.
- Under a Content Security Policy, the mate check's solver needs
  `'wasm-unsafe-eval'` in the `script-src` of the worker script's own response,
  as `onnxruntime-web` does. Without it `registerMateSolver()` answers
  `'failed'`, and the mate check stays off.
- Multi-threaded wasm without the `onnxruntime-web-use-extern-wasm`
  condition below (see Bundler configuration) can stall instead of
  failing outright — see that section for why.
- If a page later turns on these headers, a returning visitor's HTTP
  cache may still hold worker/asset files fetched before isolation was
  enabled, which the now-isolated page will refuse to use. Serving those
  files under a new URL (for example, a cache-busting filename suffix)
  forces a one-time refetch.
- A threaded wasm start that does not finish within `threadsTimeoutMs`
  (default 10 s) fails `init` with the typed error code `threads-timeout`
  instead of hanging forever. The host should persist the reply's
  `probeRecord` and start a *new* worker with `maxThreads: 1` — the failed
  worker cannot usefully retry itself, since the wasm runtime only reads
  its thread count once per worker. `KomugiClient` does this itself (see
  "Threads-timeout recovery" above) and takes `threadsTimeoutMs` as an
  option; with the raw protocol it is a field of the `init` message, and
  the worker answers a value that is not a number from 1 to 2147483647 ms
  with an error, as the client constructor does.
- A WebGPU adapter request, or a WebGPU session start (creation, warm-up
  and the probe's timing runs), that does not finish within 10 s counts as
  a WebGPU failure: `init` continues on wasm in the same worker. Importing
  the WebGPU build of `onnxruntime-web` does not count toward the 10 s;
  session creation does, including `onnxruntime-web`'s own fetch of the
  WebGPU `.wasm`. The reply's `probeRecord` is then flagged
  `webgpuTimedOut` and keeps later starts on wasm (without asking for the
  adapter again, if that was the step that stalled) for one day, after
  which WebGPU is tried again; records without the flag keep their 30-day
  lifetime. A rejecting adapter request counts as "no adapter".

## Developing

- Requires Node 22.18 or later, or 23.6 or later (for native TypeScript
  type stripping).
- `npm test` runs the suite. On a small or busy machine set
  `KOM_NO_PYTHON_TIMEOUT_MS` (see "Tests" below).
- `npm run build` emits the `dist/` directory published to npm.
- Some suites are fixture-backed and need fixture files exported by the
  Komugi repository's own Python tooling; they are not required to build
  or use the published package.
- `npm run typecheck:strict` runs the stricter, consumer-parity typecheck.

### Tests

Most of the fixture-backed suites read a small golden sample committed
under `test/fixtures/`, so `npm test` runs to green on a clean checkout
with no external fixture generation step and no Python interpreter
required. The handful of suites backed by a real ONNX model skip under
that default, with the reason `requires KOM_FULL_REGRESSION=1`, since no
model is committed to this package.

- `npm test` — the default suite against the committed fixtures; the
  ONNX-backed suites skip. Four suites type-check a small fixture project
  with `tsc`: they use `KOM_TSC` (set by `nix develop .#ci`, not `.#test`),
  else `typescript` installed under `node_modules`, else a `tsc` on `PATH`,
  and skip, saying so, when none is found (under `test:full` they fail
  instead). One test runs nearly the whole suite again, without Python, and
  fails if that takes more than 600 s. Where that is too short, set
  `KOM_NO_PYTHON_TIMEOUT_MS` to a longer time in milliseconds:
  `KOM_NO_PYTHON_TIMEOUT_MS=1800000 npm test` allows 30 minutes.
- `npm run test:full` — the same suite with `KOM_FULL_REGRESSION=1` and
  every fixture environment variable set (`KOM_MODEL` to an `.onnx` model
  and `KOM_ONNX_FIXTURE` to inputs and outputs for it); nothing skips. The
  repository's CI runs it against the released model with
  `ci/release/engine-full.sh`, which writes that fixture and points the
  other variables at the committed samples.
- `npm run test:pack` — the packaging-only suite under `test/pack/`,
  checking what actually ships in the published tarball.

## Bundler configuration

`onnxruntime-web`'s default browser build inlines the Emscripten
wasm-threads loader into the chunk that imports it. When that chunk is
the worker's own chunk, the inlined loader's pthreads re-run the
worker's own chunk on each thread instead of a dedicated loader file —
and because nothing throws, a threaded session can simply stall instead
of erroring. `onnxruntime-web`'s exports map offers a build that loads
that loader from a separate file behind the
`onnxruntime-web-use-extern-wasm` condition; a host enables it like this
(verified to move the threads loader out of the worker chunk in a
production build; not verified against a real threaded run):

```ts
// vite.config.ts (host-side, not this package)
import { defaultClientConditions, defineConfig } from 'vite';

export default defineConfig({
  resolve: {
    conditions: ['onnxruntime-web-use-extern-wasm', ...defaultClientConditions],
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web', '@komugi-ai/engine'],
  },
  worker: {
    format: 'es',
  },
});
```

- `worker: { format: 'es' }` is required too: this package's worker entry
  lazily `import()`s `onnxruntime-web` per backend, and only a module
  (`'es'`) worker bundle can split that out — Vite's default IIFE worker
  format inlines it, and the production build fails.
- `resolve.conditions` is spread with `...defaultClientConditions` rather
  than set to a bare array, because a plain `resolve.conditions` *replaces*
  Vite's default client conditions instead of extending them — omitting
  the spread silently drops Vite's own conditions, not just the ORT one.
- `optimizeDeps.exclude` matters independently: without it, Vite's
  dependency pre-bundler can pull `onnxruntime-web` (and this package)
  through a path that never sees the `resolve.conditions` override,
  reintroducing the inlined-loader problem through the back door.

For webpack 5 hosts: a run-time, non-literal `import()` of an ORT asset
URL needs `/* webpackIgnore: true */` (webpack hard-fails without it;
Vite only warns). This package's own code has no such import — the
worker loads `onnxruntime-web` through a bare specifier, not a URL
`import()` — so this only matters for a host wiring its own model URL.

## Integration guide

Hosting a release — the HTTP headers to serve, the optional CSP and
COOP/COEP headers and what they trade off, the backend ladder, the
failure contract, bundle size, the bundler requirement, and a
step-by-step checklist — is covered end to end in the integration guide:
[`packages/engine/docs/integration.md`](https://github.com/chessai/komugi/blob/main/packages/engine/docs/integration.md).
Installing this package also adds a local `komugi-assets` command (for
example in an npm script) that runs the same CLI the guide's `npx` form does.

## License

MIT — see [LICENSE](./LICENSE). See [NOTICE](./NOTICE) for third-party
credit, including gungi.js.
