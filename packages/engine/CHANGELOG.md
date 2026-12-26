# Changelog

## Unreleased

The mate check is now on by default on multi-threaded WebAssembly too, at every strength level, `casual` included. With
WebGPU and one-thread WebAssembly, on since 0.4.0, that is every backend. What a host must do, the limits and the cost
are the same as in 0.4.0, below. The engine also replies sooner, mostly on WebAssembly, because it remembers the
network's latest answers within a game. Upgrade the page and the worker together, as always.

- **When it is on.** `IN_TREE_MATE_BACKENDS.wasmMt` is now `true`, so `inTreeMate: 'auto'`, which `resolveLevel()`
  returns and a `level` request implies, turns the check on there. A search that fails on WebGPU and is retried on
  multi-threaded WebAssembly keeps it. `inTreeMate: false` still turns it off for one request, and a worker that has not
  registered the solver plays as before.
- **Strength.** In a self-play match at equal time per move on multi-threaded WebAssembly, against the same engine
  without the check, it scored +42.5 Elo (95% interval +10.2 to +75.5, 115 game pairs). The match ran on 4 threads in
  headless Chromium.
  - The conditions were those of the two matches in 0.4.0's notes. Each move had the time the engine without the check
    takes for about 400 simulations, under the `komugi` and `ligungi` rules, with pondering off. The match was played
    without the look, before the search, for the engine's own mate of up to five plies.
  - The same limits apply. Every game began after a draft played at random, used for two games with the engines changing
    sides, so the gain in a normal game was not measured and may be smaller. The match stopped when a sequential test
    accepted a gain, which tends to overstate its size.
  - `casual`, `sharp` and `awakened` use the check on this backend too, but nothing was measured for them.
- **Remembered network answers.** Within a game the worker keeps the network's latest answers, and takes a known one from
  memory instead of asking again. The search is the same, so replies come sooner; a search that its time cap ends gets
  more playouts done instead. A host need not do anything. See "Remembered network answers" in the README.
  - A move at `focused` took 0.73 of the time it took before on one-thread WebAssembly, 0.85 on four threads and 0.97 on
    WebGPU; at `casual` 0.84 on four threads and 0.89 on WebGPU. The draft gains most: on one thread it took 0.55. This
    is from two whole games with the released network, without pondering, in headless Chromium on one computer (WebGPU on
    an NVIDIA RTX 5070), beside other work. About 23 to 30% of the answers came from memory.
  - WebGPU gains little because a batch of one position takes nearly as long there as one of eight, so only a batch that
    is not needed at all saves time.
  - On one-thread WebAssembly a reply is the same with the memory and without it. On more threads and on WebGPU the last
    digits of an answer can depend on its batch, so now and then another move may be played, as between any two searches
    whose batches differ. On four threads that happened in 1 of 585 positions. In the two games above the move
    was the same in all of 190 positions on each backend.
  - What a ponder search has asked before the opponent moves is not lost when the engine must start a search of its own.
  - It takes at most about 6 MB in the worker, and is emptied with a new game and with another model, backend, number of
    threads, `rules` or `planeMapVersion`. `analyze()` has a memory of its own, so an analysis never changes a later move;
    that takes up to another 6 MB once it has been used.
  - New and optional: `stats.remembered`, how many of `stats.evaluations` came from memory. `stats.evaluations` means
    what it did, the positions whose network answer the search used, so it no longer equals the positions the network
    was asked for.
  - `answerMemory: false` on a `play()`, an `analyze()` or a search message leaves the memory out, for tests and
    comparisons.
  - A host that passes `WorkerEngine` an evaluator with each request must pass the same function every time, or nothing is
    remembered from one request to the next; `defaultBatchEvaluator()` returns a new one at every call. The evaluator must
    answer from the network's input (`encodeStatesBatch`) alone; with one that looks at more, send `answerMemory: false`.
- **Batches on WebAssembly.** They now hold just the positions the search asks about. Before, a batch of three was padded
  to four, as it still is on WebGPU. By itself this saves nothing, for such batches were rare; it matters because the
  remembered answers leave batches of any size. It changes no reply: an answer there is the same, to the last digit, in
  a batch of any size from two up.
- **Software WebGPU adapters.** One is refused again on current Chromium, which has moved the flag that marks it from the
  adapter to `adapter.info`. A browser whose only WebGPU adapter is a software one now starts on WebAssembly, as
  intended. Before, the engine first tried that adapter, which could cost about 10 s, and used it if it measured faster.
  Nothing changes with a real GPU or without WebGPU.

## 0.4.0

The engine can now look for short forced mates inside its search, and play a forced mate of its own of up to five plies
at once. Once a host has registered the solver in its worker file, this mate check is on by default for play at any
strength level, `casual` included, on WebGPU and on one-thread WebAssembly. "What a host must do", below, has the steps.
Upgrade the page and the worker together, as always.

- **What the mate check does.**
  - Each new position the search reaches after the draft is tested, in WebAssembly, for a forced mate by the side to
    move: at most five plies, every attacking move a check, up to 500 solver nodes. A position with a proven mate, or
    where the Marshal can be taken, counts as won instead of getting the network's estimate, and the result is passed up
    the tree. The engine then prefers a move that is proven to win, and avoids one that is proven to lose while another
    is left.
  - Before the search, when 0.3.0's tests have found no immediate win and no three-ply mate, the engine also looks for a
    mate of its own of at most five plies, and plays its first move at once. Such a reply has `stats.playouts` 0 and
    lists the move first in `topMoves`.
- **When it is on.**
  - `resolveLevel()` now returns `inTreeMate: 'auto'` at every level, `casual` included, and `KomugiClient.play()`
    takes the new field and passes it on. A `level` request sent straight to the worker counts as `'auto'` too.
  - The worker decides `'auto'` by the backend the search runs on: on for WebGPU and for one-thread WebAssembly, off for
    multi-threaded WebAssembly, where it has not been measured. A search retried on another backend after a failure is
    decided again there.
  - `inTreeMate: true` turns it on for one request on any backend, and `false` turns it off. Requests with their own
    `sims` or `maxMs` and without the field leave it off, and an analysis never runs it.
- **What a host must do.** If one of these is missing the check stays off: a search reports no error and answers as it
  does without the check.
  - Install this version for both the page and the worker. An older version has no `@komugi-ai/engine/mate` entry, so a
    worker file that imports it does not build, and an older worker ignores the new field.
  - Register the solver in the worker file: import `registerMateSolver` from `@komugi-ai/engine/mate` and call it. See
    "Running in a worker" in the README.
  - Spread `resolveLevel(level, ready.info)` into `play()`. A page that reads `LEVELS`, or passes on only `sims`,
    `batch` and `maxMs`, does not ask for the check.
  - Send the game's `history`. The check needs to know which positions have occurred, so it stays off without a
    `history` that leads to `fen`. It also needs the `komugi` or `ligungi` rules, and a game without a
    `scoreTerminal` hook.
- **Strength.** In self-play matches at equal time per move, against the same engine without the check, it scored
  +62.5 Elo on WebGPU (95% interval +19.5 to +107.6, 73 game pairs) and +70.4 Elo on one-thread WebAssembly (+27.0 to
  +116.2, 55 game pairs).
  - Each move had the time the engine without the check takes for about 400 simulations, so this is the strength
    near 400 simulations per move, the `focused` level's number. Each match ran until a sequential test accepted a gain,
    under the `komugi` and `ligungi` rules, with pondering off; the WebGPU one in headless Chromium, the other in Node.
  - Every match game began after a draft played at random, the same for both colours: each draft was used for two games,
    with the engines changing sides. The engine's own drafting is therefore not part of the result. The gain in a normal
    game was not measured and may be smaller.
  - A match that stops when it accepts a gain tends to overstate its size. Read the figures as evidence that the check
    helps, not as its exact worth.
  - `casual` (100 simulations), `sharp` (800) and `awakened` (1,600) use the check on the same backends, but nothing
    was measured for them.
  - The matches were played without the new look, before the search, for the engine's own mate of up to five plies.
- **Limits.**
  - The check finds only mates of at most five plies made of checks, within its node budget, at positions the search
    reaches. It does not use a proof near a repeated position or the ply limit.
  - It does not make the engine impossible to mate.
  - If the solver fails during a search, it is not asked again in that search.
- **Cost.**
  - The solver adds about 185 KB (67 KB gzipped) to the worker bundle of a host that registers it, and nothing to the
    bundle of one that does not.
  - The search code that uses it makes every worker bundle about 14 KB larger, minified (4.6 KB gzipped), with the
    solver registered or not.
  - Under a Content Security Policy the solver needs `'wasm-unsafe-eval'` in the worker's `script-src`, as
    onnxruntime-web already does.
  - The check makes a playout a little slower, so a search that runs into its time cap completes fewer of them. See
    "What `capMs` bounds" in the README.
  - The look for the engine's own mate also runs in a ponder search. It cannot be interrupted there, so a move request
    that arrives during it waits until it ends.
- **Reply and types.** A reply whose search ran the check has `stats.inTreeMate`. Its counts are for diagnosis, and its
  fields may change in any minor release. New exports of `@komugi-ai/engine`: `IN_TREE_MATE_BACKENDS`,
  `inTreeMateAutoOn`, and the types `InTreeMateMode`, `InTreeMateBackends` and `InTreeMateStats`. A host's test that
  compares `resolveLevel()`'s result with a literal must add `inTreeMate: 'auto'`.
- **Five-ply defence, for every host.** This one needs nothing registered, so replies can differ from 0.3.0 with the
  mate check off too. The test of the move about to be played (can the opponent force mate?) now looks five plies ahead
  first, up to 2,000 search nodes per move tested and 2,000 per turn. Unless that proves a mate, 0.3.0's three-ply test
  runs as before. The five-ply test is skipped within six plies of the ply limit. `config.dropMateDefence: false` turns
  both off.
- **Licences.** NOTICE now also covers what is compiled into the solver: the Rust standard library with its Unicode
  tables, hashbrown, dlmalloc and compiler_builtins.

## 0.3.0

Within the limits below, the engine no longer plays a move that lets the opponent force mate with a check, any reply
and a mating move, and it plays such a mate itself when it has one. These mates often start with a quiet-looking drop
that the search gives almost no visits, so it could miss them at any playout count. Upgrade the page and the worker
together, as always.

- After the search and the existing check for an immediate Marshal capture, the engine tests the move it is about to
  play: can the opponent give check so that every reply allows mate? If that is proven, the move is dropped, and the
  search's next choice is tested the same way, up to 500 search nodes per move and 2,000 per turn. A move the budget
  does not settle counts as passed, but a replacement is never played before the engine has also checked that no single
  reply to it wins (up to 3,000 positions per turn). If every move fails, or that second budget runs out, the engine
  plays the move 0.2.0 would have played.
- Before the search, the engine looks for the same mate for itself (up to 500 nodes) and plays it at once, as it
  already did with a move that wins immediately. Such a reply has `stats.playouts` 0 and lists the move first in
  `topMoves`.
- Both are on by default, so replies can differ from 0.2.0. Both are skipped during the draft, whenever
  `config.discovery` is `false`, and for a game with its own `scoreTerminal` hook. `config.dropMateDefence: false`
  (new) turns them off for one request; nothing else about the search changes then.
- New reply fields, all optional in the types: `stats.dropMate` (`'on'` or `'off'`), and, when it is on and
  `stats.tactical` is present, `stats.tactical.dropMateRefuted` (the moves dropped), `dropMateWitness` (our own mating
  move, or `null`) and `dropMateSkipped` (`'draft'`, `'hook'` or `null`). With `timing: true`, `stats.phases` has
  `dropMateMs`, except on a forced move. When `dropMateRefuted` is not empty, the move played can differ from
  `topMoves[0]`, as with `overridden`.
- It usually adds a few milliseconds to a move. Over 21,000 moves in random positions on a desktop, under the `komugi`
  and `ligungi` rules, 95% took under 23 ms and the slowest 112 ms. In the slowest cases we could construct, it took
  about 400 ms. The `gungijs` rules cost more: 95% under 32 ms, 260 ms at most, and about 800 ms in such cases. It is
  not cut short by `maxMs`, `moveNow()` or a stop, and it also runs at the end of a ponder search; see "What `capMs`
  bounds" in the README.
- A cached ponder result is used only for a request with the same `dropMateDefence`.

## 0.2.0

Fixes for the issues filed against 0.1.2 (#1 to #6) and the follow-ups from their review, mostly for pages that keep
one `KomugiClient` across games on single-threaded wasm. Upgrade the page and the worker together, as always.

### Upgrading from 0.1.x

- Node 22.18 or later on Node 22, or 23.6 or later, for the package's Node tooling (`engines`); the engine itself
  still runs in the browser.
- `onnxruntime-web` must be 1.31.x (peer range `~1.31.1`).
- `makeOrtSessionFactory` given a model URL now requires `options.sha256`, or takes bytes you have verified.
- `new KomugiClient(...)` throws a `RangeError` for a timer option outside its range, and for a `threadsTimeoutMs`
  that is not below `initTimeoutMs`. `play()` rejects a `maxMs` that is not finite or is above 2147483647.
  The worker fails an `init` whose `threadsTimeoutMs` is outside 1 to 2147483647 ms.
- `stop()` with nothing pending now ends the worker's pondering and drops its results and the game's bias table: call
  it when abandoning a game, not between moves of a game that continues. `stop()` while a play is waiting for the
  worker to start no longer ends the start-up, and `stop()` and `retry()` after `dispose()` do nothing.
- Send `history` with every play: the search's bias table is cleared when a new game starts, and a takeback counts as
  one.
- New worker message `ponderAbandon`; new worker replies `{ id: null, err }` (`WorkerUnreadableReply`); new
  `ponderNow` reasons `already_pondered` and `search_pending`. A host's own messages to the worker must not use the
  engine's message `type`s.
- `validateFen` (and so `parseFen`, `canonicalFen`, `boardFromFen` and play requests) rejects FENs that contradict
  themselves. `Game.play` checks moves under the game's own rules profile and rejects every move once the game has
  ended by the rules; a play request whose `history` goes on past the end is searched without it.
- A model download without a size in its card is limited to 128 MiB.

### Changes

- The ponder cache keeps only the current ponder session (at most `k` entries). It used to keep the search tree of
  every reply the engine did not predict for the life of the worker, tens of MB per move. (#1)
- Pondering no longer blocks the worker on single-threaded wasm. A ponder search now yields to the worker's message
  loop before each batch, so a move request that arrives while the engine is pondering stops it after the current
  batch instead of waiting for the whole ponder search, which could make the move time out. (#2)
- The tactical check after the search, which keeps the engine from playing a move that allows an immediate Marshal
  capture, now checks the move the search would play, and each replacement if that move is refuted, before anything
  else (only the existing 20,000-step limit can cut that short). The rest of the check stops at `maxMs`, at
  `moveNow()` or a stop, and is skipped by ponder searches, so a move request that arrives as a ponder search ends no
  longer waits for a full check either. It used to run up to about 1.5 s past `maxMs` on a desktop and, in many
  middlegame positions, never reach the chosen move, so the engine could play a move that loses its Marshal. When
  the check is cut short, the reply and `stats.tactical` can differ from 0.1.2 (a pondered reply reports
  `truncated` with far fewer transitions); complete checks give the same result as before. (#3)
- WebGPU start-up is bounded. `requestAdapter()`, and starting the WebGPU session (creation, warm-up and the timing
  runs), each give up after 10 s and fall back to wasm. Importing the WebGPU module does not count toward the 10 s;
  the runtime's `.wasm` download during session creation does. The `probeRecord` written after such a timeout keeps
  the device on wasm for one day (it carries `webgpuTimedOut: true`), and so do any thread-failure marks written by
  the same start-up; other records still last 30 days. A rejecting `requestAdapter()` now falls back to wasm instead
  of failing init. Without `ortAssets.webgpu`, the worker no longer calls `requestAdapter()` at all. Custom hosts:
  `ProbeOptions.webgpuTimeoutMs`, `SessionFactory.loadWebgpu`, `BackendRecord.webgpuTimedOut`, and `release()` on
  `ProbeSession` and `OrtSession` are new, all optional. (#4)
- The search's bias table is cleared when a new game starts: a play whose `history` has fewer than two moves, whose
  `start` differs, or whose `history` does not extend the previous play's (compared as canonical SAN, so a takeback
  also counts as a new game), and after a re-init to another model or backend. The first reply of a new game is now
  the same as from a fresh worker. Within a game the table is capped at 50,000 entries: before each search, pondering
  included, it drops first the entries that were never updated, oldest first, then those whose last update is oldest.
  Once the cap drops entries that hold corrections, replies can differ from the Python reference. The engine's own
  snapshots of the table are copy-on-write, so a move no longer deep-copies it several times. Plays without `history`
  (or with one that does not replay to its `fen`), and analyses, leave the table alone. A play the engine rejects
  before searching (an invalid `fen`, `sims`, `batch` or `maxMs`, or a position with no move) changes nothing, and a
  waiting ponder result survives it. (#5)
- `KomugiClient.stop()` while a play is still waiting for the worker to start now settles only that play as
  `stopped`. The start-up, and its runtime and model downloads, carry on, and the next play uses them. `stop()` with
  no play pending leaves the start-up alone too. `stop()` during a search that was already sent still ends the
  worker, as before. After a `stop()` during start-up, `state` stays `'starting'`, and a start-up that later fails
  latches `failed` as usual. (#5)
- `KomugiClient` checks its timer values. The constructor throws a `RangeError` for `initTimeoutMs`,
  `moveTimeoutMs` or `stopGraceMs` outside 1 to 2147483647 ms, or `moveTimeoutGraceMs` outside 0 to 2147483647 ms,
  and `play()` rejects a `maxMs` that is not finite or is above 2147483647 (with `sims`, 0 is allowed). Such values
  used to time the move out at once and restart a healthy worker. (#5)
- A worker crash reported as a browser `ErrorEvent` now keeps its message, file and line in the failure instead of
  "worker error". `stop()` and `retry()` after `dispose()` do nothing instead of throwing. (#5)
- `loadModel` limits the download for a card without `assets.onnx.bytes` to `MAX_UNSIZED_MODEL_BYTES` (128 MiB, a
  new export). It cancels the download as soon as it passes the limit, or before reading when `Content-Length` is
  already larger, and fails `model-fetch`; it used to read until the server stopped. Cards with `bytes`, which every
  released card has, are unchanged. When it cancels a body (here, or when a body is longer than the card's `bytes`)
  it no longer waits for the cancel to settle, so a stream whose cancel never settles cannot hang it. With a known
  size it copies the body into one buffer as it arrives, holding the model once instead of as chunks plus their
  joined copy: allocated in full from the card's `bytes`, and from a `Content-Length` (which may lie) started at no
  more than 8 MiB and grown as the body arrives. A failed allocation fails `model-fetch` (it was `init-failed`). The
  worker's own fetch does the same. (#5)
- The worker answers two kinds of message it used to drop, with `{ id: null, err }` (the new
  `WorkerUnreadableReply` type): a message that arrives as a `messageerror` because it could not be deserialized (for
  example an init whose `modelBytes` failed to arrive), tagged `reason: 'messageerror'`, and, untagged, a message
  whose `type` is `'init'`, `'stop'`, `'ponderSettings'` or `'ponderNow'` but has no string or number `id`. A page
  that matches replies by id ignores both, as earlier clients do. Every other message without a usable `id` (a host's
  own `{ fen }` or `{ id: {...} }` objects included) still gets no reply. `KomugiClient` fails a pending init with
  `worker-crash` on a `messageerror` reply at once instead of waiting out `initTimeoutMs`, and ignores every other
  `{ id: null }` reply. `WorkerScopeLike.addEventListener` also takes `'messageerror'` now, and the host acts only on
  events whose `type` is `'messageerror'`. (#5)
- `KomugiClientOptions` takes `threadsTimeoutMs`, which the README's threads-timeout recovery already pointed to but
  only the raw `init` message had. The client sends it with every init, including the one-thread restart after a
  threads-timeout, and the constructor throws a `RangeError` for a value outside 1 to 2147483647 ms or not below
  `initTimeoutMs` (60 s by default), since the init would always time out first. Without it the init message is
  unchanged and the worker keeps its 10 s default. The worker checks the `init` message's `threadsTimeoutMs` the same
  way and answers a value that is not a number from 1 to 2147483647 ms with an error. It used to pass the value to the
  timer unchecked, so 0, a negative number, `NaN` or `Infinity` failed a threaded start with `threads-timeout` at once
  and left the failure mark that keeps the device on one thread. (#5)
- `makeOrtSessionFactory` no longer hands a model URL to onnxruntime-web unchecked. Given a URL it now requires
  `options.sha256` (64 hex digits; its TypeScript signature requires it, and it throws a `TypeError` without it),
  fetches the model once (`options.fetch`, default `fetch`), checks the digest and creates both sessions from the
  verified bytes; a failed fetch or a mismatch rejects `createWasm()`/`createWebgpu()` with `code: 'model-fetch'` or
  `'sha-mismatch'`. It also takes the model as bytes the caller has verified, checked too when `sha256` is given. It
  keeps its own copy of the model and gives each session a fresh copy, so it works with `env.wasm.proxy = true`, where
  onnxruntime-web transfers the model's buffer, and never empties the caller's bytes. Custom hosts that passed only a
  URL must add `sha256`; nothing in this package or `KomugiClient` calls it. (#5)
- The worker's own fetch of `modelUrl` (an init without `modelBytes`, as for a released model or one without
  `bytes`) has the same 128 MiB limit. It fails the init `model-fetch` before reading when `Content-Length` is over
  the limit, cancels a streamed body as soon as it passes it, and rejects a larger non-streamed body, all before
  hashing; it used to read the whole body first. An error while reading the body is now also `model-fetch` (it was
  `init-failed`). The injectable `WorkerHostOptions.fetch` may now return `headers` and a `body` that is a
  `ReadableStream` or any `AsyncIterable<Uint8Array>`; one that returns only `ok`, `status` and `arrayBuffer()` still
  works. A `body` that is not a WHATWG stream but is async-iterable (node-fetch v2's Node Readable, say) is read chunk
  by chunk within the same limit and destroyed as soon as it passes it (or, before reading, when `Content-Length` is
  over it); only a `body` that is neither is read with `arrayBuffer()`, checked after reading. `makeOrtSessionFactory`'s
  own fetch of a model URL has the same limit and rejects `model-fetch` beyond it, and its `options.fetch`, like
  `loadModel`'s `fetch`, may return such a `body` too. `loadModel` reads such a body the same way; it used to fail
  `init-failed`. (#5)
- Custom hosts that send `ponderNow`: it answers `already_pondering` only while a ponder session is running. Once
  the session has ended (every predicted reply searched, an evaluator error, or stopped by `hidden`/`discharging`),
  `ponderNow` keeps the results already cached and searches only the predicted replies still missing; when none is,
  it starts nothing and answers `{ started: false, reason: 'already_pondered' }` (a new `reason` value). It used to
  answer `already_pondering` after a session that ended on its own, and after one stopped by `hidden`/`discharging`
  it searched every predicted reply again, dropping the cached results meanwhile. (#5)
- Custom hosts that send `ponderNow`: while a search request is queued or running (including one still waiting for
  an `init`), `ponderNow` starts nothing and answers `{ started: false, reason: 'search_pending' }` (a new `reason`
  value). It used to start a ponder session that then ran alongside that search, on the same evaluator. The search's
  own reply starts pondering as usual. (#5)
- A ponder session that replaces one still finishing its last batch of evaluator calls (after a ponder hit with `k`
  of 2 or more, or a `ponderNow` after `hidden`/`discharging` stopped a session) now waits for that batch before
  its own first batch, and the next move request waits for both. With an asynchronous backend (WebGPU) the two
  sessions' batches, or the old session's batch and the move request's search, could run at the same time. (#5)
- Custom hosts that send a search request while another is still running: the queued request no longer waits for
  the whole ponder session the running search's reply starts; that session stops before its first batch.
  (`KomugiClient` sends one request at a time.) (#5)
- Custom hosts that send `init` again to a running worker: before the new `init` runs, the worker stops any ponder
  session, drops the ponder results and the standing position built with the old evaluator (from then on `ponderNow`
  answers `no_prior_reply` until the next reply), and waits for the session's batch of evaluator calls in flight; a
  batch that never settles holds up the `init`, as it would a search. A ponder result is also
  keyed by the backend and model its session started on. A session that finished after a re-init to another model
  used to be stored under the new model and could be played as a pondered reply. (#5)
- A search request the engine rejects before searching (an invalid `fen`, `sims`, `batch`, `maxMs`, `level` or
  progress option, or a position with no move) no longer stops a running ponder session, so its results can still
  be hits. A request stops pondering once it has passed those checks, when it leaves the queue. (#5)
- `Game.play(id)` checks the move against the game's own rules. Under `ligungi` (or a `RulesConfig` with
  `selfExposureFilter`, `archerElbowBlocking` or all-or-nothing betrayal) it used to accept a move that is only legal
  under the default rules, such as one that exposes the mover's own Marshal; it now throws
  `No legal move for action <id>`, as for any other illegal id, and leaves the game unchanged. `decodeAction` takes
  an optional third `rules` argument (default `'komugi'`, as before). The engine's search, which only plays moves from
  `validMoves()`, is unaffected and no slower. (#5)
- `forEachBoardMove` and `forEachArataMove` are reentrant: their callback may call `isStalemate`, `isCheckmate`,
  `isGameOver`, `Game.validMoves`, `decodeAction`, `generateRecords` or the emitters themselves, on any board. Such a
  callback used to cut the outer call short (it could emit one move and then throw an internal value), and the
  `struct` it was handed could change under it. (#5)
- Documented, unchanged: under `ligungi` (no ply cap), the network's turn-clock input reaches 1 at ply 512 and stays
  there, and its no-progress input reaches 1 only after 512 plies without a capture, betrayal or arata and drops back to
  0 at the next one, both as in the training encoder. 1 is just past the largest value the network was trained on
  (511/512, since training games end at ply 512). A ligungi game nearing ply 512 already looks to the network like a
  capped game about to be drawn, and the moves-left term stops steering once the moves-left estimate bottoms out near 0.
  See "Using KomugiClient" in the README. (#5)
- Faster rules under `ligungi` (or any `RulesConfig` with `selfExposureFilter`): `validMoves()` no longer searches for
  checkmate or stalemate once it has a legal move, and the escape search behind `isCheckmate`, `isStalemate`,
  `isGameOver` and `winState()` no longer re-checks moves the self-exposure filter already passed. Results are
  unchanged; `validMoves()` takes about a third less time there. (#5)
- `validateFen` rejects a tower whose pieces are not single piece letters, such as `|fd:D|` or `|:|`, which it used
  to accept and `parseFen` then rejected: the two now agree on every string. (#5)
- A FEN whose hand lists the same piece twice (`D1D1/-`) is rejected (`[repeated piece]`) by `validateFen`, and so by
  `parseFen`, `canonicalFen`, `boardFromFen` and a play request. It used to be accepted, with the last count kept and
  every drop of that piece generated twice. (#5)
- `validateFen` (and so `parseFen`, `canonicalFen`, `boardFromFen` and a play request) also rejects well-formed FENs
  that contradict themselves: a move number below 1 or above 2147483647; an empty drafting field; a 3-piece tower in modes 0 to 2; a
  Marshal with a piece on top of it; a Marshal on a tower in modes 0 and 1 (from mode 2 it may stack); more than one
  Marshal of a colour, counting the board and the hand (none is fine: it was captured); a Marshal in hand while its
  side is not drafting; one side drafting while the other is to move, such as `-/- b 3 w 1`; and a drafting side with
  nothing in hand. Some of these had no legal move without being over, and a play request for them failed with the
  search's internal `no legal actions` error (under `ligungi`, the Marshal cases failed with the move filter's
  internal errors); they now fail with `Invalid FEN: ...` before any search. `validateFen` checks each FEN's own
  consistency, not that a game can reach the position: one no game reaches can still pass (for example, Black pieces
  in White's home ranks during the draft), and if its search runs into a position with no move, the play fails with
  an error reply (`a non-terminal position reported no legal action ...`), depending on the budget. The engine
  answers every FEN it is sent with a reply, never by throwing. (#5)
- The `onnxruntime-web` peer range is now `~1.31.1` (was `^1.31.0`): 1.31.1 is the version the package is tested
  with. `komugi-assets` copies that release's runtime files by name, and the worker relies on its `wasm`/`webgpu`
  entry points and module shape, any of which a later minor version may change. (#6)
- `engines` now admits Node 22.18 or later on Node 22, and 23.6 or later (`>=22.18.0 <23 || >=23.6.0`; was `>=20.0.0`,
  and Node 20 is past end of life). Run from a checkout with no build, `komugi-assets` loads the TypeScript sources,
  which needs Node's type stripping, on by default from Node 22.18 and 23.6 (Node 22.6 to 22.17 and 23.0 to 23.5 need
  `--experimental-strip-types`). This affects only the Node tooling; the engine runs in the browser as before. CI tests
  Node 22 and 24. (#6)
- New worker message `{ id, type: 'ponderAbandon' }`, answered `{ id, wasPondering }`: the worker aborts the running
  ponder session (it ends within about one batch of evaluator calls) and drops the ponder results and the standing
  position, so `ponderNow` answers `no_prior_reply`. It also clears the search's bias table and forgets the previous
  play's `history`, as a new game does, so the next request is answered as by a fresh worker. The worker, its model
  and the ponder settings stay. A search already pending when it arrives (queued, running or waiting for init) runs on
  the table it had and replies as usual; the table is cleared once it has replied, along with any pondering that reply
  started. A worker from 0.1.2 or earlier answers it with `{ id, err: 'unknown message type: ponderAbandon' }` and
  keeps pondering.
- `KomugiClient.stop()` also ends the worker's pondering. With no play pending (as after a reply, when a host
  abandons the game) it used to do nothing, and the ponder session the last reply started kept using the CPU or GPU
  until the next play or until its searches finished. Now, with the worker ready and no search sent, `stop()` sends
  `ponderAbandon`: the session ends within about one batch of evaluator calls and its results are dropped, so the
  next move gets no pondered result, even if it is the predicted reply. The game's bias table and recorded `history`
  are dropped too, so the next game starts exactly as on a fresh worker, whatever its first `history`. Call `stop()`
  when abandoning a game, not between the moves of a game that continues: there it costs the next move its pondered
  result and the corrections from the moves before. The worker is not terminated, the model and the ponder settings
  stay, and the next `play()` needs no new init. `stop()` while the worker is still starting leaves the init alone,
  and `stop()` during a search already sent still terminates the worker, as before. Hosts that already call `stop()`
  only when a game is abandoned need no change. With a worker from 0.1.2 or earlier, `stop()` behaves as before (the
  client ignores the worker's error reply).
- `Game.play(id)` accepts exactly the ids `validMoves()` returns: once the game has ended by the rules (checkmate,
  stalemate, fourfold repetition, insufficient material, a captured Marshal) it rejects every move, under every
  profile, throwing `No legal move for action <id>` as for an illegal id and leaving the game unchanged. It used to
  apply any move the move generator still produced there, although `validMoves()` was empty. The 512-ply cap is
  unchanged: `play()` and `validMoves()` ignore it, and `winState()` scores it. A play request whose `history` goes on
  after the game ended by the rules is now treated like any other history the engine cannot replay: the engine searches
  `fen` without the history (`stamp: 'mismatch'`), or answers with an error if `fen` is itself over; it used to replay
  such a history and search on. A `history` that reaches the ply cap still gets `turn_cap`, even if the game ends by the
  rules after the cap. The search is unaffected.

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
