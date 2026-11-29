// Text-content checks for the model-bytes-by-postMessage documentation:
// the README's raw worker protocol bullets and "Loading a model" section,
// and the integration guide's CSP row and paragraph. No network, no
// browser.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const README_PATH = new URL('../README.md', import.meta.url);
const GUIDE_PATH = new URL('../docs/integration.md', import.meta.url);

const readme = readFileSync(README_PATH, 'utf8');
const guide = readFileSync(GUIDE_PATH, 'utf8');

const norm = (s: string): string => s.replace(/\s+/g, ' ');

const MODEL_URL_BULLET =
  "`modelUrl` / `modelSha256` — the URL of the ONNX model, and the expected SHA-256 digest of its bytes. Without `modelBytes` the worker fetches the model itself and verifies the digest before building a session; a mismatch never reaches inference.";

const MODEL_BYTES_BULLET =
  "`modelBytes` (optional) — the model itself as an `ArrayBuffer`, best moved with the message's transfer list (`worker.postMessage(message, [message.modelBytes])`). The worker verifies it against `modelSha256` and fetches nothing; `modelUrl` is still required. A host with its own `makeInitEnv` should prefer `request.modelBytes` and check its SHA-256 the same way.";

const OWNERSHIP_PARAGRAPH =
  "**Ownership.** `model.bytes` holds the verified model bytes and `model.url` is the model's own asset URL. `KomugiClient` posts a fresh copy of `model.bytes` to every worker it starts with `postMessage`, moving the copy's buffer in the transfer list, so the page keeps its own copy for worker restarts after `stop()`, `retry()` or a crash. The worker checks the copy's SHA-256 and fetches nothing. The page holds the model in memory, briefly twice while a copy is posted. `dispose()` calls `model.release()`, which empties `model.bytes` and every view of its buffer: copy the bytes first if you need them, and never release a model while a client may still start a worker. A worker started for a released model, or for a model without `bytes`, fetches `model.url` and checks its SHA-256 instead, which needs `connect-src` for that URL in the worker's policy. One loaded model serves one client: to build another client, call `loadModel` again. A host that never builds a client from an `'ok'` result calls `result.model.release?.()` itself.";

const CUSTOM_TRANSPORTS_PARAGRAPH =
  "**Custom transports.** `JSON.stringify(model)` writes out every byte of `model.bytes`; leave `bytes` out of anything you log. A `createWorker` wrapper should pass the second `postMessage` argument (the transfer list) on to the real worker; one that drops it still works, with the buffer copied instead of moved. A wrapper that relays messages as JSON cannot carry the bytes: give its client a model without them (`{ ...model, bytes: undefined }`), and the worker fetches `model.url`.";

const CSP_PARAGRAPH =
  "**Content Security Policy.** For a model from `loadModel` that has not been released, the worker receives the model as bytes and fetches nothing for it, so no policy needs `blob:` for the model. The worker still loads onnxruntime-web: its `.mjs` (`script-src`), its `.wasm` (`connect-src`, plus `'wasm-unsafe-eval'` in `script-src`) and, with more than one thread, worker threads started from the `.mjs` URL (`worker-src`, or `script-src` when neither `worker-src` nor `child-src` is set). Serve the onnxruntime-web files from the page's own origin, as `komugi-assets` lays them out: with more than one thread and a cross-origin `.mjs`, onnxruntime-web loads it through a `blob:` URL of its own, which would need `blob:` in `script-src` and `worker-src`. A worker loaded from a non-blob URL gets its policy from its own script response, not from the page. These rules are not yet verified in a browser; please confirm them in yours before relying on them.";

const GUIDE_CSP_PARAGRAPH =
  "**If you have a CSP**, add `'wasm-unsafe-eval'` to `script-src`, as in the example row above. The page hands the worker the verified model as bytes, so no policy needs `blob:` for the model, and `connect-src 'self'` covers the model card and model (fetched by the page) and the onnxruntime-web `.wasm` (fetched by the worker) when they are served as above. CSP is a **recommended example, not a required header**: a host with no CSP needs nothing here, and pasting the whole example policy over an existing one can break the host's own inline or third-party scripts.";

function loadingAModelSection(): string {
  const start = readme.indexOf('\n## Loading a model\n');
  assert.ok(start >= 0, 'README has a "Loading a model" section');
  const next = readme.indexOf('\n## ', start + 1);
  return next >= 0 ? readme.slice(start, next) : readme.slice(start);
}

test('README raw worker protocol modelUrl/modelSha256 bullet', () => {
  assert.ok(norm(readme).includes(norm(MODEL_URL_BULLET)));
});

test('README raw worker protocol modelBytes bullet', () => {
  assert.ok(norm(readme).includes(norm(MODEL_BYTES_BULLET)));
});

test('README Loading a model Ownership paragraph', () => {
  assert.ok(norm(readme).includes(norm(OWNERSHIP_PARAGRAPH)));
});

test('README Loading a model Custom transports paragraph', () => {
  assert.ok(norm(readme).includes(norm(CUSTOM_TRANSPORTS_PARAGRAPH)));
});

test('README Loading a model Content Security Policy paragraph', () => {
  assert.ok(norm(readme).includes(norm(CSP_PARAGRAPH)));
});

test('guide If you have a CSP paragraph', () => {
  assert.ok(norm(guide).includes(norm(GUIDE_CSP_PARAGRAPH)));
});

test('README Loading a model section mentions the new model-bytes delivery', () => {
  const section = loadingAModelSection();
  for (const needle of ['model.bytes', 'postMessage', 'release()', 'dispose()', 'connect-src']) {
    assert.ok(section.includes(needle), `section is missing ${JSON.stringify(needle)}`);
  }
});

test('guide carries the CSP table row text', () => {
  assert.ok(guide.includes("script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'"));
});

test('old blob-URL sentences are gone', () => {
  assert.ok(!norm(readme).includes(norm("The returned `model.url` is a `blob:` URL")));
  assert.ok(!norm(readme).includes(norm('The worker fetches the model from a `blob:`')));
  assert.ok(!norm(guide).includes(norm('`blob:` to `connect-src`')));
});
