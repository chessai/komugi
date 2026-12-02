// The bounded model download shared by the worker's own fetch of `modelUrl`
// (worker_host.ts) and makeOrtSessionFactory's fetch of a model URL
// (backend.ts), and the size limit loadModel also applies to a card without
// `assets.onnx.bytes`. No imports: a leaf, so the worker gets it without
// the loader.

// The most a model download with no declared size may be: 128 MiB, about
// 28 times the released model (4,741,716 bytes). Re-exported from
// model_loader.ts (the public name).
export const MAX_UNSIZED_MODEL_BYTES = 128 * 1024 * 1024;

// The fields of a fetch `Response` read here. `headers` and `body` are
// optional: a response without `body` is read with `arrayBuffer()`.
export interface ModelResponseLike {
  ok: boolean;
  status: number;
  arrayBuffer(): Promise<ArrayBuffer>;
  headers?: { get(name: string): string | null };
  body?: ReadableStream<Uint8Array> | null;
}

export interface ModelFetchFn {
  (url: string): Promise<ModelResponseLike>;
}

function modelFetchError(message: string): Error & { code: string } {
  const error = new Error(message) as Error & { code: string };
  error.code = 'model-fetch';
  return error;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

// Starts a stream or reader cancel without waiting for it: a cancel that
// never settles (an injected or polyfilled stream) must not hang the
// download. A rejection or throw is ignored.
export function cancelInBackground(target: { cancel(): Promise<void> } | null | undefined): void {
  try {
    void target?.cancel().catch(() => undefined);
  } catch {
    // ignored: the download fails or finishes regardless
  }
}

function tooLargeError(url: string): Error & { code: string } {
  return modelFetchError(`model at ${url} is larger than ${MAX_UNSIZED_MODEL_BYTES} bytes, the limit for a model download with no declared size`);
}

// Fetches `url` and reads its body with readModelBody. Every failure
// rejects with an Error whose `code` is 'model-fetch'.
export async function fetchModelBytes(doFetch: ModelFetchFn, url: string): Promise<Uint8Array<ArrayBuffer>> {
  let response: ModelResponseLike;
  try {
    response = await doFetch(url);
  } catch (error) {
    throw modelFetchError(`model fetch failed for ${url}: ${errorMessage(error)}`);
  }
  if (!response.ok) throw modelFetchError(`model fetch for ${url} returned status ${response.status}`);
  return readModelBody(response, url);
}

// Reads a model body bounded by MAX_UNSIZED_MODEL_BYTES: a Content-Length
// over the limit is refused before reading, a streamed body is cancelled
// as soon as it passes it, and a non-streamed body over it is rejected,
// each with code 'model-fetch', before the caller hashes anything.
export async function readModelBody(response: ModelResponseLike, url: string): Promise<Uint8Array<ArrayBuffer>> {
  const encoding = response.headers?.get('content-encoding') ?? null;
  const declared = encoding === null || encoding === 'identity' ? Number(response.headers?.get('content-length') ?? NaN) : NaN;
  if (Number.isFinite(declared) && declared > MAX_UNSIZED_MODEL_BYTES) {
    cancelInBackground(response.body);
    throw tooLargeError(url);
  }
  const reader = response.body?.getReader();
  if (reader === undefined) {
    let raw: ArrayBuffer;
    try {
      raw = await response.arrayBuffer();
    } catch (error) {
      throw modelFetchError(`model read failed for ${url}: ${errorMessage(error)}`);
    }
    if (raw.byteLength > MAX_UNSIZED_MODEL_BYTES) throw tooLargeError(url);
    return new Uint8Array(raw);
  }
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    let next: ReadableStreamReadResult<Uint8Array>;
    try {
      next = await reader.read();
    } catch (error) {
      throw modelFetchError(`model stream failed for ${url}: ${errorMessage(error)}`);
    }
    if (next.done) break;
    if (loaded + next.value.byteLength > MAX_UNSIZED_MODEL_BYTES) {
      cancelInBackground(reader);
      throw tooLargeError(url);
    }
    chunks.push(next.value);
    loaded += next.value.byteLength;
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}
