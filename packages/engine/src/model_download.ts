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
// optional. A `body` that is a WHATWG stream or async-iterable (a Node
// Readable) is read chunk by chunk; without one, `arrayBuffer()` is used.
export interface ModelResponseLike {
  ok: boolean;
  status: number;
  arrayBuffer(): Promise<ArrayBuffer>;
  headers?: { get(name: string): string | null };
  body?: ReadableStream<Uint8Array> | AsyncIterable<Uint8Array> | null;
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

// From a Content-Length (which may lie) the buffer starts at most this big
// and grows, so a header cannot make a phone allocate the limit up front.
const INITIAL_UNTRUSTED_BYTES = 8 * 1024 * 1024;

function allocate(size: number): Uint8Array<ArrayBuffer> {
  try {
    return new Uint8Array(size);
  } catch (error) {
    throw modelFetchError(`could not allocate ${size} bytes for the model: ${errorMessage(error)}`);
  }
}

// Collects a streamed body, copying each chunk into one buffer as it
// arrives. `size` is the declared size: with `exact` (a card's `bytes`) the
// buffer is allocated in full up front; otherwise (a Content-Length) it
// starts at min(size, 8 MiB) and doubles as needed, landing on `size` when
// the body fits it, so a lying header costs at most about twice what
// arrived. Without a usable size, each chunk is copied as it arrives and
// the copies are joined at the end. Either way a source may reuse a chunk's
// buffer once it is pushed, and `bytes()` is a tight copy of what arrived.
// Every allocation
// failure is an Error with code 'model-fetch'.
export class BodyCollector {
  private buffer: Uint8Array<ArrayBuffer> | null;
  private readonly hint: number | null;
  private readonly chunks: Uint8Array[] = [];
  private size = 0;

  constructor(size: number | null, exact = false) {
    const usable = size !== null && Number.isInteger(size) && size > 0;
    this.hint = usable ? size : null;
    this.buffer = usable ? allocate(exact ? size : Math.min(size, INITIAL_UNTRUSTED_BYTES)) : null;
  }

  get loaded(): number {
    return this.size;
  }

  push(chunk: Uint8Array): void {
    if (this.buffer === null) {
      // Copied now: a source may reuse the chunk's buffer for the next one.
      const copy = allocate(chunk.byteLength);
      copy.set(chunk);
      this.chunks.push(copy);
      this.size += chunk.byteLength;
      return;
    }
    const needed = this.size + chunk.byteLength;
    const buffer = needed > this.buffer.byteLength ? this.grow(this.buffer, needed) : this.buffer;
    buffer.set(chunk, this.size);
    this.size = needed;
  }

  bytes(): Uint8Array<ArrayBuffer> {
    const buffer = this.buffer;
    if (buffer !== null && this.size === buffer.byteLength) return buffer;
    const out = allocate(this.size);
    if (buffer !== null) {
      out.set(buffer.subarray(0, this.size));
      return out;
    }
    let offset = 0;
    for (const chunk of this.chunks) {
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return out;
  }

  private grow(current: Uint8Array<ArrayBuffer>, needed: number): Uint8Array<ArrayBuffer> {
    let next = current.byteLength * 2;
    if (this.hint !== null && needed <= this.hint) next = Math.min(next, this.hint);
    next = Math.max(needed, Math.min(next, MAX_UNSIZED_MODEL_BYTES));
    const bigger = allocate(next);
    bigger.set(current.subarray(0, this.size));
    this.buffer = bigger;
    return bigger;
  }
}

// Releases a body, or a reader of one, without waiting: `cancel()` for a
// WHATWG stream or reader, else `destroy()` (a Node Readable has no
// `cancel()`). A cancel that never settles (an injected or polyfilled
// stream) must not hang the download; a rejection or throw is ignored.
export function cancelInBackground(target: unknown): void {
  if (typeof target !== 'object' || target === null) return;
  const { cancel, destroy } = target as { cancel?: unknown; destroy?: unknown };
  try {
    if (typeof cancel === 'function') {
      void Promise.resolve((cancel as () => unknown).call(target)).catch(() => undefined);
    } else if (typeof destroy === 'function') {
      (destroy as () => unknown).call(target);
    }
  } catch {
    // ignored: the download fails or finishes regardless
  }
}

function isArrayBuffer(value: unknown): value is ArrayBuffer {
  return Object.prototype.toString.call(value) === '[object ArrayBuffer]';
}

// A chunk as bytes: a Uint8Array (a Node Buffer is one) as is, any other
// view or an ArrayBuffer wrapped; anything else (text, say) is an error.
function asBytes(value: unknown): Uint8Array {
  if (value instanceof Uint8Array) return value;
  if (ArrayBuffer.isView(value)) return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
  if (isArrayBuffer(value)) return new Uint8Array(value);
  throw modelFetchError(`the model body yielded a ${typeof value} chunk, not bytes`);
}

type Chunk = { done: true } | { done: false; value: Uint8Array };

// Reads a body chunk by chunk, whatever kind it is: a WHATWG stream
// through its reader, else any async-iterable body (node-fetch v2's Node
// Readable, some polyfills). `stop()` releases the body without waiting.
export interface ChunkSource {
  next(): Promise<Chunk>;
  stop(): void;
}

// A ChunkSource for `body`, or undefined when it is missing or neither a
// stream nor async-iterable; the caller then reads it with `arrayBuffer()`,
// which can only be checked against the limit after reading.
export function chunkSourceOf(body: unknown): ChunkSource | undefined {
  if (typeof body !== 'object' || body === null) return undefined;
  if (typeof (body as { getReader?: unknown }).getReader === 'function') {
    const reader = (body as ReadableStream<unknown>).getReader();
    return {
      async next(): Promise<Chunk> {
        const result = await reader.read();
        return result.done ? { done: true } : { done: false, value: asBytes(result.value) };
      },
      stop: () => cancelInBackground(reader),
    };
  }
  const iterate = (body as { [Symbol.asyncIterator]?: unknown })[Symbol.asyncIterator];
  if (typeof iterate !== 'function') return undefined;
  const iterator = (iterate as () => AsyncIterator<unknown>).call(body);
  return {
    async next(): Promise<Chunk> {
      const result = await iterator.next();
      return result.done === true ? { done: true } : { done: false, value: asBytes(result.value) };
    },
    stop(): void {
      cancelInBackground(body);
      try {
        void Promise.resolve(iterator.return?.()).catch(() => undefined);
      } catch {
        // ignored, as in cancelInBackground
      }
    },
  };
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
// over the limit is refused before reading (and the body released); a body
// that is a stream or async-iterable is read chunk by chunk and released as
// soon as it passes the limit; only a body that is neither is read with
// `arrayBuffer()` and checked after reading. Every failure has code
// 'model-fetch' and comes before the caller hashes anything.
export async function readModelBody(response: ModelResponseLike, url: string): Promise<Uint8Array<ArrayBuffer>> {
  const encoding = response.headers?.get('content-encoding') ?? null;
  const declared = encoding === null || encoding === 'identity' ? Number(response.headers?.get('content-length') ?? NaN) : NaN;
  if (Number.isFinite(declared) && declared > MAX_UNSIZED_MODEL_BYTES) {
    cancelInBackground(response.body);
    throw tooLargeError(url);
  }
  const source = chunkSourceOf(response.body);
  if (source === undefined) {
    let raw: ArrayBuffer;
    try {
      raw = await response.arrayBuffer();
    } catch (error) {
      throw modelFetchError(`model read failed for ${url}: ${errorMessage(error)}`);
    }
    if (raw.byteLength > MAX_UNSIZED_MODEL_BYTES) throw tooLargeError(url);
    return new Uint8Array(raw);
  }
  let body: BodyCollector;
  try {
    body = new BodyCollector(Number.isFinite(declared) ? declared : null);
  } catch (error) {
    source.stop();
    throw error;
  }
  for (;;) {
    let next: Chunk;
    try {
      next = await source.next();
    } catch (error) {
      source.stop();
      throw modelFetchError(`model stream failed for ${url}: ${errorMessage(error)}`);
    }
    if (next.done) break;
    if (body.loaded + next.value.byteLength > MAX_UNSIZED_MODEL_BYTES) {
      source.stop();
      throw tooLargeError(url);
    }
    try {
      body.push(next.value);
    } catch (error) {
      source.stop();
      throw error;
    }
  }
  return body.bytes();
}
