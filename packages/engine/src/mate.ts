// KOM-1471: the `@komugi-ai/engine/mate` entry. A host that wants the in-tree
// mate check calls registerMateSolver() in its worker file, beside the import
// of `@komugi-ai/engine/worker`. This is the only module that imports the
// solver's bytes (src/mate/wasm_bytes.ts), so a bundle that never imports it
// does not carry them. Registering alone turns nothing on: a search uses the
// solver only when its request asks for the check.

import { registeredMateModule, setRegisteredMateModule } from './mate/registry.ts';
import { MATE_WASM_BASE64, MATE_WASM_SHA256 } from './mate/wasm_bytes.ts';

export { MATE_WASM_SHA256 };

// 'unsupported': this realm cannot hold the solver (no WebAssembly, or an
// Emscripten pthread). 'failed': it could not be compiled here, or did not
// export what the engine calls; nothing is registered, and a later call tries
// again.
export type MateSolverStatus = 'registered' | 'unsupported' | 'failed';

// The solver's bytes. atob, so that it runs in a browser, a worker and Node.
export function decodeMateWasm(): Uint8Array {
  const binary = atob(MATE_WASM_BASE64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

function exportNames(module: WebAssembly.Module, kind: WebAssembly.ImportExportKind): string {
  return WebAssembly.Module.exports(module)
    .filter((entry) => entry.kind === kind)
    .map((entry) => entry.name)
    .sort()
    .join(' ');
}

// Compiles the solver and registers it for every search in this realm that
// asks for the check. Calling it again is free. The compile is synchronous, so
// the first search after the call finds the solver. A browser may refuse a
// synchronous compile of this size on the main thread; the answer there is
// then 'failed'. Call it in the worker file.
export function registerMateSolver(): MateSolverStatus {
  if (registeredMateModule() !== null) return 'registered';
  // The pthread case worker.ts guards too (KOM-1208).
  if ((globalThis as { name?: unknown }).name === 'em-pthread' || typeof WebAssembly === 'undefined') {
    return 'unsupported';
  }
  try {
    const module = new WebAssembly.Module(decodeMateWasm() as BufferSource);
    if (exportNames(module, 'function') !== 'mate_buf mate_check' || exportNames(module, 'memory') !== 'memory') {
      return 'failed';
    }
    setRegisteredMateModule(module);
    return 'registered';
  } catch {
    return 'failed';
  }
}

export function mateSolverStatus(): 'registered' | 'unregistered' {
  return registeredMateModule() !== null ? 'registered' : 'unregistered';
}
