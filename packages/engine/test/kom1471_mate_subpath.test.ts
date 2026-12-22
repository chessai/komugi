// KOM-1471 U1: the `@komugi-ai/engine/mate` entry (src/mate.ts) and the
// registry it fills (src/mate/registry.ts). Every test starts from an empty
// registry and puts back any global it replaces.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { beforeEach, test } from 'node:test';
import { fileURLToPath } from 'node:url';

import * as mateEntry from '../src/mate.ts';
import { _resetMateRegistryForTests, registeredMateModule } from '../src/mate/registry.ts';
import { walkImports } from './support/import_graph.ts';

const { decodeMateWasm, MATE_WASM_SHA256, mateSolverStatus, registerMateSolver } = mateEntry;

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, '..', '..', '..');
const MATE_ENTRY = resolve(HERE, '..', 'src', 'mate.ts');

const WASM_SHA256 = 'c74decb4232dab1147846f0dea3c1307e6ec4e8f329c2ac67b109a3e23f736d0';

// A small module that exports mate_buf, mate_check and memory, as the solver
// does.
const TRAP_WASM_HEX =
  '0061736d01000000010e0260017f017f60047f7f7f7f017f03030200010503010001072203086d6174655f62756600000a6d6174655f636865636b0001066d656d6f727902000a0b0205004180080b0300000b';

beforeEach(() => _resetMateRegistryForTests());

// The registry's module is compared with ===, inside assert.ok: a failing
// assert.equal would carry the module itself, which the test runner cannot
// send between processes.
function assertUnregistered(): void {
  assert.equal(mateSolverStatus(), 'unregistered');
  assert.ok(registeredMateModule() === null);
}

// Runs `body` with WebAssembly.Module replaced, then puts it back.
function withWasmModule(replacement: typeof WebAssembly.Module, body: () => void): void {
  const real = WebAssembly.Module;
  WebAssembly.Module = replacement;
  try {
    body();
  } finally {
    WebAssembly.Module = real;
  }
}

test('M1: decodeMateWasm() gives the shipped bytes, with no Node-only decoder in the closure', () => {
  const bytes = decodeMateWasm();
  assert.equal(bytes.length, 138808);
  assert.equal(createHash('sha256').update(bytes).digest('hex'), WASM_SHA256);
  assert.equal(MATE_WASM_SHA256, WASM_SHA256);

  const { modules } = walkImports(MATE_ENTRY);
  assert.ok(modules.includes('packages/engine/src/mate.ts'));
  for (const module of modules) {
    assert.doesNotMatch(readFileSync(resolve(REPO_ROOT, module), 'utf8'), /\bBuffer\b/, module);
  }
});

test('M2: registerMateSolver() registers one module, and a second call keeps it', () => {
  assertUnregistered();
  assert.equal(registerMateSolver(), 'registered');
  assert.equal(mateSolverStatus(), 'registered');
  const module = registeredMateModule();
  assert.ok(module instanceof WebAssembly.Module);

  assert.equal(registerMateSolver(), 'registered');
  assert.ok(registeredMateModule() === module, 'the second call replaced the module');
});

test('M3: the solver exports the functions mate_buf and mate_check and the memory memory', () => {
  assert.equal(registerMateSolver(), 'registered');
  const exports = WebAssembly.Module.exports(registeredMateModule()!);
  const names = (kind: string): string[] => exports.filter((e) => e.kind === kind).map((e) => e.name).sort();
  assert.deepEqual(names('function'), ['mate_buf', 'mate_check']);
  assert.deepEqual(names('memory'), ['memory']);
});

test("M3: a module with other exports is 'failed' and is not registered", () => {
  const Real = WebAssembly.Module;
  // Compiles `hex` in place of the bytes it is given.
  const compiling = (hex: string): typeof WebAssembly.Module =>
    class extends Real {
      constructor() {
        super(Buffer.from(hex, 'hex'));
      }
    };
  const hexOf = (text: string): string => Buffer.from(text).toString('hex');
  for (const [from, to] of [
    ['mate_buf', 'mate_bug'],
    ['mate_check', 'mate_chess'],
    ['memory', 'memorx'],
  ] as const) {
    const renamed = TRAP_WASM_HEX.replace(hexOf(from), hexOf(to));
    assert.notEqual(renamed, TRAP_WASM_HEX);
    withWasmModule(compiling(renamed), () => assert.equal(registerMateSolver(), 'failed', `${from} -> ${to}`));
    assertUnregistered();
  }
  withWasmModule(compiling(TRAP_WASM_HEX), () => assert.equal(registerMateSolver(), 'registered'));
});

test("M4: without WebAssembly it is 'unsupported'; once it is back, 'registered'", () => {
  const real = globalThis.WebAssembly;
  (globalThis as { WebAssembly?: unknown }).WebAssembly = undefined;
  try {
    assert.equal(registerMateSolver(), 'unsupported');
    assertUnregistered();
  } finally {
    globalThis.WebAssembly = real;
  }
  assert.equal(registerMateSolver(), 'registered');
});

test("M5: in an Emscripten pthread it is 'unsupported' and registers nothing", () => {
  const scope = globalThis as { name?: unknown };
  assert.ok(!('name' in scope));
  scope.name = 'em-pthread';
  try {
    assert.equal(registerMateSolver(), 'unsupported');
    assertUnregistered();
  } finally {
    delete scope.name;
  }
  assert.equal(registerMateSolver(), 'registered');
});

test("M6: a compile that throws is 'failed', and a later call registers", () => {
  const throwing = class {
    constructor() {
      throw new RangeError('synchronous compile refused');
    }
  } as unknown as typeof WebAssembly.Module;
  withWasmModule(throwing, () => {
    assert.equal(registerMateSolver(), 'failed');
    assertUnregistered();
  });
  assert.equal(registerMateSolver(), 'registered');
});

test('the entry exports the public names only, never the test reset', () => {
  assert.deepEqual(Object.keys(mateEntry).sort(), [
    'MATE_WASM_SHA256',
    'decodeMateWasm',
    'mateSolverStatus',
    'registerMateSolver',
  ]);
});
