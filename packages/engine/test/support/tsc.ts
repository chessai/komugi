// Finds a TypeScript compiler for the tests that type-check a fixture project
// (kom1226_host.test.ts, kom1228_think_cap.test.ts,
// drop_mate_identity.test.ts), so the suite also runs outside
// `nix develop .#ci`. Order: KOM_TSC (only `.#ci` sets it; `.#test` has
// neither KOM_TSC nor typescript), then
// typescript installed under node_modules (resolved from this package, so a
// workspace root install counts), then a `tsc` on PATH: its real path when
// that is a Node script, else the typescript package installed beside a
// wrapper. The result is a JS entry point the callers run with
// `process.execPath`. null means none was found: those tests skip with
// TSC_SKIP_REASON (no_python_regression.test.ts expects exactly that), except
// under KOM_FULL_REGRESSION=1, where nothing may skip and they fail instead.

import { closeSync, openSync, readSync, realpathSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { delimiter, join } from 'node:path';

import { FULL_REGRESSION } from '../fixture.ts';

export const TSC_SKIP_REASON = 'no TypeScript compiler: set KOM_TSC, install typescript, or put tsc on PATH';

// The tests that skip with TSC_SKIP_REASON when resolveTsc() returns null.
export const TSC_TESTS = [
  'kom1226 AC2: PlayRequest.rules accepts a RulesConfig literal with no cast (strict tsc)',
  'AC3: the three ThinkCap forms compile with no cast; {fen} alone is a type error (strict tsc)',
  'stats_literal_without_drop_mate_typechecks',
  'KOM-1471 S9: inTreeMate is typed on raw and level requests and plays, and refused on analyses (strict tsc)',
] as const;

function isNodeScript(path: string): boolean {
  let fd: number | undefined;
  try {
    if (!statSync(path).isFile()) return false;
    fd = openSync(path, 'r');
    const head = Buffer.alloc(128);
    const n = readSync(fd, head, 0, head.length, 0);
    const firstLine = head.subarray(0, n).toString('utf8').split('\n')[0] ?? '';
    return firstLine.startsWith('#!') && /\bnode\b/.test(firstLine);
  } catch {
    return false;
  } finally {
    if (fd !== undefined) closeSync(fd);
  }
}

export function resolveTsc(env: Record<string, string | undefined> = process.env): string | null {
  const fromEnv = env.KOM_TSC;
  if (fromEnv) return fromEnv;
  try {
    return createRequire(import.meta.url).resolve('typescript/bin/tsc');
  } catch {
    // not installed under node_modules
  }
  for (const dir of (env.PATH ?? '').split(delimiter)) {
    if (dir === '') continue;
    let real: string;
    try {
      real = realpathSync(join(dir, 'tsc'));
    } catch {
      continue;
    }
    if (isNodeScript(real)) return real; // a symlink to typescript/bin/tsc (npm global, node_modules/.bin)
    // A wrapper script (Nix) or a Windows-style shim: the package sits beside it.
    for (const entry of [
      join(dir, '..', 'lib', 'node_modules', 'typescript', 'bin', 'tsc'),
      join(dir, 'node_modules', 'typescript', 'bin', 'tsc'),
    ]) {
      if (isNodeScript(entry)) return realpathSync(entry);
    }
  }
  return null;
}

// The compiler for a tsc-backed test: its entry point, or null after skipping the test with TSC_SKIP_REASON. Under
// KOM_FULL_REGRESSION=1 a missing compiler throws instead.
export function tscOrSkip(t: { skip(message?: string): void }): string | null {
  const tsc = resolveTsc();
  if (tsc !== null) return tsc;
  if (FULL_REGRESSION) {
    throw new Error('KOM_FULL_REGRESSION=1 but no TypeScript compiler was found: set KOM_TSC, install typescript, or put tsc on PATH');
  }
  t.skip(TSC_SKIP_REASON);
  return null;
}
