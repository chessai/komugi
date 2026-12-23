// KOM-1471: the engine with other values in IN_TREE_MATE_BACKENDS (levels.ts).
// The shipped table has every backend on, so with it no test can see whether
// `'auto'` asks the table at all. The table is frozen and nothing overrides it,
// so this loads a copy of src/ in which its values, and nothing else, differ.

import assert from 'node:assert/strict';
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

import type { InTreeMateBackends } from '../../src/levels.ts';

const SRC = fileURLToPath(new URL('../../src', import.meta.url));
const TABLE = /(?<=export const IN_TREE_MATE_BACKENDS: Readonly<InTreeMateBackends> = Object\.freeze\()\{[^}]*\}(?=\);)/g;

// What a test needs of one copy. The copy has classes and a solver registry of
// its own: an engine of it knows its own BackendError only.
export interface EngineSource {
  engine: typeof import('../../src/engine.ts');
  levels: typeof import('../../src/levels.ts');
  mate: typeof import('../../src/mate.ts');
  errors: typeof import('../../src/batch_evaluator.ts');
}

export async function sourceWithBackends(table: InTreeMateBackends): Promise<EngineSource> {
  const dir = mkdtempSync(join(tmpdir(), 'komugi-kom1471-table-'));
  try {
    writeFileSync(join(dir, 'package.json'), '{ "type": "module" }\n');
    cpSync(SRC, join(dir, 'src'), { recursive: true });
    const levelsPath = join(dir, 'src', 'levels.ts');
    const text = readFileSync(levelsPath, 'utf8');
    assert.equal(text.match(TABLE)?.length, 1, 'levels.ts has one table');
    writeFileSync(levelsPath, text.replace(TABLE, JSON.stringify(table)));
    const load = (name: string): Promise<unknown> => import(pathToFileURL(join(dir, 'src', name)).href);
    const source = {
      engine: await load('engine.ts'),
      levels: await load('levels.ts'),
      mate: await load('mate.ts'),
      errors: await load('batch_evaluator.ts'),
    } as EngineSource;
    assert.deepEqual(source.levels.IN_TREE_MATE_BACKENDS, table);
    return source;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}
