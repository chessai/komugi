// KOM-1471 U6: what the CHANGELOG, the README, the integration guide and the
// Vite example say about the mate check, held against the code where a number
// or a file can be compared.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { IN_TREE_MATE_BACKENDS } from '../src/levels.ts';
import { IN_TREE_MATE_BUDGET, IN_TREE_MATE_PLIES } from '../src/search/intree_mate.ts';
import {
  ROOT_TIER_LINE3_BUDGET,
  ROOT_TIER_LINE5_BUDGET,
  ROOT_TIER_PLIES,
  ROOT_TIER_PRECHECK_BUDGET,
} from '../src/search/root_tier.ts';

const read = (path: string): string => readFileSync(new URL(`../${path}`, import.meta.url), 'utf8');
const flat = (text: string): string => text.replace(/\s+/g, ' ');

const changelog = read('CHANGELOG.md');
const readme = read('README.md');
const guide = read('docs/integration.md');
const example = read('examples/vite/README.md');
const workerFile = read('examples/vite/src/komugi.worker.ts');

// The `## ` sections of a page, by heading.
function sections(page: string): Array<{ heading: string; body: string }> {
  return page
    .split(/^## /m)
    .slice(1)
    .map((part) => {
      const end = part.indexOf('\n');
      return { heading: part.slice(0, end), body: part.slice(end + 1) };
    });
}

function section(page: string, heading: RegExp): string {
  const found = sections(page).filter((part) => heading.test(part.heading));
  assert.equal(found.length, 1, `one section ${heading}`);
  return found[0]!.body;
}

const tsBlocks = (text: string): string[] => [...text.matchAll(/^```ts\n([\s\S]*?)^```$/gm)].map((match) => match[1]!);

// The release notes that introduce the check: the oldest section naming its
// entry.
function mateNotes(): { heading: string; body: string } {
  const notes = sections(changelog).filter((part) => part.body.includes('@komugi-ai/engine/mate')).at(-1);
  assert.ok(notes !== undefined, 'the CHANGELOG names @komugi-ai/engine/mate');
  return notes;
}

// The release notes that turn the check on for multi-threaded wasm: the oldest
// section naming its entry of the table.
function threadedNotes(): { heading: string; body: string } {
  const notes = sections(changelog).filter((part) => part.body.includes('`IN_TREE_MATE_BACKENDS.wasmMt`')).at(-1);
  assert.ok(notes !== undefined, 'the CHANGELOG names IN_TREE_MATE_BACKENDS.wasmMt');
  return notes;
}

test("the README and the guide show the example's worker file, character for character", () => {
  assert.equal(tsBlocks(section(readme, /^Running in a worker$/))[0], workerFile);
  assert.deepEqual(tsBlocks(section(guide, /The mate check$/)), [workerFile]);
});

test('the notes stand under one Unreleased heading until a release renames it to its version', () => {
  const version = (JSON.parse(read('package.json')) as { version: string }).version;
  for (const [{ heading }, released] of [[mateNotes(), '0.3.0'], [threadedNotes(), '0.4.0']] as const) {
    assert.notEqual(heading, released);
    if (version === released) {
      assert.equal(heading, 'Unreleased');
      assert.equal(changelog.match(/^## Unreleased$/gm)?.length, 1);
    }
  }
});

test('the notes say what a host sends, what was measured, and where the licences are', () => {
  const body = flat(mateNotes().body);
  for (const text of ["inTreeMate: 'auto'", '`history`', 'near 400 simulations', 'NOTICE']) {
    assert.ok(body.includes(text), `the notes are missing ${JSON.stringify(text)}`);
  }
});

test('no page says the engine cannot be mated', () => {
  const claim = /cannot be mated|can't be mated|unmateable|never be mated|impossible to mate/i;
  const allowed = 'It does not make the engine impossible to mate.';
  for (const [name, page] of Object.entries({ changelog, readme, guide, example })) {
    // Flattened too: a line break must not hide the claim.
    const text = name === 'changelog' ? flat(page).replace(allowed, '') : flat(page);
    assert.doesNotMatch(text, claim, name);
  }
  assert.equal(flat(changelog).split(allowed).length, 2, 'the CHANGELOG says so once');
});

test('no Elo figure is given for a level that was not measured', () => {
  for (const { heading, body } of [mateNotes(), threadedNotes()]) {
    const items = body.split(/\n(?=\s*- )/);
    const withElo = items.filter((item) => /\bElo\b/.test(item));
    assert.ok(withElo.length > 0, heading);
    for (const item of withElo) assert.doesNotMatch(item, /casual|sharp|awakened/, item);
  }
  assert.doesNotMatch(section(readme, /^Mate check$/), /\bElo\b/);
});

test('the CHANGELOG and the README say what the match results leave out', () => {
  const pages = {
    changelog: flat(mateNotes().body),
    'newer changelog': flat(threadedNotes().body),
    readme: flat(section(readme, /^Mate check$/)),
  };
  for (const [name, page] of Object.entries(pages)) {
    for (const text of ['began after a draft played at random', 'was not measured and may be smaller', 'tends to overstate']) {
      assert.ok(page.includes(text), `the ${name} is missing ${JSON.stringify(text)}`);
    }
  }
});

test('the README asks for the whole game', () => {
  assert.ok(flat(readme).includes('`start` and `history` together must be the whole game.'));
});

test('the README names the backends that are on, and the budgets, as the code has them', () => {
  const mate = flat(section(readme, /^Mate check$/));
  for (const [backend, on] of Object.entries(IN_TREE_MATE_BACKENDS)) {
    assert.ok(mate.includes(`\`${backend}: ${on}\``), `the README says ${backend}: ${on}`);
  }
  assert.equal(IN_TREE_MATE_PLIES, 5);
  assert.equal(ROOT_TIER_PLIES, 5);
  assert.ok(mate.includes(`at most five plies, every attacking move a check, up to ${IN_TREE_MATE_BUDGET} solver nodes`));
  const n = (value: number): string => value.toLocaleString('en-US');
  const cap = flat(section(readme, /^Strength levels$/));
  assert.ok(cap.includes(`up to ${n(ROOT_TIER_PRECHECK_BUDGET)} solver nodes`));
  assert.ok(cap.includes(`of up to ${n(ROOT_TIER_LINE3_BUDGET)} and ${n(ROOT_TIER_LINE5_BUDGET)} nodes`));
});
