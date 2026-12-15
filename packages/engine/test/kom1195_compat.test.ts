// KOM-1195 AC1 (docs/design/kom1195-analysis-api.md sections 2, 8, 9 U0):
// every golden in `test/fixtures/kom1195_compat_goldens.json.gz`, recorded
// on the pre-change base by `test/kom1195_record_goldens.ts`, is replayed
// through `handleFast` with no new field and must be byte-identical
// (`JSON.stringify`, `ms` zeroed, `descriptor` kept). Committed green on the
// base, so a later unit that changes an un-opted request's path goes red;
// the `g0p88` check below proves the fixture sits where that can happen
// (re-review N6).
//
// KOM-1355 (Unit 7b, U7): the goldens were re-recorded with the same script
// once the production identity turned the drop-mate defence on;
// `kom1195_compat_goldens_pre1355.json.gz` is a byte copy of the file as it
// stood before that, and `golden_field_diff` bounds what the re-recording
// may change.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { test } from 'node:test';
import { gunzipSync } from 'node:zlib';

import { loadFixture } from './fixture.ts';
import {
  GOLDEN_BATCHES,
  GOLDEN_SIMS,
  GOLDENS_PATH,
  NEVER_MS,
  parityGoldenName,
  runGolden,
} from './kom1195_record_goldens.ts';
import type { GoldenRecord } from './kom1195_record_goldens.ts';
import type { WorkerReply } from '../src/protocol.ts';

const RAW = readFileSync(GOLDENS_PATH);
const GOLDENS = JSON.parse(gunzipSync(RAW).toString('utf8')) as GoldenRecord[];
const BY_NAME = new Map(GOLDENS.map((rec) => [rec.name, rec]));

const PRE1355_PATH = resolve(dirname(GOLDENS_PATH), 'kom1195_compat_goldens_pre1355.json.gz');
const PRE1355 = JSON.parse(gunzipSync(readFileSync(PRE1355_PATH)).toString('utf8')) as GoldenRecord[];

// The request fields KOM-1195 adds (section 2); no golden may carry one.
const NEW_FIELDS = ['stoppable', 'progressEveryPlayouts', 'progressEveryMs', 'topN', 'analyze', 'nodeCeiling'];

test('kom1195 goldens: gzip with a zero header mtime, unique names, no new field on any request', () => {
  assert.equal(RAW[0], 0x1f);
  assert.equal(RAW[1], 0x8b);
  assert.equal(RAW.readUInt32LE(4), 0, 'gzip header mtime');
  assert.ok(GOLDENS.length > 0, 'empty golden fixture');
  assert.equal(BY_NAME.size, GOLDENS.length, 'duplicate golden names');
  for (const rec of GOLDENS) {
    for (const field of NEW_FIELDS) {
      assert.ok(!(field in rec.request), `${rec.name}: request carries ${field}`);
    }
    assert.ok(!('err' in rec.reply), `${rec.name}: golden reply is an error`);
  }
  const kinds = new Set(GOLDENS.map((rec) => rec.kind));
  for (const kind of ['parity', 'level', 'history', 'kom1198']) assert.ok(kinds.has(kind as GoldenRecord['kind']), kind);
});

test('kom1195 goldens: >= 4 records per committed non-terminal parity position, all at sims 96', () => {
  const positions = loadFixture().filter((rec) => !rec.terminal);
  assert.ok(positions.length > 0, 'no non-terminal parity positions');
  for (const pos of positions) {
    const records = GOLDENS.filter((rec) => rec.kind === 'parity' && rec.position === pos.id);
    assert.ok(records.length >= 4, `${pos.id}: ${records.length} records`);
    for (const rec of records) {
      assert.equal((rec.request as { sims?: number }).sims, GOLDEN_SIMS, `${rec.name}: sims`);
      assert.equal(rec.request.fen, pos.fen, `${rec.name}: fen`);
    }
    for (const batch of GOLDEN_BATCHES) {
      const plain = BY_NAME.get(parityGoldenName(pos.id, batch, false));
      const capped = BY_NAME.get(parityGoldenName(pos.id, batch, true));
      assert.ok(plain !== undefined && capped !== undefined, `${pos.id} b${batch}: missing a maxMs variant`);
      assert.equal((plain.request as { batch?: number }).batch, batch);
      assert.equal((capped.request as { batch?: number }).batch, batch);
      assert.ok(!('maxMs' in plain.request), `${plain.name}: maxMs`);
      assert.equal((capped.request as { maxMs?: number }).maxMs, NEVER_MS);
    }
  }
});

test('kom1195 goldens: g0p88 batch-8 goldens with and without maxMs differ (N6)', () => {
  const plain = BY_NAME.get(parityGoldenName('g0p88', 8, false));
  const capped = BY_NAME.get(parityGoldenName('g0p88', 8, true));
  assert.ok(plain !== undefined && capped !== undefined, 'g0p88 batch-8 goldens missing');
  assert.notEqual(JSON.stringify(plain.reply), JSON.stringify(capped.reply));
});

test('kom1195 AC1: every golden reply equals a fresh run byte-for-byte (ms zeroed)', async () => {
  for (const golden of GOLDENS) {
    const reply = await runGolden(golden.engine, golden.request);
    assert.equal(JSON.stringify(reply), JSON.stringify(golden.reply), golden.name);
  }
});

// Drops the keys `drop` selects, keeping every other key in its original
// order (the comparison below is a JSON.stringify one).
function withoutKeys(obj: object, drop: (key: string) => boolean): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(obj)) if (!drop(key)) out[key] = value;
  return out;
}

// The fields Unit 7b allows to differ on every record: `stats.dropMate` and
// every `stats.tactical.dropMate*` key.
function stripDropMate(record: GoldenRecord): GoldenRecord {
  const reply = record.reply;
  if ('err' in reply) return record;
  const stats = withoutKeys(reply.stats, (key) => key === 'dropMate');
  if (reply.stats.tactical !== null) {
    stats.tactical = withoutKeys(reply.stats.tactical, (key) => key.startsWith('dropMate'));
  }
  return { ...record, reply: { ...reply, stats } as unknown as WorkerReply };
}

// With the check off, the engine still gives the replies recorded before it
// existed (every eighth record: a full replay takes as long as AC1's).
test('pre1355 goldens replay with dropMateDefence off', async () => {
  let replayed = 0;
  for (let i = 0; i < PRE1355.length; i += 8) {
    const pre = PRE1355[i]!;
    const request = { ...pre.request, config: { ...pre.request.config, dropMateDefence: false } };
    const reply = await runGolden(pre.engine, request);
    assert.ok(!('err' in reply) && reply.stats.dropMate === 'off', `${pre.name}: stats.dropMate`);
    assert.equal(JSON.stringify(stripDropMate({ ...pre, reply }).reply), JSON.stringify(pre.reply), pre.name);
    replayed += 1;
  }
  assert.ok(replayed >= 25, `only ${replayed} records replayed`);
});

// U7: pre1355 vs the re-recorded goldens. Every record may differ in
// `stats.dropMate` and `stats.tactical.dropMate*`; a record whose new
// `dropMateRefuted` is non-empty or whose `dropMateWitness` is non-null may
// differ in any field; nothing else may differ.
test('golden_field_diff', () => {
  assert.equal(GOLDENS.length, PRE1355.length, 'record count');
  for (let i = 0; i < GOLDENS.length; i++) {
    const now = GOLDENS[i]!;
    const pre = PRE1355[i]!;
    assert.equal(now.name, pre.name, `record ${i}: name`);
    assert.ok(!('err' in pre.reply) && !('dropMate' in pre.reply.stats), `${pre.name}: pre1355 reply has stats.dropMate`);
    assert.ok(!('err' in now.reply) && 'dropMate' in now.reply.stats, `${now.name}: new reply lacks stats.dropMate`);
    const tactical = 'err' in now.reply ? null : now.reply.stats.tactical;
    const fired =
      tactical !== null &&
      ((tactical.dropMateRefuted?.length ?? 0) > 0 || (tactical.dropMateWitness ?? null) !== null);
    if (fired) continue;
    assert.equal(JSON.stringify(stripDropMate(now)), JSON.stringify(pre), now.name);
  }
});
