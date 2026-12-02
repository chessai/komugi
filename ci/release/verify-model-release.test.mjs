// Tests for verify-model-release.mjs over hand-built releases: a protobuf
// .onnx carrying only the metadata the verifier reads, a card and
// models.json in the release shape, and the GitHub release object.
// Run: node --test ci/release/verify-model-release.test.mjs

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { checksumsText, main, onnxMetadataProps, VerifyError, verifyRelease } from './verify-model-release.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const LICENSE_PATH = join(HERE, 'model-release', 'LICENSE');
const LICENSE_BYTES = readFileSync(LICENSE_PATH);

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

function varint(n) {
  const out = [];
  while (n >= 0x80) {
    out.push((n & 0x7f) | 0x80);
    n = Math.floor(n / 128);
  }
  out.push(n);
  return Buffer.from(out);
}

const field = (number, payload) => Buffer.concat([varint(number * 8 + 2), varint(payload.length), payload]);
const entry = (key, value) => field(14, Buffer.concat([field(1, Buffer.from(key)), field(2, Buffer.from(value))]));

// ir_version, a stand-in graph, then metadata_props entries.
function onnxBytes(props, seed) {
  const graph = field(7, Buffer.from(`graph ${seed}`));
  return Buffer.concat([Buffer.from([0x08, 0x08]), graph, ...props.map(([k, v]) => entry(k, v))]);
}

// One consistent release in a fresh directory; `edit` may change any part
// before the files and the release object are written.
function makeRelease(options = {}) {
  const { planeMap = '3', withPt = true, withLicense = false, edit = () => {} } = options;
  const onnx = onnxBytes([['komugi.plane_map_version', planeMap]], 'a');
  const pt = Buffer.from('pt bytes');
  const onnxSha = sha256(onnx);
  const id = `komugi-t1-s100-${onnxSha.slice(0, 8)}`;
  const card = {
    id,
    campaign: 't1',
    iteration: 1,
    step: 100,
    compatibilityKey: { planeMapVersion: 3, actionEncodingVersion: 2, rulesProfile: 'ligungi', architectureTag: 'b10c128' },
    modesTrained: ['advanced'],
    assets: {
      pt: { path: `${id}.pt`, sha256: sha256(pt), bytes: pt.length },
      onnx: { path: `${id}.onnx`, sha256: onnxSha, bytes: onnx.length },
    },
    sourceCheckpoint: { name: 'checkpoint-000000100-0123456789abcdef.pt', sha256: 'c'.repeat(64) },
    exportOpset: 17,
    exportParity: { n: 4, maxAbsDelta: 0.0001, atol: 0.02, rtol: 0.0001 },
    evalPointers: [],
    license: 'MIT, Copyright (c) 2026 chessai',
    createdAt: '2026-11-29T19:54:40Z',
  };
  const index = { schemaVersion: 1, recommended: { advanced: id }, models: { [id]: { card: `${id}.card.json`, onnxSha256: onnxSha } } };
  const r = { id, tag: `model-${id}`, card, index, files: new Map(), extraRelease: [] };
  r.files.set(`${id}.onnx`, onnx);
  if (withPt) r.files.set(`${id}.pt`, pt);
  if (withLicense) r.files.set('LICENSE', LICENSE_BYTES);
  edit(r);
  if (!r.files.has(`${r.id}.card.json`)) r.files.set(`${r.id}.card.json`, Buffer.from(JSON.stringify(r.card)));
  if (!r.files.has('models.json')) r.files.set('models.json', Buffer.from(JSON.stringify(r.index)));
  r.dir = mkdtempSync(join(tmpdir(), 'verify-model-release-test-'));
  const assets = [];
  for (const [name, bytes] of r.files) {
    writeFileSync(join(r.dir, name), bytes);
    assets.push({ name, size: bytes.length, digest: `sha256:${sha256(bytes)}`, state: 'uploaded' });
  }
  r.release = { tag_name: r.tag, immutable: false, assets: [...assets, ...r.extraRelease] };
  return r;
}

function verify(r, overrides = {}) {
  try {
    return verifyRelease({ tag: r.tag, release: r.release, assetsDir: r.dir, licenseBytes: LICENSE_BYTES, ...overrides });
  } finally {
    rmSync(r.dir, { recursive: true, force: true });
  }
}

function refuses(r, pattern, overrides) {
  assert.throws(() => verify(r, overrides), (e) => e instanceof VerifyError && pattern.test(e.message), `expected a refusal matching ${pattern}`);
}

test('a consistent release without LICENSE verifies, and LICENSE joins the subjects', () => {
  const r = makeRelease();
  const summary = verify(r);
  assert.equal(summary.id, r.id);
  assert.equal(summary.licenseMissing, true);
  assert.equal(summary.ptShipped, true);
  assert.deepEqual(
    summary.subjects.map((s) => s.name),
    ['LICENSE', `${r.id}.card.json`, `${r.id}.onnx`, `${r.id}.pt`, 'models.json'],
  );
  const license = summary.subjects.find((s) => s.name === 'LICENSE');
  assert.equal(license.sha256, sha256(LICENSE_BYTES));
  for (const s of summary.subjects.filter((x) => x.name !== 'LICENSE')) assert.equal(s.sha256, sha256(r.files.get(s.name)));
  assert.equal(checksumsText(summary.subjects).split('\n')[0], `${sha256(LICENSE_BYTES)}  LICENSE`);
});

test('a release that ships the committed LICENSE verifies', () => {
  const summary = verify(makeRelease({ withLicense: true }));
  assert.equal(summary.licenseMissing, false);
  assert.equal(summary.subjects.length, 5);
});

test('a release without the .pt verifies; the card still names it', () => {
  const summary = verify(makeRelease({ withPt: false }));
  assert.equal(summary.ptShipped, false);
  assert.equal(summary.subjects.some((s) => s.name.endsWith('.pt')), false);
});

test('a LICENSE that differs from the committed one is refused', () => {
  refuses(makeRelease({ edit: (r) => r.files.set('LICENSE', Buffer.from('MIT License\n')) }), /LICENSE: the release's LICENSE differs/);
});

test('an asset that does not hash to the digest GitHub recorded is refused', () => {
  const r = makeRelease();
  r.release.assets[0].digest = `sha256:${'0'.repeat(64)}`;
  refuses(r, /hashes to [0-9a-f]{64}, GitHub recorded sha256:0{64}/);
});

test('an asset without a GitHub digest is refused', () => {
  const r = makeRelease();
  delete r.release.assets[0].digest;
  refuses(r, /has no sha256 digest recorded by GitHub/);
});

test('an .onnx that does not hash to the card sha256 is refused', () => {
  const r = makeRelease({ edit: (x) => { x.card.assets.onnx.sha256 = x.index.models[x.id].onnxSha256 = `${x.id.slice(-8)}${'0'.repeat(56)}`; } });
  refuses(r, /card assets\.onnx\.sha256: card says/);
});

test('a .pt that does not hash to the card sha256 is refused', () => {
  refuses(makeRelease({ edit: (r) => { r.card.assets.pt.sha256 = '0'.repeat(64); } }), /card assets\.pt\.sha256/);
});

test('an index whose onnxSha256 disagrees with the card is refused by the model registry', () => {
  refuses(makeRelease({ edit: (r) => { r.index.models[r.id].onnxSha256 = 'f'.repeat(64); } }), /model registry: incompatible-model: onnxSha256/);
});

test('a card for another id is refused by the model registry', () => {
  refuses(makeRelease({ edit: (r) => { r.card.id = 'komugi-t1-s101-00000000'; } }), /model registry: incompatible-model: id/);
});

test('a card with another license is refused by the model registry', () => {
  refuses(makeRelease({ edit: (r) => { r.card.license = 'CC-BY-4.0'; } }), /model registry: incompatible-model: card: license/);
});

test('a card for another action encoding is refused by the model registry', () => {
  refuses(makeRelease({ edit: (r) => { r.card.compatibilityKey.actionEncodingVersion = 1; } }), /model registry: incompatible-model: actionEncodingVersion/);
});

test('a models.json listing a second model is refused', () => {
  const edit = (r) => { r.index.models['komugi-t1-s99-abcdef01'] = { card: 'komugi-t1-s99-abcdef01.card.json', onnxSha256: 'a'.repeat(64) }; };
  refuses(makeRelease({ edit }), /models\.json: lists \[.*\]; a release's models\.json lists only/);
});

test('an .onnx whose plane-map metadata disagrees with the card is refused', () => {
  refuses(makeRelease({ planeMap: '4' }), /compatibilityKey\.planeMapVersion: card says 3, .* metadata says "4"/);
});

test('an .onnx without plane-map metadata is refused', () => {
  const edit = (r) => {
    const onnx = onnxBytes([], 'b');
    const sha = sha256(onnx);
    const id = `komugi-t1-s100-${sha.slice(0, 8)}`;
    r.files = new Map([[`${id}.onnx`, onnx]]);
    r.id = id;
    r.tag = `model-${id}`;
    r.card.id = id;
    r.card.assets = { pt: { path: `${id}.pt`, sha256: 'a'.repeat(64) }, onnx: { path: `${id}.onnx`, sha256: sha } };
    r.index.recommended = { advanced: id };
    r.index.models = { [id]: { card: `${id}.card.json`, onnxSha256: sha } };
  };
  refuses(makeRelease({ edit }), /metadata_props has no "komugi\.plane_map_version"/);
});

test('an unexpected asset is refused', () => {
  refuses(makeRelease({ edit: (r) => r.files.set('notes.txt', Buffer.from('x')) }), /unexpected asset "notes\.txt"/);
});

test('a missing .onnx is refused', () => {
  const r = makeRelease();
  r.release.assets = r.release.assets.filter((a) => !a.name.endsWith('.onnx'));
  refuses(r, /asset komugi-t1-s100-[0-9a-f]{8}\.onnx is missing/);
});

test('downloaded files that are not the release assets are refused', () => {
  const r = makeRelease();
  writeFileSync(join(r.dir, 'stray'), 'x');
  refuses(r, /download: files \[.*stray.*\] are not the release's assets/);
});

test('a tag that is not a model release tag, or names another release, is refused', () => {
  const r = makeRelease();
  refuses(r, /tag "engine-v0\.1\.2" is not model-komugi/, { tag: 'engine-v0.1.2' });
  const s = makeRelease();
  refuses(s, /release: tag_name is/, { tag: 'model-komugi-t1-s100-00000000' });
});

test('--card-sha256 binds the card', () => {
  const r = makeRelease();
  const cardSha = sha256(r.files.get(`${r.id}.card.json`));
  assert.equal(verify(r, { cardSha256: cardSha }).id, r.id);
  refuses(makeRelease(), /hashes to [0-9a-f]{64}, expected 0{64} \(--card-sha256\)/, { cardSha256: '0'.repeat(64) });
});

test('onnxMetadataProps reads every entry and refuses a truncated model', () => {
  const bytes = onnxBytes([['a', '1'], ['komugi.plane_map_version', '3']], 'c');
  assert.deepEqual([...onnxMetadataProps(bytes)], [['a', '1'], ['komugi.plane_map_version', '3']]);
  assert.throws(() => onnxMetadataProps(bytes.subarray(0, bytes.length - 1)), /onnx: truncated protobuf/);
});

test('main writes the checksums file and prints the summary', () => {
  const r = makeRelease({ withLicense: true });
  const work = mkdtempSync(join(tmpdir(), 'verify-model-release-main-'));
  try {
    const releaseJson = join(work, 'release.json');
    const checksums = join(work, 'checksums.txt');
    writeFileSync(releaseJson, JSON.stringify(r.release));
    let out = '';
    let err = '';
    const argv = ['--tag', r.tag, '--release-json', releaseJson, '--assets', r.dir, '--license', LICENSE_PATH, '--checksums', checksums];
    assert.equal(main(argv, (s) => { out += s; }, (s) => { err += s; }), 0, err);
    const summary = JSON.parse(out);
    assert.equal(readFileSync(checksums, 'utf8'), checksumsText(summary.subjects));
    assert.equal(main(argv.slice(0, -2), () => {}, () => {}), 2);
    writeFileSync(join(r.dir, 'stray'), 'x');
    assert.equal(main(argv, () => {}, (s) => { err += s; }), 1);
    assert.match(err, /verify-model-release: refused: download/);
  } finally {
    rmSync(work, { recursive: true, force: true });
    rmSync(r.dir, { recursive: true, force: true });
  }
});
