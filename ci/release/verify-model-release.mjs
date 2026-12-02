#!/usr/bin/env node
// Verify the downloaded assets of one model release (the GitHub release
// tagged model-<id>) before .github/workflows/attest-model-release.yml
// attests them. Run by ci/release/verify-model-release.sh, which downloads
// the release; needs Node with type stripping (22.18+, 23.6+ or 24) because
// it imports the engine's model registry from source.
//
// Refuses unless:
// - the release holds models.json, <id>.card.json and <id>.onnx, optionally
//   <id>.pt and LICENSE, and nothing else; the downloaded files are exactly
//   those assets, and each hashes to the sha256 digest GitHub recorded for it;
// - the card and models.json resolve through the engine's own model registry
//   (packages/engine/src/model_registry.ts: card fields and license, the
//   id/card/index binding, the id's sha8, compatibility with this engine);
// - models.json lists this model only, under its card file name;
// - the .onnx (and the .pt, when the release ships it) hash to the sha256
//   and size the card records;
// - the .onnx's komugi.plane_map_version metadata equals the card's
//   planeMapVersion;
// - a LICENSE asset, when present, is byte-identical to the committed
//   ci/release/model-release/LICENSE, whose MIT and copyright lines match
//   the card's license field;
// - the card hashes to --card-sha256, when given.
//
// Prints a JSON summary and writes --checksums in sha256sum format: every
// release asset, plus the committed LICENSE when the release has none (the
// workflow then adds it).

import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { resolveModelById } from '../../packages/engine/src/model_registry.ts';

const TAG_PATTERN = /^model-(komugi-[a-z0-9]+-s[0-9]+-[0-9a-f]{8})$/;
const SHA256_PATTERN = /^[0-9a-f]{64}$/;
const DIGEST_PATTERN = /^sha256:([0-9a-f]{64})$/;
const MODELS = 'models.json';
const LICENSE = 'LICENSE';
// onnx_export.PLANE_MAP_VERSION_METADATA_KEY, stamped by export_net.
const PLANE_MAP_KEY = 'komugi.plane_map_version';
// ONNX ModelProto field number of metadata_props (repeated StringStringEntryProto).
const METADATA_PROPS_FIELD = 14;

const USAGE =
  'usage: verify-model-release.mjs --tag <model-id-tag> --release-json <file> --assets <dir> ' +
  '--license <file> --checksums <out-file> [--card-sha256 <sha256>]';

export class VerifyError extends Error {}

function fail(message) {
  throw new VerifyError(message);
}

function sha256(bytes) {
  return createHash('sha256').update(bytes).digest('hex');
}

function isRecord(value) {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseJson(bytes, what) {
  try {
    return JSON.parse(bytes.toString('utf8'));
  } catch {
    return fail(`${what} is not valid JSON`);
  }
}

function readVarint(buf, state, end) {
  let value = 0;
  let scale = 1;
  for (let i = 0; i < 10; i++) {
    if (state.pos >= end) fail('onnx: truncated protobuf');
    const byte = buf[state.pos++];
    value += (byte & 0x7f) * scale;
    if ((byte & 0x80) === 0) return value;
    scale *= 128;
  }
  return fail('onnx: malformed protobuf varint');
}

// Walks the protobuf fields in buf[start, end), calling visit(field, from, to)
// for each length-delimited one and skipping the rest.
function walkFields(buf, start, end, visit) {
  const state = { pos: start };
  while (state.pos < end) {
    const key = readVarint(buf, state, end);
    const field = Math.floor(key / 8);
    const wireType = key % 8;
    if (wireType === 0) {
      readVarint(buf, state, end);
    } else if (wireType === 1) {
      state.pos += 8;
    } else if (wireType === 5) {
      state.pos += 4;
    } else if (wireType === 2) {
      const length = readVarint(buf, state, end);
      const from = state.pos;
      state.pos += length;
      if (state.pos > end) fail('onnx: truncated protobuf');
      visit(field, from, state.pos);
    } else {
      fail(`onnx: unsupported protobuf wire type ${wireType}`);
    }
    if (state.pos > end) fail('onnx: truncated protobuf');
  }
}

// The ONNX model's metadata_props as a Map, read straight from the protobuf.
export function onnxMetadataProps(buf) {
  const props = new Map();
  walkFields(buf, 0, buf.length, (field, from, to) => {
    if (field !== METADATA_PROPS_FIELD) return;
    let key;
    let value = '';
    walkFields(buf, from, to, (entryField, entryFrom, entryTo) => {
      const text = buf.subarray(entryFrom, entryTo).toString('utf8');
      if (entryField === 1) key = text;
      else if (entryField === 2) value = text;
    });
    if (key === undefined) fail('onnx: a metadata_props entry has no key');
    if (props.has(key)) fail(`onnx: metadata_props has ${JSON.stringify(key)} twice`);
    props.set(key, value);
  });
  return props;
}

function checkCardAsset(asset, name, bytes, field) {
  if (asset.path !== name) fail(`card ${field}.path: ${JSON.stringify(asset.path)}, expected ${JSON.stringify(name)}`);
  const actual = sha256(bytes);
  if (asset.sha256 !== actual) fail(`card ${field}.sha256: card says ${asset.sha256}, ${name} hashes to ${actual}`);
  if (asset.bytes !== undefined && asset.bytes !== bytes.length) {
    fail(`card ${field}.bytes: card says ${asset.bytes}, ${name} has ${bytes.length}`);
  }
}

// The committed LICENSE must state the terms the card's license field names
// ("MIT, <copyright line>").
function checkLicenseText(licenseBytes, cardLicense) {
  const match = /^MIT, (.+)$/.exec(cardLicense);
  if (match === null) fail(`card license: ${JSON.stringify(cardLicense)} is not "MIT, <copyright>"`);
  const lines = licenseBytes.toString('utf8').split('\n');
  if (!lines.includes('MIT License')) fail('LICENSE: the committed license has no "MIT License" line');
  if (!lines.includes(match[1])) fail(`LICENSE: the committed license has no ${JSON.stringify(match[1])} line`);
}

// release: the GitHub REST release object (GET /repos/{owner}/{repo}/releases/tags/{tag}).
export function verifyRelease({ tag, release, assetsDir, licenseBytes, cardSha256 }) {
  const tagMatch = TAG_PATTERN.exec(tag);
  if (tagMatch === null) fail(`tag ${JSON.stringify(tag)} is not model-komugi-<campaign>-s<step>-<sha8>`);
  const id = tagMatch[1];
  if (cardSha256 !== undefined && !SHA256_PATTERN.test(cardSha256)) fail('--card-sha256 is not 64 lowercase hex digits');
  if (!isRecord(release) || release.tag_name !== tag) {
    fail(`release: tag_name is ${JSON.stringify(isRecord(release) ? release.tag_name : release)}, expected ${tag}`);
  }
  if (!Array.isArray(release.assets)) fail('release: assets missing or malformed');

  const cardName = `${id}.card.json`;
  const onnxName = `${id}.onnx`;
  const ptName = `${id}.pt`;
  const allowed = [MODELS, cardName, onnxName, ptName, LICENSE];
  const recorded = new Map();
  for (const asset of release.assets) {
    if (!isRecord(asset) || typeof asset.name !== 'string') fail('release: malformed asset entry');
    const { name } = asset;
    if (recorded.has(name)) fail(`release: asset ${name} is listed twice`);
    if (!allowed.includes(name)) fail(`release: unexpected asset ${JSON.stringify(name)}; a model release holds only ${allowed.join(', ')}`);
    if (asset.state !== 'uploaded') fail(`release: asset ${name} is in state ${JSON.stringify(asset.state)}`);
    const digest = DIGEST_PATTERN.exec(typeof asset.digest === 'string' ? asset.digest : '');
    if (digest === null) fail(`release: asset ${name} has no sha256 digest recorded by GitHub (${JSON.stringify(asset.digest)})`);
    recorded.set(name, { sha256: digest[1], size: asset.size });
  }
  for (const name of [MODELS, cardName, onnxName]) {
    if (!recorded.has(name)) fail(`release: asset ${name} is missing`);
  }

  const downloaded = readdirSync(assetsDir).sort();
  const listed = [...recorded.keys()].sort();
  if (downloaded.join('\n') !== listed.join('\n')) {
    fail(`download: files [${downloaded.join(', ')}] are not the release's assets [${listed.join(', ')}]`);
  }
  const bytes = new Map();
  const digests = new Map();
  for (const [name, { sha256: want, size }] of recorded) {
    const data = readFileSync(join(assetsDir, name));
    const actual = sha256(data);
    if (actual !== want) fail(`${name}: hashes to ${actual}, GitHub recorded sha256:${want}`);
    if (data.length !== size) fail(`${name}: has ${data.length} bytes, GitHub recorded ${size}`);
    bytes.set(name, data);
    digests.set(name, actual);
  }
  if (cardSha256 !== undefined && digests.get(cardName) !== cardSha256) {
    fail(`${cardName}: hashes to ${digests.get(cardName)}, expected ${cardSha256} (--card-sha256)`);
  }

  const index = parseJson(bytes.get(MODELS), MODELS);
  const card = parseJson(bytes.get(cardName), cardName);
  const resolved = resolveModelById(id, index, card, (asset) => asset.path);
  if (resolved.status !== 'ok') fail(`model registry: ${resolved.failure.code}: ${resolved.failure.message}`);

  const ids = Object.keys(index.models);
  if (ids.length !== 1 || ids[0] !== id) {
    fail(`${MODELS}: lists [${ids.join(', ')}]; a release's models.json lists only ${id}`);
  }
  if (index.models[id].card !== cardName) {
    fail(`${MODELS}: models[${id}].card is ${JSON.stringify(index.models[id].card)}, expected ${JSON.stringify(cardName)}`);
  }

  checkCardAsset(card.assets.onnx, onnxName, bytes.get(onnxName), 'assets.onnx');
  if (card.assets.pt.path !== ptName) fail(`card assets.pt.path: ${JSON.stringify(card.assets.pt.path)}, expected ${JSON.stringify(ptName)}`);
  if (bytes.has(ptName)) checkCardAsset(card.assets.pt, ptName, bytes.get(ptName), 'assets.pt');

  const planeMap = onnxMetadataProps(bytes.get(onnxName)).get(PLANE_MAP_KEY);
  if (planeMap === undefined) fail(`${onnxName}: metadata_props has no ${JSON.stringify(PLANE_MAP_KEY)}`);
  const cardPlaneMap = card.compatibilityKey.planeMapVersion;
  if (!/^[0-9]+$/.test(planeMap) || Number(planeMap) !== cardPlaneMap) {
    fail(`compatibilityKey.planeMapVersion: card says ${cardPlaneMap}, ${onnxName} metadata says ${JSON.stringify(planeMap)}`);
  }

  checkLicenseText(licenseBytes, card.license);
  const licenseMissing = !bytes.has(LICENSE);
  if (!licenseMissing && !bytes.get(LICENSE).equals(licenseBytes)) {
    fail('LICENSE: the release\'s LICENSE differs from ci/release/model-release/LICENSE');
  }

  const subjects = [...digests].map(([name, digest]) => ({ name, sha256: digest }));
  if (licenseMissing) subjects.push({ name: LICENSE, sha256: sha256(licenseBytes) });
  subjects.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  return {
    tag,
    id,
    immutable: release.immutable === true,
    licenseMissing,
    ptShipped: bytes.has(ptName),
    subjects,
  };
}

export function checksumsText(subjects) {
  return subjects.map(({ name, sha256: digest }) => `${digest}  ${name}\n`).join('');
}

// main(argv, out?, err?) -> exit code.
export function main(argv, out = (s) => process.stdout.write(s), err = (s) => process.stderr.write(s)) {
  let values;
  try {
    ({ values } = parseArgs({
      args: argv,
      strict: true,
      options: {
        tag: { type: 'string' },
        'release-json': { type: 'string' },
        assets: { type: 'string' },
        license: { type: 'string' },
        checksums: { type: 'string' },
        'card-sha256': { type: 'string' },
      },
    }));
  } catch (e) {
    err(`verify-model-release: ${e.message}\n${USAGE}\n`);
    return 2;
  }
  for (const name of ['tag', 'release-json', 'assets', 'license', 'checksums']) {
    if (values[name] === undefined) {
      err(`verify-model-release: --${name} is required\n${USAGE}\n`);
      return 2;
    }
  }
  try {
    const summary = verifyRelease({
      tag: values.tag,
      release: parseJson(readFileSync(values['release-json']), values['release-json']),
      assetsDir: values.assets,
      licenseBytes: readFileSync(values.license),
      cardSha256: values['card-sha256'],
    });
    writeFileSync(values.checksums, checksumsText(summary.subjects));
    out(`${JSON.stringify(summary, null, 2)}\n`);
    err(`verify-model-release: ok ${summary.id}\n`);
    return 0;
  } catch (e) {
    const kind = e instanceof VerifyError ? 'refused' : 'error';
    err(`verify-model-release: ${kind}: ${e instanceof Error ? e.message : String(e)}\n`);
    return 1;
  }
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main(process.argv.slice(2));
}
