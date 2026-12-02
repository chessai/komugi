// The agreement helpers ort.test.ts compares onnxruntime-web's outputs with: a NaN or infinite value on either
// side, or arrays of different lengths, must never pass.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { maxAbsDelta, maxExcess } from './support/tolerance.ts';

const ATOL = 1e-4;
const RTOL = 2e-6;

test('maxExcess: close finite values pass, with the relative term scaling by |want|', () => {
  assert.ok(maxExcess([1.00005, -2], [1, -2], RTOL) <= ATOL);
  // A released policy logit: 1.37e-4 off at -203.66 passes, the same delta at 1 does not.
  assert.ok(maxExcess([-203.66 + 1.37e-4], [-203.66], RTOL) <= ATOL);
  assert.ok(maxExcess([1 + 1.37e-4], [1], RTOL) > ATOL);
});

test('maxExcess: a NaN on either side never passes', () => {
  assert.equal(maxExcess([NaN], [0.39], RTOL), Infinity);
  assert.equal(maxExcess([0.39], [NaN], RTOL), Infinity);
  assert.equal(maxExcess([1, NaN, 3], [1, 2, 3], RTOL), Infinity);
  assert.equal(maxExcess([NaN, NaN, NaN], [1, 2, 3], RTOL), Infinity);
});

test('maxExcess: an infinite value on either side never passes', () => {
  assert.equal(maxExcess([1], [Infinity], RTOL), Infinity);
  assert.equal(maxExcess([Infinity], [1], RTOL), Infinity);
  assert.equal(maxExcess([-Infinity], [-Infinity], RTOL), Infinity);
});

test('maxExcess: arrays of different lengths never pass', () => {
  assert.equal(maxExcess([1, 2], [1, 2, 3], RTOL), Infinity);
  assert.equal(maxExcess([], [1], RTOL), Infinity);
});

test('maxAbsDelta: NaN, infinite values and a length mismatch report Infinity', () => {
  assert.equal(maxAbsDelta([1, 2], [1, 2.5]), 0.5);
  assert.equal(maxAbsDelta([1, NaN], [1, 2]), Infinity);
  assert.equal(maxAbsDelta([NaN, NaN], [1, 2]), Infinity);
  assert.equal(maxAbsDelta([1], [Infinity]), Infinity);
  assert.equal(maxAbsDelta([Infinity], [Infinity]), Infinity);
  assert.equal(maxAbsDelta([1], [1, 2]), Infinity);
});
