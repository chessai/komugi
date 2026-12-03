// Output-agreement helpers for the real-model suites (ort.test.ts). A NaN or infinite value on either side, or
// arrays of different lengths, report Infinity, so they can never pass a tolerance check.

function comparable(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) return false;
  }
  return true;
}

// The largest amount by which |a - b| exceeds the relative term rtol * |b|; callers compare it against an
// absolute tolerance (|a - b| <= atol + rtol * |b|, as numpy's allclose).
export function maxExcess(a: ArrayLike<number>, b: ArrayLike<number>, rtol: number): number {
  if (!comparable(a, b)) return Infinity;
  let max = -Infinity;
  for (let i = 0; i < a.length; i++) {
    max = Math.max(max, Math.abs(a[i] - b[i]) - rtol * Math.abs(b[i]));
  }
  return max;
}

export function maxAbsDelta(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (!comparable(a, b)) return Infinity;
  let max = 0;
  for (let i = 0; i < a.length; i++) {
    max = Math.max(max, Math.abs(a[i] - b[i]));
  }
  return max;
}
