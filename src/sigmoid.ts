import ndarray from '@stdlib/ndarray-ctor';
import ndarray2array from '@stdlib/ndarray-to-array';
import exp from '@stdlib/math-base-special-exp';

import type { ndarray as NdArray } from '@stdlib/types/ndarray';

type NdArrayWithIget = NdArray & { iget: (i: number) => number };

/**
 * Sigmoid: σ(x) = 1 / (1 + e^(-x))
 * Returns a new ndarray with the sigmoid function applied element-wise.
 */
export function sigmoid(x: NdArray): NdArray {
  const data = x.data;
  const n = x.length;

  // Fast path: clone with slice (single memcopy), then map in-place on the cloned buffer
  if (data instanceof Float64Array && x.offset === 0 && data.length === n) {
    const out = data.slice();
    for (let i = 0; i < n; i++) {
      out[i] = 1 / (1 + exp(-out[i]));
    }
    return ndarray('float64', out, Array.from(x.shape), Array.from(x.strides), 0, x.order);
  }

  // General fallback: handles arbitrary strides and offsets
  const arr = x as NdArrayWithIget;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = arr.iget(i);
    out[i] = 1 / (1 + exp(-v));
  }
  return ndarray('float64', out, Array.from(x.shape), Array.from(x.strides), 0, x.order);
}

/**
 * Sigmoid prime: σ'(x) = σ(x) * (1 - σ(x))
 * Returns a new ndarray with the sigmoid prime function applied element-wise.
 * Computed directly from x — no intermediate sigmoid array allocated.
 */
export function sigmoidPrime(x: NdArray): NdArray {
  const data = x.data;
  const n = x.length;

  // Fast path: read directly from contiguous buffer
  if (data instanceof Float64Array && x.offset === 0 && data.length === n) {
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const s = 1 / (1 + exp(-data[i]));
      out[i] = s * (1 - s);
    }
    return ndarray('float64', out, Array.from(x.shape), Array.from(x.strides), 0, x.order);
  }

  // General fallback
  const arr = x as NdArrayWithIget;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = arr.iget(i);
    const s = 1 / (1 + exp(-v));
    out[i] = s * (1 - s);
  }
  return ndarray('float64', out, Array.from(x.shape), Array.from(x.strides), 0, x.order);
}

// --- Demo ---

function testSigmoid() {
  const z = ndarray(
    'float64',
    new Float64Array([-2.0, -1.0, 0.0, 1.0, 2.0, 0.5]),
    [2, 3],
    [3, 1],
    0,
    'row-major',
  );

  console.log('Input z (unchanged after calls):');
  console.log(ndarray2array(z));

  const s = sigmoid(z);
  console.log('\nsigmoid(z):');
  console.log(ndarray2array(s));

  // Verify: σ'(x) = σ(x) * (1 - σ(x)), computed from s directly
  console.log('\nsigmoidPrime(z):');
  console.log(ndarray2array(sigmoidPrime(z)));

  // Cross-check: s * (1 - s) element-wise
  const sp = ndarray2array(s) as number[][];
  console.log('\nCross-check s*(1-s):');
  console.log(sp.map((row) => row.map((v) => v * (1 - v))));
}

if (import.meta.main) {
  testSigmoid();
}
