import ndarray from '@stdlib/ndarray-ctor';
import ndarray2array from '@stdlib/ndarray-to-array';
import exp from '@stdlib/math-base-special-exp';

import type { ndarray as NdArray } from '@stdlib/types/ndarray';

export function ndarrayMap(x: NdArray, f: (v: number) => number): NdArray {
  const n = x.length; // number of elements in the array
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = f((x as unknown as { iget: (i: number) => number }).iget(i));
  }
  return ndarray('float64', out, Array.from(x.shape), Array.from(x.strides), 0, x.order);
}

// Sigmoid: σ(x) = 1 / (1 + e^(-x))
export function sigmoid(x: NdArray): NdArray {
  return ndarrayMap(x, (v) => 1.0 / (1.0 + exp(-v)));
}

// Sigmoid prime: σ'(x) = σ(x) * (1 - σ(x))
export function sigmoidPrime(x: NdArray): NdArray {
  const s = sigmoid(x);
  return ndarrayMap(s, (v) => v * (1 - v));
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

  console.log('Input z:');
  console.log(ndarray2array(z));

  console.log('\nsigmoid(z):');
  console.log(ndarray2array(sigmoid(z)));

  console.log('\nsigmoidPrime(z):');
  console.log(ndarray2array(sigmoidPrime(z)));
}

if (import.meta.main) {
  testSigmoid();
}
