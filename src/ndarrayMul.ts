import ndarray from '@stdlib/ndarray-ctor';
import dgemm from '@stdlib/blas/base/dgemm/lib/index.js';
import type { ndarray as NdArray } from '@stdlib/types/ndarray';

// Matrix multiplication: (m x k) * (k x n) = (m x n)
export function mulNdarray(x: NdArray, y: NdArray): NdArray {
  if (x.shape[1] !== y.shape[0]) {
    throw new Error('Input arrays must have compatible shapes for multiplication');
  }

  const M = x.shape[0];
  const K = x.shape[1];
  const N = y.shape[1];
  const out = new Float64Array(M * N);

  // C = 1.0 * x * y + 0.0 * C
  dgemm.ndarray(
    'no-transpose',
    'no-transpose',
    M,
    N,
    K,
    1.0,
    x.data as Float64Array,
    x.strides[0],
    x.strides[1],
    x.offset,
    y.data as Float64Array,
    y.strides[0],
    y.strides[1],
    y.offset,
    0.0,
    out,
    N,
    1,
    0,
  );

  return ndarray('float64', out, [M, N], [N, 1], 0, 'row-major');
}

// --- Demo ---

function testMulNdarray() {
  const a = ndarray('float64', new Float64Array([1, 2, 3, 4]), [2, 2], [2, 1], 0, 'row-major');
  const b = ndarray('float64', new Float64Array([5, 6, 7, 8]), [2, 2], [2, 1], 0, 'row-major');

  console.log('Array a:');
  console.log(a.toString());

  console.log('\nArray b:');
  console.log(b.toString());

  const product = mulNdarray(a, b);
  console.log('\na * b:');
  console.log(product.toString());
}

if (import.meta.main) {
  testMulNdarray();
}
