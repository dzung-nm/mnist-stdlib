import ndarray from '@stdlib/ndarray-ctor';
import type { ndarray as NdArray } from '@stdlib/types/ndarray';

// Matrix multiplication: (m x n) * (n x p) = (m x p)
export function mulNdarray(x: NdArray, y: NdArray): NdArray {
  if (x.shape[1] !== y.shape[0]) {
    throw new Error('Input arrays must have compatible shapes for multiplication');
  }

  const rows = x.shape[0];
  const cols = y.shape[1];
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      let sum = 0;
      for (let k = 0; k < x.shape[1]; k++) {
        sum +=
          (x as unknown as { get: (i: number, j: number) => number }).get(i, k) *
          (y as unknown as { get: (i: number, j: number) => number }).get(k, j);
      }
      out[i * cols + j] = sum;
    }
  }
  return ndarray('float64', out, [rows, cols], [cols, 1], 0, 'row-major');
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
