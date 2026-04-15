import ndarray from '@stdlib/ndarray-ctor';
import type { ndarray as NdArray } from '@stdlib/types/ndarray';

export function transpose(x: NdArray): NdArray {
  const rows = x.shape[0];
  const cols = x.shape[1];
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      out[j * rows + i] = (x as unknown as { get: (i: number, j: number) => number }).get(i, j);
    }
  }
  return ndarray('float64', out, [cols, rows], [rows, 1], 0, 'row-major');
}

// --- Demo ---

function testTranspose() {
  const a = ndarray('float64', new Float64Array([1, 2, 3]), [3, 1], [1, 1], 0, 'row-major');

  console.log('Array a:');
  console.log(a.toString());

  const transposed = transpose(a);
  console.log('\nTransposed a:');
  console.log(transposed.toString());
}

if (import.meta.main) {
  testTranspose();
}
