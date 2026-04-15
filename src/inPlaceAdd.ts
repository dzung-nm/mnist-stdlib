/**
 * In-place addition of two NdArrays.
 * @param x The first NdArray, which will be modified to hold the result.
 * @param y The second NdArray, which will be added to the first NdArray.
 * @throws Will throw an error if the shapes of the input arrays do not match.
 */

import ndarray from '@stdlib/ndarray-ctor';
import binary from '@stdlib/ndarray-base-binary';
import add from '@stdlib/math-base-ops-add';
import daxpy from '@stdlib/blas/base/daxpy/lib/index.js';
import type { ndarray as NdArray } from '@stdlib/types/ndarray';

export function inPlaceAdd(x: NdArray, y: NdArray): void {
  if (x.shape.toString() !== y.shape.toString()) {
    throw new Error('Input arrays must have the same shape');
  }

  const xData = x.data;
  const yData = y.data;
  const n = x.length;

  // Fast path: contiguous Float64Array with no offset — use BLAS daxpy (no JS callback overhead)
  if (
    xData instanceof Float64Array &&
    yData instanceof Float64Array &&
    x.offset === 0 &&
    y.offset === 0 &&
    (xData as Float64Array).length === n &&
    (yData as Float64Array).length === n
  ) {
    daxpy.ndarray(n, 1.0, yData as Float64Array, 1, 0, xData as Float64Array, 1, 0);
    return;
  }

  // General fallback: handles arbitrary strides and offsets
  binary([x, y, x], add);
}

// --- Demo ---

function testInPlaceAdd() {
  const a = ndarray('float64', new Float64Array([1, 2, 3]), [3, 1], [1, 1], 0, 'row-major');
  const b = ndarray('float64', new Float64Array([4, 5, 6]), [3, 1], [1, 1], 0, 'row-major');

  console.log('Array a before in-place addition:');
  console.log(a.toString());

  console.log('\nArray b:');
  console.log(b.toString());

  inPlaceAdd(a, b);

  console.log('\nArray a after in-place addition (a += b):');
  console.log(a.toString());
}

if (import.meta.main) {
  testInPlaceAdd();
}
