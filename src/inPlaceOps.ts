/**
 * In-place element-wise operations on two NdArrays.
 * @param x The first NdArray, which will be modified to hold the result.
 * @param y The second NdArray.
 * @param operation The operation to apply: 'add', 'sub', or 'mul'.
 * @throws Will throw an error if the shapes of the input arrays do not match.
 */

import ndarray from '@stdlib/ndarray-ctor';
import binary from '@stdlib/ndarray-base-binary';
import add from '@stdlib/math-base-ops-add';
import sub from '@stdlib/math-base-ops-sub';
import mul from '@stdlib/math-base-ops-mul';
import daxpy from '@stdlib/blas/base/daxpy/lib/index.js';
import type { ndarray as NdArray } from '@stdlib/types/ndarray';

export function inPlaceOps(x: NdArray, y: NdArray, operation: 'add' | 'sub' | 'mul'): void {
  if (x.shape.toString() !== y.shape.toString()) {
    throw new Error('Input arrays must have the same shape');
  }

  const xData = x.data;
  const yData = y.data;
  const n = x.length;

  // Fast path for add/sub: contiguous Float64Array with no offset — use BLAS daxpy
  if (
    operation !== 'mul' &&
    xData instanceof Float64Array &&
    yData instanceof Float64Array &&
    x.offset === 0 &&
    y.offset === 0 &&
    (xData as Float64Array).length === n &&
    (yData as Float64Array).length === n
  ) {
    const alpha = operation === 'add' ? 1.0 : -1.0;
    daxpy.ndarray(n, alpha, yData as Float64Array, 1, 0, xData as Float64Array, 1, 0);
    return;
  }

  // General fallback: handles arbitrary strides, offsets, and mul
  const op = operation === 'add' ? add : operation === 'sub' ? sub : mul;
  binary([x, y, x], op);
}

export const inPlaceAdd = (x: NdArray, y: NdArray): void => inPlaceOps(x, y, 'add');
export const inPlaceSub = (x: NdArray, y: NdArray): void => inPlaceOps(x, y, 'sub');
export const inPlaceMul = (x: NdArray, y: NdArray): void => inPlaceOps(x, y, 'mul');

// --- Demo ---

function testInPlaceOps() {
  const a = ndarray('float64', new Float64Array([1, 2, 3]), [3, 1], [1, 1], 0, 'row-major');
  const b = ndarray('float64', new Float64Array([4, 5, 6]), [3, 1], [1, 1], 0, 'row-major');

  console.log('a:', [...(a.data as Float64Array)]);
  console.log('b:', [...(b.data as Float64Array)]);

  inPlaceAdd(a, b);
  console.log('a += b →', [...(a.data as Float64Array)]); // [5, 7, 9]

  inPlaceSub(a, b);
  console.log('a -= b →', [...(a.data as Float64Array)]); // [1, 2, 3]

  inPlaceMul(a, b);
  console.log('a *= b →', [...(a.data as Float64Array)]); // [4, 10, 18]
}

if (import.meta.main) {
  testInPlaceOps();
}
