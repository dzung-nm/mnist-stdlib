import ndarray from '@stdlib/ndarray-ctor';
import zeros from '@stdlib/ndarray-zeros';
import binary from '@stdlib/ndarray-base-binary';
import add from '@stdlib/math-base-ops-add';
import sub from '@stdlib/math-base-ops-sub';
import mul from '@stdlib/math-base-ops-mul';

import type { NumericAndGenericDataType } from '@stdlib/types/ndarray';
import type { ndarray as NdArray } from '@stdlib/types/ndarray';

/**
 * Calculate the element-wise addition, subtraction, or multiplication of two ndarrays.
 * The function checks that the input arrays have the same shape, creates an output 
 * array filled with zeros, and then applies the specified operation using a binary function.
 */
function compute(x: NdArray, y: NdArray, operation: 'add' | 'sub' | 'mul'): NdArray {
  if (x.shape.toString() !== y.shape.toString()) {
    throw new Error('Input arrays must have the same shape');
  }

  const z = zeros(x.shape, {
    dtype: x.dtype as NumericAndGenericDataType,
  });

  const op = operation === 'add' ? add : operation === 'sub' ? sub : mul;

  /**
   * binary( arrays, fcn )
   * arrays: [input1, input2, output]
   * fcn: function to process each pair of elements
   */
  binary([x, y, z], op);

  return z;
}

export const Hadamard = (x: NdArray, y: NdArray) => compute(x, y, 'mul');
export const Add = (x: NdArray, y: NdArray) => compute(x, y, 'add');
export const Subtract = (x: NdArray, y: NdArray) => compute(x, y, 'sub');

// --- Demo ---

function testCompute() {
  const a = ndarray('float64', new Float64Array([1, 2, 3]), [3], [1], 0, 'row-major');
  const b = ndarray('float64', new Float64Array([4, 5, 6]), [3], [1], 0, 'row-major');

  console.log('Array a:');
  console.log(a.toString());

  console.log('\nArray b:');
  console.log(b.toString());

  const sum = compute(a, b, 'add');
  console.log('\na + b:');
  console.log(sum.toString());
  const difference = compute(a, b, 'sub');
  console.log('\na - b:');
  console.log(difference.toString());

  const product = compute(a, b, 'mul');
  console.log('\na * b:');
  console.log(product.toString());
}

if (import.meta.main) {
  testCompute();
}
