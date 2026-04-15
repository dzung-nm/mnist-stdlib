import ndarray from '@stdlib/ndarray-ctor';
import zeros from '@stdlib/ndarray-zeros';
import ndarray2array from '@stdlib/ndarray-to-array';

import type { NumericAndGenericDataType } from '@stdlib/types/ndarray';
import type { ndarray as NdArray } from '@stdlib/types/ndarray';

/**
 * Creates a copy of an array of ndarrays, where each new ndarray
 * has the same shape and data type as the original, but filled with zeros.
 * * @param x - Array of ndarrays.
 * @returns A new array containing zero-filled ndarrays.
 */
export function createZeroCopy(x: NdArray[]): NdArray[] {
  // Map over the input array to create a zero-filled version of each element
  return x.map((arr) => {
    /**
     * zeros() is a high-level helper that:
     * 1. Extracts the shape from the input ndarray.
     * 2. Extracts the dtype (e.g., 'float64', 'int32').
     * 3. Returns a new ndarray filled with 0s.
     */
    return zeros(arr.shape, {
      dtype: arr.dtype as NumericAndGenericDataType,
    });
  });
}

// --- Demo ---

function testCreateZeroCopy() {
  const original = [
    ndarray('float64', new Float64Array([1, 2, 3]), [3], [1], 0, 'row-major'),
    ndarray('float64', new Float64Array([4, 5]), [2], [1], 0, 'row-major'),
  ];

  console.log('Original arrays:');
  original.forEach((arr, i) => {
    console.log(`Array ${i}:`, ndarray2array(arr));
  });

  const zeroCopies = createZeroCopy(original);

  console.log('\nZero-filled copies:');
  zeroCopies.forEach((arr, i) => {
    console.log(`Array ${i}:`, ndarray2array(arr));
  });
}

if (import.meta.main) {
  testCreateZeroCopy();
}
