import ndarray from '@stdlib/ndarray-ctor';
import type { ndarray as NdArray } from '@stdlib/types/ndarray';

type NdArrayWithAccessors = NdArray & {
  iget: (i: number) => number;
  iset: (i: number, v: number) => void;
};

export function inPlaceMap(x: NdArray, f: (v: number) => number): void {
  const data = x.data;
  const n = x.length;

  // Fast path: contiguous Float64Array with no offset
  if (data instanceof Float64Array && x.offset === 0 && data.length === n) {
    for (let i = 0; i < n; i++) {
      data[i] = f(data[i]);
    }
    return;
  }

  // General fallback: handles arbitrary strides and offsets
  const arr = x as NdArrayWithAccessors;
  for (let i = 0; i < n; i++) {
    arr.iset(i, f(arr.iget(i)));
  }
}

// --- Demo ---

function testInPlaceMap() {
  const a = ndarray('float64', new Float64Array([1, 2, 3, 4]), [2, 2], [2, 1], 0, 'row-major');

  console.log('a before:', [...(a.data as Float64Array)]); // [1, 2, 3, 4]

  inPlaceMap(a, (v) => v * v);
  console.log('a after squaring:', [...(a.data as Float64Array)]); // [1, 4, 9, 16]
}

if (import.meta.main) {
  testInPlaceMap();
}
