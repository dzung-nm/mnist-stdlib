import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import ndarray from '@stdlib/ndarray-ctor';

import type { ndarray as NdArray } from '@stdlib/types/ndarray';

type TrainingItem = [NdArray, NdArray]; // [image (784,1), one-hot label (10,1)]
type TestItem = [NdArray, number]; // [image (784,1), label]

interface MnistDataset {
  images: NdArray; // shape [N, 784], float32
  labels: NdArray; // shape [N], uint8
  count: number;
}

interface MnistData {
  training: MnistDataset;
  validation: MnistDataset;
  test: MnistDataset;
}

interface MnistFormatted {
  trainingData: TrainingItem[];
  validationData: TestItem[];
  testData: TestItem[];
}

function loadImages(filePath: string): { count: number; dims: number; data: Float32Array } {
  const buf = readFileSync(filePath);
  const count = buf.readUInt32LE(0);
  const dims = buf.readUInt32LE(4);
  const data = new Float32Array(buf.buffer, buf.byteOffset + 8, count * dims);
  return { count, dims, data };
}

function loadLabels(filePath: string): { count: number; data: Uint8Array } {
  const buf = readFileSync(filePath);
  const count = buf.readUInt32LE(0);
  const data = new Uint8Array(buf.buffer, buf.byteOffset + 4, count);
  return { count, data };
}

function buildDataset(dataDir: string, name: string): MnistDataset {
  const img = loadImages(join(dataDir, `${name}-images.bin`));
  const lbl = loadLabels(join(dataDir, `${name}-labels.bin`));

  const images = ndarray('float32', img.data, [img.count, img.dims], [img.dims, 1], 0, 'row-major');
  const labels = ndarray('uint8', lbl.data, [lbl.count], [1], 0, 'row-major');

  return { images, labels, count: img.count };
}

function loadMNIST(dataDir: string): MnistData {
  return {
    training: buildDataset(dataDir, 'train'),
    validation: buildDataset(dataDir, 'validation'),
    test: buildDataset(dataDir, 'test'),
  };
}

function imageToColumn(dataset: MnistDataset, index: number): NdArray {
  // const offset = index * 784;
  const slice = new Float64Array(784);
  for (let i = 0; i < 784; i++) {
    slice[i] = dataset.images.get(index, i);
  }
  return ndarray('float64', slice, [784, 1], [1, 1], 0, 'row-major');
}

function oneHotLabel(label: number): NdArray {
  const data = new Float64Array(10);
  data[label] = 1.0;
  return ndarray('float64', data, [10, 1], [1, 1], 0, 'row-major');
}

function formatTraining(dataset: MnistDataset): TrainingItem[] {
  const result: TrainingItem[] = new Array(dataset.count);
  for (let i = 0; i < dataset.count; i++) {
    result[i] = [imageToColumn(dataset, i), oneHotLabel(dataset.labels.get(i))];
  }
  return result;
}

function formatTest(dataset: MnistDataset): TestItem[] {
  const result: TestItem[] = new Array(dataset.count);
  for (let i = 0; i < dataset.count; i++) {
    result[i] = [imageToColumn(dataset, i), dataset.labels.get(i)];
  }
  return result;
}

function loadMNISTFormatted(dataDir: string): MnistFormatted {
  const raw = loadMNIST(dataDir);
  return {
    trainingData: formatTraining(raw.training),
    validationData: formatTest(raw.validation),
    testData: formatTest(raw.test),
  };
}

export { loadMNIST, loadMNISTFormatted };
export type { MnistData, MnistDataset, MnistFormatted, TrainingItem, TestItem };
