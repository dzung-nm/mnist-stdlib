import ndarray from '@stdlib/ndarray-ctor';
import type { ndarray as NdArray } from '@stdlib/types/ndarray';

import { sigmoid, sigmoidPrime, ndarrayMap } from './sigmoid.ts';
import { boxMullerRandom } from './boxMuller.ts';
import { createZeroCopy } from './zerosCopy.ts';
import { Add, Subtract, Hadamard } from './ndarrayOps.ts';
import { mulNdarray } from './ndarrayMul.ts';
import { transpose } from './transpose.ts';
import type { TrainingItem, TestItem } from './loadMNIST.ts';
import { loadMNISTFormatted } from './loadMNIST.ts';
import { shuffled } from './shuffle.ts';

type NetworkOptions = {
  sizes: number[];
};

class Network {
  sizes: number[];
  numLayers: number;
  biases: NdArray[];
  weights: NdArray[];

  constructor(options: NetworkOptions) {
    this.sizes = options.sizes;
    this.numLayers = this.sizes.length;

    this.biases = Array.from({ length: this.numLayers - 1 }, (_, i) => {
      const size = this.sizes[i + 1];
      return ndarray(
        'float64',
        Array.from({ length: size }, () => boxMullerRandom()),
        [size, 1],
        [1, 1],
        0,
        'row-major',
      );
    });

    this.weights = Array.from({ length: this.numLayers - 1 }, (_, i) => {
      const rows = this.sizes[i + 1];
      const cols = this.sizes[i];
      return ndarray(
        'float64',
        Array.from({ length: rows * cols }, () => boxMullerRandom()),
        [rows, cols],
        [cols, 1],
        0,
        'row-major',
      );
    });
  }

  backPropagate(x: NdArray, y: NdArray): { nabla_b: NdArray[]; nabla_w: NdArray[] } {
    const nabla_b = createZeroCopy(this.biases);
    const nabla_w = createZeroCopy(this.weights);

    // feedforward
    const activations: NdArray[] = [x];
    const zs: NdArray[] = [];
    for (let i = 0; i < this.numLayers - 1; i++) {
      const w = this.weights[i];
      const a = activations[i];
      const b = this.biases[i];
      const z = Add(mulNdarray(w, a), b);
      // Note: The above code is a direct implementation of the feedforward step.
      // In practice, you would want to optimize this by combining the operations and avoiding unnecessary array creations.
      // For example, you could compute z in-place without creating intermediate arrays for the weighted input and bias addition.
      // However, for clarity and correctness, we are keeping it straightforward here.
      // const z = ndarray('float64', new Float64Array(w.shape[0]), [w.shape[0], 1], [1, 1], 0, 'row-major');
      // for (let j = 0; j < w.shape[0]; j++) {
      //   let zj = b.get(j, 0);
      //   for (let k = 0; k < w.shape[1]; k++) {
      //     zj += w.get(j, k) * a.get(k, 0);
      //   }
      //   z.set(j, 0, zj);
      // }
      zs.push(z);
      activations.push(sigmoid(z));
    }

    // backward pass
    const lastActivation = activations[activations.length - 1];
    const lastZ = zs[zs.length - 1];
    let delta = Hadamard(Subtract(lastActivation, y), sigmoidPrime(lastZ));

    for (let l = this.numLayers - 2; l >= 0; l--) {
      nabla_b[l] = delta;
      const aPrev = activations[l];
      nabla_w[l] = mulNdarray(delta, transpose(aPrev));

      if (l > 0) {
        const wT = transpose(this.weights[l]);
        delta = mulNdarray(wT, delta);
        const zPrev = zs[l - 1];
        delta = Hadamard(delta, sigmoidPrime(zPrev));
      }
    }

    return { nabla_b, nabla_w };
  }

  updateMiniBatch(miniBatch: TrainingItem[], eta: number) {
    // Implementation for updating the network's weights and biases using a mini-batch of training data
    const nabla_b = createZeroCopy(this.biases);
    const nabla_w = createZeroCopy(this.weights);

    miniBatch.forEach(([x, y]) => {
      const { nabla_b: delta_nabla_b, nabla_w: delta_nabla_w } = this.backPropagate(x, y);
      for (let i = 0; i < nabla_b.length; i++) {
        // Todo: This is not the most efficient way to accumulate the gradients, but it is straightforward.
        nabla_b[i] = Add(nabla_b[i], delta_nabla_b[i]);
        nabla_w[i] = Add(nabla_w[i], delta_nabla_w[i]);
      }
    });

    for (let i = 0; i < this.biases.length; i++) {
      const etaOverBatchSize = eta / miniBatch.length;
      this.biases[i] = Subtract(
        this.biases[i],
        ndarrayMap(nabla_b[i], (v) => v * etaOverBatchSize),
      );
      this.weights[i] = Subtract(
        this.weights[i],
        ndarrayMap(nabla_w[i], (v) => v * etaOverBatchSize),
      );
    }
  }

  feedForward(x: NdArray): NdArray {
    let activation = x;
    for (let i = 0; i < this.numLayers - 1; i++) {
      const w = this.weights[i];
      const b = this.biases[i];
      const z = Add(mulNdarray(w, activation), b);
      activation = sigmoid(z);
    }
    return activation;
  }

  evaluate(testData: TestItem[]): number {
    const testResults = testData.map(([x, y]) => {
      const output = this.feedForward(x);
      const data = Array.from(output.data as Float64Array);
      const predicted = data.indexOf(Math.max(...data));
      return predicted === y ? 1 : 0;
    });
    return testResults.reduce((a: number, b: number) => a + b, 0);
  }

  SDG(
    trainingData: TrainingItem[],
    epochs: number,
    miniBatchSize: number,
    eta: number,
    testData?: TestItem[],
  ) {
    for (let epoch = 0; epoch < epochs; epoch++) {
      const timeStart = Date.now();

      const shuffledData = shuffled(trainingData);

      const miniBatches = [];
      for (let i = 0; i < shuffledData.length; i += miniBatchSize) {
        miniBatches.push(shuffledData.slice(i, i + miniBatchSize));
      }

      miniBatches.forEach((miniBatch) => this.updateMiniBatch(miniBatch, eta));

      const timeTaken = (Date.now() - timeStart) / 1000;

      if (testData) {
        const testResults = this.evaluate(testData);
        const accuracy = (testResults / testData.length) * 100;
        console.log(
          `Epoch ${epoch + 1}: ${testResults} / ${testData.length} (${accuracy.toFixed(2)}%) - Time: ${timeTaken}s`,
        );
      } else {
        console.log(`Epoch ${epoch + 1} completed in ${timeTaken}s`);
      }
    }
  }
}

if (import.meta.main) {
  const net = new Network({ sizes: [784, 30, 10] });
  const mnist = loadMNISTFormatted('data');
  const trainingData = mnist.trainingData.slice(0, 5000); // Use a subset of the training data for faster testing
  const testData = mnist.testData.slice(0, 1000); // Use a subset of the test data for faster testing
  net.SDG(trainingData, 10, 10, 3.0, testData);
}
