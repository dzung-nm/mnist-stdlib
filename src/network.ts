import { writeFileSync } from 'node:fs';
import ndarray from '@stdlib/ndarray-ctor';
import type { ndarray as NdArray } from '@stdlib/types/ndarray';
import plot from '@stdlib/plot';

import { sigmoid, sigmoidPrime } from './sigmoid.ts';
import { boxMullerRandom } from './boxMuller.ts';
import { createZeroCopy } from './zerosCopy.ts';
import { Subtract } from './ndarrayOps.ts';
import { mulNdarray } from './ndarrayMul.ts';
import { transpose } from './transpose.ts';
import type { TrainingItem, TestItem } from './loadMNIST.ts';
import { loadMNISTFormatted } from './loadMNIST.ts';
import { shuffled } from './shuffle.ts';
import { inPlaceAdd, inPlaceSub, inPlaceMul } from './inPlaceOps.ts';
import { inPlaceMap } from './inPlaceMap.ts';
import { coloredLabel } from './utils.ts';

const COST_FUNCTIONS = {
  QUADRATIC: 'quadratic',
  CROSS_ENTROPY: 'cross-entropy',
} as const;

type CostFunction = (typeof COST_FUNCTIONS)[keyof typeof COST_FUNCTIONS];

type NetworkOptions = {
  sizes: number[];
  costFunc?: CostFunction;
};

class Network {
  sizes: number[];
  numLayers: number;
  biases: NdArray[];
  weights: NdArray[];
  costFunc: CostFunction;

  constructor(options: NetworkOptions) {
    this.sizes = options.sizes;
    this.numLayers = this.sizes.length;
    this.costFunc = options.costFunc || COST_FUNCTIONS.QUADRATIC;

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

  backPropagate(x: NdArray, y: NdArray, nablas: { nabla_b: NdArray[]; nabla_w: NdArray[] }) {
    const { nabla_b, nabla_w } = nablas;

    // feedforward
    const activations: NdArray[] = [x];
    const zs: NdArray[] = [];
    for (let i = 0; i < this.numLayers - 1; i++) {
      // z = w * a + b
      const z = mulNdarray(this.weights[i], activations[i]);
      inPlaceAdd(z, this.biases[i]);
      zs.push(z);
      activations.push(sigmoid(z));
    }

    // backward pass
    const lastActivation = activations[activations.length - 1];
    const lastZ = zs[zs.length - 1];
    let delta: NdArray;
    if (this.costFunc === COST_FUNCTIONS.CROSS_ENTROPY) {
      delta = Subtract(lastActivation, y);
    } else {
      // Default to quadratic cost function
      // delta = (output - y) * sigmoidPrime(z)
      delta = Subtract(lastActivation, y);
      inPlaceMul(delta, sigmoidPrime(lastZ));
    }

    for (let l = this.numLayers - 2; l >= 0; l--) {
      inPlaceAdd(nabla_b[l], delta);
      const aPrev = activations[l];
      inPlaceAdd(nabla_w[l], mulNdarray(delta, transpose(aPrev)));

      if (l > 0) {
        const wT = transpose(this.weights[l]);
        delta = mulNdarray(wT, delta);
        const zPrev = zs[l - 1];
        inPlaceMul(delta, sigmoidPrime(zPrev));
      }
    }
  }

  updateMiniBatch(miniBatch: TrainingItem[], eta: number, regularization: number, trainingDataSize: number) {
    // Implementation for updating the network's weights and biases using a mini-batch of training data
    const nabla_b = createZeroCopy(this.biases);
    const nabla_w = createZeroCopy(this.weights);
    const weightDecay = 1 - (eta * regularization) / trainingDataSize;

    miniBatch.forEach(([x, y]) => this.backPropagate(x, y, { nabla_b, nabla_w }));

    for (let i = 0; i < this.biases.length; i++) {
      const etaOverBatchSize = eta / miniBatch.length;
      inPlaceMap(nabla_b[i], (v) => v * etaOverBatchSize);
      inPlaceMap(nabla_w[i], (v) => v * etaOverBatchSize);
      inPlaceSub(this.biases[i], nabla_b[i]);
      inPlaceMap(this.weights[i], (v) => v * weightDecay);
      inPlaceSub(this.weights[i], nabla_w[i]);
    }
  }

  feedForward(x: NdArray): NdArray {
    let activation = x;
    for (let i = 0; i < this.numLayers - 1; i++) {
      const z = mulNdarray(this.weights[i], activation);
      inPlaceAdd(z, this.biases[i]);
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

  evaluateOnTraining(trainingData: TrainingItem[]): number {
    const trainingResults = trainingData.map(([x, y]) => {
      const output = this.feedForward(x);
      const data = Array.from(output.data as Float64Array);
      const predicted = data.indexOf(Math.max(...data));
      const actual = Array.from(y.data as Float64Array).indexOf(1);
      return predicted === actual ? 1 : 0;
    });
    return trainingResults.reduce((a: number, b: number) => a + b, 0);
  }

  /**
   * Detects if the training process is overfitting or stalling.
   * * @param accuracies - Array of accuracy values (e.g., [0.52, 0.67, ...])
   * @param patience - Number of epochs to wait for an improvement before stopping.
   * @param minDelta - Minimum change in accuracy to be considered an improvement.
   * @returns boolean - True if the training should be terminated.
   */
  shouldStopEarly(accuracies: number[], patience: number = 20, minDelta: number = 0.1): boolean {
    if (accuracies.length <= patience) {
      return false;
    }

    const recentAccuracies = accuracies.slice(-patience);
    const maxRecentAccuracy = Math.max(...recentAccuracies);
    const previousMaxAccuracy = Math.max(...accuracies.slice(0, -patience));

    if (maxRecentAccuracy < previousMaxAccuracy + minDelta) {
      console.log(`Early stopping triggered: max recent accuracy (${maxRecentAccuracy.toFixed(4)}) did 
      not improve over previous max accuracy (${previousMaxAccuracy.toFixed(4)}) by at least ${minDelta}`);
      return true;
    }

    return false;
  }

  SDG(
    data: {
      trainingData: TrainingItem[];
      validationData: TestItem[];
      testData: TestItem[];
    },
    params: {
      epochs: number;
      miniBatchSize: number;
      eta: number;
      regularization: number;
      stopEarly?: boolean;
    },
  ) {
    const { trainingData, validationData, testData } = data;
    const { epochs, miniBatchSize, eta, regularization, stopEarly = true } = params;

    const trainingAccuracies: number[] = [];
    const validationAccuracies: number[] = [];
    const testAccuracies: number[] = [];

    for (let epoch = 0; epoch < epochs; epoch++) {
      const timeStart = Date.now();

      const shuffledData = shuffled(trainingData);

      const miniBatches = [];
      for (let i = 0; i < shuffledData.length; i += miniBatchSize) {
        miniBatches.push(shuffledData.slice(i, i + miniBatchSize));
      }

      miniBatches.forEach((miniBatch) => this.updateMiniBatch(miniBatch, eta, regularization, trainingData.length));

      const timeTaken = (Date.now() - timeStart) / 1000;

      const trainingResults = this.evaluateOnTraining(trainingData);
      const trainingAccuracy = (trainingResults / trainingData.length) * 100;
      trainingAccuracies.push(trainingAccuracy);
      const validationResults = this.evaluate(validationData);
      const validationAccuracy = (validationResults / validationData.length) * 100;
      validationAccuracies.push(validationAccuracy);
      const testResults = this.evaluate(testData);
      const testAccuracy = (testResults / testData.length) * 100;
      testAccuracies.push(testAccuracy);
      console.log(
        `Epoch ${(epoch + 1).toString().padStart(3, '0')}: time = ${timeTaken.toFixed(3)}s,`,
        `Training Accuracy: ${trainingAccuracy.toFixed(2)}%,`,
        `Validation Accuracy: ${validationAccuracy.toFixed(2)}%,`,
        `\x1b[90mTest Accuracy: ${testAccuracy.toFixed(2)}%\x1b[0m`,
      );

      if (stopEarly && this.shouldStopEarly(validationAccuracies)) {
        break;
      }
    }

    const epochIndices = Array.from({ length: trainingAccuracies.length }, (_, i) => i + 1);
    const plt = plot([epochIndices, epochIndices], [trainingAccuracies, testAccuracies], {
      title: 'Accuracy on Training and Test Data',
      xLabel: 'Epoch',
      yLabel: 'Accuracy (%)',
      labels: ['Training', 'Test'],
      renderFormat: 'html',
    });
    const html = plt.render('html');
    writeFileSync('results/accuracy_plot.html', html);
    console.log('Accuracy plot is saved to results/accuracy_plot.html');
  }
}

if (import.meta.main) {
  console.log('================================');

  // Initialize the network
  const net = new Network({
    sizes: [784, 30, 10],
    costFunc: COST_FUNCTIONS.CROSS_ENTROPY,
  });
  console.log('Network initialized with sizes =', net.sizes, ' and cost function =', net.costFunc);

  // Load MNIST data
  const mnist = loadMNISTFormatted('data');
  const trainingDataVol = 50000; // Use a smaller subset of training data for faster training during development
  const trainingData = mnist.trainingData.slice(0, trainingDataVol);
  const validationData = mnist.validationData;
  const testData = mnist.testData;
  console.log(
    coloredLabel(
      `Loaded MNIST data with ${trainingData.length} training samples, ${validationData.length} validation samples, and ${testData.length} test samples`,
    ),
  );

  // Setup training parameters
  const epochs = 30;
  const miniBatchSize = 10;
  const eta = 0.5;
  const regularization = 5.0; // L2 regularization parameter, turn it off by setting to 0
  const stopEarly = false; // Enable early stopping based on validation accuracy

  console.log(
    coloredLabel(
      `Starting training for ${epochs} epochs with mini-batch size = ${miniBatchSize}, learning rate = ${eta}, L2 regularization = ${regularization}`,
    ),
  );
  console.log('================================');
  net.SDG(
    {
      trainingData,
      validationData,
      testData,
    },
    {
      epochs,
      miniBatchSize,
      eta,
      regularization,
      stopEarly,
    },
  );
}
