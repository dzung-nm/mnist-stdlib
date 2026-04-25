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

const WEIGHT_INIT_METHODS = {
  STANDARD: 'standard',
  XAVIER: 'xavier',
  HE: 'he',
} as const;

type WeightInitMethod = (typeof WEIGHT_INIT_METHODS)[keyof typeof WEIGHT_INIT_METHODS];

type TrainingParams = {
  epochs: number;
  miniBatchSize: number;
  eta: number;
  regularizationL1?: number;
  regularizationL2?: number;
  stopEarly: boolean;
};

type TrainingData = {
  trainingData: TrainingItem[];
  validationData: TestItem[];
  testData: TestItem[];
};

type NetworkOptions = {
  sizes: number[];
  costFunc?: CostFunction;
  weightInitMethod?: WeightInitMethod;
  trainingParams: TrainingParams;
  data: TrainingData;
};

class Network {
  // Network configuration
  sizes: number[];
  costFunc: CostFunction;
  weightInitMethod: WeightInitMethod;
  trainingParams: TrainingParams;
  data: TrainingData;

  // Private properties
  numLayers: number;
  biases: NdArray[] = [];
  weights: NdArray[] = [];

  // For tracking accuracy over epochs
  trainingAccuracies: number[] = [];
  validationAccuracies: number[] = [];
  testAccuracies: number[] = [];

  constructor(options: NetworkOptions) {
    this.sizes = options.sizes;
    this.costFunc = options.costFunc || COST_FUNCTIONS.QUADRATIC;
    this.weightInitMethod = options.weightInitMethod || WEIGHT_INIT_METHODS.STANDARD;
    this.trainingParams = options.trainingParams;
    this.data = options.data;

    this.numLayers = this.sizes.length;
    this.weightInitializer();
  }

  weightInitializer() {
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

    const randomWeight = (rows: number, cols: number) => {
      const scale =
        this.weightInitMethod === WEIGHT_INIT_METHODS.XAVIER
          ? Math.sqrt(1 / cols)
          : this.weightInitMethod === WEIGHT_INIT_METHODS.HE
          ? Math.sqrt(2 / cols)
          : 1;
      return Array.from({ length: rows * cols }, () => boxMullerRandom() * scale);
    };

    this.weights = Array.from({ length: this.numLayers - 1 }, (_, i) => {
      const rows = this.sizes[i + 1];
      const cols = this.sizes[i];
      return ndarray(
        'float64',
        randomWeight(rows, cols),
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

  updateMiniBatch(miniBatch: TrainingItem[]) {
    const { eta, regularizationL1, regularizationL2 } = this.trainingParams;
    const trainingDataSize = this.data.trainingData.length;

    const nabla_b = createZeroCopy(this.biases);
    const nabla_w = createZeroCopy(this.weights);

    miniBatch.forEach(([x, y]) => this.backPropagate(x, y, { nabla_b, nabla_w }));

    for (let i = 0; i < this.biases.length; i++) {
      const etaOverBatchSize = eta / miniBatch.length;
      inPlaceMap(nabla_b[i], (v) => v * etaOverBatchSize);
      inPlaceMap(nabla_w[i], (v) => v * etaOverBatchSize);
      inPlaceSub(this.biases[i], nabla_b[i]);

      // Apply regularizations to weights before updating
      if (typeof regularizationL1 === 'number' && typeof regularizationL2 === 'number') {
        const weightDecay = 1 - (eta * regularizationL2) / trainingDataSize;
        // Apply both L1 and L2 regularization
        inPlaceMap(
          this.weights[i],
          (v) => v * weightDecay - (Math.sign(v) * eta * regularizationL1) / trainingDataSize,
        );
      } else if (typeof regularizationL2 === 'number') {
        // Apply L2 regularization only
        const weightDecay = 1 - (eta * regularizationL2) / trainingDataSize;
        inPlaceMap(this.weights[i], (v) => v * weightDecay);
      } else if (typeof regularizationL1 === 'number') {
        // Apply L1 regularization only
        inPlaceMap(
          this.weights[i],
          (v) => v - (Math.sign(v) * eta * regularizationL1) / trainingDataSize,
        );
      }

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

  evaluateOnTestData(testData: TestItem[]): number {
    const testResults = testData.map(([x, y]) => {
      const output = this.feedForward(x);
      const data = Array.from(output.data as Float64Array);
      const predicted = data.indexOf(Math.max(...data));
      return predicted === y ? 1 : 0;
    });
    return testResults.reduce((a: number, b: number) => a + b, 0);
  }

  evaluateOnTrainingData(trainingData: TrainingItem[]): number {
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

  calculateAccuracyAndLog(epoch: number, timeTaken: number): void {
    const { trainingData, validationData, testData } = this.data;

    const trainingResults = this.evaluateOnTrainingData(trainingData);
    const trainingAccuracy = (trainingResults / trainingData.length) * 100;
    this.trainingAccuracies.push(trainingAccuracy);

    const validationResults = this.evaluateOnTestData(validationData);
    const validationAccuracy = (validationResults / validationData.length) * 100;
    const isNewValidationRecord =
      this.validationAccuracies.length === 0 ||
      validationAccuracy > Math.max(...this.validationAccuracies);
    this.validationAccuracies.push(validationAccuracy);

    const testResults = this.evaluateOnTestData(testData);
    const testAccuracy = (testResults / testData.length) * 100;
    this.testAccuracies.push(testAccuracy);

    const validationLabel = isNewValidationRecord
      ? `\x1b[92m\x1b[1mValidation Accuracy: ${validationAccuracy.toFixed(2)}%\x1b[0m`
      : `Validation Accuracy: ${validationAccuracy.toFixed(2)}%`;

    console.log(
      `Epoch ${(epoch + 1).toString().padStart(3, '0')}: time = ${timeTaken.toFixed(3)}s,`,
      `Training Accuracy: ${trainingAccuracy.toFixed(2)}%,`,
      `${validationLabel},`,
      `\x1b[90mTest Accuracy: ${testAccuracy.toFixed(2)}%\x1b[0m`,
    );
  }

  drawPlots() {
    const epochIndices = Array.from({ length: this.trainingAccuracies.length }, (_, i) => i + 1);
    const plt = plot([epochIndices, epochIndices], [this.trainingAccuracies, this.testAccuracies], {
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

  SDG() {
    const { epochs, miniBatchSize, stopEarly } = this.trainingParams;

    this.trainingAccuracies = [];
    this.validationAccuracies = [];
    this.testAccuracies = [];

    for (let epoch = 0; epoch < epochs; epoch++) {
      const timeStart = Date.now();

      const miniBatches = [];
      const shuffledData = shuffled(this.data.trainingData);
      for (let i = 0; i < shuffledData.length; i += miniBatchSize) {
        miniBatches.push(shuffledData.slice(i, i + miniBatchSize));
      }

      miniBatches.forEach((miniBatch) => this.updateMiniBatch(miniBatch));

      const timeTaken = (Date.now() - timeStart) / 1000;

      this.calculateAccuracyAndLog(epoch, timeTaken);

      if (stopEarly && this.shouldStopEarly(this.validationAccuracies)) {
        break;
      }
    }

    this.drawPlots();
  }
}

if (import.meta.main) {
  console.log('================================');

  // Load MNIST data
  const mnist = loadMNISTFormatted('data');

  // Initialize the network
  const net = new Network({
    sizes: [784, 30, 10],
    costFunc: COST_FUNCTIONS.CROSS_ENTROPY,
    weightInitMethod: WEIGHT_INIT_METHODS.XAVIER,
    trainingParams: {
      epochs: 200,
      miniBatchSize: 10,
      eta: 0.5, // Learning rate
      regularizationL1: 1, // L1 regularization parameter
      regularizationL2: 1, // L2 regularization parameter
      stopEarly: true, // Enable early stopping based on validation accuracy
    },
    data: {
      trainingData: mnist.trainingData.slice(0, 10000), // Use a smaller subset of training data for faster training during development
      validationData: mnist.validationData,
      testData: mnist.testData,
    },
  });

  console.log('Network initialized with sizes =', net.sizes, ' and cost function =', net.costFunc, 'and weight initialization method =', net.weightInitMethod);
  console.log('Training parameters:', net.trainingParams);
  console.log(
    coloredLabel(
      `Loaded MNIST data with ${net.data.trainingData.length} training samples, ${net.data.validationData.length} validation samples, and ${net.data.testData.length} test samples`,
    ),
  );

  console.log('================================');

  net.SDG();
}
