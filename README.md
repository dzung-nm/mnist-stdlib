# MNIST Neural Network with stdlib

A TypeScript implementation of a neural network for MNIST digit recognition, built with [@stdlib](https://stdlib.io/) - just my learning!.

## Project Structure

- `src/network.ts`: Core network architecture
- `src/loadMNIST.ts`: MNIST dataset loading utilities
- `data/`: Training and test data directory
- `results/`: Output visualization and metrics

## Getting Started

### Prerequisites

Before running the program, you may need to extract the training and test data:

1. Navigate to the `data/` directory
2. Extract the `Archive.zip` file - it contains the required `*.bin` data files

### Running the Program

To run the neural network:

```bash
node ./src/network.ts
```
