# Neural Network From Scratch

A lightweight educational neural network library implemented entirely in Python using NumPy.

This project demonstrates how core deep learning components — layers, activations, loss functions, optimizers, and metrics — can be implemented from first principles without relying on high-level frameworks such as PyTorch or TensorFlow.

## Features

### Layers
- Dense (fully connected)
- Dropout

### Activation Functions
- ReLU
- Sigmoid
- LeakyReLU
- Tanh
- Softmax

### Loss Functions
- Mean Squared Error (MSE)
- CrossEntropy
- BinaryCrossEntropy

### Optimizers
- SGD
- Adam

### Metrics
- Accuracy
- Precision
- Recall
- F1Score

## Project Structure

```text
neural-network-from-scratch/
├── neural_net/                  # Core neural network implementation
|   ├── __init__.py
│   ├── activations.py
│   ├── layers.py
│   ├── losses.py
│   ├── metrics.py
│   ├── network.py
│   └── optimizers.py
│
├── examples/
│   └── example_training.py      # Example training workflows
│
├── tests/                       # Unit tests (planned)
│
├── README.md
└── requirements.txt
```

## How It Works

The library follows a simple sequential design:
1. **Build**: Stack layers and activations using the `NeuralNetwork` class.
2. **Configure**: Set a loss function and optimizer.
3. **Metrics**: Optionally add evaluation metrics.
4. **Train**: Use the built-in training loop with your data.
5. **Predict**: Run inference using the `predict()` method.

The main `NeuralNetwork` class manages:
- Forward propagation through all layers.
- Backward propagation through the network.
- Parameter collection from trainable layers.
- Optimizer updates.
- Metric evaluation on training and validation data.

## Implemented Components

| Category | Components |
| :--- | :--- |
| **Layers** | Dense, Dropout |
| **Activations** | ReLU, Sigmoid, LeakyReLU, Tanh, Softmax |
| **Losses** | MSE, CrossEntropy, BinaryCrossEntropy |
| **Optimizers** | SGD, Adam |
| **Metrics** | Accuracy, Precision, Recall, F1Score |

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Hushak01/neural-network-from-scratch.git
   cd neural-network-from-scratch
   ```

2. **Install dependencies**:
   The project requires Python 3.9+ and NumPy.
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

Run the provided example script to see the library in action:
```bash
python examples/example_training.py
```

### Usage Example

```python
import numpy as np
from neural_net.network import NeuralNetwork
from neural_net.layers import Dense
from neural_net.activations import ReLU, Softmax
from neural_net.losses import CrossEntropy
from neural_net.optimizers import Adam
from neural_net.metrics import Accuracy

# Example dataset
x_train = np.random.rand(500, 4)
y_train = np.eye(3)[np.random.randint(0, 3, 500)]

# Build network
model = NeuralNetwork()
model.add(Dense(input_size=4, output_size=10))
model.add(ReLU())
model.add(Dense(input_size=10, output_size=3))
model.add(Softmax())

# Configure training
model.set_loss(CrossEntropy())
model.set_optimizer(Adam(learning_rate=0.01))
model.add_metric(Accuracy())

# Train
model.train(x_train, y_train, epochs=20, batch_size=32)
```

## Example Scenarios Included

The `example_training.py` script demonstrates several patterns:
- **Multi-class classification**: Using Dense, ReLU, Softmax, and CrossEntropy.
- **Multi-label classification**: Using Dense, ReLU, Sigmoid, and BinaryCrossEntropy.
- **Architecture Experimentation**: Shows how to stack multiple hidden layers and include dropout regularization.

## Educational Purpose

This project is intended for:

- Students learning neural network fundamentals
- Developers who want to understand backpropagation and training pipelines at a lower level
- Experimentation with simple feedforward architectures
- Portfolio demonstration of machine learning fundamentals and modular software design

## Roadmap

Planned improvements:

- Add a comprehensive test suite
- Implement model save/load functionality
- Expand layer types
- Improve training history reporting
- Package the project for installation via pip

*Note: This is not intended to replace production-grade frameworks like PyTorch or TensorFlow.*

## Contributing

Contributions, suggestions, and improvements are welcome! You can contribute by reporting bugs, improving documentation, adding tests, or extending the library with new features.

