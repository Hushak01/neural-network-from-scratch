import numpy as np

from neural_net.network import NeuralNetwork
from neural_net.layers import Dense, Dropout
from neural_net.activations import ReLU, Sigmoid, LeakyReLU, Softmax
from neural_net.losses import MSE, CrossEntropy, BinaryCrossEntropy
from neural_net.optimizers import Adam
from neural_net.metrics import Accuracy, Precision, Recall, F1Score

# Create sample data
X = np.random.randn(100, 2)
y = (np.sum(X, axis=1) > 0).astype(int).reshape(-1, 1)

# Dataset
x_train = np.random.rand(500, 2)
y_train = np.eye(2)[(x_train[:, 0] + x_train[:, 1] > 1).astype(int)]
x_val = np.random.rand(100, 2)
y_val = np.eye(2)[(x_val[:, 0] + x_val[:, 1] > 1).astype(int)]

# Create and configure the network
network = NeuralNetwork()
network.add(Dense(2, 128))        # First hidden layer with 128 neurons
network.add(ReLU())
network.add(Dense(128, 64))       # Second hidden layer with 64 neurons
network.add(ReLU())
network.add(Dense(64, 32))        # Third hidden layer with 32 neurons
network.add(LeakyReLU(alpha=0.01))
network.add(Dropout(rate=0.3))
network.add(Dense(32, 2))         # Output layer with 1 neuron
network.add(Softmax())

# Set loss and optimizer
network.set_loss(CrossEntropy())
network.set_optimizer(Adam(learning_rate=0.01))

network.add_metric(Accuracy())
network.add_metric(Precision())

# Train the network
#network.train(x_train, y_train, epochs=50, batch_size=32, x_val=x_val, y_val=y_val)

# Make predictions
test_input = np.array([[1.0, 2.0]])
#prediction = network.predict(test_input)
#print(f"Prediction for input {test_input}: {prediction}")




# Dataset: Multi-class (3 classes)

x_train = np.random.rand(500, 4)
y_train = np.eye(3)[np.random.randint(0, 3, 500)]
x_val = np.random.rand(100, 4)
y_val = np.eye(3)[np.random.randint(0, 3, 100)]

# Build network
nn = NeuralNetwork()
nn.add(Dense(input_size=4, output_size=10))
nn.add(ReLU())
nn.add(Dense(input_size=10, output_size=3))
nn.add(Softmax())

# Set loss, optimizer, and metrics
nn.set_loss(CrossEntropy())
nn.set_optimizer(Adam(learning_rate=0.01))
nn.add_metric(Accuracy())

# Train network
#nn.train(x_train, y_train, epochs=20, batch_size=32, x_val=x_val, y_val=y_val)



# Dataset: Multi-label (3 labels)
x_train = np.random.rand(500, 4)
y_train = (np.random.rand(500, 3) > 0.5).astype(int)
x_val = np.random.rand(100, 4)
y_val = (np.random.rand(100, 3) > 0.5).astype(int)

# Build network
nn = NeuralNetwork()
nn.add(Dense(input_size=4, output_size=10))
nn.add(ReLU())
nn.add(Dense(input_size=10, output_size=3))
nn.add(Sigmoid())

# Set loss, optimizer, and metrics
nn.set_loss(BinaryCrossEntropy())
nn.set_optimizer(Adam(learning_rate=0.01))
nn.add_metric(Accuracy())
nn.add_metric(Precision())
nn.add_metric(Recall())
nn.add_metric(F1Score())

# Set multi-label mode
nn.set_multi_label(True)

# Train network
#nn.train(x_train, y_train, epochs=20, batch_size=32, x_val=x_val, y_val=y_val)


