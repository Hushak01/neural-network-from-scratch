import numpy as np

class Layer:
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input):
        raise NotImplementedError

    def backward(self, output_gradient, learning_rate):
        raise NotImplementedError

class Dense(Layer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.weights = np.random.randn(output_size, input_size) * 0.01
        self.bias = np.zeros((output_size, 1))
        self.weights_gradient = None
        self.bias_gradient = None

    def forward(self, input):
        self.input = input
        return np.dot(self.input, self.weights.T) + self.bias.T

    def backward(self, output_gradient, learning_rate):
        self.weights_gradient = np.dot(output_gradient.T, self.input) / output_gradient.shape[0]
        self.bias_gradient = np.mean(output_gradient, axis=0).reshape(self.bias.shape)
        input_gradient = np.dot(output_gradient, self.weights)
        
        # Weights and biases are updated by the optimizer, so we only calculate gradients here.
        return input_gradient
        
        
        

class Dropout(Layer):
    def __init__(self, rate=0.5):
        super().__init__()
        self.rate = rate
        self.mask = None

    def forward(self, input):
        self.input = input
        # During training, apply dropout mask
        self.mask = (np.random.rand(*input.shape) > self.rate).astype(float)
        return self.input * self.mask

    def backward(self, output_gradient, learning_rate=None):
        # Only pass the gradient through the active neurons
        return output_gradient * self.mask