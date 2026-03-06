import numpy as np

class Activation:
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input):
        raise NotImplementedError

    def backward(self, output_gradient, learning_rate=None):
        raise NotImplementedError

class ReLU(Activation):
    
    
    
    def forward(self, input):
        self.input = input
        return np.maximum(0, input)

    def backward(self, output_gradient,learning_rate=None):
        return np.where(self.input > 0, output_gradient, 0)

class Sigmoid(Activation):
    def forward(self, input):
        self.input = input
        self.output = 1 / (1 + np.exp(-input))
        return self.output

    def backward(self, output_gradient,learning_rate=None):
        return output_gradient * self.output * (1 - self.output)
        
        
       
class LeakyReLU(Activation):
    def __init__(self, alpha=0.01):
        super().__init__()
        self.alpha = alpha

    def forward(self, input):
        self.input = input
        return np.where(input > 0, input, self.alpha * input)

    def backward(self, output_gradient, learning_rate=None):
        return np.where(self.input > 0, output_gradient, self.alpha * output_gradient)


class Tanh(Activation):
    def forward(self, input):
        self.input = input
        self.output = np.tanh(input)
        return self.output

    def backward(self, output_gradient, learning_rate=None):
        return output_gradient * (1 - np.square(self.output))


class Softmax(Activation):
    def forward(self, input):
        # For numerical stability, subtract max value in each row
        exp_values = np.exp(input - np.max(input, axis=1, keepdims=True))
        self.output = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        return self.output

    def backward(self, output_gradient, learning_rate=None):
        # Gradient calculation for Softmax usually comes with CrossEntropy
        return output_gradient