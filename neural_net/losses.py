import numpy as np

class Loss:
    
    
    def calculate(self, predicted, actual):
        raise NotImplementedError

    def gradient(self, predicted, actual):
        raise NotImplementedError

class MSE(Loss):
    def calculate(self, predicted, actual):
        return np.mean(np.power(predicted - actual, 2))

    def gradient(self, predicted, actual):
        return 2 * (predicted - actual) / predicted.size

class CrossEntropy(Loss):
    def calculate(self, predicted, actual):
        epsilon = 1e-15
        predicted = np.clip(predicted, epsilon, 1 - epsilon)
        return -np.mean(actual * np.log(predicted) + (1 - actual) * np.log(1 - predicted))

    def gradient(self, predicted, actual):
        epsilon = 1e-15
        predicted = np.clip(predicted, epsilon, 1 - epsilon)
        return -(actual / predicted - (1 - actual) / (1 - predicted))
        
        
class BinaryCrossEntropy(Loss):
    def calculate(self, predicted, actual):
        epsilon = 1e-15
        predicted = np.clip(predicted, epsilon, 1 - epsilon)
        return -np.mean(actual * np.log(predicted) + (1 - actual) * np.log(1 - predicted))

    def gradient(self, predicted, actual):
        epsilon = 1e-15
        predicted = np.clip(predicted, epsilon, 1 - epsilon)
        return -(actual / predicted - (1 - actual) / (1 - predicted)) / actual.size