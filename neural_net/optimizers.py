import numpy as np

class Optimizer:
    def __init__(self, learning_rate=0.01, l2_lambda=0.0):
        self.learning_rate = learning_rate
        self.l2_lambda = l2_lambda

class SGD(Optimizer):
    def update(self, params_and_grads):
        for (param, grad) in params_and_grads:
            # Add L2 regularization term
            grad += self.l2_lambda * param
            param -= self.learning_rate * grad

class Adam(Optimizer):
    
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = []
        self.v = []
        self.t = 0
        
        
    def update(self, params_and_grads):
        if not self.m or not self.v:
            self.m = [np.zeros_like(param) for param, _ in params_and_grads]
            self.v = [np.zeros_like(param) for param, _ in params_and_grads]

        self.t += 1
        lr_t = self.learning_rate * (np.sqrt(1 - self.beta2 ** self.t) / (1 - self.beta1 ** self.t))

        for i, (param, grad) in enumerate(params_and_grads):
            # Add L2 regularization term
            grad += self.l2_lambda * param
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * np.square(grad)

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            param -= lr_t * m_hat / (np.sqrt(v_hat) + self.epsilon)