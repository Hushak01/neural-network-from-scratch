class NeuralNetwork:
    def __init__(self):
        self.layers = []
        self.loss = None
        self.optimizer = None
        self.metrics = []
        self.multi_label = False

    def add(self, layer):
        self.layers.append(layer)

    def set_loss(self, loss):
        self.loss = loss

    def set_optimizer(self, optimizer):
        self.optimizer = optimizer

    def add_metric(self, metric):
        self.metrics.append(metric)
        
    def set_multi_label(self, multi_label):
    	self.multi_label = multi_label
    
    

    def predict(self, input_data):
        output = input_data
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def evaluate_metrics(self, predicted, actual):
        results = {}
        for metric in self.metrics:
            results[metric.__class__.__name__] = metric.calculate(predicted, actual, multi_label = self.multi_label)
        return results

    def train(self, x_train, y_train, epochs, batch_size=32, x_val=None, y_val=None):
        for epoch in range(epochs):
            err = 0
            for i in range(0, len(x_train), batch_size):
                batch_x = x_train[i:i + batch_size]
                batch_y = y_train[i:i + batch_size]

                output = self.predict(batch_x)
                err += self.loss.calculate(output, batch_y)

                grad = self.loss.gradient(output, batch_y)
                for layer in reversed(self.layers):
                    grad = layer.backward(grad, self.optimizer.learning_rate)

                params_and_grads = []
                for layer in self.layers:
                    if hasattr(layer, 'weights'):
                        params_and_grads.append((layer.weights, layer.weights_gradient))
                        params_and_grads.append((layer.bias, layer.bias_gradient))

                self.optimizer.update(params_and_grads)

            err /= len(x_train)

            # Evaluate metrics on training data
            metrics_results = self.evaluate_metrics(self.predict(x_train), y_train)
            
            # Evaluate metrics on validation data, if provided
            val_results = {}
            if x_val is not None and y_val is not None:
                val_results = self.evaluate_metrics(self.predict(x_val), y_val)

            # Display metrics
            print(f'Epoch {epoch + 1}/{epochs}, error={err}')
            for name, value in metrics_results.items():
                print(f"  Train {name}: {value:.4f}")
            for name, value in val_results.items():
                print(f"  Validation {name}: {value:.4f}")