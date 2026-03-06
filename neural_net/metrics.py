import numpy as np

class Metric:
    def calculate(self, predicted, actual):
        raise NotImplementedError

class Accuracy(Metric):
    def calculate(self, predicted, actual, multi_label=False):
        if multi_label:
            # Round predictions to binary values for multi-label tasks
            predicted_labels = (predicted >= 0.5).astype(int)
            return np.mean(predicted_labels == actual)
        else:
            # For multi-class tasks, use argmax
            predicted_labels = np.argmax(predicted, axis=1)
            actual_labels = np.argmax(actual, axis=1)
            return np.mean(predicted_labels == actual_labels)

class Precision(Metric):
    def calculate(self, predicted, actual, multi_label=False):
        if multi_label:
            predicted_labels = (predicted >= 0.5).astype(int)
            true_positive = np.sum((predicted_labels == 1) & (actual == 1))
            false_positive = np.sum((predicted_labels == 1) & (actual == 0))
        else:
            predicted_labels = np.argmax(predicted, axis=1)
            actual_labels = np.argmax(actual, axis=1)
            true_positive = np.sum((predicted_labels == actual_labels) & (actual_labels == 1))
            false_positive = np.sum((predicted_labels != actual_labels) & (predicted_labels == 1))
        return true_positive / (true_positive + false_positive + 1e-8)

class Recall(Metric):
    def calculate(self, predicted, actual, multi_label=False):
        if multi_label:
            predicted_labels = (predicted >= 0.5).astype(int)
            true_positive = np.sum((predicted_labels == 1) & (actual == 1))
            false_negative = np.sum((predicted_labels == 0) & (actual == 1))
        else:
            predicted_labels = np.argmax(predicted, axis=1)
            actual_labels = np.argmax(actual, axis=1)
            true_positive = np.sum((predicted_labels == actual_labels) & (actual_labels == 1))
            false_negative = np.sum((predicted_labels != actual_labels) & (actual_labels == 1))
        return true_positive / (true_positive + false_negative + 1e-8)

class F1Score(Metric):
    def calculate(self, predicted, actual, multi_label=False):
        precision = Precision().calculate(predicted, actual, multi_label)
        recall = Recall().calculate(predicted, actual, multi_label)
        return 2 * (precision * recall) / (precision + recall + 1e-8)