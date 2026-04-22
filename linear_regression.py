import numpy as np

class LinearRegression:
    def __init__(self, lr = 0.01, n_iters = 1000):
        self.waight = None
        self.bias = None
        self.lr = lr
        self.n_iters = n_iters

    def fit(self, X, y):
        n_samples, n_features = X.shape

        self.waight = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            y_predicted = np.dot(X, self.waight) + self.bias

            dw = (1/n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1/n_samples) * np.sum(y_predicted - y)

            self.waight -= self.lr * dw
            self.bias -= self.lr * db


    def predict(self, X):
        return np.dot(X, self.waight) + self.bias
        