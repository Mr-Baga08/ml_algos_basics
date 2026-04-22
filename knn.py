# Euclidian Distance: sqrt((x1-x2)^2 + (y1-y2)^2) for 2 dimensional data
# For n-dimensional data: sqrt((x1-x2)^2 + (y1-y2)^2 + (z1-z2)^2 + ...) 
import numpy as np
from collections import Counter


class KNN:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
    
    def predict(self, X):
        predicted_labels = [self._predict(x) for x in X]
        return predicted_labels
    
    def _predict(self, x):  
        # Compute distances between x and all examples in the training set
        distances = np.sqrt(np.sum((self.X_train - x)**2, axis=1))
        # Sort by distance and return indices of the first k neighbors
        k_indices = np.argpartition(distances, self.k)[:self.k]
        # Extract the labels of the k nearest neighbor
        k_nearest_labels = self.y_train[k_indices]
        # Return the most common class label among the neighbors
        most_common = Counter(k_nearest_labels).most_common(1)[0][0]
        return most_common