# classifiers.py
"""
The brains of the operation!
This file contains your custom-built KNN and Logistic Regression classifiers.
"""
import numpy as np
from tqdm import tqdm # A lovely progress bar to show that something is happening!

class KNN:
    """
    Your custom K-Nearest Neighbors classifier.
    It predicts based on the votes of its closest friends in the data.
    """
    def __init__(self, k=1):
        """Initializes our KNN with a 'k' value."""
        self.k = k
        self.X = None
        self.y = None

    def fit(self, df):
        """
        The 'learning' part. For KNN, this is super easy.
        It just memorizes all the training data. Talk about a photographic memory!
        """
        self.X = np.array(df.iloc[:, :-1])
        self.y = np.array(df.iloc[:, -1])

    def predict(self, X):
        """
        Makes predictions for a new set of data points.
        This is the exact logic you provided.
        """
        y_pred = np.array([])
        # Looping through each test point to find its destiny.
        for test in tqdm(X, desc="KNN Predicting"):
            # Calculate the distance from our new point to all the training points.
            
            distances = np.linalg.norm(self.X - test, axis=1)
            # Find the closest neighbors, average their labels, and see if it's >= 0.5.
            pred = (sum(self.y[np.argsort(distances)[:self.k]]) / self.k) >= 0.5
            y_pred = np.append(y_pred, pred)
        return y_pred.astype(int) # Make sure the output is a clean 0 or 1.

    def predict_proba(self, X):
        """
        Calculates a weighted probability score.
        Closer neighbors get a bigger say in the final probability. Sticking to your logic!
        """
        epsilon = 1e-9 # A tiny number to avoid dividing by zero, which is a big no-no.
        y_pred = np.array([])
        for test in tqdm(X, desc="KNN Probabilities"):
            distances = np.linalg.norm(self.X - test, axis=1)
            sorted_distances = np.sort(distances)
            
            # The numerator is the sum of neighbor labels weighted by their inverse distance.
            numerator = sum(self.y[np.argsort(distances)[:self.k]] / (epsilon + sorted_distances)[:self.k])
            # The denominator is the sum of the inverse distances.
            denominator = sum(1 / (epsilon + sorted_distances)[:self.k])
            
            pred = numerator / denominator
            y_pred = np.append(y_pred, pred)
        return y_pred

    def accuracy(self, y_pred, y_true):
        """Calculates the accuracy: (correct predictions) / (total predictions)."""
        return sum(y_pred == y_true) / len(y_true)

    def precision(self, y_pred, y_true):
        """
        Calculates precision: Of all the points we predicted as positive, how many were actually positive?
        It's a measure of our model's confidence.
        """
        # A little check to avoid division by zero if the model predicts no positives.
        return sum(y_pred[y_true == 1] == 1) / sum(y_pred == 1) if sum(y_pred == 1) > 0 else 0

    def recall(self, y_pred, y_true):
        """
        Calculates recall: Of all the actual positive points, how many did we find?
        It's a measure of our model's thoroughness.
        """
        return sum(y_pred[y_true == 1] == 1) / sum(y_true == 1) if sum(y_true == 1) > 0 else 0


class LogisticRegression:
    """
    Your custom Logistic Regression classifier, built from the ground up.
    It learns a linear boundary using the power of gradient descent.
    """
    def __init__(self, threshold=0.5, learning_rate=0.001, epochs=1000):
        """Initializes our model with some important settings."""
        self.threshold = threshold
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.losses = [] # To track our model's journey to enlightenment (or at least, lower loss).
        self.w = None
        self.b = None

    def fit(self, df):
        """
        The training function where the model learns by adjusting its weights (w) and bias (b).
        It's like tuning an instrument until it plays the right notes.
        """
        X = np.array(df.iloc[:, :-1])
        self.X = X # Storing for potential later use
        Y = np.array(df.iloc[:, -1])
        self.Y = Y # Storing for potential later use

        # Let's start with a blank slate: weights and bias initialized to zero.
        self.w = np.zeros(self.X.shape[1])
        self.b = 0

        # The training loop: practice makes perfect!
        for _ in tqdm(range(self.epochs), desc="Logistic Regression Training"):
            # The linear part of the model.
            z = np.dot(self.X, self.w) + self.b
            # Squashing the result into a probability between 0 and 1.
            y_pred = self.sigmoid(z)
            
            self.losses.append(self.cross_entropy_loss(y_pred, self.Y))
            
            # Figure out how wrong we were.
            delta = y_pred - self.Y
            
            # Update the weights and bias based on the error. Tiny steps in the right direction!
            self.w -= self.learning_rate * np.dot(self.X.T, delta) / len(self.Y)
            self.b -= self.learning_rate * np.sum(delta) / len(self.Y)

    def sigmoid(self, z):
        """The magical sigmoid function that turns numbers into probabilities."""
        return 1 / (1 + np.exp(-z))

    def cross_entropy_loss(self, y_pred, y_true):
        """Calculates how 'surprised' the model is by the correct answer."""
        epsilon = 1e-9 # A safety net to prevent math from breaking (log(0) is a big problem).
        return -np.mean(y_true * np.log(y_pred + epsilon) + (1 - y_true) * np.log(1 - y_pred + epsilon))

    def predict_proba(self, X):
        """Calculates the raw probability for each data point."""
        z = np.dot(X, self.w) + self.b
        return self.sigmoid(z)

    def predict(self, X):
        """Makes the final call: 0 or 1, based on our probability threshold."""
        y_pred_proba = self.predict_proba(X)
        return (y_pred_proba >= self.threshold).astype(int)

    # Accuracy, Precision, and Recall are the same holy trinity of metrics.
    def accuracy(self, y_pred, y_true):
        return sum(y_pred == y_true) / len(y_true)

    def precision(self, y_pred, y_true):
        return sum(y_pred[y_true == 1] == 1) / sum(y_pred == 1) if sum(y_pred == 1) > 0 else 0

    def recall(self, y_pred, y_true):
        return sum(y_pred[y_true == 1] == 1) / sum(y_true == 1) if sum(y_true == 1) > 0 else 0