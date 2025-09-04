# gmm_model.py
"""
The clustering maestro! 🎶
This file contains our custom Gaussian Mixture Model (GMM) implementation.
"""
import numpy as np
from scipy.stats import multivariate_normal as mvn
from tqdm import tqdm # A handy progress bar to make waiting less boring.

class GMM:
    """
    A Gaussian Mixture Model for clustering data, built from scratch.
    It assumes the data is a mix of several Gaussian (bell curve) distributions.
    """
    def __init__(self, K, max_iter=20, smoothing=1e-2):
        """Initializes our GMM with the number of clusters (K) and other settings."""
        self.K = K
        self.max_iter = max_iter
        self.smoothing = smoothing # A small value to prevent math errors.

    def fit(self, X):
        """
        The main training function where the model learns the parameters of the Gaussians.
        It uses the Expectation-Maximization (EM) algorithm. It's an iterative dance!
        """
        n, d = X.shape
        
        # --- Initialization ---
        self.mu = np.random.randn(self.K, d)
        self.sigma = np.array([np.eye(d)] * self.K)
        self.pi = np.ones(self.K) / self.K # We'll assume each cluster is equally likely at first.
        
        costs = [] # To track if our model is getting better.

        for i in tqdm(range(self.max_iter), desc="GMM Training"):
            # --- E-Step (Expectation) ---
            # We calculate the responsibility of each cluster for each data point.
            gammas = np.zeros((n, self.K))
            for k in range(self.K):
                gammas[:, k] = self.pi[k] * mvn.pdf(X, self.mu[k], self.sigma[k])
            
            # Normalize the responsibilities so they sum to 1 for each data point.
            gammas /= (gammas.sum(axis=1, keepdims=True) + self.smoothing)
            
            # --- M-Step (Maximization) ---
            # Now we update our Gaussian parameters based on the new responsibilities.
            # We're refining our guesses based on the E-step.
            for k in range(self.K):
                gamma_k_sum = gammas[:, k].sum()
                self.pi[k] = gamma_k_sum / n
                self.mu[k] = np.dot(gammas[:, k], X) / gamma_k_sum
                
                # Update the covariance matrix for each cluster.
                delta = X - self.mu[k]
                self.sigma[k] = np.dot(gammas[:, k] * delta.T, delta) / gamma_k_sum + np.eye(d) * self.smoothing

            # Calculate the cost (log-likelihood) to see how well we're doing.
            cost = np.log(np.array([self.pi[k] * mvn.pdf(X, self.mu[k], self.sigma[k]) for k in range(self.K)]).sum(axis=0)).mean()
            costs.append(cost)

        return costs