# pca_model.py
"""
The dimension reduction specialist!
This file contains our custom Principal Component Analysis (PCA) implementation.
"""
import numpy as np

def compute_Z(X, K):
    """
    Computes the top K principal components of X.
    This is like finding the most important directions in our data.
    """
    # Step 1: Calculate the covariance matrix. This tells us how features vary together.
    covariance_matrix = np.cov(X, rowvar=False)
    
    # Step 2: Find the eigenvalues and eigenvectors of the covariance matrix.
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    
    # Step 3: Sort the eigenvectors by their corresponding eigenvalues in descending order.
    sorted_indices = np.argsort(eigenvalues)[::-1]
    sorted_eigenvectors = eigenvectors[:, sorted_indices]
    
    # Step 4: Select the top K eigenvectors to form our projection matrix.
    projection_matrix = sorted_eigenvectors[:, :K]
    
    # Step 5: Project the original data onto the new, lower-dimensional space.
    Z = np.dot(X, projection_matrix)
    return Z

def compute_X_restored(Z, X):
    """
    Restores the data back to its original dimensions from the PCA components.
    It won't be perfect, but it's the best reconstruction we can get with K dimensions.
    """
    # We use the same steps as above to get the projection matrix.
    covariance_matrix = np.cov(X, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    sorted_eigenvectors = eigenvectors[:, sorted_indices]
    
    # K is determined by the shape of our reduced data Z.
    K = Z.shape[1]
    projection_matrix = sorted_eigenvectors[:, :K]
    
    # To restore, we project the reduced data back using the transpose of the matrix.
    X_restored = np.dot(Z, projection_matrix.T)
    return X_restored