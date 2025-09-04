# data_utils.py
"""
The data's personal trainer.
This module handles loading and normalizing the data to get it ready for our algorithms.
"""
import numpy as np
import pandas as pd

def load_data(path):
    """Loads a dataset from the specified CSV file path."""
    print(f"Loading data from {path}...")
    return pd.read_csv(path, header=None).values

def normalize_X(X):
    """
    Normalizes the feature matrix X.
    It's like making sure all our features are speaking the same language!
    """
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    
    X_m = (X - mu) / sd
    return X_m, mu, sd