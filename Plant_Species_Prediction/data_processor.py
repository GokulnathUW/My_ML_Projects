# data_processor.py
"""
The data's personal stylist.
This module takes the raw data and makes it look presentable for our model.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_and_split_data(path):
    """Loads the data and splits it into training, validation, and test sets like a ninja."""
    data = pd.read_csv(path)

    train_val, test = train_test_split(data, test_size=0.2, random_state=0)
    train, val = train_test_split(train_val, test_size=0.125, random_state=0) # 0.125 * 0.8 = 0.1

    return train, val, test

def separate_labels(train, val, test):
    """Separates the features from the labels because we don't want the model to cheat."""
    y_train = train.pop('Class')
    y_val = val.pop('Class')
    y_test = test.pop('Class')

    # Converting labels to NumPy arrays, because that's how TensorFlow likes them.
    return np.array(y_train), np.array(y_val), np.array(y_test)

def normalize_features(train, val, test):
    """
    Standardizes the features so they all play nicely together.
    No feature gets to be the loud one in the room!
    """
    stats = train.describe().transpose()
    
    # Apply the normalization to all datasets.
    train_norm = (train - stats['mean']) / stats['std']
    val_norm = (val - stats['mean']) / stats['std']
    test_norm = (test - stats['mean']) / stats['std']
    
    return train_norm, val_norm, test_norm