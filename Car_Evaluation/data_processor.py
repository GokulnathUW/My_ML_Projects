# data_processor.py
"""
Contains functions for data cleaning and preparation.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_and_prep_data(path, columns):
    """Loads and converts categorical data to numeric codes."""
    data = pd.read_csv(path, names=columns)

    # Convert categorical text to numeric values for the model.
    data['Buying'].replace({'low': 0, 'med': 1, 'high': 2, 'vhigh': 3}, inplace=True)
    data['Maintenance'].replace({'low': 0, 'med': 1, 'high': 2, 'vhigh': 3}, inplace=True)
    data['Doors'].replace({'5more': 5}, inplace=True)
    data['Persons'].replace({'more': 6}, inplace=True)
    data['Lug_boot'].replace({'med': 1, 'big': 2, 'small': 0}, inplace=True)
    data['Safety'].replace({'low': 0, 'med': 1, 'high': 2}, inplace=True)
    data['Label'].replace({'unacc': 0, 'acc': 1, 'good': 2, 'vgood': 3}, inplace=True)

    # Ensure 'Doors' and 'Persons' columns are numeric types.
    data['Doors'] = pd.to_numeric(data['Doors'])
    data['Persons'] = pd.to_numeric(data['Persons'])

    return data

def split_data(data):
    """Splits the data into training and testing sets."""

    train, test = train_test_split(data, test_size=0.2, random_state=0)
    y_train = train.pop('Label')
    y_test = test.pop('Label')

    return train, test, y_train, y_test