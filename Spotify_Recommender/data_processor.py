# data_processor.py
"""
The data's sound engineer.
This module cleans up our tracks (data) and gets them ready for the main event.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_and_clean_data(path, columns_to_drop):
    """Loads the data and gets rid of the columns we don't need."""
    data = pd.read_csv(path, low_memory=False)
    data.drop(columns=columns_to_drop, inplace=True)
    
    return data

def encode_labels(data):
    """Converts our text-based genres into numbers the model can understand."""
    label_encoder = LabelEncoder()
    data['genre'] = label_encoder.fit_transform(data['genre'])
    return data

def split_data(data):
    """Splits our data into training, validation, and test sets."""
    train_val, test = train_test_split(data, test_size=0.2, random_state=0)
    train, val = train_test_split(train_val, test_size=0.125, random_state=0) # 0.125 * 0.8 = 0.1
    
    return train, val, test

def separate_labels(train, val, test):
    """Pulls the 'genre' column out to use as our target labels."""
    y_train = train.pop('genre')
    y_val = val.pop('genre')
    y_test = test.pop('genre')
    
    return y_train, y_val, y_test

def normalize_features(train, val, test):
    """
    Normalizes the features to make sure they're all on the same scale.
    This helps the model learn more effectively.
    """
    stats = train.describe().transpose()
    
    train_norm = (train - stats['mean']) / stats['std']
    val_norm = (val - stats['mean']) / stats['std']
    test_norm = (test - stats['mean']) / stats['std']
    
    return train_norm, val_norm, test_norm