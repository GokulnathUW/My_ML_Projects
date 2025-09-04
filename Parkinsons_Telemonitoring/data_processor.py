# data_processor.py
"""
The data's personal trainer.
This script whips the raw data into shape, getting it ready for the big game (modeling).
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_and_prep_data(path, log_cols):
    """Loads the data, gives some columns a mathematical massage (log transform), and politely asks the outliers to leave."""
    data = pd.read_csv(path)

    # Dropping columns we don't need. It's not personal, it's data science.
    data.pop('subject#')
    data.pop('test_time')

    # Applying a log transform to calm down the skewed data.
    for col in log_cols:
        data[col] = np.log(data[col])

    # Time to deal with the outliers. Some data points just can't follow the rules.
    data = data[data['DFA'] > 0.4]
    data = data[data['PPE'] > -2.5]
    data = data[data['PPE'] < 0]

    # Gently nudging the remaining 'PPE' outliers back in line.
    min_t = data['PPE'].quantile(0.03)
    max_t = data['PPE'].quantile(0.97)
    data.loc[data['PPE'] < min_t, 'PPE'] = min_t
    data.loc[data['PPE'] > max_t, 'PPE'] = max_t

    return data

def normalize_and_split(data, features):
    """Puts all the data on the same scale so no feature gets a big head, then splits it into a study group and a final exam."""
    # Standardizing the data so every feature feels equally important.
    data_mean = data.mean()
    data_std = data.std()
    data_norm = (data - data_mean) / data_std

    # Separating the questions (X) from the answers (y).
    X = data_norm[features]
    y = data_norm['total_UPDRS']

    # Splitting our data for training (learning) and testing (the big test!).
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

    return X_train, X_test, y_train, y_test