# data_processor.py
"""
Welcome to the data gym!
Here, we'll get our data into shape for the models.
"""
import pandas as pd

def load_data(train_path, cv_path, test_path):
    """Loads the training, cross-validation, and test datasets."""
    train_df = pd.read_excel(train_path)
    cv_df = pd.read_excel(cv_path)
    test_df = pd.read_excel(test_path)

    # Getting rid of that extra 'Unnamed: 0' column that sometimes sneaks in.
    for df in [train_df, cv_df, test_df]:
        if 'Unnamed: 0' in df.columns:
            df.pop('Unnamed: 0')
    
    return train_df, cv_df, test_df

def feature_engineering(train_df):
    """Creates new features to help our model learn better."""
    train_df.loc[train_df['Light'] <= 200, 'Light'] = 0
    train_df.loc[train_df['Light'] > 200, 'Light'] = 1
    
    train_df.loc[train_df['CO2'] <= 600, 'CO2'] = 0
    train_df.loc[train_df['CO2'] > 600, 'CO2'] = 1

    # Removing 'HumidityRatio' since it's highly correlated with other features.
    train_df.pop('HumidityRatio')
    return train_df

def normalize_data(df, stats):
    """Scales the data so all features are on a level playing field."""
    return (df - stats['mean']) / stats['std']