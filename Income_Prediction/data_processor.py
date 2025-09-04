# data_processor.py
"""
The data's personal stylist.
This is where we take raw data and give it a complete makeover before it's ready for the spotlight (the model).
"""
import pandas as pd

def remove_missing(df):
    """
    This function is a detective that finds the mysterious ' ?' culprit,
    gets rid of it, and then banishes any row that's not pulling its weight (i.e., has missing data).
    """
    for column in df.columns:
        df.loc[df[column] == ' ?', column] = None
    df.dropna(inplace=True)
    return df

def feature_engineer(df):
    """
    Welcome to the feature factory!
    Here, we'll chop, dice, and transform our data into something the model can actually understand.
    """
    # First, let's call in the cleaner to handle the mess.
    df = remove_missing(df)

    # Some numbers are just too wild. Time to tell them to calm down a bit.
    df.loc[df['fnlwgt'] > 500000, 'fnlwgt'] = 500000
    df.loc[df['age'] > 70, 'age'] = 70

    # Putting all the different school levels into a few neat buckets.
    # It's like sorting laundry, but for data.
    df.loc[df['education-num'].isin([2, 3, 4, 5, 6]), 'education-num'] = 1
    df.loc[df['education-num'].isin([7, 8]), 'education-num'] = 2
    df.loc[df['education-num'].isin([9, 10]), 'education-num'] = 3
    df.loc[df['education-num'].isin([11, 12]), 'education-num'] = 4
    df.loc[df['education-num'].isin([13, 14, 15, 16]), 'education-num'] = 5
    df.loc[df['education-num'] > 5, 'education-num'] = 6

    # Turning text into numbers because models are better at math than they are at reading.
    df['sex'].replace({' Male': 0, ' Female': 1}, inplace=True)
    df.loc[df['native-country'] == ' United-States', 'native-country'] = 1
    df.loc[df['native-country'] != 1, 'native-country'] = 0

    # Merging two columns into one. Why have two when one will do the trick?
    df['capital'] = df['capital-gain'] - df['capital-loss']
    df.loc[(df['capital'] > 0) & (df['capital'] <= 20000), 'capital'] = 1
    df.loc[df['capital'] > 20000, 'capital'] = 2
    df.loc[df['capital'] < 0, 'capital'] = -1

    # Time to say goodbye to the columns we no longer need. Thanks for your service!
    df.drop(labels=['capital-gain', 'capital-loss', 'occupation', 'education'], axis=1, inplace=True)

    # Splitting up the questions (features) from the answers (target).
    # Can't let the model cheat!
    y = df.pop('target')
    x = df

    return x, y

def normalize_features(df, stats):
    """
    Puts all the numerical features on the same scale, so that 'age' doesn't
    unfairly bully 'hours-per-week'.
    """
    for col in stats.columns:
        df[col] = (df[col] - stats.loc['mean', col]) / stats.loc['std', col]
    return df