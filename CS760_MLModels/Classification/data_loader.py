# data_loader.py
"""
Our trusty data librarian.
This module fetches the breast cancer dataset and gets it ready for our models.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

def get_data():
    """
    Loads the breast cancer dataset and splits it into training and test sets.
    It's like separating the study materials from the final exam!
    """
    # Loading the dataset from scikit-learn's wonderful collection.
    X, y = load_breast_cancer(return_X_y=True)
    
    # Splitting the data so our models have something to learn from (train)
    # and something to be tested on (test).
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test