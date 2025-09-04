# main.py
"""
The grand finale!
This script brings all our modules together to run the comparison.
"""
import numpy as np

# Let's bring in our custom-built helpers and config.
import config
import data_loader
import classifiers
import evaluation

def main():
    """The main function to orchestrate our model showdown."""
    print("Loading and splitting the data...")
    # Getting our data ready for the models.
    X_train, X_test, y_train, y_test = data_loader.get_data()
    
    print("Training the K-Nearest Neighbors model...")
    # Creating and training our homemade KNN.
    knn = classifiers.KNN(k=config.K_NEIGHBORS)
    knn.fit(X_train, y_train)
    
    print("Training the Logistic Regression model...")
    # And now for the veteran, Logistic Regression.
    lr = classifiers.get_logistic_regression()
    lr.fit(X_train, y_train)
    
    print("\nModels trained! Now, let's see how they did...")
    # We need prediction probabilities for the ROC curve.
    # Note: For our custom KNN, we're using the inverse of the distance as a stand-in for probability.
    # It's a simple way to get a score for the ROC curve.
    knn_probs = [1 / np.linalg.norm(x - X_train) for x in X_test] 
    lr_probs = lr.predict_proba(X_test)[:, 1]
    
    # Time to generate our performance report card.
    evaluation.plot_roc_curve(y_test, knn_probs, lr_probs)

# This classic Python line ensures our script runs when it's supposed to.
if __name__ == "__main__":
    main()