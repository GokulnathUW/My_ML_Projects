# main.py
"""
This is where the magic happens!
We'll train our models and see which one is the best at predicting room occupancy.
"""
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import config
import data_processor as dp

def main():
    """The main function to run our room occupancy prediction models."""
    train, cv, test = dp.load_data(config.TRAIN_DATA_PATH, config.CV_DATA_PATH, config.TEST_DATA_PATH)

    train = dp.feature_engineering(train)
    
    y_train = train.pop('Occupancy')
    y_cv = cv.pop('Occupancy')
    y_test = test.pop('Occupancy')

    # We need to get the stats from our training data to normalize everything.
    stats = train.describe().transpose()

    train_norm = dp.normalize_data(train, stats)
    cv_norm = dp.normalize_data(cv, stats)
    test_norm = dp.normalize_data(test, stats)

    # --- Support Vector Machine (SVM) ---
    print("Training the SVM model...")
    param_svm = [{'C': [1, 2, 3, 4, 5], 'kernel': ['linear', 'poly', 'rbf', 'sigmoid']}]
    svm = SVC()
    grid_svm = GridSearchCV(svm, param_svm, cv=5, scoring='neg_mean_squared_error', return_train_score=True)
    grid_svm.fit(train, y_train)
    print(f"Best SVM parameters: {grid_svm.best_params_}")

    # --- Decision Tree ---
    print("\nTraining the Decision Tree model...")
    param_tree = [{'max_depth': [10, 11, 12, 13, 14], 'max_features': [0.2, 0.4, 0.6, 0.8, 1.0]}]
    tree = DecisionTreeClassifier(random_state=0)
    grid_tree = GridSearchCV(tree, param_tree, cv=5, scoring='neg_mean_squared_error')
    grid_tree.fit(train, np.array(y_train))
    print(f"Best Decision Tree parameters: {grid_tree.best_params_}")

    # --- K-Nearest Neighbors (KNN) ---
    print("\nTraining the KNN model... ")
    param_knn = [{'n_neighbors': [10, 11, 12, 13, 14, 15]}]
    knn = KNeighborsClassifier() [cite: 3102]
    grid_knn = GridSearchCV(knn, param_knn, cv=5, scoring='neg_mean_squared_error')
    grid_knn.fit(train, y_train)
    print(f"Best KNN parameters: {grid_knn.best_params_}")

    # Let's see how our best KNN model did on the test data!
    best_knn = grid_knn.best_estimator_
    knn_pred = best_knn.predict(test)
    conf_matrix = confusion_matrix(y_test, knn_pred)
    f1_score = precision_recall_fscore_support(y_test, knn_pred)
    
    print("\n--- KNN Model Evaluation ---")
    print("Confusion Matrix:")
    print(conf_matrix)
    print("\nPrecision, Recall, F1-Score:")
    print(f1_score)


# This little line makes sure our script runs when we tell it to.
if __name__ == "__main__":
    main()