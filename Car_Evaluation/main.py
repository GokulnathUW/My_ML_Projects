# main.py
"""
Main script to run the car evaluation models.
This file loads data, trains several classifiers, and finds the best parameters.
"""
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report

# Import our custom helper modules.
import config
import data_processor

def main():
    """Main function to run the model training and evaluation."""
    print("Loading and preparing data...")
    data = data_processor.load_and_prep_data(config.DATA_PATH, config.COLUMN_NAMES)
    x_train, x_test, y_train, y_test = data_processor.split_data(data)

    # --- Model Definitions ---
    models = {
        'SVC': OneVsRestClassifier(LinearSVC(max_iter=1500, random_state=0)),
        'DecisionTree': DecisionTreeClassifier(random_state=0),
        'RandomForest': RandomForestClassifier(n_estimators=500, random_state=0),
        'KNeighbors': KNeighborsClassifier()
    }

    # --- Parameter Grids for GridSearchCV ---
    # Defining the hyperparameters to search for each model.
    params = {
        'SVC': {'estimator__C': [1, 2, 3, 4, 5]},
        'DecisionTree': {'max_depth': [10, 11, 12, 13, 14], 'max_features': [2, 3, 4, 5, 6]},
        'RandomForest': {'max_depth': [10, 11, 12, 13, 14], 'max_features': [2, 3, 4, 5, 6]},
        'KNeighbors': {'n_neighbors': [5, 6, 7, 8, 9, 10]}
    }

    print("\n--- Starting Model Training and Tuning ---")

    # Loop through each model to find the best version.
    for name, model in models.items():
        print(f"\nTuning {name}...")
        grid_search = GridSearchCV(model, params[name], cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(x_train, y_train)

        # Get the best version of the model.
        best_model = grid_search.best_estimator_
        print(f"Best parameters for {name}: {grid_search.best_params_}")

        # Predict on the test data and show the results.
        predictions = best_model.predict(x_test)
        print(f"\nClassification Report for {name}:")
        print(classification_report(y_test, predictions))
        print("-" * 40)

# This makes sure the script runs when called directly.
if __name__ == "__main__":
    main()