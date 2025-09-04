# main.py
"""
The main stage!
This script calls in the data, trains our model, and sees how smart it becomes. Let the show begin!
"""
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import r2_score

# Summoning our trusty data-wrangling assistants.
import config
import data_processor

def main():
    """The master plan. Follow along as we turn a humble CSV into a prediction powerhouse."""
    print("Loading and getting the data ready for its big moment...")
    full_data = data_processor.load_and_prep_data(config.DATA_PATH, config.LOG_TRANSFORM_COLS)
    X_train, X_test, y_train, y_test = data_processor.normalize_and_split(full_data, config.FINAL_FEATURES)

    print("Choosing our champion: the SGD Regressor...")
    model = SGDRegressor(random_state=0)

    # Here are all the knobs we're going to turn to find the best version of our model. It's like a science experiment!
    param_grid = {
        'eta0': [0.0005, 0.001, 0.005, 0.009],
        'alpha': [0.00001, 0.00003, 0.00005]
    }

    print("Let the tuning games begin! This might take a moment...")
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    # And the winner is... let's grab the best model from the competition.
    final_model = grid_search.best_estimator_
    print(f"\nAnd the best settings are: {grid_search.best_params_}")

    print("Time for the final exam...")
    predictions = final_model.predict(X_test)

    # The moment of truth. Let's see if our model is a genius or just guessing.
    r2 = r2_score(y_test, predictions)
    print(f"R-squared score: {r2:.4f}. The closer to 1, the better!")

# This classic Python line makes sure the magic only happens when you run this script directly.
if __name__ == "__main__":
    main()