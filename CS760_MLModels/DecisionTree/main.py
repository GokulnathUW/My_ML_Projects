# main.py
"""
The director's chair for our project.
This script orchestrates the entire show, from loading data to the final plot.
"""
from sklearn import tree
from sklearn.model_selection import train_test_split

# Let's bring in our custom-built assistants.
import data_loader
import model
import plotter

def main():
    """The main function to run our decision tree comparison."""
    # First things first, let's get the data.
    datasets = data_loader.load_all_datasets()
    
    # We'll loop through each dataset to train and plot a model for it.
    for name, df in datasets.items():
        print(f"\n--- Processing dataset: {name} ---")
        X = df[['x1', 'x2']]
        y = df['y']
        
        # Let's train two models for comparison: our custom one and scikit-learn's.
        
        # --- Our Custom Decision Tree ---
        custom_clf = decision_tree_model.DecisionTree(max_depth=3)
        custom_clf.fit(X, y)
        
        # Time to visualize our custom tree's decisions.
        plotter.plot_decision_boundary(
            custom_clf,
            X,
            y,
            f"Custom Decision Tree on {name}.txt",
            f"custom_tree_{name}.png"
        )
        
        # --- Scikit-learn's Decision Tree ---
        print(f"\nTraining scikit-learn's tree for comparison on {name}.txt...")
        sklearn_clf = tree.DecisionTreeClassifier(max_depth=3)
        sklearn_clf.fit(X, y)
        
        # And now, let's see how the pro does it.
        plotter.plot_decision_boundary(
            sklearn_clf,
            X,
            y,
            f"Scikit-learn Decision Tree on {name}.txt",
            f"sklearn_tree_{name}.png"
        )

# This little line is the "on" switch for our entire script.
if __name__ == "__main__":
    main()