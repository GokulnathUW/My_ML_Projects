# plotter.py
"""
The art department!
This module is responsible for creating our beautiful decision boundary plots.
"""
import matplotlib.pyplot as plt
from sklearn.inspection import DecisionBoundaryDisplay

def plot_decision_boundary(model, X, y, title, filename):
    """
    Creates and saves a plot showing the decision boundaries and data points.
    It's like a map of the model's brain!
    """
    plt.figure()
    
    # This is the magic function from scikit-learn that draws the decision regions.
    DecisionBoundaryDisplay.from_estimator(
        model,
        X,
        cmap=plt.cm.RdYlBu,
        response_method="predict",
        xlabel=X.columns[0],
        ylabel=X.columns[1],
    )

    # Now we scatter our actual data points on top to see how they fit.
    plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y, cmap=plt.cm.RdYlBu, edgecolor="black")
    
    # Every good piece of art needs a title.
    plt.title(title)
    
    # Saving our masterpiece to a file.
    plt.savefig(filename)
    print(f"Plot saved as {filename}")