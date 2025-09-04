# decision_tree_model.py
"""
The blueprint for our very own Decision Tree!
This file contains the Node and DecisionTree classes that bring our model to life.
"""
import numpy as np
from collections import Counter
import decision_tree_utils as utils

class Node:
    """
    Represents a single node in our decision tree.
    It's like a single question or a final answer in our flowchart.
    """
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        """Checks if this node is a leaf (a final decision)."""
        return self.value is not None

class DecisionTree:
    """
    Our homemade Decision Tree classifier.
    It learns by recursively finding the best questions to ask to split the data.
    """
    def __init__(self, max_depth=100, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def _find_best_split(self, X, y):
        """Finds the best question (feature and threshold) to split the data on."""
        best_gain = -1
        best_split = None
        
        # Iterate through all features and all unique thresholds to find the winner.
        for feature_index in range(X.shape[1]):
            thresholds = np.unique(X.iloc[:, feature_index])
            for threshold in thresholds:
                split = (feature_index, threshold)
                gain = utils.information_gain(X, y, split)
                
                if gain > best_gain:
                    best_gain = gain
                    best_split = split
                    
        return best_split

    def _grow_tree(self, X, y, depth=0):
        """The recursive heart of the tree-building process."""
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))
        
        # Check if we should stop growing and create a leaf node.
        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split):
            leaf_value = Counter(y).most_common(1)[0][0]
            return Node(value=leaf_value)
            
        # Find the best split for the current node.
        feature, threshold = self._find_best_split(X, y)
        
        # If no split provides any gain, make it a leaf.
        if feature is None:
            leaf_value = Counter(y).most_common(1)[0][0]
            return Node(value=leaf_value)

        # Split the data and recursively grow the left and right branches.
        left_indices = X.iloc[:, feature] < threshold
        right_indices = ~left_indices
        
        left_child = self._grow_tree(X[left_indices], y[left_indices], depth + 1)
        right_child = self._grow_tree(X[right_indices], y[right_indices], depth + 1)
        
        return Node(feature, threshold, left_child, right_child)

    def fit(self, X, y):
        """Starts the tree-growing process."""
        print("Growing a custom decision tree... watering the roots now.")
        self.root = self._grow_tree(X, y)
        print("Tree grown!")

    def predict(self, X):
        """Makes predictions for a set of data points."""
        return np.array([self._traverse_tree(x, self.root) for _, x in X.iterrows()])

    def _traverse_tree(self, x, node):
        """Navigates the tree for a single data point to find its prediction."""
        if node.is_leaf_node():
            return node.value
            
        if x.iloc[node.feature] < node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

    def print_tree(self, tree = None, indent = " "):
        """Print the tree. Appreciate its growth."""
        if not tree:
        tree = self.root

        if tree.value is not None:
        print(tree.value)
        else:
        print("X_"+tree.feature, ">=", tree.threshold, "?", tree.info_gain)
        print("%sleft:" % (indent), end="")
        self.print_tree(tree.left, indent+indent)
        print("%sright:" % (indent), end="")
        self.print_tree(tree.right, indent+indent)

