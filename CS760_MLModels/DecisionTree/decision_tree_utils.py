# decision_tree_utils.py
"""
The math whiz corner!
This file contains the helper functions that do the heavy lifting for our decision tree.
"""
import numpy as np

def entropy(y):
    """
    Calculates the entropy of a set of labels.
    Think of it as a measure of surprise or impurity. High entropy means a lot of mix-and-match labels.
    """
    hist = np.bincount(y)
    ps = hist / len(y)
    
    # We add a tiny number (1e-10) to avoid trying to take the log of zero, which makes math sad.
    return -np.sum([p * np.log2(p + 1e-10) for p in ps if p > 0])

def information_gain(X, y, split):
    """
    Calculates how much a split reduces entropy.
    It's like asking, "How much less confused are we after this split?"
    """
    # The parent's entropy before the split.
    parent_entropy = entropy(y)
    
    # Split the data based on the threshold.
    feature, threshold = split
    left_indices = X.iloc[:, feature] < threshold
    right_indices = ~left_indices
    
    y_left, y_right = y[left_indices], y[right_indices]
    
    # If a split results in an empty side, it's not a good one!
    if len(y_left) == 0 or len(y_right) == 0:
        return 0
        
    # Calculate the weighted average entropy of the children.
    n = len(y)
    n_left, n_right = len(y_left), len(y_right)
    e_left, e_right = entropy(y_left), entropy(y_right)
    
    child_entropy = (n_left / n) * e_left + (n_right / n) * e_right
    
    # Information gain is the parent's entropy minus the children's weighted entropy.
    ig = parent_entropy - child_entropy
    return ig