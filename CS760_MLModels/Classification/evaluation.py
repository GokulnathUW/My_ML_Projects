# evaluation.py
"""
The report card generator.
This module helps us score our models and visualize how well they performed.
"""
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

def plot_roc_curve(y_test, knn_probs, lr_probs):
    """
    Plots the Receiver Operating Characteristic (ROC) curve.
    It's a fancy way to see how good our models are at distinguishing between classes.
    """
    # Calculate the ROC curve points for KNN.
    fpr_knn, tpr_knn, _ = roc_curve(y_test, knn_probs)
    roc_auc_knn = auc(fpr_knn, tpr_knn)
    
    # And now for Logistic Regression.
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_probs)
    roc_auc_lr = auc(fpr_lr, tpr_lr)
    
    # Let's get plotting!
    plt.figure()
    plt.plot(fpr_knn, tpr_knn, color='darkorange', lw=2, label=f'KNN ROC curve (area = {roc_auc_knn:.2f})')
    plt.plot(fpr_lr, tpr_lr, color='cornflowerblue', lw=2, label=f'Logistic Regression ROC curve (area = {roc_auc_lr:.2f})')
    
    # A straight line for reference. A model that performs worse than this is just guessing!
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    
    # Making our plot look professional with labels and a title.
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    
    # Saving our beautiful creation.
    plt.savefig("roc_curve.png")
    print("ROC curve plot saved as roc_curve.png")