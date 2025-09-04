# main.py
"""
The grand finale! 🎉
This script brings all our modules together to run PCA and GMM on our datasets.
"""
import matplotlib.pyplot as plt
import data_utils
import pca_model
import gmm_model

def main():
    """The main function to orchestrate our data analysis pipeline."""
    # --- Part 1: PCA on the 1000D dataset ---
    print("--- Running PCA on 1000D data ---")
    data_1000d = data_utils.load_data('data1000D.csv')
    X_m, mu, sd = data_utils.normalize_X(data_1000d)
    
    # Let's reduce our 1000-dimensional data to just 2 dimensions!
    Z = pca_model.compute_Z(X_m, K=2)
    
    # Now, let's see what the reduced data looks like.
    plt.figure()
    plt.scatter(Z[:, 0], Z[:, 1])
    plt.title("PCA: 1000D Data Reduced to 2D")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.savefig("pca_1000d_to_2d.png")
    print("PCA plot for 1000D data saved as pca_1000d_to_2d.png")
    
    # --- Part 2: GMM on the 2D dataset ---
    print("\n--- Running GMM on 2D data ---")
    data_2d = data_utils.load_data('data2D.csv')
    
    # We'll try clustering with K=2 and K=5 to see what happens.
    for k_clusters in [2, 5]:
        print(f"\nTraining GMM with K={k_clusters}...")
        gmm = gmm_model.GMM(K=k_clusters)
        costs = gmm.fit(data_2d)
        
        # Let's plot the learning curve (cost vs. iterations).
        plt.figure()
        plt.plot(costs)
        plt.title(f"GMM Log-Likelihood for K={k_clusters}")
        plt.xlabel("Iteration")
        plt.ylabel("Log-Likelihood")
        plt.savefig(f"gmm_cost_k{k_clusters}.png")
        print(f"GMM cost plot for K={k_clusters} saved as gmm_cost_k{k_clusters}.png")

# This is the "on" switch for our script. Let's get this show on the road!
if __name__ == "__main__":
    main()