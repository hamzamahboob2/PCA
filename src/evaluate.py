import numpy as np
from sklearn.metrics import accuracy_score, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

def plot_2d_projection(Z, labels=None, title="2D projection"):
    plt.figure(figsize=(6,5))
    if labels is None:
        plt.scatter(Z[:,0], Z[:,1], s=10)
    else:
        sns.scatterplot(x=Z[:,0], y=Z[:,1], hue=labels, palette='tab10', s=30, legend='brief')
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.show()

def reconstruction_error(X_true, X_recon):
    return mean_squared_error(X_true.reshape(len(X_true), -1), X_recon.reshape(len(X_recon), -1))

def pca_anomaly_scores(pca_wrapper, X, n_components=None):
    """Residual (reconstruction) error per sample used as an anomaly score."""
    Z = pca_wrapper.transform(X) if hasattr(pca_wrapper, 'transform') else pca_wrapper.transform(X)
    Xr = pca_wrapper.inverse_transform(Z)
    errs = np.mean((X - Xr)**2, axis=1)
    return errs
