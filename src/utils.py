import numpy as np
from sklearn.preprocessing import StandardScaler

def standardize(X):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    return Xs, scaler

def flatten_images(X):
    """If X is images as (n, H, W) or list of arrays, flatten to (n, H*W)"""
    X = np.asarray(X)
    if X.ndim == 3:
        n, h, w = X.shape
        return X.reshape(n, h*w)
    return X.reshape(len(X), -1)
