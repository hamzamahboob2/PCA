import numpy as np

class PCAScratch:
    """
    Simple PCA implementation from scratch using NumPy.
    Methods:
      - fit(X): compute mean, components, explained variance
      - transform(X, k): project onto top-k components
      - inverse_transform(Z): reconstruct
    """
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None

    def fit(self, X):
        # X: (n_samples, n_features)
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        # covariance
        cov = np.cov(Xc, rowvar=False)
        # eigen decomposition
        eigvals, eigvecs = np.linalg.eigh(cov)  # for symmetric cov
        # sort descending
        idx = np.argsort(eigvals)[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]
        if self.n_components is None:
            self.n_components = X.shape[1]
        self.components_ = eigvecs[:, :self.n_components].T  # shape (k, n_features)
        self.explained_variance_ = eigvals[:self.n_components]
        return self

    def transform(self, X, n_components=None):
        if n_components is None:
            n_components = self.n_components
        Xc = X - self.mean_
        return np.dot(Xc, self.components_[:n_components].T)

    def inverse_transform(self, Z):
        # Z: (n_samples, k)
        return np.dot(Z, self.components_) + self.mean_
