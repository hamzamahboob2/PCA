from sklearn.decomposition import PCA
import numpy as np

class PCAWrapper:
    def __init__(self, n_components):
        self.n_components = n_components
        self.model = PCA(n_components=n_components)

    def fit(self, X):
        self.model.fit(X)
        return self

    def transform(self, X):
        return self.model.transform(X)

    def inverse_transform(self, Z):
        return self.model.inverse_transform(Z)

    def explained_variance_ratio_(self):
        return self.model.explained_variance_ratio_
