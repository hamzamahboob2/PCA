import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from torchvision import datasets, transforms
import torch

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)
    return DATA_DIR

def generate_synthetic(path=None, n_samples=500, random_state=42):
    """Generate a small 2D+noise synthetic dataset and save as CSV."""
    rng = np.random.RandomState(random_state)
    n = n_samples
    # 3 Gaussian clusters in 5D (2 informative dims + 3 noise dims)
    centers = np.array([[0,0],[3,4],[-3,4]])
    labels = rng.randint(0, 3, size=n)
    X_core = centers[labels] + rng.normal(scale=0.5, size=(n,2))
    noise = rng.normal(scale=1.0, size=(n,3))
    X = np.hstack([X_core, noise])
    cols = [f"x{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    df['label'] = labels
    if path is None:
        ensure_data_dir()
        path = os.path.join(DATA_DIR, "synthetic.csv")
    df.to_csv(path, index=False)
    return df

def load_synthetic(path=None):
    if path is None:
        ensure_data_dir()
        path = os.path.join(DATA_DIR, "synthetic.csv")
    if not os.path.exists(path):
        return generate_synthetic(path)
    return pd.read_csv(path)

def load_iris_df():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['label'] = iris.target
    return df

def load_mnist_flat(train=True, max_samples=2000):
    """Download MNIST and return flattened images (max_samples cap)."""
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = datasets.MNIST(root=os.path.join(DATA_DIR, "mnist"), train=train, download=True, transform=transform)
    n = min(len(dataset), max_samples)
    imgs = []
    labels = []
    for i in range(n):
        img, lbl = dataset[i]
        imgs.append(img.numpy().reshape(-1))  # flatten 28x28
        labels.append(lbl)
    X = np.stack(imgs).astype(np.float32) / 255.0
    y = np.array(labels, dtype=int)
    return X, y
