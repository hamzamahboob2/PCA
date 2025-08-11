import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.data_loader import load_synthetic, load_iris_df, load_mnist_flat
from src.pca_sklearn_wrapper import PCAWrapper
from src.pca_scratch import PCAScratch
from src.evaluate import plot_2d_projection, reconstruction_error, pca_anomaly_scores
from src.utils import standardize, flatten_images
from src.autoencoder import SimpleAutoencoder, train_autoencoder
import torch

st.set_page_config(layout="wide", page_title="PCA AI Toolkit")

st.title("PCA AI Toolkit 🎛️")
st.markdown("Interactive playground for Principal Component Analysis and practical use-cases")

# Sidebar options
dataset_choice = st.sidebar.selectbox("Dataset", ["Synthetic", "Iris", "MNIST (small)"])
if dataset_choice == "Synthetic":
    df = load_synthetic()
    X = df.drop(columns=['label']).values
    y = df['label'].values
elif dataset_choice == "Iris":
    df = load_iris_df()
    X = df.drop(columns=['label']).values
    y = df['label'].values
else:
    X, y = load_mnist_flat(train=True, max_samples=1000)
    # keep X in shape (n,784)
    y = y

# standardize features for PCA (except images scaled already)
X_std, scaler = standardize(X)

st.sidebar.markdown("## PCA settings")
n_components = st.sidebar.slider("Number of PCA components", 2, min(2, X.shape[1]), min(50, X.shape[1]))
use_sklearn = st.sidebar.checkbox("Use sklearn PCA (else from-scratch PCA)", value=True)

st.header("Dimensionality Reduction")
if use_sklearn:
    pca = PCAWrapper(n_components=n_components)
    pca.fit(X_std)
    Z = pca.transform(X_std)
    var_ratio = pca.explained_variance_ratio_()
else:
    pca = PCAScratch(n_components=n_components)
    pca.fit(X_std)
    Z = pca.transform(X_std)
    # compute explained variance ratio (approx)
    var_ratio = (pca.explained_variance_ / np.sum(pca.explained_variance_))

st.write(f"Explained variance ratio (first components): {np.round(var_ratio[:5], 3)}")
if n_components >= 2:
    st.subheader("2D Projection")
    if X_std.shape[1] >= 2:
        plot_2d_projection(Z[:, :2], labels=y, title=f"{dataset_choice} - PCA 2D")
        st.pyplot(plt.gcf())
    else:
        st.write("Not enough dims for 2D plot.")

# Reconstruction / compression
st.header("Reconstruction & Compression (images only)")
if dataset_choice == "MNIST (small)":
    # show sample original and reconstructed using PCA
    reconstructed = pca.inverse_transform(Z)
    mse = reconstruction_error(X_std, reconstructed)
    st.write(f"PCA reconstruction MSE (standardized data): {mse:.6f}")

    # Visual comparison for 6 images
    n_show = 6
    idx = np.random.choice(len(X), size=n_show, replace=False)
    fig, axes = plt.subplots(3, n_show, figsize=(n_show*1.5, 4))
    for i, ii in enumerate(idx):
        orig = (X[ii].reshape(28,28))
        rec = (reconstructed[ii].reshape(28,28))
        axes[0, i].imshow(orig, cmap='gray'); axes[0,i].axis('off'); axes[0,i].set_title("orig")
        axes[1, i].imshow(rec, cmap='gray'); axes[1,i].axis('off'); axes[1,i].set_title("pca rec")
    st.pyplot(fig)

    st.subheader("Autoencoder baseline")
    lat_dim = st.sidebar.slider("AE latent dim", 4, 128, 32)
    if st.sidebar.button("Train AE (small, quick)"):
        ae = SimpleAutoencoder(input_dim=28*28, latent_dim=lat_dim)
        ae = train_autoencoder(ae, X, epochs=8, batch_size=256, lr=1e-3)
        # reconstruction
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            recon = ae(X_t).numpy()
        mse_ae = reconstruction_error(X, recon)
        st.write(f"AE reconstruction MSE: {mse_ae:.6f}")
        # show few images
        fig2, axes2 = plt.subplots(2, n_show, figsize=(n_show*1.5, 3))
        for i, ii in enumerate(idx):
            axes2[0, i].imshow(X[ii].reshape(28,28), cmap='gray'); axes2[0,i].axis('off')
            axes2[1, i].imshow(recon[ii].reshape(28,28), cmap='gray'); axes2[1,i].axis('off')
        st.pyplot(fig2)

st.header("Anomaly detection with PCA")
if st.button("Run anomaly detection (PCA residuals)"):
    # treat label==0 as normal for synthetic/iris demonstration
    scores = pca_anomaly_scores(pca, X_std)
    df_scores = pd.DataFrame({'score': scores, 'label': y})
    st.write(df_scores.describe())
    st.write("Top anomalies:")
    st.write(df_scores.sort_values('score', ascending=False).head(10))
    st.bar_chart(df_scores['score'].head(50))

st.markdown("---")
st.markdown("Developed by PCA AI Toolkit — modify parameters and test different datasets.")
