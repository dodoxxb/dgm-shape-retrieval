from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


def fit_pca_projection(features: np.ndarray, target_dim: int, random_state: int = 13) -> dict:
    x = np.asarray(features, dtype=float)
    k = int(min(target_dim, x.shape[1], x.shape[0]))
    pca = PCA(n_components=k, random_state=random_state)
    pca.fit(x)
    return {
        "mean": pca.mean_,
        "components": pca.components_,
        "explained_variance": pca.explained_variance_,
    }


def apply_pca_projection(features: np.ndarray, projection: dict, l2_normalize: bool = False) -> np.ndarray:
    x = np.asarray(features, dtype=float)
    mean = np.asarray(projection["mean"], dtype=float)
    components = np.asarray(projection["components"], dtype=float)
    z = (x - mean[None, :]) @ components.T
    if l2_normalize:
        norms = np.linalg.norm(z, axis=1, keepdims=True) + 1.0e-12
        z = z / norms
    return z
