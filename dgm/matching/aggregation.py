from __future__ import annotations

import numpy as np
from sklearn.cluster import MiniBatchKMeans


def pool_mean_std_max(local_features: np.ndarray) -> np.ndarray:
    local_features = np.asarray(local_features, dtype=float)
    return np.concatenate(
        [
            local_features.mean(axis=0),
            local_features.std(axis=0),
            local_features.max(axis=0),
        ],
        axis=0,
    )


def fit_codebook(local_feature_list: list[np.ndarray], n_clusters: int, random_state: int = 13) -> dict:
    stacked = np.concatenate([np.asarray(x, dtype=float) for x in local_feature_list], axis=0)
    mean = stacked.mean(axis=0, keepdims=True)
    std = stacked.std(axis=0, keepdims=True) + 1.0e-12
    z = (stacked - mean) / std
    model = MiniBatchKMeans(n_clusters=n_clusters, random_state=random_state, batch_size=4096, n_init="auto")
    model.fit(z)
    return {"mean": mean, "std": std, "centers": model.cluster_centers_}


def encode_vlad(
    local_features: np.ndarray,
    codebook: dict,
    power_norm: bool = True,
    intra_norm: bool = True,
) -> np.ndarray:
    z = (np.asarray(local_features, dtype=float) - codebook["mean"]) / codebook["std"]
    centers = np.asarray(codebook["centers"], dtype=float)
    distances = ((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    assign = distances.argmin(axis=1)

    residuals = np.zeros((centers.shape[0], centers.shape[1]), dtype=float)
    for idx in range(centers.shape[0]):
        mask = assign == idx
        if np.any(mask):
            residuals[idx] = (z[mask] - centers[idx]).sum(axis=0)

    if intra_norm:
        norms = np.linalg.norm(residuals, axis=1, keepdims=True) + 1.0e-12
        residuals = residuals / norms

    vlad = residuals.reshape(-1)
    if power_norm:
        vlad = np.sign(vlad) * np.sqrt(np.abs(vlad))
    vlad = vlad / (np.linalg.norm(vlad) + 1.0e-12)
    return vlad
