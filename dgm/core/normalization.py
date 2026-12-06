from __future__ import annotations

import numpy as np


def zscore_features(features: np.ndarray, axis: int = 0) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    mean = features.mean(axis=axis, keepdims=True)
    std = features.std(axis=axis, keepdims=True)
    return (features - mean) / (std + 1.0e-12)


def log_compress(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    return np.sign(features) * np.log1p(np.abs(features))

