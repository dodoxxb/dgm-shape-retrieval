"""Fit only on explicitly supplied source auxiliary shapes."""
from dataclasses import dataclass

import numpy as np
from scipy.fft import dct
from sklearn.cluster import MiniBatchKMeans

from .gallery import unit
from .matching.aggregation import encode_vlad, pool_mean_std_max
from .matching.projection import apply_pca_projection, fit_pca_projection

READOUTS = ("identity", "contrast", "smooth", "rotation", "log")


def readout_matrix(dim, kind):
    if kind == "rotation":
        return dct(np.eye(dim), type=2, norm="ortho", axis=1)
    power = {"identity": 0., "contrast": .5, "smooth": -.5, "log": 0.}[kind]
    if not power:
        return np.eye(dim)
    diff = np.diff(np.eye(dim), axis=0)
    w, v = np.linalg.eigh(np.eye(dim) + diff.T @ diff)
    return (v * w**power) @ v.T


@dataclass(frozen=True)
class Calibration:
    mean: np.ndarray
    std: np.ndarray
    transform: np.ndarray
    floor: np.ndarray | None
    readout: str

    def apply(self, x):
        if self.floor is not None:
            x = np.log(np.maximum(x, self.floor))
        z = (x - self.mean) / self.std
        return z if self.readout in ("identity", "log") else z @ self.transform


def calibrate(sample, kind):
    floor = None
    if kind == "log":
        if any(not np.any(col > 0) for col in sample.T):
            raise ValueError("Log readout requires positive source values in each channel")
        floor = np.array([np.median(col[col > 0]) for col in sample.T]) * 1e-6
        sample = np.log(np.maximum(sample, floor))
    return Calibration(sample.mean(0, keepdims=True), sample.std(0, keepdims=True) + 1e-12,
                       readout_matrix(sample.shape[1], kind), floor, kind)


def auxiliary_sample(indexed_features):
    indexed_features = list(indexed_features)
    if not indexed_features:
        raise ValueError("Source auxiliary split cannot be empty")
    return np.concatenate([
        x[np.random.default_rng(np.random.SeedSequence([123, i])).choice(
            len(x), min(4096, len(x)), replace=False)]
        for i, x in indexed_features
    ])


@dataclass(frozen=True)
class Encoder:
    calibration: Calibration | None
    codebook: dict | None
    projection: dict | None

    def encode(self, features):
        if self.codebook is None:
            raw = np.stack([pool_mean_std_max(x) for x in features])
        else:
            raw = np.stack([encode_vlad(self.calibration.apply(x), self.codebook) for x in features])
        if self.projection is not None:
            raw = apply_pca_projection(raw, self.projection, l2_normalize=True)
        return unit(raw)


def fit_encoder(indexed_aux, *, codebook_seed=13, kind="identity", dimension=32, clusters=16,
                pooling=False):
    indexed_aux = list(indexed_aux)
    if len(indexed_aux) < 2:
        raise ValueError("The encoder requires at least two auxiliary shapes")
    if pooling:
        if kind != "identity":
            raise ValueError("Pooling supports the identity readout only")
        params = book = None
        raw = np.stack([pool_mean_std_max(x) for _, x in indexed_aux])
    else:
        sample = auxiliary_sample(indexed_aux)
        params = calibrate(sample, kind)
        centers = MiniBatchKMeans(n_clusters=clusters, random_state=codebook_seed, batch_size=4096,
                                  n_init="auto").fit(params.apply(sample)).cluster_centers_
        book = {"mean": 0., "std": 1., "centers": centers}
        raw = np.stack([encode_vlad(params.apply(x), book) for _, x in indexed_aux])
    projection = fit_pca_projection(raw, dimension, 13) if dimension else None
    return Encoder(params, book, projection)
