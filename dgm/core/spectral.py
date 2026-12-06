from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy.sparse import identity
from scipy.sparse.linalg import eigsh

from .laplacian import cotangent_laplacian


def laplace_spectrum(
    vertices: np.ndarray,
    faces: np.ndarray,
    eigen_count: int = 32,
) -> tuple[np.ndarray, np.ndarray, object, object]:
    laplacian, mass = cotangent_laplacian(vertices, faces)
    n_vertices = len(vertices)
    k = int(min(max(2, eigen_count), max(2, n_vertices - 1)))
    if n_vertices <= 64:
        dense_l = laplacian.toarray() + 1.0e-8 * np.eye(n_vertices)
        dense_m = mass.toarray()
        evals, evecs = linalg.eigh(dense_l, dense_m)
        evals = evals[:k]
        evecs = evecs[:, :k]
    else:
        evals, evecs = eigsh(
            laplacian + 1.0e-8 * identity(n_vertices),
            k=k,
            M=mass,
            sigma=1.0e-8,
            which="LM",
        )
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]
    evals = np.asarray(evals, dtype=float)
    tolerance = 1.0e-8 * max(1.0, float(np.max(np.abs(evals))))
    if np.min(evals) < -tolerance:
        raise ValueError("Negative stiffness spectrum: check the cotangent sign convention.")
    evals = np.maximum(evals, 0.0)
    return evals, np.asarray(evecs, dtype=float), laplacian, mass


def log_time_grid(evals: np.ndarray, n_times: int) -> np.ndarray:
    evals = np.maximum(np.asarray(evals[1:], dtype=float), 1.0e-6)
    return np.geomspace(4.0 * np.log(10.0) / evals[-1], 4.0 * np.log(10.0) / evals[0], num=n_times)
