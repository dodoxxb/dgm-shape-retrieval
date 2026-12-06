from collections.abc import Iterable

import numpy as np
from scipy.sparse import csc_matrix, identity
from scipy.sparse.linalg import factorized


def diffusion_distance_proxy(response: np.ndarray) -> np.ndarray:
    response = np.maximum(np.asarray(response, dtype=float), 0.0)
    response /= response.max() + 1.0e-12
    field = -np.log(response + 1.0e-12)
    field -= field.min()
    scale = np.percentile(field, 95)
    if scale <= 1.0e-12:
        scale = field.max()
    return field / scale if scale > 1.0e-12 else np.zeros_like(field)


def build_heat_solvers(laplacian, mass, time_scales: Iterable[float]):
    # A two-step readout reuses this factorization and inserts M between solves.
    identity_term = 1.0e-8 * identity(laplacian.shape[0])
    return [(float(t), factorized(csc_matrix(mass + float(t)*laplacian + identity_term)))
            for t in time_scales]
