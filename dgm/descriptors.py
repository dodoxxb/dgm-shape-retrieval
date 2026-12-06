"""Spectral signatures and matched sparse diffusion readouts."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular

from .core.geodesic import build_heat_solvers, diffusion_distance_proxy
from .core.laplacian import cotangent_laplacian
from .core.moments import per_vertex_field_moments
from .core.normalization import log_compress, zscore_features
from .core.spectral import laplace_spectrum, log_time_grid

SCALES = (0.01, 0.03, 0.07, 0.15)
SPECTRAL = tuple(f"{f}{k}" for f in ("HKS", "WKS") for k in (16, 32, 48, 96))
FEATURES = (*SPECTRAL, "Moments96", "Moments2", "Self96", "Self4", "Pool96")
BANKS = (*FEATURES, "HW48")


def farthest_points(vertices, count, seed=13):
    if count >= len(vertices):
        return np.arange(len(vertices))
    ids = np.empty(count, dtype=int)
    ids[0] = np.random.default_rng(seed).integers(len(vertices))
    distances = np.full(len(vertices), np.inf)
    for i in range(1, count):
        distances = np.minimum(distances, np.linalg.norm(vertices - vertices[ids[i-1]], axis=1))
        ids[i] = distances.argmax()
    return np.sort(ids)


def nystrom_diagonal(columns, seeds):
    w = columns[seeds]
    w = (w + w.T) / 2
    jitter = max(1e-12, 1e-10 * float(np.trace(w)) / len(seeds))
    chol = cholesky(w + jitter * np.eye(len(seeds)), lower=True, check_finite=False)
    solved = solve_triangular(chol, columns.T, lower=True, check_finite=False)
    return np.einsum("ij,ij->j", solved, solved)


def seeded_readouts(v, f, wanted, *, seed_count=96, fps_seed=13, batched=False,
                    scales=SCALES):
    ids = farthest_points(v, seed_count, fps_seed)
    lap, mass = cotangent_laplacian(v, f)
    impulse = np.zeros((len(v), len(ids)))
    impulse[ids, np.arange(len(ids))] = 1
    moments, moments2, self_diag = [], [], []
    need_diag = "Self96" in wanted or "Self4" in wanted
    for _, solve in build_heat_solvers(lap, mass, scales):
        b1 = solve(impulse) if batched else np.column_stack([solve(u) for u in impulse.T])
        if "Moments96" in wanted or "Pool96" in wanted:
            moments.append(per_vertex_field_moments(np.stack([diffusion_distance_proxy(b) for b in b1.T])))
        if need_diag or "Moments2" in wanted:
            b2 = solve(mass @ b1)
            if need_diag:
                self_diag.append(nystrom_diagonal(b2, ids))
            if "Moments2" in wanted:
                moments2.append(per_vertex_field_moments(np.stack([diffusion_distance_proxy(b) for b in b2.T])))
    result = {}
    if moments:
        result["Moments96"] = log_compress(zscore_features(np.concatenate(moments, axis=1), axis=0))
        if "Pool96" in wanted:
            result["Pool96"] = result["Moments96"]
    if moments2:
        result["Moments2"] = log_compress(zscore_features(np.concatenate(moments2, axis=1), axis=0))
    if need_diag:
        d = np.stack(self_diag, axis=1)
        result.update(Self4=d, Self96=np.column_stack((d, d[:, :-1] - d[:, 1:])))
    return {name: result[name] for name in wanted}


def spectral_signatures(evals, evecs, wanted, channels=24):
    out = {}
    if "HKS" in wanted:
        times = log_time_grid(evals, channels)
        out["HKS"] = np.stack([(evecs**2) @ np.exp(-evals*t) for t in times], axis=1)
    if "WKS" in wanted:
        log_e = np.log(np.maximum(evals[1:], 1e-6))
        energies = np.linspace(log_e.min(), log_e.max(), channels)
        sigma = max(energies[1] - energies[0], 1e-6)
        filters = []
        for energy in energies:
            w = np.exp(-(energy - log_e)**2 / (2*sigma*sigma))
            filters.append((evecs[:, 1:]**2) @ (w / (w.sum() + 1e-12)))
        out["WKS"] = np.stack(filters, axis=1)
    return out


def extract_features(vertices, faces, methods, *, batched=False):
    methods = set(methods)
    if methods.difference(FEATURES):
        raise ValueError(f"Unknown descriptor(s): {sorted(methods.difference(FEATURES))}")
    result = {}
    for k in (16, 32, 48, 96):
        wanted = [f for f in ("HKS", "WKS") if f"{f}{k}" in methods]
        if wanted:
            # Match the ARPACK initialization in the reference extractor.
            np.random.seed(13)
            e, u, _, _ = laplace_spectrum(vertices, faces, k)
            result.update({f"{f}{k}": a for f, a in spectral_signatures(e, u, wanted).items()})
    diffused = methods.difference(SPECTRAL)
    if diffused:
        result.update(seeded_readouts(vertices, faces, diffused, batched=batched))
    return result
