from __future__ import annotations

import numpy as np
from scipy import sparse


def triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return 0.5 * np.linalg.norm(cross, axis=1)


def vertex_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    areas = triangle_areas(vertices, faces)
    vertex_mass = np.zeros(len(vertices), dtype=float)
    for corner in range(3):
        np.add.at(vertex_mass, faces[:, corner], areas / 3.0)
    return vertex_mass


def cotangent_laplacian(vertices: np.ndarray, faces: np.ndarray) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    e0 = v1 - v2
    e1 = v2 - v0
    e2 = v0 - v1

    double_area = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    double_area = np.maximum(double_area, 1.0e-12)

    # Each dot product uses the two edges pointing away from the same vertex.
    cot0 = np.einsum("ij,ij->i", e1, -e2) / double_area
    cot1 = np.einsum("ij,ij->i", e2, -e0) / double_area
    cot2 = np.einsum("ij,ij->i", e0, -e1) / double_area

    i = np.concatenate(
        [
            faces[:, 1],
            faces[:, 2],
            faces[:, 2],
            faces[:, 0],
            faces[:, 0],
            faces[:, 1],
        ]
    )
    j = np.concatenate(
        [
            faces[:, 2],
            faces[:, 1],
            faces[:, 0],
            faces[:, 2],
            faces[:, 1],
            faces[:, 0],
        ]
    )
    w = 0.5 * np.concatenate([cot0, cot0, cot1, cot1, cot2, cot2])
    off_diag = sparse.coo_matrix((-w, (i, j)), shape=(len(vertices), len(vertices)))
    diagonal = sparse.diags(-np.asarray(off_diag.sum(axis=1)).ravel())
    laplacian = (off_diag + diagonal).tocsr()

    mass = sparse.diags(vertex_areas(vertices, faces))
    return laplacian, mass.tocsr()
