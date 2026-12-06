"""Order-preserving mesh I/O for the fixed splits."""
from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray


def load_mesh(path):
    loaded = trimesh.load(path, process=False, maintain_order=True)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"Expected a single triangle mesh: {path}")
    return Mesh(np.asarray(loaded.vertices, dtype=float), np.asarray(loaded.faces, dtype=int))


def normalize_mesh(mesh):
    vertices = mesh.vertices.astype(float).copy()
    if len(vertices) < 3 or not len(mesh.faces) or not np.isfinite(vertices).all():
        raise ValueError("Expected a finite, nonempty triangle mesh")
    vertices -= vertices.mean(axis=0, keepdims=True)
    tri = vertices[mesh.faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = .5 * float(np.linalg.norm(cross, axis=1).sum())
    if area <= 1e-12:
        raise ValueError("Mesh area is zero or numerically degenerate")
    vertices /= np.sqrt(area)
    return Mesh(vertices, mesh.faces.copy())


def save_off(path, vertices, faces):
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError(f"Invalid triangle indices for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="ascii") as f:
        f.write(f"OFF\n{len(vertices)} {len(faces)} 0\n")
        np.savetxt(f, vertices, fmt="%.17g")
        np.savetxt(f, faces, fmt="3 %d %d %d")
