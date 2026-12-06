from __future__ import annotations

import numpy as np

def per_vertex_field_moments(
    field_stack: np.ndarray,
    stats: tuple[str, ...] = ("mean", "var", "skew", "kurtosis", "min", "max"),
) -> np.ndarray:
    field_stack = np.asarray(field_stack, dtype=float)
    mean = field_stack.mean(axis=0)
    centered = field_stack - mean
    var = centered.var(axis=0)
    std = np.sqrt(var + 1.0e-12)
    pieces = []
    for name in stats:
        if name == "mean":
            pieces.append(mean)
        elif name == "var":
            pieces.append(var)
        elif name == "skew":
            pieces.append(np.mean((centered / std) ** 3, axis=0))
        elif name == "kurtosis":
            pieces.append(np.mean((centered / std) ** 4, axis=0))
        elif name == "min":
            pieces.append(field_stack.min(axis=0))
        elif name == "max":
            pieces.append(field_stack.max(axis=0))
        else:
            raise ValueError(f"Unsupported local field moment stat: {name}")
    return np.stack(pieces, axis=1)

