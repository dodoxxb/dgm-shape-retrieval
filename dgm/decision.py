"""Source-only policy selection and finite-grid coordinate replay."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Cell:
    bank: str
    mode: str
    mAP: float
    seconds: float = 0.

    @property
    def key(self):
        return self.bank, self.mode


def select(cells, policy="quality", tolerance=.010):
    if not cells or policy not in ("quality", "economy"):
        raise ValueError("Selection requires nonempty cells and a known policy")
    if any(not math.isfinite(c.mAP) or not math.isfinite(c.seconds) for c in cells):
        raise ValueError("Non-finite criterion")
    best = max(c.mAP for c in cells)
    tail = lambda c: (c.bank, c.mode != "direct", c.mode)
    if policy == "quality":
        return min(cells, key=lambda c: (-c.mAP, c.seconds, *tail(c)))
    return min((c for c in cells if c.mAP >= best-tolerance),
               key=lambda c: (c.seconds, -c.mAP, *tail(c)))


def replay(cells, *, start=("WKS48", "direct"), first="index", policy="quality"):
    """Reveal scores from one coordinate at a time; never use unseen scores."""
    grid = {c.key: c for c in cells}
    if len(grid) != len(cells) or start not in grid or first not in ("index", "feature"):
        raise ValueError("Invalid replay grid, start or coordinate")
    axes = (0, 1) if first == "index" else (1, 0)
    incumbent = grid[start]
    seen = {start: incumbent}
    history = []
    while True:
        count = len(seen)
        for axis in axes:
            seen.update({key: cell for key, cell in grid.items() if key[axis] == incumbent.key[axis]})
            incumbent = select(list(seen.values()), policy)
            history.append(dict(changed="index" if axis == 0 else "feature", bank=incumbent.bank,
                                mode=incumbent.mode, AP=incumbent.mAP, visited=len(seen)))
        if len(seen) == count:
            return incumbent, history
