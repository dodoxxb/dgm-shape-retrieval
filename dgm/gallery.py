"""Exact gallery-only nearest-neighbor rules for leave-one-out evaluation."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

GALLERY_RULES = ("direct", "G1-half", "G1-mutual", "G1")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _codes(codes):
    z = np.asarray(codes, dtype=float)
    if z.ndim != 2 or z.shape[0] < 2 or not z.shape[1]:
        raise ValueError("Expected at least two gallery codes in a dense matrix")
    if not np.isfinite(z).all() or np.any(np.linalg.norm(z, axis=1) <= 1e-12):
        raise ValueError("Cosine ranking requires finite, nonzero codes")
    return z


def _augment(z, nearest, rule):
    if rule == "direct":
        return z
    scale = 0.5 if rule == "G1-half" else 1.
    if rule == "G1-mutual":
        scale = (nearest[nearest] == np.arange(len(nearest)))[:, None]
    mixed = z + scale * z[nearest]
    stable = np.linalg.norm(mixed, axis=1) > 1e-12
    # Antipodal sums do not have a cosine direction.
    return unit(np.where(stable[:, None], mixed, z))


@dataclass(frozen=True)
class LeaveOneOutGallery:
    """Cache for fixed L2-normalized codes in shape-ID order."""
    codes: np.ndarray
    first: np.ndarray
    second: np.ndarray

    @classmethod
    def prepare(cls, codes, block_rows=256):
        z = _codes(codes)
        if block_rows < 1:
            raise ValueError("block_rows must be positive")
        n = len(z)
        first = np.empty(n, dtype=int)
        second = np.empty(n, dtype=int)
        for start in range(0,n,block_rows):
            stop = min(start+block_rows,n)
            query = np.arange(start,stop)
            rows = np.arange(stop-start)
            d = cdist(z[start:stop],z,"cosine")
            d[rows,query] = np.inf
            first[start:stop] = d.argmin(axis=1)
            d[rows,first[start:stop]] = np.inf
            second[start:stop] = d.argmin(axis=1) if n>2 else -1
        return cls(z,first,second)

    def neighbor_ids(self, query):
        """Global row IDs of the gallery-only nearest neighbor, or -1."""
        if not 0 <= query < len(self.codes):
            raise IndexError(query)
        keep = np.arange(len(self.codes)) != query
        return np.where(self.first[keep] == query,self.second[keep],self.first[keep])

    def rank(self, query, rule):
        if rule not in GALLERY_RULES:
            raise ValueError(f"Unknown gallery rule: {rule}")
        if not 0 <= query < len(self.codes):
            raise IndexError(query)
        ids = np.flatnonzero(np.arange(len(self.codes))!=query)
        g = self.codes[ids]
        if rule!="direct" and len(ids)>1:
            nn = self.neighbor_ids(query)
            # Convert global row IDs to indices of the query-excluded gallery.
            g = _augment(g,nn-(nn>query),rule)
        d = cdist(self.codes[query:query+1],g,"cosine")[0]
        return ids[np.argsort(d,kind="stable")]


def _brute(z, query, rule):
    ids=np.flatnonzero(np.arange(len(z))!=query)
    g=z[ids]
    if rule!="direct" and len(ids)>1:
        distances=cdist(g,g,"cosine")
        np.fill_diagonal(distances,np.inf)
        g=_augment(g,distances.argmin(axis=1),rule)
    return ids[np.argsort(cdist(z[query:query+1],g,"cosine")[0],kind="stable")]


def brute_rank(codes, query, rule):
    """Slow reference: physically remove the query before finding neighbors."""
    z=_codes(codes)
    if rule not in GALLERY_RULES or not 0<=query<len(z):
        raise ValueError("Invalid rule or query index")
    return _brute(z,query,rule)


def brute_ranks(codes, rule):
    z=_codes(codes)
    if rule not in GALLERY_RULES:
        raise ValueError(f"Unknown gallery rule: {rule}")
    return np.stack([_brute(z,i,rule) for i in range(len(z))])


def rank_metrics(indices, labels, query):
    pos=np.asarray(labels)[indices]==labels[query]
    rank=np.arange(1,len(pos)+1)
    n=int(pos.sum())
    return dict(AP=float((np.cumsum(pos)/rank)[pos].sum()/n) if n else 0.,
                top1=float(pos[0]),Hit5=float(pos[:5].any()),
                Recall5=float(pos[:5].sum()/n) if n else 0.)
