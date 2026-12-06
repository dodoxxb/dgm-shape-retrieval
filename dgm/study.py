"""Mesh extraction and reproducible source-frozen evaluation."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import csv
import re

import numpy as np
from threadpoolctl import threadpool_limits

from .descriptors import BANKS, extract_features
from .encoding import fit_encoder
from .gallery import GALLERY_RULES, LeaveOneOutGallery, rank_metrics, unit
from .utils.io import load_mesh, normalize_mesh

DATASETS = ("faust_reg", "tosca")
METRICS = ("AP", "top1", "Hit5", "Recall5")


@dataclass(frozen=True)
class Shape:
    index: int
    shape_id: str
    label: str
    role: str


def read_split(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["shape_id"])
    ids = [r["shape_id"] for r in rows]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", i) or i in (".", "..") for i in ids):
        raise ValueError(f"Invalid or duplicate shape identifier in {path}")
    if {r["role"] for r in rows} != {"aux", "test"}:
        raise ValueError(f"Expected auxiliary and test roles in {path}")
    if any(not r["label"] for r in rows):
        raise ValueError(f"Missing relevance labels in {path}")
    return [Shape(i, r["shape_id"], r["label"], r["role"]) for i, r in enumerate(rows)]


def parts(bank):
    if bank not in BANKS:
        raise ValueError(f"Unknown feature configuration {bank}")
    return ("HKS48", "WKS48") if bank == "HW48" else (bank,)


def _extract(task):
    path, out, methods, batched = task
    with threadpool_limits(1):
        mesh = normalize_mesh(load_mesh(path))
        values = extract_features(mesh.vertices, mesh.faces, methods, batched=batched)
    if not all(np.isfinite(x).all() for x in values.values()):
        raise ValueError(f"Non-finite features for {path}")
    np.savez(out, **values)
    return path.name


def extract_collection(rows, meshes, out, banks, *, workers=1, batched=False):
    meshes, out = Path(meshes), Path(out)
    methods = tuple(dict.fromkeys(name for bank in banks for name in parts(bank)))
    tasks = [(meshes / (r.shape_id + ".off"), out / (r.shape_id + ".npz"), methods, batched) for r in rows]
    absent = [path for path, *_ in tasks if not path.is_file()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} mesh file(s) not found; first: {absent[0]}")
    if any(path.exists() for _, path, *_ in tasks):
        raise ValueError(f"Use a fresh output directory to avoid stale feature caches: {out}")
    out.mkdir(parents=True, exist_ok=True)
    if workers == 1:
        for task in tasks:
            _extract(task)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(_extract, tasks):
                pass


def _read(features, shape, key):
    path = Path(features) / (shape.shape_id + ".npz")
    with np.load(path, allow_pickle=False) as data:
        return data[key]


def encode_study(splits, cache_dirs, banks, seeds, *, readout="identity", dimension=32):
    """Yield frozen source encodings; never fit with target or evaluation rows."""
    sources = tuple(splits)
    for bank in banks:
        keys = parts(bank)
        if readout != "identity" and bank not in ("HKS48", "WKS48", "Self4"):
            raise ValueError("Scale transforms require ordered channels (HKS48, WKS48 or Self4)")
        data = {ds: {k: [_read(cache_dirs[ds], row, k) for row in splits[ds]] for k in keys}
                for ds in sources}
        for source in sources:
            aux = [r.index for r in splits[source] if r.role == "aux"]
            for seed in seeds:
                models = {k: fit_encoder(((i, data[source][k][i]) for i in aux), codebook_seed=seed,
                                         kind=readout, dimension=dimension, pooling=(k == "Pool96"))
                          for k in keys}
                for target in sources:
                    rows = [r for r in splits[target] if r.role == "test"]
                    parts_z = [models[k].encode([data[target][k][r.index] for r in rows]) for k in keys]
                    yield source, target, bank, seed, rows, unit(np.concatenate(parts_z, axis=1))


def audit(splits, cache_dirs, banks, seeds, rules, **kwargs):
    all_rows = []
    for source, target, bank, seed, queries, codes in encode_study(splits, cache_dirs, banks, seeds, **kwargs):
        labels = np.array([q.label for q in queries])
        ranker = LeaveOneOutGallery.prepare(codes)
        for rule in rules:
            all_rows.extend(dict(source=source, target=target, bank=bank, seed=seed, mode=rule,
                                 query=q.shape_id, **rank_metrics(ranker.rank(i, rule), labels, i))
                            for i, q in enumerate(queries))
    return all_rows


def aggregate(rows):
    keys = ("source", "target", "bank", "mode")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return [dict(zip(keys, key), **{m: np.mean([r[m] for r in group]) for m in METRICS})
            for key, group in sorted(groups.items())]


def gallery_choices(cells, banks, rules):
    """One source-selected mode per feature bank; compare to matched G1."""
    table = {(r["source"], r["target"], r["bank"], r["mode"]): r["AP"] for r in cells}
    for source, target in (DATASETS, DATASETS[::-1]):
        for bank in banks:
            dev = {rule: table[source, source, bank, rule] for rule in rules}
            chosen = next(r for r in GALLERY_RULES if r in dev and dev[r] >= max(dev.values()) - 1e-12)
            score, baseline = table[source, target, bank, chosen], table[source, target, bank, "G1"]
            yield dict(source=source, target=target, bank=bank, chosen=chosen,
                       dev_map=dev[chosen], target_map=score, same_feature_G1=baseline, delta=score-baseline)


def write_rows(path, keys, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
