"""Time the exact leave-one-out shortcut independently of mesh extraction."""
import argparse
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from dgm.gallery import LeaveOneOutGallery, brute_ranks, unit


def cached(z):
    gallery = LeaveOneOutGallery.prepare(z)
    return np.stack([gallery.rank(i, "G1") for i in range(len(z))])


def benchmark(sizes, repeats):
    with threadpool_limits(1):
        for n in sizes:
            z = unit(np.random.default_rng(20261206+n).normal(size=(n, 32)))
            ranks = cached(z)
            np.testing.assert_array_equal(ranks, brute_ranks(z, "G1"))
            times = {"cached": [], "rebuild": []}
            fns = [("cached", cached), ("rebuild", lambda z: brute_ranks(z, "G1"))]
            for rep in range(repeats):
                for tag, fn in (fns[::-1] if rep % 2 else fns):
                    t0 = perf_counter()
                    actual = fn(z)
                    times[tag].append(perf_counter() - t0)
                    np.testing.assert_array_equal(actual, ranks)
            yield n, median(times["cached"]), median(times["rebuild"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[128, 512, 1024])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.sizes) < 2 or args.repeats < 1:
        parser.error("Use at least 2 gallery items and 1 repeat")
    print("n,cached_seconds,rebuild_seconds,speedup")
    for n, cached_s, rebuild_s in benchmark(args.sizes, args.repeats):
        print(f"{n},{cached_s:.7g},{rebuild_s:.7g},{rebuild_s/cached_s:.5g}", flush=True)


if __name__ == "__main__":
    main()
