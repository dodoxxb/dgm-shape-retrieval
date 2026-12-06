"""Convert user-supplied FAUST PLY or TOSCA VERT/TRI to ordered triangle OFF."""
import argparse
from pathlib import Path

import numpy as np

from dgm.study import DATASETS, read_split
from dgm.utils.io import load_mesh, save_off


def convert(dataset, source, output, rows):
    for shape in rows:
        stem = source / shape.shape_id
        if dataset == "faust_reg":
            mesh = load_mesh(stem.with_suffix(".ply"))
            vertices, faces = mesh.vertices, mesh.faces
        else:
            vertices = np.loadtxt(stem.with_suffix(".vert"), dtype=float, ndmin=2)
            faces = np.loadtxt(stem.with_suffix(".tri"), dtype=int, ndmin=2) - 1
        if vertices.shape[1] != 3 or faces.shape[1] != 3:
            raise ValueError(f"Expected XYZ vertices and triangular faces: {stem}")
        save_off(output / (shape.shape_id + ".off"), vertices, faces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("source", type=Path, help="directory containing original meshes")
    parser.add_argument("--output", type=Path, required=True, help="output data root")
    parser.add_argument("--splits", type=Path, default=Path(__file__).resolve().parents[1]/"splits")
    args = parser.parse_args()
    rows = read_split(args.splits / f"{args.dataset}.csv")
    convert(args.dataset, args.source, args.output / args.dataset, rows)
    print(f"Converted {len(rows)} {args.dataset} meshes")


if __name__ == "__main__":
    main()
