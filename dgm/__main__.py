"""Command line for the compact experiment release."""
import argparse
import csv
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from .decision import Cell, replay, select
from .descriptors import BANKS
from .encoding import READOUTS
from .gallery import GALLERY_RULES
from .study import DATASETS, METRICS, aggregate, audit, extract_collection, gallery_choices, read_split, write_rows

DEFAULT_SPLITS = Path(__file__).resolve().parents[1] / "splits"
DEFAULT_BANKS = ("HKS48", "WKS48", "Self96")


def put_csv(path, rows):
    rows = list(rows)
    if rows:
        write_rows(path, tuple(rows[0]), rows)


def main():
    parser = argparse.ArgumentParser(prog="python -m dgm", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract", help="extract local descriptors from OFF meshes")
    extract.add_argument("--data", type=Path, required=True)
    extract.add_argument("--features", type=Path, required=True)
    extract.add_argument("--dataset", nargs="+", choices=DATASETS, default=DATASETS)
    extract.add_argument("--workers", type=int, default=1)
    extract.add_argument("--batched", action="store_true")
    measure = sub.add_parser("audit", help="fit on source auxiliary shapes and score fixed query galleries")
    measure.add_argument("--features", type=Path, required=True)
    measure.add_argument("--output", type=Path, required=True)
    measure.add_argument("--rules", nargs="+", choices=GALLERY_RULES, default=GALLERY_RULES)
    measure.add_argument("--seeds", nargs="+", type=int, default=(13,14,15))
    measure.add_argument("--dimension", type=int, default=32, help="PCA dimension; 0 keeps raw codes")
    measure.add_argument("--readout", choices=READOUTS, default="identity")
    for command in (extract, measure):
        command.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
        command.add_argument("--banks", nargs="+", choices=BANKS, default=DEFAULT_BANKS)
    search = sub.add_parser("replay", help="replay decisions using source-only scores")
    search.add_argument("--scores", type=Path, required=True)
    search.add_argument("--source", choices=DATASETS, required=True)
    search.add_argument("--first", choices=("index", "feature"), default="index")
    search.add_argument("--policy", choices=("quality", "economy"), default="quality")
    search.add_argument("--timing", type=Path, help="measured source timing CSV: bank,seconds")
    args = parser.parse_args()
    if args.command == "extract":
        if args.workers < 1:
            parser.error("--workers must be positive")
        for ds in args.dataset:
            rows = read_split(args.splits / f"{ds}.csv")
            extract_collection(rows, args.data / ds, args.features / ds, args.banks,
                               workers=args.workers, batched=args.batched)
            print(f"{ds}: extracted {len(rows)} meshes", flush=True)
    elif args.command == "audit":
        if args.dimension < 0 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Use a nonnegative dimension and distinct codebook seeds")
        if len(set(args.banks)) != len(args.banks) or len(set(args.rules)) != len(args.rules):
            parser.error("Use distinct banks and gallery rules")
        rows = {ds: read_split(args.splits / f"{ds}.csv") for ds in DATASETS}
        with threadpool_limits(1):
            results = audit(rows, {ds: args.features / ds for ds in DATASETS}, args.banks, args.seeds, args.rules,
                            readout=args.readout, dimension=args.dimension)
        cells = aggregate(results)
        args.output.mkdir(parents=True, exist_ok=False)
        put_csv(args.output / "per_query.csv", results)
        put_csv(args.output / "all_cells.csv", cells)
        if "G1" in args.rules:
            put_csv(args.output / "gallery_choices.csv", gallery_choices(cells, args.banks, args.rules))
        print(f"Scored {len(results)} query-runs; results in {args.output}")
    else:
        if args.policy == "economy" and args.timing is None:
            parser.error("--policy economy requires measured --timing")
        times = {}
        if args.timing is not None:
            with args.timing.open(newline="", encoding="utf-8") as f:
                times = {r["bank"]: float(r["seconds"]) for r in csv.DictReader(f)}
        with args.scores.open(newline="", encoding="utf-8") as f:
            all_rows = list(csv.DictReader(f))
        native = [r for r in all_rows if r["source"] == r["target"] == args.source]
        if args.timing is not None and any(r["bank"] not in times or times[r["bank"]] <= 0 for r in native):
            parser.error("--timing requires a positive duration for every source bank")
        cells = [Cell(r["bank"], r["mode"], float(r["AP"]), times.get(r["bank"], 0.)) for r in native]
        choice, history = replay(cells, first=args.first, policy=args.policy)
        exhaustive = select(cells, args.policy)
        frozen = [{k: r[k] for k in ("target", *METRICS)} for r in all_rows
                  if r["source"] == args.source and (r["bank"], r["mode"]) == choice.key]
        print(json.dumps(dict(chosen=choice.key, exhaustive=exhaustive.key, visited=history[-1]["visited"],
                              history=history, frozen=frozen), indent=2))


if __name__ == "__main__":
    main()
