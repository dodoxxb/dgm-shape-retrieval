# Reproduce the Core Experiments

Run commands from the repository root after installing `requirements.txt`.
See [data and credits](RESOURCES.md) for data providers, citation links, and license boundaries.

## Data

- Use the 100 registered training meshes from [MPI FAUST](https://faust-leaderboard.is.tuebingen.mpg.de/). Obtain them from the publisher under its data terms, not from this repository. Use `tr_reg_*`, not raw scans or the official test challenge.
- Use the 80 high-resolution TOSCA meshes listed in `splits/tosca.csv` ([TOSCA project resources](http://tosca.cs.technion.ac.il/book/resources_data.html); [dataset associated with the authors' book](https://people.lu.usi.ch/bronstem/publications_book.html)). Do not substitute altered versions from a different SHREC track.
- Names, vertex and face order matter for seeded extraction. Do not remesh, simplify, or reorder. `data/faust_reg/<shape_id>.off` and `data/tosca/<shape_id>.off` are read with triangle order preserved. The runner centers and scales each shape to unit surface area. If meshes already use OFF, skip conversion.

```bash
python -m tools.prepare_meshes faust_reg /path/to/registrations --output data
python -m tools.prepare_meshes tosca /path/to/toscahires-asci --output data
```

The conversion commands read original PLY (FAUST) or paired headerless VERT/TRI with 1-based faces (TOSCA), respectively. The supplied splits have 50/50 and 41/39 source auxiliary/evaluation shapes. These are study splits, not the datasets' official matching protocols.

## Clean Decision Grid

```bash
python -m dgm extract --data data --features features --workers 4 \
  --banks HKS16 HKS32 HKS48 HKS96 WKS16 WKS32 WKS48 WKS96 Moments96 Moments2 Self96 Self4
python -m dgm audit --features features --output runs/grid --rules direct G1 \
  --banks HKS16 HKS32 HKS48 HKS96 WKS16 WKS32 WKS48 WKS96 Moments96 Self96 HW48
python -m dgm replay --scores runs/grid/all_cells.csv --source tosca --first index
python -m dgm replay --scores runs/grid/all_cells.csv --source tosca --first feature
```

`HW48` encodes HKS48 and WKS48 independently, concatenates the two unit codes and renormalizes. It shares the per-mesh spectral basis. `--policy economy` requires `--timing` with a `bank,seconds` CSV of measured **source** prepared-gallery query costs. The built-in cost-free example is the quality policy; replay counts unique evaluated cells, not runtime.

## Readouts and Gallery

```bash
python -m dgm audit --features features --output runs/readout --rules direct \
  --banks Moments2 Self96
python -m dgm audit --features features --output runs/wks-base --rules direct G1 --banks WKS48
python -m dgm audit --features features --output runs/wks-smooth --rules direct G1 \
  --banks WKS48 --readout smooth
python -m dgm audit --features features --output runs/gallery --banks HKS48 WKS48 Self96
python -m tools.benchmark_gallery --sizes 128 512 1024
```

`Moments2` and `Self96` share twice-diffused fields. The first compares seed-conditioned relation summaries; the second estimates diagonal responses. For the scale-metric grid, rerun each candidate (`identity`, `contrast`, `smooth`, `rotation`, `log`) for HKS48, WKS48, or Self4, with unique outputs. For Self96 compare against the default seven-channel baseline separately; contrast or smoothing should apply to its four ordered scale values (`Self4`), not to the appended bands.

`AP` in `all_cells.csv` is mAP. The target `tosca,faust_reg,WKS48,G1` row tests the TOSCA fit on FAUST-Reg. Native cells (`source == target`) are development, not independent generalization. Keep `--seeds 13 14 15` for reported averages. Use fresh output directories. `--batched` changes sparse back-substitution batching for extraction, not the descriptor definition. Minor differences across libraries, mesh copies or ARPACK builds are possible; judge results with the documented metric precision rather than bitwise spectral equality.

[Supplementary protocols](SUPPLEMENTARY_PROTOCOL.md) records the setup of the scalar, capacity, fusion and perturbation experiments and distinguishes rerunnable repository commands from the original research workflows. The code-only package does not reproduce every appendix figure or whole-pipeline timing sweep. It does not include fitted arrays or generated scores.
