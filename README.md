# Rethinking Descriptor Evaluation in 3D Shape Retrieval

[Preprint record](https://arxiv.org/abs/2605.29004) | [中文](README.zh-CN.md) | [Reproduce](docs/REPRODUCE.md) | [Protocol](docs/PROTOCOL.md)

Shape retrieval scores depend on the local descriptor, the fitted encoder, and the rule used to build the gallery. This CPU benchmark changes one part at a time and checks source-selected configurations on the other collection with no refit.

- **Features:** Heat Kernel Signature (HKS), Wave Kernel Signature (WKS), Diffused Geodesic Moments, and the two-step Self96 readout. Self96 is a controlled alternative, not a universal winner.
- **Evaluation:** Source-auxiliary VLAD/PCA, Direct and G1 ranking, gallery-only controls, and source-only configuration replay. Exact cached leave-one-out ranking is checked against a brute-force implementation.
- **Scope:** FAUST-Reg identity retrieval and TOSCA category retrieval. The compact runner reproduces the clean decision grid, main readout comparison, and gallery controls, not every historical capacity, fusion, timing, or noise ablation in the preprint.

## Quick Start

Tested on Linux with Python 3.13 and the pinned numerical stack. No GPU or datasets are needed for the tests.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m tools.benchmark_gallery --sizes 128 512 --repeats 3
```

Place your own legally obtained meshes as described in [Reproduce](docs/REPRODUCE.md). For the compact gallery audit:

```bash
python -m dgm extract --data data --features features --workers 4
python -m dgm audit --features features --output runs/gallery
```

The audit writes `per_query.csv`, `all_cells.csv`, and `gallery_choices.csv`. Check the frozen rows rather than choosing a rule after inspecting the target. On the two fixed splits the HKS48 mutual variant selected on FAUST-Reg goes from 0.7931 (G1) to 0.7851 on TOSCA. The other five source/feature selections retain G1. The synthetic speed measurement is for the whole leave-one-out gallery audit, not mesh extraction or online single-query speed.

## Repository Layout

| Path | Contents |
| --- | --- |
| `dgm/` | Descriptors, source-only encoding, ranking and decision replay |
| `tools/` | Dataset conversion for local originals and index benchmark |
| `splits/` | Shape IDs, relevance labels, and fixed auxiliary/test roles |
| `tests/` | Geometry, leakage, exact ranking, and end-to-end regressions |
| `docs/` | Reproduction commands, interpretation, and scope |

Citation metadata is in [`CITATION.cff`](CITATION.cff). No meshes, feature caches, fitted models or presenter materials are distributed. Software license status: [`LICENSE_PENDING.txt`](LICENSE_PENDING.txt).
