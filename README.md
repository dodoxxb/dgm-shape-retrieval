# Rethinking Descriptor Evaluation in 3D Shape Retrieval

Zhicheng Du<sup>1</sup> · Changyue Liu<sup>2</sup> · Wenji Xi<sup>3</sup> · Zhaotian Xie<sup>1</sup> · Zhuo Deng<sup>1</sup> · Ziheng Zhang<sup>1</sup> · Yang Liu<sup>1</sup> · Lan Ma<sup>1,†</sup>

<sup>1</sup> Tsinghua Shenzhen International Graduate School, Tsinghua University · <sup>2</sup> Guangzhou International Economics College · <sup>3</sup> The University of Sheffield · <sup>†</sup> Corresponding author

[arXiv record](https://arxiv.org/abs/2605.29004) · [中文](README.zh-CN.md) · [Reproduction](docs/REPRODUCE.md) · [Protocol](docs/PROTOCOL.md) · [Data and credits](docs/RESOURCES.md)

**A descriptor ranking can reverse without changing the descriptor.** This CPU benchmark separates the local descriptor, the fitted encoder, and the gallery rule. It then tests whether a configuration chosen on one collection transfers to another without refitting.

<p align="center">
  <img src="docs/figures/tosca_gallery_reversal.png" width="600" alt="On TOSCA, WKS96 leads Self96 under Direct ranking, but Self96 leads under G1.">
</p>

*Figure 1 of the preprint. On the same TOSCA development queries, G1 changes only the gallery codes: each is blended with its closest other gallery code. The narrow axis makes the small crossover visible; it is not a significance claim.*

## Findings

| Question | Matched result | Boundary |
| --- | --- | --- |
| Does a source choice transfer? | Two settings less than 0.001 mAP apart on TOSCA differ by 0.0665 on FAUST-Reg. | The shift changes both the collection and the relevance criterion. |
| Can the same fields support a better descriptor? | Replacing DGM's cross-seed moments with Self96's approximate self-responses raises FAUST-Reg mAP from 0.402 to 0.769. | The two-step fields are fixed; the method-specific encoders follow the same fitting recipe. |
| Can the audit guide an improvement to WKS? | Source-selected WKS48 smoothing raises frozen FAUST-Reg mAP from 0.624 to 0.698 under the same G1 rule. | Other readouts or gallery variants do not reliably improve transfer. |
| Can leave-one-out evaluation cost less? | The two-neighbor cache gives identical rankings in 6,408 real query-rule comparisons. At 1,024 synthetic codes, a complete G1 audit takes 0.56 s versus 18.62 s for rebuilding. | The timed stage starts from fixed codes; it is not an online query or mesh extraction speedup. |

The study uses FAUST-Reg for identity retrieval and TOSCA for category retrieval. Neither collection is an independent confirmation of a universally better descriptor. HKS (Heat Kernel Signature), WKS (Wave Kernel Signature) and DGM (Diffused Geodesic Moments) use no supervised descriptor training; VLAD and PCA are fitted on source auxiliary shapes.

## Getting Started

Tested on Linux with Python 3.13. These checks need neither dataset meshes nor a GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Obtain the original meshes under the providers' terms and follow the [data layout](docs/REPRODUCE.md#data). To run the four-rule gallery comparison:

```bash
python -m dgm extract --data data --features features --workers 4
python -m dgm audit --features features --output runs/gallery
```

Read `gallery_choices.csv` for the source-selected target rows and `all_cells.csv` for the full grid. `per_query.csv` retains per-query metrics. The [reproduction guide](docs/REPRODUCE.md) also covers the full decision grid, matched DGM readouts, WKS smoothing, and the synthetic index benchmark.

## Repository Contents

| Path | Contents |
| --- | --- |
| [`dgm/`](dgm/) | Descriptors, source-only VLAD/PCA, gallery ranking, and decision replay |
| [`tools/`](tools/) | Dataset conversion and exact leave-one-out timing benchmark |
| [`splits/`](splits/) | Fixed shape IDs, relevance labels, and fitting/evaluation assignments |
| [`tests/`](tests/) | Geometry, source isolation, gallery equivalence, and end-to-end checks |
| [`docs/`](docs/) | Reproduction, protocol, resource credits, and [supplementary experiments](docs/SUPPLEMENTARY_PROTOCOL.md) |

This compact runner covers the core clean retrieval and scale-readout experiments. It does not include every capacity, fusion, or noise sweep in the preprint. Meshes, feature caches, fitted models, and presentation materials are not distributed.

## Citation

This repository accompanies the revised preprint. Cite v2 once it appears in the [arXiv version history](https://arxiv.org/abs/2605.29004) and identify the code revision used. The same preferred citation is in [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{du2026rethinking,
  title         = {Rethinking Descriptor Evaluation in {3D} Shape Retrieval},
  author        = {Du, Zhicheng and Liu, Changyue and Xi, Wenji and Xie, Zhaotian
                   and Deng, Zhuo and Zhang, Ziheng and Liu, Yang and Ma, Lan},
  year          = {2026},
  eprint        = {2605.29004v2},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2605.29004},
  url           = {https://arxiv.org/abs/2605.29004v2}
}
```

## Acknowledgements and License

We thank the FAUST and TOSCA authors and the maintainers of the scientific Python and geometry tools used in this work. [Data and credits](docs/RESOURCES.md) lists source links and distinguishes evaluation inputs from exploratory resources. The original project code uses [Apache-2.0](LICENSE); the preprint, third-party software, and datasets are not covered by this code license. See [NOTICE](NOTICE).
