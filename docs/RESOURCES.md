# Data, Software, and Acknowledgements

We thank the dataset creators, researchers who developed the descriptor and encoding baselines, and maintainers of the open-source tools below.

## Data used for the reported retrieval evaluation

| Dataset | Provider and citation | Use |
| --- | --- | --- |
| FAUST-Reg | [MPI FAUST download](https://faust-leaderboard.is.tuebingen.mpg.de/), [Bogo et al.](https://doi.org/10.1109/CVPR.2014.491) | 100 registered training meshes; retrieve by subject identity. |
| TOSCA high-resolution | [Dataset project](http://tosca.cs.technion.ac.il/book/resources_data.html), [author's resource page](https://people.lu.usi.ch/bronstem/publications_book.html), [Bronstein et al.](https://doi.org/10.1007/978-0-387-73301-2) | 80 meshes; retrieve by the nine category labels in the fixed manifest. |

The [reproduction guide](REPRODUCE.md) describes the exact inputs and the mesh conversion. Original meshes are not redistributed. Obtain them under their providers' terms. The Apache-2.0 software license does not grant any rights to these datasets, paper figures, fitted models, or feature caches.

## Software

- Runtime dependencies: [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [scikit-learn](https://scikit-learn.org/stable/), [threadpoolctl](https://github.com/joblib/threadpoolctl), and [Trimesh](https://trimesh.org/). They are installed separately and retain their upstream licenses and citation guidance.
- [Matplotlib](https://matplotlib.org/) and [scikit-image](https://scikit-image.org/) supported analysis or figure preparation; they are not required by the compact retrieval runner.
- The implemented baselines follow the descriptions of [HKS](https://doi.org/10.1111/j.1467-8659.2009.01515.x), [WKS](https://doi.org/10.1109/ICCVW.2011.6130444), and [VLAD](https://doi.org/10.1109/CVPR.2010.5540039). The [spectral descriptor comparison](https://github.com/ChunyuanLI/spectral_descriptors) and [reciprocal image reranking](https://github.com/zhunzhong07/person-re-ranking) are related research references, not imported implementations. The one-edge mutual gallery control is not a reimplementation of k-reciprocal encoding.

## Exploratory resources

[Kids](https://cvg.cit.tum.de/data/datasets/kids) and [SHREC20B](https://orca.cardiff.ac.uk/id/eprint/134584/) were used in earlier explorations, not as evaluation data in the revised preprint. The [SHREC track list](https://www.projects.science.uu.nl/shrec/tracks%20overview.html) identifies the non-isometric correspondence benchmark under 2020. [potpourri3d](https://github.com/nmwsharp/potpourri3d) and [pyFM](https://github.com/RobinMagnet/pyFM) supported exploratory geometry and correspondence work. Neither is a dependency of this runner or used to generate its reported retrieval comparisons.

The repository is not a redistributor of these datasets or software. See [LICENSE](../LICENSE) for the project code and [NOTICE](../NOTICE) for acknowledgements.
