[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
<!-- TODO: add a tests badge once a GitHub Actions workflow exists in .github/workflows/ -->
<!-- TODO: enable when the docs are live:
[![Docs](https://readthedocs.org/projects/smalti/badge/?version=latest)](https://smalti.readthedocs.io)
-->
<!-- TODO: enable when smalti is on PyPI:
[![PyPI](https://img.shields.io/pypi/v/smalti.svg)](https://pypi.org/project/smalti/)
-->

# smalti – Spatial Marked point processes with Associations, Latent Trends and Interactions

smalti is a Python package for fitting generative marked spatial point process
models, with a latent trend and pairwise interaction functions $\phi_{ij}(r)$, to
spatial omics data. It works with pandas DataFrames at its core, with optional
AnnData adapters, and handles one or several modalities in one model, e.g. host
cells and microbial reads.

<p align="center">
  <img src="docs/_static/overview.png" width="800" alt="smalti overview">
</p>
<!-- TODO: add the overview figure docs/_static/overview.png -->

## Documentation

Installation, tutorials and the API reference will be on
[Read the Docs](https://smalti.readthedocs.io). <!-- TODO: the docs are not live yet -->
The example data (Ntekas et al.) and how to download them: [data/README.md](data/README.md).

## Installation

smalti needs Python 3.11 or newer. Install it from GitHub with uv or pip:

```bash
uv add git+https://github.com/le-schwa/smalti.git
```

```bash
pip install git+https://github.com/le-schwa/smalti.git
```

Optional extras: `plot` (matplotlib), `anndata`, `spatialdata`, `expression`
(scanpy) and `latent` (umap-learn, scikit-learn), e.g.
`pip install "smalti[plot,anndata] @ git+https://github.com/le-schwa/smalti.git"`.

### Development install

```bash
git clone https://github.com/le-schwa/smalti.git
cd smalti
uv sync --all-extras             # the package, all extras and the dev group (pytest, ruff)
uv run pytest -m "not slow"      # fast tests; drop -m to run the slow ones too
uv run ruff check .
```

## Key capabilities

- **Represent** points of several modalities and their observation window with
  `PointPattern` (from a DataFrame or, with `smalti.io`, from AnnData and
  SpatialData) and `Domain` (a raster of compartments such as tissue and lumen).
- **Split** a pattern into fit, validation and test parts by independent thinning
  (`smalti.pp.thin`), the cross-validation of point processes, and reduce
  oversampled modalities with `smalti.pp.subsample`.
- **Fit** a marked Gibbs model with a first-order trend (per compartment or a latent
  field learned from covariates) and pairwise interaction curves by
  pseudolikelihood with PyTorch (`Smalti`).
- **Edit and simulate** a fitted model: fix interaction curves at chosen distances
  with pins (`Smalti.pin`), and draw patterns from it by birth-death MCMC
  (`Smalti.simulate`) for envelope tests (`smalti.evaluate`).
- **Compare and plot** the interaction curves of several fits or conditions
  (`smalti.compare`, `smalti.pl`).

## Quick start

```python
import numpy as np
import pandas as pd
import smalti
from smalti import Domain, PointPattern, Smalti

rng = np.random.default_rng(0)  # toy data: 2,000 cells of 3 types in 500 x 500 µm
df = pd.DataFrame({"x": rng.uniform(0, 500, 2000), "y": rng.uniform(0, 500, 2000),
                   "cell_type": rng.choice(["T cell", "B cell", "Macrophage"], 2000)})

pattern = PointPattern.from_dataframe(df, x="x", y="y", mark="cell_type", default_block="cell")
domain = Domain.rectangle(500, 500, px_um=5)  # one compartment, "window"
split = smalti.pp.thin(pattern, {"fit": 0.5, "val": 0.2, "test": 0.3}, seed=0)

sm = Smalti(pattern, domain, support={"cell": "window"}, split=split)
sm.fit()
sm.pnll()  # PNLL per point on the fit, val and test parts
sm.pl.interaction([("T cell", "B cell"), ("Macrophage", "Macrophage")])  # needs [plot]
```

## Contributing

Issues and pull requests are welcome on
[GitHub](https://github.com/le-schwa/smalti).

## Citation

If you use smalti, please cite:

```bibtex
@inproceedings{schwarzmeier2026smalti,
  author    = {Schwarzmeier, Leander and M{\"u}ller, Christian L.},
  title     = {A Generative Latent Neural Spatial Point Process Model for
               Host--Microbe Spatial Transcriptomics Data},
  booktitle = {NeurIPS 2026 Workshop on Machine Learning for Spatially Resolved
               High-dimensional Biology (ml4spatialbio)},
  year      = {2026}
}
```

## Acknowledgements

smalti is developed in the group of Christian L. Müller (Helmholtz Munich / LMU
Munich).
