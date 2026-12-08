[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Tests](https://github.com/le-schwa/smalti/actions/workflows/tests.yml/badge.svg)](https://github.com/le-schwa/smalti/actions/workflows/tests.yml)
[![Docs](https://readthedocs.org/projects/smalti/badge/?version=latest)](https://smalti.readthedocs.io)
<!-- TODO: enable when smalti is on PyPI:
[![PyPI](https://img.shields.io/pypi/v/smalti.svg)](https://pypi.org/project/smalti/)
-->

# smalti – Spatial Marked point processes with Analysis, Latent Trends and Interactions

smalti is a Python package for fitting generative marked spatial point process
models, with a latent trend and pairwise interaction functions $\varphi_{ij}(r)$, to
spatial omics data. It works with pandas DataFrames at its core, with optional
AnnData adapters, and handles one or several modalities in one model, e.g. host
cells and microbial reads.

<p align="center">
  <img src="docs/_static/overview.png" width="100%" alt="The smalti pipeline: a first-order component learned from covariates (encoder, latent field, ground and mark net), a pairwise component on exact point locations (neighbourhood, interaction function, interaction score), combined into the conditional intensity, fitted by pseudolikelihood and used to predict types">
</p>

## Documentation

Installation, the model, tutorials and the API reference are on
[Read the Docs](https://smalti.readthedocs.io). Start with the
[host–microbe tutorial](https://smalti.readthedocs.io/en/latest/tutorials/host_microbe.html)
and the page on [interpreting results](https://smalti.readthedocs.io/en/latest/interpreting.html).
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

Host cells and microbial reads of one section, with host gene expression per cell. The
defaults of `Smalti` are the model of the ml4spatialbio workshop poster: a latent trend
on the gene input, interaction range 90 µm, a hard core for the cells, and private latent
dimensions for the microbes. Only the mark net differs: tanh instead of the poster's SIREN.

```python
import smalti
from smalti import Smalti
from smalti.model import quadrature
from smalti.pp import expression_field

# pattern: PointPattern of blocks "cell" and "microbe"; domain: Domain with "tissue" and
# "lumen"; split: Split into fit / val / test; adata: host counts per cell (AnnData)
support = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
quad = quadrature(domain, split.fit, support)
cov = expression_field(adata, quad, domain, split.fit,
                       region_sd={"tissue": 150.0, "lumen": 800.0})

fits = [Smalti(pattern, domain, support, covariates=cov, split=split, seed=s)
        for s in range(5)]
for sm in fits:
    sm.fit()

# size-relative strength over 1-2 contact diameters, over the refits; radii: radius in µm
# per type, e.g. {("cell", "B cells"): 4.1, ..., "microbe": 2.0}
table = smalti.compare.interaction_strength(fits, window=(1, 2), sizes=radii)
smalti.pl.interaction_heatmap(table)  # needs the [plot] extra
sim, _ = fits[0].simulate()           # the model is generative
```

The [host–microbe tutorial](https://smalti.readthedocs.io/en/latest/tutorials/host_microbe.html)
runs this workflow end to end on example data; a first fit on toy data is in the
[basics tutorial](https://smalti.readthedocs.io/en/latest/tutorials/basics.html).

## Contributing

Issues and pull requests are welcome on
[GitHub](https://github.com/le-schwa/smalti); see the
[contributing guide](https://smalti.readthedocs.io/en/latest/contributing.html).

## Citation

If you use smalti, please cite (also in [CITATION.cff](CITATION.cff)):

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
