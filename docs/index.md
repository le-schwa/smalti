[![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/le-schwa/smalti/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://github.com/le-schwa/smalti/blob/main/pyproject.toml)
[![Docs](https://readthedocs.org/projects/smalti/badge/?version=latest)](https://smalti.readthedocs.io)

# smalti – Spatial Marked point processes with Analysis, Latent Trends and Interactions

**smalti** is a Python package for fitting generative marked spatial point process
models, with a latent trend and pairwise interaction functions $\varphi_{ij}(r)$, to
spatial omics data. It works with pandas DataFrames at its core, with optional
AnnData adapters, and handles one or several modalities in one model, e.g. host
cells and microbial reads.

```{image} _static/overview.png
:alt: The smalti pipeline: first-order component, pairwise component, conditional intensity, fit and prediction
:width: 100%
:align: center
```

## Manuscript

Please see our workshop paper {cite:p}`schwarzmeier2026smalti` to learn more; the
BibTeX entry is under {doc}`references`.

## smalti's key applications

- **Represent** points of several modalities and their observation window with
  {class}`~smalti.PointPattern` (from a DataFrame or, with {mod}`smalti.io`, from
  AnnData and SpatialData) and {class}`~smalti.Domain` (a raster of compartments
  such as tissue and lumen).
- **Split** a pattern into fit, validation and test parts by independent thinning
  ({func}`smalti.pp.thin`), the cross-validation of point processes, and reduce
  oversampled modalities with {func}`smalti.pp.subsample`.
- **Fit** a marked Gibbs model with a first-order trend (per compartment or a latent
  field learned from covariates) and pairwise interaction curves by
  pseudolikelihood with PyTorch ({class}`~smalti.Smalti`).
- **Edit and simulate** a fitted model: fix interaction curves at chosen distances
  with pins ({meth}`Smalti.pin <smalti.Smalti.pin>`), and draw patterns from it by
  birth-death MCMC ({meth}`Smalti.simulate <smalti.Smalti.simulate>`) for envelope
  tests ({mod}`smalti.evaluate`).
- **Compare and plot** the interaction curves of several fits or conditions
  ({mod}`smalti.compare`, {mod}`smalti.pl`).

## Getting started with smalti

::::{grid} 1 2 2 2
:gutter: 2

:::{grid-item-card} Installation
:link: installation
:link-type: doc

How to install smalti and its optional extras.
:::

:::{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc

A first fit and the worked examples.
:::

:::{grid-item-card} API
:link: api/index
:link-type: doc

All public classes and functions.
:::

:::{grid-item-card} Example data
:link: data
:link-type: doc

The Ntekas et al. host–microbe data: source, download and preprocessing.
:::
::::

## Contributing to smalti

We are happy about any contributions! Issues and pull requests are welcome on
[GitHub](https://github.com/le-schwa/smalti); see the {doc}`contributing`.

```{toctree}
:caption: General
:hidden:
:maxdepth: 2

installation
api/index
data
changelog
references
contributing
```

```{toctree}
:caption: User guide
:hidden:
:maxdepth: 2

model
interpreting
migration
```

```{toctree}
:caption: Gallery
:hidden:
:maxdepth: 1

tutorials/index
```
