# Installation

smalti needs Python 3.11 or newer. Install it from GitHub with uv or pip:

```bash
uv add git+https://github.com/le-schwa/smalti.git
```

```bash
pip install git+https://github.com/le-schwa/smalti.git
```

<!-- TODO: add `pip install smalti` once smalti is on PyPI -->

## Optional extras

| Extra | Installs | Needed for |
|---|---|---|
| `plot` | matplotlib | {mod}`smalti.pl` |
| `anndata` | anndata | {func}`smalti.io.from_anndata` |
| `spatialdata` | spatialdata | {func}`smalti.io.points_from_spatialdata`, {func}`smalti.io.domain_from_spatialdata` |
| `expression` | scanpy | {func}`smalti.pp.expression_pcs` |
| `latent` | umap-learn, scikit-learn | {func}`smalti.tl.latent_umap`, {func}`smalti.tl.latent_clusters` |
| `docs` | Sphinx and extensions | building this documentation |

For example:

```bash
pip install "smalti[plot,anndata] @ git+https://github.com/le-schwa/smalti.git"
```

## Development install

```bash
git clone https://github.com/le-schwa/smalti.git
cd smalti
uv sync --all-extras             # the package, all extras and the dev group (pytest, ruff)
uv run pytest -m "not slow"      # fast tests; drop -m to run the slow ones too
uv run ruff check .
```

See {doc}`contributing` for building the documentation.
