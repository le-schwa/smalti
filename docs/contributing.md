# Contributing guide

Issues and pull requests are welcome on
[GitHub](https://github.com/le-schwa/smalti).

## Development setup

```bash
git clone https://github.com/le-schwa/smalti.git
cd smalti
uv sync --all-extras             # the package, all extras and the dev group (pytest, ruff)
uv run pytest -m "not slow"      # fast tests; drop -m to run the slow ones too
uv run ruff check .
```

## Documentation

The documentation is built with Sphinx and hosted on
[Read the Docs](https://smalti.readthedocs.io). To build it locally:

```bash
uv sync --extra docs
uv run sphinx-build -M html docs docs/_build
```

and open `docs/_build/html/index.html`. The API pages under `docs/generated/` are
created by autosummary on every build and are not tracked in git.

Docstrings use the NumPy style. Tutorial notebooks in `docs/tutorials/` are
committed with their outputs and are not executed during the build.
