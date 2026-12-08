"""Sphinx configuration of the smalti documentation."""

from __future__ import annotations

import sys
import tomllib
import warnings
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))  # builds also without an installed package

# sphinx-autodoc-typehints still calls a Sphinx API that Sphinx 10 removes.
warnings.filterwarnings("ignore", message=".*_RstSnippetParser.set_application.*")

# -- Project information (from pyproject.toml) ------------------------------

with open(ROOT / "pyproject.toml", "rb") as f:
    _meta = tomllib.load(f)["project"]

project = _meta["name"]
author = ", ".join(a["name"] for a in _meta["authors"])
copyright = f"{datetime.now():%Y}, {author}"
release = _meta["version"]
version = ".".join(release.split(".")[:2])

repository_url = "https://github.com/le-schwa/smalti"

# -- General configuration --------------------------------------------------

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx_autodoc_typehints",  # after napoleon
    "sphinx_copybutton",
    "sphinx_design",
    "sphinxcontrib.bibtex",
]

templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "**.ipynb_checkpoints",
    "**/* [0-9].*",  # conflict copies such as "api 2.md" made by iCloud sync
    "* [0-9].*",
    "dev/**",  # internal working documents (docs/dev/), not part of the site
]
source_suffix = {".rst": "restructuredtext", ".md": "myst-nb", ".ipynb": "myst-nb"}
master_doc = "index"
default_role = "py:obj"  # `Smalti` in docstrings links to the object

# -- Autodoc / autosummary --------------------------------------------------

autosummary_generate = True
autosummary_imported_members = True
autodoc_member_order = "groupwise"
autodoc_typehints = "description"
autoclass_content = "class"
autodoc_default_options = {"show-inheritance": False}  # members: see the class template

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = True
napoleon_use_param = True

typehints_defaults = "braces"
always_document_param_types = False

# -- MyST / notebooks -------------------------------------------------------

myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath", "deflist", "html_image"]
myst_heading_anchors = 3
nb_execution_mode = "off"  # notebooks are committed pre-run

# -- Bibliography -----------------------------------------------------------

bibtex_bibfiles = ["references.bib"]
bibtex_reference_style = "author_year"

# -- Intersphinx ------------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "anndata": ("https://anndata.readthedocs.io/en/stable/", None),
}

# -- HTML output ------------------------------------------------------------

html_theme = "sphinx_book_theme"  # the layout of the squidpy docs, without its branding
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_title = "smalti"
html_theme_options = {
    "repository_url": repository_url,
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_download_button": True,
    "use_fullscreen_button": True,
    "logo": {"text": "smalti"},
    "home_page_in_toc": False,
    "show_toc_level": 2,
    "show_navbar_depth": 1,
}

# -- Hooks ------------------------------------------------------------------

# Constants re-exported at the top level carry their ``#:`` comments in the
# module that defines them; without this hook autodoc shows the docstring of
# their type (e.g. that of ``dict``).
_REEXPORTED = {
    "smalti.LATENT_DEFAULTS": "smalti._smalti",
    "smalti.LATENT_NB68": "smalti._smalti",
}


def _reexported_attr_docs(app, what, name, obj, options, lines):
    if name not in _REEXPORTED:
        return
    from sphinx.pycode import ModuleAnalyzer

    docs = ModuleAnalyzer.for_module(_REEXPORTED[name]).find_attr_docs()
    found = docs.get(("", name.rsplit(".", 1)[1]))
    if found:
        lines[:] = list(found)


def setup(app):
    app.connect("autodoc-process-docstring", _reexported_attr_docs)
