"""smalti.

`Smalti`, the wrapper for the standard analysis, `pl`, the plots, `compare`,
the comparison of interaction curves, `evaluate`, the checks of a fitted model
against the data, and `tl`, the trend and the latent field of a fit, are
imported on first access (PEP 562), so ``import smalti`` loads neither torch
nor matplotlib.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from smalti import io, model, pp
from smalti.data import Domain, PointPattern

if TYPE_CHECKING:
    from smalti import compare, evaluate, pl, tl
    from smalti._smalti import Smalti

_LAZY = {"Smalti": "smalti._smalti"}
_LAZY_MODULES = ("compare", "evaluate", "pl", "tl")

__all__ = [
    "Domain",
    "PointPattern",
    "Smalti",
    "compare",
    "evaluate",
    "io",
    "model",
    "pl",
    "pp",
    "tl",
]


def __getattr__(name: str):
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value  # later accesses skip __getattr__
        return value
    if name in _LAZY_MODULES:
        return importlib.import_module(f"{__name__}.{name}")  # sets the attribute
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
