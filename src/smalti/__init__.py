"""smalti.

`Smalti`, the wrapper for the standard analysis, `pl`, the plots, and
`compare`, the comparison of interaction curves, are imported on first access
(PEP 562), so ``import smalti`` loads neither torch nor matplotlib.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from smalti import io, model, pp
from smalti.data import Domain, PointPattern

if TYPE_CHECKING:
    from smalti import compare, pl
    from smalti._smalti import Smalti

_LAZY = {"Smalti": "smalti._smalti"}
_LAZY_MODULES = ("compare", "pl")

__all__ = ["Domain", "PointPattern", "Smalti", "compare", "io", "model", "pl", "pp"]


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
