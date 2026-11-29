"""smalti.

`Smalti`, the wrapper for the standard analysis, is imported on first access
(PEP 562), so ``import smalti`` does not load torch.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from smalti import io, model, pp
from smalti.data import Domain, PointPattern

if TYPE_CHECKING:
    from smalti._smalti import Smalti

_LAZY = {"Smalti": "smalti._smalti"}

__all__ = ["Domain", "PointPattern", "Smalti", "io", "model", "pp"]


def __getattr__(name: str):
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value  # later accesses skip __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
