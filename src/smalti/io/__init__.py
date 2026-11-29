"""Readers for the scverse ecosystem: AnnData and SpatialData.

The adapters build the usual smalti objects, a `PointPattern`
(`from_anndata`, `points_from_spatialdata`) and a `Domain`
(`domain_from_spatialdata`); the model and the covariates do not change.
They are imported on first access (PEP 562), so ``import smalti`` loads
neither anndata nor spatialdata. Install the extras with
``pip install 'smalti[anndata]'`` or ``pip install 'smalti[spatialdata]'``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from smalti.io._anndata import from_anndata
    from smalti.io._spatialdata import domain_from_spatialdata, points_from_spatialdata

_LAZY = {
    "from_anndata": "smalti.io._anndata",
    "points_from_spatialdata": "smalti.io._spatialdata",
    "domain_from_spatialdata": "smalti.io._spatialdata",
}

__all__ = ["domain_from_spatialdata", "from_anndata", "points_from_spatialdata"]


def __getattr__(name: str):
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value  # later accesses skip __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
