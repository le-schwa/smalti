"""Pre-processing of point patterns.

The covariate channels (`Covariates`, `expression_pcs`, `signed_distance`
and, for diagnostics only, `log_density` from `smalti.pp.covariates`) are
imported on first access (PEP 562), so ``import smalti`` does not load them.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from smalti.pp.check import check_alignment, support_mask
from smalti.pp.split import Split, thin
from smalti.pp.subsample import subsample

if TYPE_CHECKING:
    from smalti.pp.covariates import Covariates, expression_pcs, log_density, signed_distance

_LAZY = {
    "Covariates": "smalti.pp.covariates",
    "expression_pcs": "smalti.pp.covariates",
    "log_density": "smalti.pp.covariates",
    "signed_distance": "smalti.pp.covariates",
}

__all__ = [
    "Covariates",
    "Split",
    "check_alignment",
    "expression_pcs",
    "log_density",
    "signed_distance",
    "subsample",
    "support_mask",
    "thin",
]


def __getattr__(name: str):
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value  # later accesses skip __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
