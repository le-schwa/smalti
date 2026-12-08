"""Pre-processing of point patterns.

The covariate channels (`Covariates`, `expression_field`, `expression_pcs`,
`signed_distance` and, for diagnostics only, `log_density`) are imported on
first access (PEP 562), so ``import smalti`` does not load them.
`expression_field` builds the gene input of the final latent field.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from smalti.pp.check import check_alignment, support_mask
from smalti.pp.split import Split, thin
from smalti.pp.subsample import subsample

if TYPE_CHECKING:
    from smalti.pp.covariates import Covariates, expression_pcs, log_density, signed_distance
    from smalti.pp.expression import ARTEFACT_PATTERNS, expression_field

_LAZY = {
    "ARTEFACT_PATTERNS": "smalti.pp.expression",
    "Covariates": "smalti.pp.covariates",
    "expression_field": "smalti.pp.expression",
    "expression_pcs": "smalti.pp.covariates",
    "log_density": "smalti.pp.covariates",
    "signed_distance": "smalti.pp.covariates",
}

__all__ = [
    "ARTEFACT_PATTERNS",
    "Covariates",
    "Split",
    "check_alignment",
    "expression_field",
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
