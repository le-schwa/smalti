"""Model building blocks: radial basis, neighbour sums, quadrature, intensity,
interaction, hard core, pseudolikelihood and fitting.

The torch-based names (`LinearInteraction`, `GibbsDesign`, `gibbs_design`,
`pseudo_nll`, `fit`) are imported on first access (PEP 562), so ``import smalti``
does not load torch.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from smalti.model.basis import NeighbourSums, RadialBasis, neighbour_sums
from smalti.model.hardcore import HardCore
from smalti.model.intensity import HomogeneousIntensity, Intensity
from smalti.model.quadrature import Quadrature, quadrature

if TYPE_CHECKING:
    from smalti.model.interaction import LinearInteraction
    from smalti.model.likelihood import GibbsDesign, gibbs_design, pseudo_nll
    from smalti.model.training import fit

_LAZY = {
    "LinearInteraction": "smalti.model.interaction",
    "GibbsDesign": "smalti.model.likelihood",
    "gibbs_design": "smalti.model.likelihood",
    "pseudo_nll": "smalti.model.likelihood",
    "fit": "smalti.model.training",
}

__all__ = [
    "GibbsDesign",
    "HardCore",
    "HomogeneousIntensity",
    "Intensity",
    "LinearInteraction",
    "NeighbourSums",
    "Quadrature",
    "RadialBasis",
    "fit",
    "gibbs_design",
    "neighbour_sums",
    "pseudo_nll",
    "quadrature",
]


def __getattr__(name: str):
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value  # later accesses skip __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
