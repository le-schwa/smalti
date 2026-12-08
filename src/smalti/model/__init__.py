"""Model building blocks: radial basis, neighbour sums, quadrature, intensity,
interaction, saturation, hard core, pseudolikelihood, fitting and simulation.

The torch-based names (`LinearInteraction`, `EmbeddingInteraction`, `FreeFormInteraction`,
`BasisInteraction`,
`PinnedInteraction`, `Saturation`, `saturate`,
`GibbsDesign`, `gibbs_design`, `pseudo_nll`, `saturation_report`, `fit`,
`birth_death`, `GroundMarkIntensity`, `GibbsModel`, `Term`, `Const`,
`Region`, `Latent`, `loss_terms`, `Ramp`) are imported on first access (PEP 562), so ``import smalti`` does
not load torch.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from smalti.model.basis import BinBasis, NeighbourSums, RadialBasis, neighbour_sums
from smalti.model.hardcore import HardCore, hard_core_mask
from smalti.model.intensity import HomogeneousIntensity, Intensity
from smalti.model.quadrature import Quadrature, quadrature

if TYPE_CHECKING:
    from smalti.model.ground_mark import Const, GibbsModel, GroundMarkIntensity, Region, Term
    from smalti.model.interaction import (
        BasisInteraction,
        EmbeddingInteraction,
        FreeFormInteraction,
        LinearInteraction,
        PinnedInteraction,
    )
    from smalti.model.latent import Latent
    from smalti.model.likelihood import (
        GibbsDesign,
        gibbs_design,
        loss_terms,
        pseudo_nll,
        saturation_report,
    )
    from smalti.model.saturation import Saturation, saturate
    from smalti.model.simulate import birth_death
    from smalti.model.training import Ramp, fit

_LAZY = {
    "Const": "smalti.model.ground_mark",
    "GibbsModel": "smalti.model.ground_mark",
    "GroundMarkIntensity": "smalti.model.ground_mark",
    "Region": "smalti.model.ground_mark",
    "Term": "smalti.model.ground_mark",
    "LinearInteraction": "smalti.model.interaction",
    "EmbeddingInteraction": "smalti.model.interaction",
    "BasisInteraction": "smalti.model.interaction",
    "PinnedInteraction": "smalti.model.interaction",
    "FreeFormInteraction": "smalti.model.interaction",
    "Latent": "smalti.model.latent",
    "loss_terms": "smalti.model.likelihood",
    "Ramp": "smalti.model.training",
    "GibbsDesign": "smalti.model.likelihood",
    "gibbs_design": "smalti.model.likelihood",
    "pseudo_nll": "smalti.model.likelihood",
    "saturation_report": "smalti.model.likelihood",
    "Saturation": "smalti.model.saturation",
    "saturate": "smalti.model.saturation",
    "fit": "smalti.model.training",
    "birth_death": "smalti.model.simulate",
}

__all__ = [
    "BasisInteraction",
    "BinBasis",
    "Const",
    "EmbeddingInteraction",
    "FreeFormInteraction",
    "GibbsDesign",
    "GibbsModel",
    "GroundMarkIntensity",
    "HardCore",
    "HomogeneousIntensity",
    "Intensity",
    "Latent",
    "LinearInteraction",
    "NeighbourSums",
    "PinnedInteraction",
    "Quadrature",
    "RadialBasis",
    "Ramp",
    "Region",
    "Saturation",
    "Term",
    "birth_death",
    "fit",
    "gibbs_design",
    "hard_core_mask",
    "loss_terms",
    "neighbour_sums",
    "pseudo_nll",
    "quadrature",
    "saturate",
    "saturation_report",
]


def __getattr__(name: str):
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value  # later accesses skip __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
