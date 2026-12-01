"""Checking a fitted model against the data.

`stats` (summary statistics G, K, L and g per pair of types), `envelopes`
(simulations of the model and global rank envelopes of a statistic) and
`marks` (how well the model predicts the type and the block of a point). The functions are
imported on first access (PEP 562), so ``import smalti`` loads none of them.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from smalti.evaluate.envelopes import envelope, rank_envelope_test, simulate_many
    from smalti.evaluate.marks import block_accuracy, mark_accuracy, mark_prediction
    from smalti.evaluate.stats import (
        default_r,
        k_function,
        l_function,
        nearest_neighbour_G,
        overlap_area,
        pair_correlation,
    )

_LAZY = {
    "default_r": "smalti.evaluate.stats",
    "k_function": "smalti.evaluate.stats",
    "l_function": "smalti.evaluate.stats",
    "nearest_neighbour_G": "smalti.evaluate.stats",
    "overlap_area": "smalti.evaluate.stats",
    "pair_correlation": "smalti.evaluate.stats",
    "envelope": "smalti.evaluate.envelopes",
    "rank_envelope_test": "smalti.evaluate.envelopes",
    "simulate_many": "smalti.evaluate.envelopes",
    "block_accuracy": "smalti.evaluate.marks",
    "mark_accuracy": "smalti.evaluate.marks",
    "mark_prediction": "smalti.evaluate.marks",
}

__all__ = [
    "block_accuracy",
    "default_r",
    "envelope",
    "k_function",
    "l_function",
    "mark_accuracy",
    "mark_prediction",
    "nearest_neighbour_G",
    "overlap_area",
    "pair_correlation",
    "rank_envelope_test",
    "simulate_many",
]


def __getattr__(name: str):
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value  # later accesses skip __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
