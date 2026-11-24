"""Geyer-type saturation: an upper bound on the interaction sum S.

The interaction ``S(u, c) = sum_{k, t} theta[k, c, t] * N[u, k, t]`` is an
unbounded sum over neighbours. If any part of ``phi`` is attractive, ``S``
grows with the number of nearby points and the Gibbs density need not be
integrable. Bounding ``S`` from above gives

    lambda*(u, c) <= lambda_c(u) * exp(bound)

for every configuration (local stability), the standard sufficient condition
for the density to exist and for a birth-death sampler to simulate it.

The bound acts on the finished sum ``S`` (target "sum"), not on ``theta`` or
on the neighbour sums ``N``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

MODES = ("soft", "hard")


def saturate(s: Tensor, bound: float, mode: str = "soft") -> Tensor:
    """Bound ``s`` from above; entries ``s <= 0`` are returned unchanged.

    Parameters
    ----------
    s : Tensor
        Interaction sums, any shape.
    bound : float
        Upper bound, finite and > 0.
    mode : {"soft", "hard"}
        ``"soft"``: ``bound * s / (bound + s)`` for ``s > 0``, with unit slope
        at 0 and tending to ``bound``. ``"hard"``: ``min(s, bound)``.

    Returns
    -------
    Tensor
        Same shape and dtype as ``s``.

    Raises
    ------
    ValueError
        If ``bound`` is not finite and > 0, or ``mode`` is unknown.

    Notes
    -----
    Only the upper tail is bounded. ``S -> -inf`` is integrable (it is a hard
    core); a symmetric cap such as ``bound * tanh(S / bound)`` would also cap
    repulsion at ``-bound`` and destroy it, and with it the hard core.

    The soft form is rational rather than ``tanh``: its derivative
    ``(bound / (bound + s))**2`` decays quadratically, while that of
    ``tanh`` decays exponentially and underflows a few multiples of ``bound``
    above it, where it would act as a hard clamp. A location driven far past
    the bound can still be pulled back.

    ``bound`` is fixed, not learned: the pseudolikelihood is monotone in it
    (relaxing the bound can only improve the fit), so an optimiser would drive
    it to infinity and recover the unbounded model.
    """
    bound = _check_bound(bound)
    if mode == "hard":
        return torch.clamp(s, max=bound)
    if mode == "soft":
        # `where` evaluates both branches: computing the positive one on a clamped
        # copy keeps `bound + s == 0` at s == -bound out of value and gradient
        pos = s.clamp_min(0.0)
        return torch.where(s > 0, bound * pos / (bound + pos), s)
    raise ValueError(f"unknown saturation mode {mode!r}, expected one of {list(MODES)}")


@dataclass(frozen=True, eq=False)
class Saturation:
    """A fixed upper bound on the interaction sum ``S``.

    Parameters
    ----------
    bound : float
        Upper bound on ``S``, finite and > 0; ``lambda*(u, c) <=
        lambda_c(u) * exp(bound)``.
    mode : {"soft", "hard"}
        Shape of the bound, see `saturate`.

    Raises
    ------
    ValueError
        If ``bound`` is not finite and > 0, or ``mode`` is unknown.

    See Also
    --------
    saturate : the function applied by ``__call__``, with the reasoning behind
        bounding only the upper tail, the rational soft form and a fixed bound.

    Notes
    -----
    The bound makes the model locally stable, which simulation needs. Once a
    location is deep in the bound its gradient is nearly flat, so ``phi`` may
    grow without changing the fit; check with
    `smalti.model.saturation_report` how often the bound binds before reading
    magnitudes off ``phi``.
    """

    bound: float = 3.0
    mode: str = "soft"

    def __post_init__(self) -> None:
        object.__setattr__(self, "bound", _check_bound(self.bound))
        if self.mode not in MODES:
            raise ValueError(
                f"unknown saturation mode {self.mode!r}, expected one of {list(MODES)}"
            )

    def __call__(self, s: Tensor) -> Tensor:
        """``saturate(s, self.bound, self.mode)``."""
        return saturate(s, self.bound, self.mode)

    def __repr__(self) -> str:
        return f"Saturation({self.mode}, bound {self.bound:g})"


def _check_bound(bound: float) -> float:
    value = float(bound)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"bound must be finite and > 0, got {bound!r}")
    return value
