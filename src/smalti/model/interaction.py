"""Pairwise interaction linear in the neighbour sums.

The conditional intensity of a marked Gibbs process is factored as
``lambda*(u, c) = lambda_c(u) * exp(S(u, c))`` with the interaction

    S(u, c) = sum_{k, t} theta[k, c, t] * N[u, k, t],

where ``N`` are the neighbour sums of `smalti.model.neighbour_sums`. The
pair potential between a type-``c`` location and a type-``t`` point at
distance ``r`` is then ``phi(r, c, t) = sum_k theta[k, c, t] * B_k(r)``.
An optional `Saturation` bounds the finished sum ``S`` from above. This
module holds ``theta`` and evaluates ``S``; it estimates nothing.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from smalti.data.pattern import Vocab, _check_vocab, _normalise_vocab
from smalti.model.basis import RadialBasis
from smalti.model.saturation import Saturation


class LinearInteraction(nn.Module):
    """Free symmetric weights ``theta[k, c, t]`` on a fixed radial basis.

    ``theta`` is the symmetric part ``(A + A^T) / 2`` of a free parameter
    ``A`` of shape (K, T, T), so ``theta[k, c, t] == theta[k, t, c]`` holds by
    construction rather than by a penalty: a pair potential that is not
    symmetric is not a pairwise potential. ``A`` starts at zero, so a fresh
    model has ``S == 0``, the Poisson model with the fixed intensity.

    Parameters
    ----------
    vocab : sequence of (str, str)
        Types as ``(block, mark)`` pairs, in the order of the type axes of
        ``theta`` and of the neighbour sums.
    basis : RadialBasis
        The basis the neighbour sums were computed with.
    saturation : Saturation, optional
        Upper bound on the finished sum ``S``; None (the default) leaves ``S``
        unbounded.

    Raises
    ------
    ValueError
        If ``vocab`` is not a valid vocabulary.
    TypeError
        If ``basis`` is not a `RadialBasis` or ``saturation`` is neither None
        nor a `Saturation`.

    Notes
    -----
    `raw` is the unbounded ``S``; `forward` applies the saturation to it, so
    the bound acts on ``S``, not on ``theta``. A `HardCore` is not part of the
    model: `pseudo_nll` adds its penalty to the output of `forward`, after the
    saturation, so that the bound never caps the exclusion. `profile` stays
    the unsaturated ``phi`` without hard core.
    """

    def __init__(
        self,
        vocab: Sequence[tuple[str, str]],
        basis: RadialBasis,
        *,
        saturation: Saturation | None = None,
    ) -> None:
        super().__init__()
        vocab = _normalise_vocab(vocab)
        _check_vocab(vocab)
        if not isinstance(basis, RadialBasis):
            raise TypeError(f"basis must be a RadialBasis, got {type(basis).__name__}")
        if saturation is not None and not isinstance(saturation, Saturation):
            raise TypeError(
                f"saturation must be a Saturation or None, got {type(saturation).__name__}"
            )
        self.vocab: Vocab = vocab
        self.basis = basis
        self.saturation = saturation
        self.n_types = len(vocab)
        self.n_basis = basis.n_basis
        self.A = nn.Parameter(
            torch.zeros(self.n_basis, self.n_types, self.n_types, dtype=torch.float32)
        )

    def theta(self) -> Tensor:
        """(K, T, T) weights, symmetric in the last two axes."""
        return (self.A + self.A.transpose(1, 2)) / 2

    def raw(self, n: Tensor) -> Tensor:
        """Unsaturated interaction ``S(u, c)`` at every location.

        Parameters
        ----------
        n : Tensor
            (m, K, T) neighbour sums, e.g. from ``NeighbourSums.values``, in
            the dtype of the model.

        Returns
        -------
        Tensor
            (m, T) ``S``; (0, T) if ``m == 0``.

        Raises
        ------
        ValueError
            If ``n`` is not 3-D, its K or T does not match the model, or its
            dtype differs from the model's.
        """
        if n.ndim != 3:
            raise ValueError(f"n must have shape (m, K, T), got {tuple(n.shape)}")
        if n.shape[1] != self.n_basis:
            raise ValueError(
                f"n has {n.shape[1]} basis functions, the model has K = {self.n_basis}"
            )
        if n.shape[2] != self.n_types:
            raise ValueError(f"n has {n.shape[2]} types, the model has T = {self.n_types}")
        if n.dtype != self.A.dtype:
            raise ValueError(f"n has dtype {n.dtype}, the model has {self.A.dtype}")
        return torch.einsum("ukt,kct->uc", n, self.theta())

    def forward(self, n: Tensor) -> Tensor:
        """Interaction ``S(u, c)`` at every location, saturated if set.

        Parameters
        ----------
        n : Tensor
            (m, K, T) neighbour sums, as for `raw`.

        Returns
        -------
        Tensor
            (m, T) ``saturation(raw(n))``, or ``raw(n)`` without saturation.

        Raises
        ------
        ValueError
            As `raw`.
        """
        s = self.raw(n)
        # The bound acts on the finished sum. The hard core is not part of the
        # model: `pseudo_nll` adds its penalty to this result, after the bound.
        if self.saturation is None:
            return s
        return self.saturation(s)

    @torch.no_grad()
    def profile(self, r: np.ndarray | Sequence[float] | float) -> np.ndarray:
        """Pair potential ``phi(r, c, t) = sum_k theta[k, c, t] * B_k(r)``.

        Parameters
        ----------
        r : float or array of float
            Distances in µm; flattened to (n,).

        Returns
        -------
        np.ndarray
            (n, T, T), symmetric in the last two axes; 0 where ``r > r_max``.
        """
        theta = self.theta()
        b = torch.as_tensor(self.basis(r), dtype=theta.dtype, device=theta.device)
        return torch.einsum("rk,kct->rct", b, theta).cpu().numpy()

    def penalty(self) -> Tensor:
        """0-dim float64 penalty on ``theta``; 0 (no regulariser yet).

        Callers add it to the data term, ``pseudo_nll(...) + model.penalty()``.
        """
        return torch.zeros((), dtype=torch.float64, device=self.A.device)

    @property
    def n_free(self) -> int:
        """Number of free parameters, ``K * T * (T + 1) / 2``."""
        return self.n_basis * self.n_types * (self.n_types + 1) // 2

    def __repr__(self) -> str:
        sat = "" if self.saturation is None else f", {self.saturation}"
        return (
            f"LinearInteraction(T={self.n_types}, K={self.n_basis}, "
            f"{self.n_free:,} free parameters{sat})"
        )
