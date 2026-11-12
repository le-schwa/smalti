"""Log pseudolikelihood of a marked Gibbs process on a quadrature grid.

With ``lambda*(u, c) = lambda_c(u) * exp(S(u, c))``, the negative log
pseudolikelihood per point of a part ``s`` of a split is

    PNLL_s = -( sum_i [log lambda_{c_i}(x_i) + delta_s + S(x_i, c_i)]
                - w * sum_j sum_c support[j, c]
                      * exp(log lambda_c(u_j) + delta_s + S(u_j, c)) ) / n_s,

with quadrature nodes ``u_j`` of weight ``w`` and the offset
``delta_s = log(p_s / p_fit)`` of `smalti.pp.Split.offset`. The neighbour
sums in ``S`` always run over the fit part (the conditioning), whichever part
is scored. `gibbs_design` precomputes everything that does not depend on the
interaction parameters; `pseudo_nll` evaluates the PNLL for a model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from smalti._support import Support
from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern, Vocab, _check_vocab, _normalise_vocab
from smalti.model.basis import RadialBasis, neighbour_sums
from smalti.model.intensity import Intensity
from smalti.model.quadrature import Quadrature
from smalti.pp.check import support_mask

EXP_CLIP = 30.0  # upper bound on the exponent in the integral term


@dataclass(frozen=True, eq=False)
class GibbsDesign:
    """Everything the PNLL of one scored part needs, precomputed.

    Inputs are copied into torch tensors on construction: float32, except
    ``mark`` and the ``active`` indices (int64) and ``support`` (bool).

    Parameters
    ----------
    vocab : tuple of (str, str)
        Type order of all type axes.
    mark : Tensor
        (n,) int64 type of every scored point.
    log_lam_pts : Tensor
        (n,) ``log lambda_{c_i}(x_i)``, finite.
    log_lam_quad : Tensor
        (M, T) ``log lambda_c(u_j)``; finite wherever ``support`` is True.
    nb_pts_active : Tensor
        (n_act,) int64, strictly increasing indices of the points with a
        neighbour in the conditioning pattern.
    nb_pts_values : Tensor
        (n_act, K, T) neighbour sums at those points.
    nb_quad_active : Tensor
        (M_act,) int64, strictly increasing indices of the active nodes.
    nb_quad_values : Tensor
        (M_act, K, T) neighbour sums at those nodes.
    support : Tensor
        (M, T) bool, whether node ``j`` is in the support of type ``c``.
    weight : float
        Area of every node in µm², > 0.
    offset : float
        Log-intensity offset ``delta_s`` of the scored part, finite.

    Raises
    ------
    ValueError
        If the shapes do not fit together or a value is out of range.

    See Also
    --------
    gibbs_design : builds a design from a pattern, a quadrature and an intensity.
    """

    vocab: Vocab
    mark: Tensor  # (n,) int64
    log_lam_pts: Tensor  # (n,) float32
    log_lam_quad: Tensor  # (M, T) float32
    nb_pts_active: Tensor  # (n_act,) int64
    nb_pts_values: Tensor  # (n_act, K, T) float32
    nb_quad_active: Tensor  # (M_act,) int64
    nb_quad_values: Tensor  # (M_act, K, T) float32
    support: Tensor  # (M, T) bool
    weight: float  # µm² per node
    offset: float  # delta_s

    def __post_init__(self) -> None:
        vocab = _normalise_vocab(self.vocab)
        _check_vocab(vocab)
        t_types = len(vocab)

        mark = _tensor(self.mark, torch.int64)
        if mark.ndim != 1:
            raise ValueError(f"mark must have shape (n,), got {tuple(mark.shape)}")
        n = mark.numel()
        if n and (mark.min() < 0 or mark.max() >= t_types):
            raise ValueError(f"mark indices must lie in [0, {t_types})")

        log_lam_pts = _tensor(self.log_lam_pts, torch.float32)
        if log_lam_pts.shape != (n,):
            raise ValueError(f"log_lam_pts must have shape ({n},), got {tuple(log_lam_pts.shape)}")
        if not torch.isfinite(log_lam_pts).all():
            raise ValueError("log_lam_pts contains non-finite values")

        support = torch.as_tensor(self.support).clone()
        if support.dtype != torch.bool:
            raise ValueError(f"support must be a bool array, got {support.dtype}")
        if support.ndim != 2 or support.shape[1] != t_types:
            raise ValueError(f"support must have shape (M, {t_types}), got {tuple(support.shape)}")
        m = support.shape[0]

        log_lam_quad = _tensor(self.log_lam_quad, torch.float32)
        if log_lam_quad.shape != (m, t_types):
            raise ValueError(
                f"log_lam_quad must have shape ({m}, {t_types}), got {tuple(log_lam_quad.shape)}"
            )
        if not torch.isfinite(log_lam_quad[support]).all():
            raise ValueError("log_lam_quad contains non-finite values at nodes in the support")

        k_basis = None
        nb = {}
        for what, n_loc in (("pts", n), ("quad", m)):
            active = _tensor(getattr(self, f"nb_{what}_active"), torch.int64)
            values = _tensor(getattr(self, f"nb_{what}_values"), torch.float32)
            if active.ndim != 1:
                raise ValueError(f"nb_{what}_active must be 1-D, got {tuple(active.shape)}")
            if active.numel() and (
                active.min() < 0 or active.max() >= n_loc or (active.diff() <= 0).any()
            ):
                raise ValueError(
                    f"nb_{what}_active must be strictly increasing indices in [0, {n_loc})"
                )
            if values.ndim != 3 or values.shape[0] != active.numel() or values.shape[2] != t_types:
                raise ValueError(
                    f"nb_{what}_values must have shape ({active.numel()}, K, {t_types}), "
                    f"got {tuple(values.shape)}"
                )
            if k_basis is not None and values.shape[1] != k_basis:
                raise ValueError(
                    f"nb_pts_values and nb_quad_values differ in K ({k_basis} and "
                    f"{values.shape[1]})"
                )
            k_basis = values.shape[1]
            nb[what] = (active, values)

        weight, offset = float(self.weight), float(self.offset)
        if not (math.isfinite(weight) and weight > 0):
            raise ValueError(f"weight must be finite and > 0, got {self.weight!r}")
        if not math.isfinite(offset):
            raise ValueError(f"offset must be finite, got {self.offset!r}")

        for name, value in (
            ("vocab", vocab),
            ("mark", mark),
            ("log_lam_pts", log_lam_pts),
            ("log_lam_quad", log_lam_quad),
            ("nb_pts_active", nb["pts"][0]),
            ("nb_pts_values", nb["pts"][1]),
            ("nb_quad_active", nb["quad"][0]),
            ("nb_quad_values", nb["quad"][1]),
            ("support", support),
            ("weight", weight),
            ("offset", offset),
        ):
            object.__setattr__(self, name, value)

    @property
    def n_points(self) -> int:
        """Number of scored points n."""
        return self.mark.numel()

    @property
    def n_nodes(self) -> int:
        """Number of quadrature nodes M."""
        return self.support.shape[0]

    @property
    def n_types(self) -> int:
        """Number of types T."""
        return len(self.vocab)

    @property
    def n_basis(self) -> int:
        """Number of basis functions K."""
        return self.nb_quad_values.shape[1]

    def __repr__(self) -> str:
        tensors = (
            self.mark,
            self.log_lam_pts,
            self.log_lam_quad,
            self.nb_pts_active,
            self.nb_pts_values,
            self.nb_quad_active,
            self.nb_quad_values,
            self.support,
        )
        mb = sum(t.numel() * t.element_size() for t in tensors) / 1e6
        return (
            f"GibbsDesign({self.n_points:,} points ({self.nb_pts_active.numel():,} active), "
            f"{self.n_nodes:,} nodes ({self.nb_quad_active.numel():,} active), "
            f"T={self.n_types}, K={self.n_basis}, offset={self.offset:+.4g}, {mb:.1f} MB)"
        )


def gibbs_design(
    points: PointPattern,
    conditioning: PointPattern,
    quad: Quadrature,
    basis: RadialBasis,
    intensity: Intensity,
    *,
    offset: float = 0.0,
    exclude_zero: bool | None = None,
    domain: Domain | None = None,
    support: Support | None = None,
) -> GibbsDesign:
    """Precompute the PNLL terms of ``points``, conditioned on ``conditioning``.

    Parameters
    ----------
    points : PointPattern
        The scored part (fit, val or test).
    conditioning : PointPattern
        The points the neighbour sums run over: always the fit part.
    quad : Quadrature
        Integration nodes; ``quad.type_support(points)`` gives the support.
    basis : RadialBasis
        Radial basis of the interaction.
    intensity : Intensity
        Fixed first-order intensity, fitted on the fit part.
    offset : float
        Log-intensity offset of the scored part, ``Split.offset(name)``; 0 for
        the fit part.
    exclude_zero : bool, optional
        Passed to `neighbour_sums` for the sums at the points. By default
        True exactly when ``points is conditioning`` (a point is not its own
        neighbour); val or test against fit keep pairs at distance 0.
    domain : Domain, optional
        If given, check with `smalti.pp.support_mask` that every scored point
        lies in the support of its block.
    support : mapping of str to str or sequence of str, optional
        The support used for ``quad``; only used with ``domain``.

    Returns
    -------
    GibbsDesign

    Raises
    ------
    ValueError
        If the vocabularies of ``points``, ``conditioning`` and ``intensity``
        differ, a block of ``points`` is missing from ``quad``, or (with
        ``domain``) points lie outside the support of their block.

    Notes
    -----
    A scored point outside the support of its block has a finite point term,
    but the integral never covers its location, so the PNLL is biased. Without
    ``domain`` this is not checked; filter the points with
    ``points.subset(smalti.pp.support_mask(points, domain, support))`` first,
    or pass ``domain`` and ``support``.
    """
    if not (points.vocab == conditioning.vocab == tuple(intensity.vocab)):
        raise ValueError("points, conditioning and intensity must have the same vocab")
    if domain is not None:
        _check_points_in_support(points, domain, support)
    if exclude_zero is None:
        exclude_zero = points is conditioning

    type_support = quad.type_support(points)
    nb_pts = neighbour_sums(points.xy, conditioning, basis, exclude_zero=exclude_zero)
    nb_quad = neighbour_sums(quad.xy, conditioning, basis)
    log_lam_pts = intensity.log_lambda(points.xy)[np.arange(points.n), points.mark]
    log_lam_quad = np.array(intensity.log_lambda(quad.xy), dtype=np.float32)
    return GibbsDesign(
        vocab=points.vocab,
        mark=points.mark,
        log_lam_pts=log_lam_pts,
        log_lam_quad=log_lam_quad,
        nb_pts_active=nb_pts.active,
        nb_pts_values=nb_pts.values,
        nb_quad_active=nb_quad.active,
        nb_quad_values=nb_quad.values,
        support=type_support,
        weight=quad.weight,
        offset=offset,
    )


def pseudo_nll(model: nn.Module, design: GibbsDesign) -> Tensor:
    """Negative log pseudolikelihood per scored point.

    With the interaction at zero (``S == 0``) this is the Poisson negative
    log-likelihood of the fixed intensity. The exponent of the integral is
    clipped at ``EXP_CLIP`` (30) against overflow during fitting; the point
    term stays exact. Both large sums are taken in float64.

    Parameters
    ----------
    model : nn.Module
        Interaction with a ``vocab`` and ``model(n) -> S`` for (m, K, T)
        neighbour sums, e.g. `LinearInteraction`. The neighbour sums are cast
        to the dtype of its parameters (a no-op for float32).
    design : GibbsDesign
        The scored part.

    Returns
    -------
    Tensor
        float64 scalar, differentiable with respect to the model parameters.

    Raises
    ------
    ValueError
        If the vocabularies of ``model`` and ``design`` differ.
    """
    if tuple(model.vocab) != design.vocab:
        raise ValueError("model and design must have the same vocab")
    dtype = next(model.parameters()).dtype
    t_types = design.n_types

    s_pts_all = _scatter(
        model(design.nb_pts_values.to(dtype)), design.nb_pts_active, design.n_points, t_types
    )
    s_pts = s_pts_all.gather(1, design.mark[:, None]).squeeze(1)
    s_quad = _scatter(
        model(design.nb_quad_values.to(dtype)), design.nb_quad_active, design.n_nodes, t_types
    )

    point_term = (design.log_lam_pts.to(dtype) + design.offset + s_pts).double().sum()
    exponent = torch.clamp(design.log_lam_quad.to(dtype) + design.offset + s_quad, max=EXP_CLIP)
    # outside the support the node contributes nothing; `where` before `exp` also
    # keeps non-finite log lambda there out of the value and the gradient
    exponent = torch.where(design.support, exponent.double(), -torch.inf)
    integral = design.weight * torch.exp(exponent).sum()
    return -(point_term - integral) / max(design.n_points, 1)


# ----------------------------------------------------------------------
# Helpers


def _tensor(x, dtype: torch.dtype) -> Tensor:
    """A copy of ``x`` as a CPU tensor of ``dtype``."""
    if isinstance(x, Tensor):
        return x.detach().to(device="cpu", dtype=dtype).clone()
    return torch.tensor(np.asarray(x), dtype=dtype)


def _scatter(values: Tensor, active: Tensor, n_locations: int, n_types: int) -> Tensor:
    """(n_locations, T) with ``values`` at the ``active`` rows and zero elsewhere."""
    out = values.new_zeros(n_locations, n_types)
    if active.numel():
        out = out.index_copy(0, active, values)
    return out


def _check_points_in_support(points: PointPattern, domain: Domain, support: Support | None) -> None:
    outside = ~support_mask(points, domain, support)
    if outside.any():
        per_block = np.bincount(points.point_block[outside], minlength=len(points.blocks))
        detail = ", ".join(f"{b}: {c:,}" for b, c in zip(points.blocks, per_block) if c)
        raise ValueError(
            f"{int(outside.sum()):,} scored points lie outside the support of their block "
            f"({detail}); filter them with smalti.pp.support_mask"
        )
