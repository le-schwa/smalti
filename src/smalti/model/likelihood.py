"""Log pseudolikelihood of a marked Gibbs process on a quadrature grid.

With ``lambda*(u, c) = lambda_c(u) * exp(S(u, c))``, the negative log
pseudolikelihood per point of a part ``s`` of a split is

    PNLL_s = -( sum_i [log lambda_{c_i}(x_i) + delta_s + S(x_i, c_i)]
                - w * sum_j sum_c support[j, c]
                      * exp(log lambda_c(u_j) + delta_s + S(u_j, c)) ) / n_s,

with quadrature nodes ``u_j`` of weight ``w`` and the offset
``delta_s = log(p_s / p_fit)`` of `smalti.pp.Split.offset`. The neighbour
sums in ``S`` always run over the fit part (the conditioning), whichever part
is scored. With a `HardCore`, ``S`` also gets ``-penalty * h_b(u)`` for the
types of block ``b``, added after the interaction. `gibbs_design` precomputes
everything that does not depend on the interaction parameters; `pseudo_nll`
evaluates the PNLL for a model; `saturation_report` shows how much a
`Saturation` of ``S`` binds on a design.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from smalti._support import Support
from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern, Vocab, _check_vocab, _normalise_vocab
from smalti.model.basis import RadialBasis, neighbour_sums
from smalti.model.hardcore import HardCore
from smalti.model.intensity import Intensity
from smalti.model.quadrature import Quadrature
from smalti.pp.check import support_mask

EXP_CLIP = 30.0  # upper bound on the exponent in the integral term


@dataclass(frozen=True, eq=False)
class GibbsDesign:
    """Everything the PNLL of one scored part needs, precomputed.

    Inputs are copied into torch tensors on construction: float32, except
    ``mark``, the ``active`` indices and ``type_block`` (int64) and
    ``support`` (bool). The hard-core fields are either all given or all None.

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
    hc_pts : Tensor, optional
        (n, B) number of conditioning points of each block inside its hard-core
        radius, at every scored point.
    hc_quad : Tensor, optional
        (M, B) the same at every node.
    type_block : Tensor, optional
        (T,) int64 block index of every type, in ``[0, B)``.
    hc_penalty : float, optional
        Penalty per excluding neighbour, finite and > 0.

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
    hc_pts: Tensor | None = None  # (n, B) float32
    hc_quad: Tensor | None = None  # (M, B) float32
    type_block: Tensor | None = None  # (T,) int64
    hc_penalty: float | None = None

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

        hc = self._check_hard_core(n, m, t_types)

        for name, value in (
            *hc.items(),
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

    def _check_hard_core(self, n: int, m: int, t_types: int) -> dict:
        fields = ("hc_pts", "hc_quad", "type_block", "hc_penalty")
        given = [getattr(self, f) is not None for f in fields]
        if not any(given):
            return {}
        if not all(given):
            raise ValueError(f"the hard-core fields {list(fields)} must be all given or all None")
        type_block = _tensor(self.type_block, torch.int64)
        hc_pts = _tensor(self.hc_pts, torch.float32)
        hc_quad = _tensor(self.hc_quad, torch.float32)
        if hc_pts.ndim != 2 or hc_pts.shape[0] != n:
            raise ValueError(f"hc_pts must have shape ({n}, B), got {tuple(hc_pts.shape)}")
        n_blocks = hc_pts.shape[1]
        if hc_quad.shape != (m, n_blocks):
            raise ValueError(
                f"hc_quad must have shape ({m}, {n_blocks}), got {tuple(hc_quad.shape)}"
            )
        if type_block.shape != (t_types,):
            raise ValueError(
                f"type_block must have shape ({t_types},), got {tuple(type_block.shape)}"
            )
        if t_types and (type_block.min() < 0 or type_block.max() >= n_blocks):
            raise ValueError(f"type_block must lie in [0, {n_blocks})")
        for what, hc in (("hc_pts", hc_pts), ("hc_quad", hc_quad)):
            if not (torch.isfinite(hc).all() and (hc >= 0).all()):
                raise ValueError(f"{what} must be finite and >= 0")
        penalty = float(self.hc_penalty)
        if not (math.isfinite(penalty) and penalty > 0):
            raise ValueError(f"hc_penalty must be finite and > 0, got {self.hc_penalty!r}")
        return {
            "hc_pts": hc_pts,
            "hc_quad": hc_quad,
            "type_block": type_block,
            "hc_penalty": penalty,
        }

    @property
    def has_hard_core(self) -> bool:
        """Whether the design carries a hard core."""
        return self.hc_penalty is not None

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
        if self.has_hard_core:
            tensors += (self.hc_pts, self.hc_quad, self.type_block)
        mb = sum(t.numel() * t.element_size() for t in tensors) / 1e6
        hc = f"hard core (penalty {self.hc_penalty:g})" if self.has_hard_core else "no hard core"
        return (
            f"GibbsDesign({self.n_points:,} points ({self.nb_pts_active.numel():,} active), "
            f"{self.n_nodes:,} nodes ({self.nb_quad_active.numel():,} active), "
            f"T={self.n_types}, K={self.n_basis}, offset={self.offset:+.4g}, {hc}, {mb:.1f} MB)"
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
    hard_core: HardCore | None = None,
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
    hard_core : HardCore, optional
        Exclusion of conditioning points of the same block closer than
        ``r0``; counted with the same ``exclude_zero`` as the neighbour sums.
        Every ``r0`` must be below ``basis.r_max``.

    Returns
    -------
    GibbsDesign

    Raises
    ------
    ValueError
        If the vocabularies of ``points``, ``conditioning`` and ``intensity``
        differ, a block of ``points`` is missing from ``quad``, or (with
        ``domain``) points lie outside the support of their block, or (with
        ``hard_core``) an ``r0`` is not below ``basis.r_max`` or a scored point
        has a conditioning point of its own block closer than ``r0``.

    Notes
    -----
    A scored point outside the support of its block has a finite point term,
    but the integral never covers its location, so the PNLL is biased. Without
    ``domain`` this is not checked; filter the points with
    ``points.subset(smalti.pp.support_mask(points, domain, support))`` first,
    or pass ``domain`` and ``support``.

    With ``hard_core``, run ``hard_core.check`` on the whole pattern before
    splitting it; a scored point inside ``r0`` of a conditioning point of its
    own block would get ``-penalty`` in its point term and is an error here.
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
    hc = {}
    if hard_core is not None:
        too_wide = {b: r for b, r in hard_core.r0.items() if r >= basis.r_max}
        if too_wide:
            raise ValueError(
                f"hard-core radii {too_wide} must be below r_max = {basis.r_max:g} µm; "
                "the hard core corrects the interaction at short range"
            )
        hc_pts = hard_core.counts(points.xy, conditioning, exclude_zero=exclude_zero)
        _check_points_outside_hard_core(points, hc_pts, hard_core)
        hc = {
            "hc_pts": hc_pts,
            "hc_quad": hard_core.counts(quad.xy, conditioning),
            "type_block": points.type_block,
            "hc_penalty": hard_core.penalty,
        }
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
        **hc,
    )


def pseudo_nll(model: nn.Module, design: GibbsDesign) -> Tensor:
    """Negative log pseudolikelihood per scored point.

    With the interaction at zero (``S == 0``) this is the Poisson negative
    log-likelihood of the fixed intensity. The exponent of the integral is
    clipped at ``EXP_CLIP`` (30) against overflow during fitting; the point
    term stays exact. Both large sums are taken in float64. A hard core in
    ``design`` is added to ``S`` after the model, i.e. after any saturation
    inside it.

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
    s_quad = _scatter(
        model(design.nb_quad_values.to(dtype)), design.nb_quad_active, design.n_nodes, t_types
    )
    if design.has_hard_core:  # after the model: a bound on S never caps the exclusion
        pen = design.hc_penalty
        s_pts_all = s_pts_all - pen * design.hc_pts[:, design.type_block].to(dtype)
        s_quad = s_quad - pen * design.hc_quad[:, design.type_block].to(dtype)
    s_pts = s_pts_all.gather(1, design.mark[:, None]).squeeze(1)

    point_term = (design.log_lam_pts.to(dtype) + design.offset + s_pts).double().sum()
    exponent = torch.clamp(design.log_lam_quad.to(dtype) + design.offset + s_quad, max=EXP_CLIP)
    # outside the support the node contributes nothing; `where` before `exp` also
    # keeps non-finite log lambda there out of the value and the gradient
    exponent = torch.where(design.support, exponent.double(), -torch.inf)
    integral = design.weight * torch.exp(exponent).sum()
    return -(point_term - integral) / max(design.n_points, 1)


@torch.no_grad()
def saturation_report(model: nn.Module, design: GibbsDesign, *, tol: float = 0.05) -> pd.DataFrame:
    """Raw against saturated ``S`` on a design: how much the bound binds.

    The bound is guarding the model when ``raw_max`` is well above the bound
    while ``frac_near_bound`` stays small; a ``frac_near_bound`` near 1 means
    the bound carries the fit, and a ``raw_max`` far below the bound means it
    is inert. The hard core is not included: this describes ``S`` only.

    Parameters
    ----------
    model : nn.Module
        Interaction with a ``vocab``, ``raw(n)`` (the unsaturated ``S``) and
        ``saturation`` (None or a `Saturation`), e.g. `LinearInteraction`.
    design : GibbsDesign
        The locations to describe.
    tol : float
        An entry counts as near the bound if its saturated ``S`` is at least
        ``bound * (1 - tol)``; in [0, 1).

    Returns
    -------
    pd.DataFrame
        Index ``where`` in ("points", "nodes"); columns ``n`` (entries
        considered), ``frac_pos`` (fraction with raw ``S > 0``),
        ``frac_near_bound``, ``raw_max``, ``raw_q99`` (99 % quantile of raw
        ``S``) and ``sat_max`` (max of the saturated ``S``). Points count
        their observed type only, nodes every type in the support. Locations
        without neighbours are included with ``S == 0``. Without saturation,
        ``frac_near_bound`` and ``sat_max`` are NaN; with no entries all
        statistics but ``n`` are NaN.

    Raises
    ------
    TypeError
        If ``model`` has no ``raw`` method.
    ValueError
        If the vocabularies of ``model`` and ``design`` differ, or ``tol`` is
        not in [0, 1).
    """
    if not callable(getattr(model, "raw", None)):
        raise TypeError(
            f"{type(model).__name__} has no raw method; saturation_report needs the "
            "unsaturated S, e.g. from LinearInteraction.raw"
        )
    if tuple(model.vocab) != design.vocab:
        raise ValueError("model and design must have the same vocab")
    if not 0.0 <= tol < 1.0:
        raise ValueError(f"tol must lie in [0, 1), got {tol!r}")
    saturation = getattr(model, "saturation", None)
    dtype = next(model.parameters()).dtype
    t_types = design.n_types

    raw_pts = _scatter(
        model.raw(design.nb_pts_values.to(dtype)), design.nb_pts_active, design.n_points, t_types
    )
    raw_quad = _scatter(
        model.raw(design.nb_quad_values.to(dtype)), design.nb_quad_active, design.n_nodes, t_types
    )
    entries = {
        "points": raw_pts.gather(1, design.mark[:, None]).squeeze(1),
        "nodes": raw_quad[design.support],
    }
    rows = {}
    for where, raw in entries.items():
        raw = raw.double().numpy()
        row = {"n": raw.size}
        empty = raw.size == 0
        row["frac_pos"] = np.nan if empty else float(np.mean(raw > 0))
        if saturation is None or empty:
            row["frac_near_bound"] = np.nan
            sat_max = np.nan
        else:
            sat = saturation(torch.from_numpy(raw)).numpy()
            row["frac_near_bound"] = float(np.mean(sat >= saturation.bound * (1 - tol)))
            sat_max = float(sat.max())
        row["raw_max"] = np.nan if empty else float(raw.max())
        row["raw_q99"] = np.nan if empty else float(np.quantile(raw, 0.99))
        row["sat_max"] = sat_max
        rows[where] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "where"
    return table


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


def _check_points_outside_hard_core(
    points: PointPattern, hc_pts: np.ndarray, hard_core: HardCore
) -> None:
    own = hc_pts[np.arange(points.n), points.point_block] > 0
    if own.any():
        per_block = np.bincount(points.point_block[own], minlength=len(points.blocks))
        detail = ", ".join(f"{b}: {c:,}" for b, c in zip(points.blocks, per_block) if c)
        raise ValueError(
            f"{int(own.sum()):,} scored points have a conditioning point of their own block "
            f"closer than r0 ({detail}); they would get -{hard_core.penalty:g} in the point "
            "term. Check r0 with HardCore.check on the whole pattern before splitting"
        )
