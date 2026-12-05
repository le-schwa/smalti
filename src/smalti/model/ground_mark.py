"""Trainable first-order intensity with a ground × mark structure.

`GroundMarkIntensity` makes ``log lambda_c(u)`` a model fitted jointly with
the interaction, instead of a fixed number per type stored in the design.
`GibbsModel` bundles an interaction and an intensity into the one module that
`pseudo_nll`, `fit`, `saturation_report` and `birth_death` accept.

The intensity is a ground intensity of all points times a mark
distribution over the types, both with fixed offsets and zero-initialised
trainable parts, so that a fresh model is exactly the homogeneous intensity.

The trainable parts are a sum of `Term` modules. A term reads named
per-location inputs (the region index, a node index, ...), returns its
contribution ``(g, m)`` and may carry a `Term.penalty` (a regulariser of its
parameters) and named `Term.loss_terms` (losses that need the data of one
evaluation, e.g. the reconstruction and KL terms of a latent field). The
intensity itself can add a calibration of its integrated mass per block
(``calib_weight``, see `smalti.model.likelihood.mass_calibration`). Built in
are `Const` and `Region`; `smalti.model.latent.Latent` is a latent field. New
features are new terms, without changes to the likelihood.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn

from smalti._support import Support, resolve_support
from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern, Vocab, _check_vocab, _normalise_vocab
from smalti.model.intensity import Intensity
from smalti.model.quadrature import Quadrature

if TYPE_CHECKING:
    from smalti.model.likelihood import GibbsDesign

_MASKED = -1e30  # finite stand-in for -inf inside the softmax (no NaN, no inf - inf)

Inputs = Mapping[str, Tensor]


def _zero() -> Tensor:
    return torch.zeros((), dtype=torch.float64)


# ----------------------------------------------------------------------
# Terms: the trainable parts g(u) and m_c(u)


@dataclass(frozen=True)
class TermShape:
    """What a term needs to size itself, passed to `Term.bind`.

    Attributes
    ----------
    vocab : tuple of (str, str)
        Types, the columns of ``m``.
    regions : tuple of str
        Region names in index order, the values of the ``"region"`` input.
    """

    vocab: Vocab
    regions: tuple[str, ...]

    @property
    def n_types(self) -> int:
        """Number of types T."""
        return len(self.vocab)

    @property
    def n_regions(self) -> int:
        """Number of regions R."""
        return len(self.regions)


class Term(nn.Module):
    """One additive part of the trainable intensity.

    A term is created unbound (``Region()``) and sized by the
    `GroundMarkIntensity` it is given to: the intensity calls `bind` once
    with a `TermShape`, and `bind` calls `build`, where a subclass creates
    its parameters. A term can be bound only once, so that two intensities
    never share parameters by accident.

    Subclasses set
    --------------
    inputs : tuple of str
        Names of the per-location inputs `forward` reads. ``"region"`` is
        always present; any other name must be supplied by some term's
        `provide`.
    build(shape)
        Create parameters, zero-initialised so that the start identity of
        `GroundMarkIntensity` holds for any combination of terms.
    forward(inputs) -> (g, m)
        ``g`` (n,) and ``m`` (n, T), float64.
    provide(intensity, xy) -> dict, optional
        Inputs this term computes itself at locations ``xy`` (numpy arrays
        with first axis n), e.g. a depth from the domain.
    penalty() -> Tensor, optional
        A 0-dim float64 loss added by the caller (`GibbsModel.penalty`); 0
        by default.
    loss_terms(design, log_lam_pts, log_lam_quad) -> dict of str to Tensor, optional
        Named 0-dim losses of one evaluation, called by
        `smalti.model.likelihood.loss_terms` right after the forward call
        whose ``log lambda`` it receives: (n, T) at the scored points of
        ``design`` and (M, T) at its nodes, ``-inf`` where a type is not
        allowed. The design gives the data of the evaluation (marks,
        support, node weight, offset, inputs). None by default. Their
        weights are `loss_weights` (1 for a name not listed).
    check_quadrature(quad), optional
        Raise ValueError if the term cannot be used with the quadrature of a
        design; called by `gibbs_design`. Accepts every quadrature by
        default.

    Parameters should be float64: they are indexed per point and node, and
    the backward pass sums ~1e5 contributions onto few parameters, which in
    float32 leaves a gradient error of ~1e-4.
    """

    inputs: tuple[str, ...] = ()
    loss_weights: Mapping[str, float] = MappingProxyType({})

    def __init__(self) -> None:
        super().__init__()
        self._shape: TermShape | None = None

    @property
    def shape(self) -> TermShape:
        """The `TermShape` given to `bind`."""
        if self._shape is None:
            raise RuntimeError(f"{type(self).__name__} is not bound to an intensity yet")
        return self._shape

    @property
    def is_bound(self) -> bool:
        """Whether `bind` has been called."""
        return self._shape is not None

    def bind(self, shape: TermShape) -> None:
        """Size the term for an intensity; called once by `GroundMarkIntensity`.

        Raises
        ------
        ValueError
            If the term is already bound.
        """
        if self._shape is not None:
            raise ValueError(
                f"{type(self).__name__} is already bound to an intensity; create a new term"
            )
        self._shape = shape
        self.build(shape)

    def build(self, shape: TermShape) -> None:
        """Create the parameters; nothing by default."""

    def provide(self, intensity: GroundMarkIntensity, xy: np.ndarray) -> dict[str, np.ndarray]:
        """Inputs this term computes at ``xy``; none by default."""
        return {}

    def forward(self, inputs: Inputs) -> tuple[Tensor, Tensor]:
        raise NotImplementedError

    def penalty(self) -> Tensor:
        """0-dim float64 penalty; 0 by default."""
        return _zero()

    def loss_terms(
        self, design: GibbsDesign, log_lam_pts: Tensor, log_lam_quad: Tensor
    ) -> dict[str, Tensor]:
        """Named losses of the last evaluation; none by default."""
        return {}

    def check_quadrature(self, quad: Quadrature) -> None:
        """Raise ValueError if the term cannot be used with ``quad``; accepts any by default."""

    def extra_repr(self) -> str:
        return "" if self.is_bound else "unbound"


class Const(Term):
    """``g(u) = a`` (scalar), ``m_c(u) = b_c`` (T,): one value for the whole window."""

    def build(self, shape: TermShape) -> None:
        self.a = nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.b = nn.Parameter(torch.zeros(shape.n_types, dtype=torch.float64))

    def forward(self, inputs: Inputs) -> tuple[Tensor, Tensor]:
        n = inputs["region"].shape[0]
        return self.a.expand(n), self.b.expand(n, -1)


class Region(Term):
    """``g(u) = a[r(u)]`` (R,), ``m_c(u) = b[r(u), c]`` (R, T): one value per region."""

    inputs = ("region",)

    def build(self, shape: TermShape) -> None:
        self.a = nn.Parameter(torch.zeros(shape.n_regions, dtype=torch.float64))
        self.b = nn.Parameter(torch.zeros(shape.n_regions, shape.n_types, dtype=torch.float64))

    def forward(self, inputs: Inputs) -> tuple[Tensor, Tensor]:
        r = inputs["region"]
        return self.a[r], self.b[r]


# ----------------------------------------------------------------------
# The intensity


class GroundMarkIntensity(nn.Module):
    """First-order intensity ``lambda_c(u)`` as ground intensity × mark distribution.

    The model is

        log lambda_c(u) = log Lambda(u) + log p_c(u)
        log Lambda(u)   = base[r(u)] + g(u)
        p_c(u)          = softmax over the types c' allowed at u of (log pi_c' + m_c'(u)),

    with ``p_c(u) = 0`` (``log lambda_c = -inf``) for a type not allowed at
    ``u`` and ``(g, m)`` the sum over the `terms`. ``r(u)`` is the region at
    ``u``: the index of its domain compartment in `regions` (label order).
    The support of a block is a set of compartments, so the allowed types
    are a function of the region, the table `allowed` (R, T).

    Initialisation identity
    -----------------------
    ``log pi`` and ``base`` are fixed buffers set from the homogeneous
    estimate ``lambda_c^hom = max(n_c, min_count) / |W_c|`` of
    `HomogeneousIntensity.from_pattern`:

        log pi_c = log lambda_c^hom,    base[r] = log sum_{c allowed in r} lambda_c^hom.

    Every term starts at zero, so ``g = m = 0`` and

        Lambda(u) * p_c(u) = sum_{c'} lambda_c'^hom * lambda_c^hom / sum_{c'} lambda_c'^hom
                           = lambda_c^hom

    for every allowed ``(u, c)``: a fresh model is exactly the homogeneous
    intensity, and fitting starts from the Poisson baseline.

    Masked softmax
    --------------
    The softmax runs over the allowed types only. Logits of types that are not
    allowed are replaced by a large finite negative number (not ``-inf``)
    before ``log_softmax``, and the result is set to ``-inf`` afterwards with
    ``torch.where``. A row with a single allowed type then gives
    ``log p = 0`` for it, and no ``-inf - (-inf)`` appears, so neither the
    value nor the gradient has a NaN; masked entries get a zero gradient.

    Terms and inputs
    ----------------
    Each `Term` adds to ``g`` and ``m``; ``(Region(),)`` is the default and
    ``(Const(), Region())`` is redundant but valid. With `Region` the model
    can reach any ``lambda_{c, r} > 0`` per allowed (type, region); the
    Poisson fit then gives ``n_{c, r} / area_r``. The terms read named
    per-location inputs: `inputs` computes them at given locations (always
    ``"region"``, plus what the terms `provide`), `gibbs_design` stores them
    for the points and nodes, and `log_lambda_inputs` evaluates the model on
    them. `penalty` sums the penalties of the terms; `pseudo_nll` does not
    add it (see `GibbsModel`).

    Parameters
    ----------
    vocab : sequence of (str, str)
        Types as ``(block, mark)`` pairs.
    domain : Domain
        Label raster; its compartments are the regions.
    allowed : np.ndarray
        (R, T) bool, whether type ``c`` may lie in region ``r``.
    log_pi : np.ndarray
        (T,) finite ``log pi_c``.
    base : np.ndarray
        (R,) finite ``base[r]``.
    terms : sequence of Term, optional
        Unbound terms; they are bound (sized) here. ``(Region(),)`` by
        default.
    calib_weight : float
        Weight, >= 0, of the loss term ``"calib"``: the squared log ratio of
        the integrated intensity to the number of points, per block
        (`smalti.model.likelihood.mass_calibration`), added by
        `smalti.model.likelihood.loss_terms`. 0 (default) leaves it out.
    trend_scale_um : float, optional
        Fix the spatial scale of the trend: the final ``log lambda_c`` of
        every type is smoothed with a Gaussian kernel of this standard
        deviation (µm) on the node raster of ``grid``, within every region
        (compartment) and per support with an edge correction, and every
        location reads the smoothed raster of its own region bilinearly
        (`smalti.model.smoothing.TrendSmoother`). The boundaries of the
        domain stay sharp: they are given, and a density that jumps there
        (e.g. microbes at the lumen) must not leak into the other side; a
        region's level ``base[r]`` is kept exactly. The model is
        evaluated at all nodes of ``grid`` on every call (one draw of a
        latent field); ``p_c`` follows from the smoothed ``lambda_c``. None
        (default): no smoothing, every location reads its own inputs.
    grid : Quadrature, optional
        The nodes of the smoothing; required with ``trend_scale_um``.

    Raises
    ------
    ValueError
        If a shape does not fit, a value is not finite, or a term is already
        bound.
    TypeError
        If a term is not a `Term`.

    See Also
    --------
    GroundMarkIntensity.from_pattern : builds the model from a pattern.
    """

    def __init__(
        self,
        vocab: Sequence[tuple[str, str]],
        domain: Domain,
        allowed: np.ndarray,
        log_pi: np.ndarray,
        base: np.ndarray,
        *,
        terms: Sequence[Term] | None = None,
        calib_weight: float = 0.0,
        trend_scale_um: float | None = None,
        grid: Quadrature | None = None,
    ) -> None:
        super().__init__()
        calib_weight = float(calib_weight)
        if not (math.isfinite(calib_weight) and calib_weight >= 0):
            raise ValueError(f"calib_weight must be finite and >= 0, got {calib_weight!r}")
        vocab = _normalise_vocab(vocab)
        _check_vocab(vocab)
        labels = sorted(domain.names)
        n_regions, n_types = len(labels), len(vocab)
        allowed = np.asarray(allowed)
        if allowed.dtype != bool or allowed.shape != (n_regions, n_types):
            raise ValueError(f"allowed must be a ({n_regions}, {n_types}) bool array")
        log_pi = np.asarray(log_pi, dtype=np.float64)
        base = np.asarray(base, dtype=np.float64)
        if log_pi.shape != (n_types,) or not np.isfinite(log_pi).all():
            raise ValueError(f"log_pi must have shape ({n_types},) with finite values")
        if base.shape != (n_regions,) or not np.isfinite(base).all():
            raise ValueError(f"base must have shape ({n_regions},) with finite values")
        terms = (Region(),) if terms is None else tuple(terms)
        bad = [type(t).__name__ for t in terms if not isinstance(t, Term)]
        if bad:
            raise TypeError(f"terms must be Term instances, got {bad}")

        self.vocab: Vocab = vocab
        self.domain = domain
        self.calib_weight = calib_weight
        self.regions: tuple[str, ...] = tuple(domain.names[k] for k in labels)
        # label -> region index; -1 for unobserved (-1), empty (0) and unused labels
        lookup = np.full(max(labels, default=0) + 2, -1, dtype=np.int64)
        lookup[np.asarray(labels, dtype=np.int64) + 1] = np.arange(n_regions)
        self._label_to_region = lookup
        self.register_buffer("allowed_rt", torch.from_numpy(allowed.copy()))
        self.register_buffer("log_pi", torch.from_numpy(log_pi.copy()))
        self.register_buffer("base", torch.from_numpy(base.copy()))
        shape = TermShape(vocab, self.regions)
        for term in terms:
            term.bind(shape)
        self.terms = nn.ModuleList(terms)
        self.trend_scale_um = None if trend_scale_um is None else float(trend_scale_um)
        self._smoother = None
        if self.trend_scale_um is not None:
            if grid is None:
                raise ValueError("trend_scale_um needs the grid (the quadrature) to smooth on")
            from smalti.model.smoothing import TrendSmoother

            raw = self._raw_inputs(grid.xy)
            if (raw["region"] < 0).any():
                raise ValueError("nodes of the grid lie outside every compartment")
            self._smoother = TrendSmoother(grid, self.trend_scale_um, allowed[raw["region"]],
                                           raw["region"])  # fmt: skip
            self._grid_inputs = {k: torch.as_tensor(np.array(v)) for k, v in raw.items()}

    @classmethod
    def from_pattern(
        cls,
        pattern: PointPattern,
        domain: Domain,
        support: Support | None = None,
        *,
        quad: Quadrature | None = None,
        terms: Sequence[Term] | None = None,
        min_count: float = 0.5,
        calib_weight: float = 0.0,
        trend_scale_um: float | None = None,
    ) -> GroundMarkIntensity:
        """Build the model so that it starts at the homogeneous intensity.

        Parameters
        ----------
        pattern : PointPattern
            Points to count (the fit part); gives the vocabulary.
        domain : Domain
            Label raster; its compartments are the regions.
        support : mapping of str to str or sequence of str, optional
            Compartment name(s) per block, as in `quadrature`.
        quad : Quadrature, optional
            If given, ``|W_c|`` is the quadrature area of the block
            (`Quadrature.area`), exactly as in
            `HomogeneousIntensity.from_pattern`; otherwise the pixel area of
            its compartments in ``domain``. Pass the quadrature of the design
            to start bit-for-bit at the homogeneous fit.
        terms : sequence of Term, optional
            Unbound terms, ``(Region(),)`` by default.
        min_count : float
            Floor on ``n_c``, > 0.
        calib_weight : float
            Weight of the mass calibration, as in the constructor.
        trend_scale_um : float, optional
            Smoothing scale of the trend, as in the constructor; needs
            ``quad`` (the grid).

        Returns
        -------
        GroundMarkIntensity

        Raises
        ------
        ValueError
            If ``min_count`` is not finite and > 0, ``support`` is invalid,
            a term is already bound, or a block has a support of area 0.
        """
        min_count = float(min_count)
        if not (math.isfinite(min_count) and min_count > 0):
            raise ValueError(f"min_count must be finite and > 0, got {min_count!r}")
        block_labels = resolve_support(pattern.blocks, domain, support)
        if quad is not None:
            block_area = np.array([quad.area(b) for b in pattern.blocks], dtype=np.float64)
        else:
            block_area = np.array(
                [domain.area([domain.names[k] for k in sorted(ls)]) for ls in block_labels],
                dtype=np.float64,
            )
        empty = [b for b, a in zip(pattern.blocks, block_area) if a <= 0]
        if empty:
            raise ValueError(f"blocks {empty} have a support of area 0")
        n_c = pattern.counts().to_numpy(dtype=np.float64)
        type_block = np.asarray(pattern.type_block)
        lam = np.maximum(n_c, min_count) / block_area[type_block]

        labels = sorted(domain.names)
        allowed = np.array(
            [[lab in block_labels[type_block[c]] for c in range(len(lam))] for lab in labels],
            dtype=bool,
        ).reshape(len(labels), len(lam))
        total = (allowed * lam[None, :]).sum(axis=1)
        base = np.where(total > 0, np.log(np.where(total > 0, total, 1.0)), 0.0)
        return cls(
            pattern.vocab,
            domain,
            allowed,
            np.log(lam),
            base,
            terms=terms,
            calib_weight=calib_weight,
            trend_scale_um=trend_scale_um,
            grid=quad,
        )

    @property
    def allowed(self) -> np.ndarray:
        """(R, T) bool, whether type ``c`` may lie in region ``r``."""
        return self.allowed_rt.cpu().numpy().copy()

    @property
    def input_names(self) -> tuple[str, ...]:
        """Names of the inputs the terms read, ``"region"`` first."""
        names = ["region"]
        for term in self.terms:
            names += [k for k in term.inputs if k not in names]
        if self._smoother is not None:
            names += ["trend_cell", "trend_w"]
        return tuple(names)

    def region_index(self, xy: np.ndarray) -> np.ndarray:
        """(n,) int64 region of every location; -1 outside every compartment."""
        xy = np.asarray(xy, dtype=np.float64)
        if xy.size == 0:
            xy = xy.reshape(0, 2)
        labels = self.domain.label_at(xy)
        labels = np.clip(labels, -1, len(self._label_to_region) - 2)
        return self._label_to_region[labels + 1]

    def _raw_inputs(self, xy: np.ndarray) -> dict[str, np.ndarray]:
        """The region and what the terms provide at ``xy`` (no smoothing inputs)."""
        xy = np.asarray(xy, dtype=np.float64)
        if xy.size == 0:
            xy = xy.reshape(0, 2)
        out: dict[str, np.ndarray] = {"region": self.region_index(xy)}
        for term in self.terms:
            for name, value in term.provide(self, xy).items():
                value = np.asarray(value)
                if value.shape[:1] != (len(xy),):
                    raise ValueError(
                        f"input {name!r} of {type(term).__name__} must have first axis "
                        f"{len(xy)}, got shape {value.shape}"
                    )
                out[name] = value
        return out

    def inputs(self, xy: np.ndarray) -> dict[str, np.ndarray]:
        """Every per-location input the model needs at ``xy``.

        Always ``"region"`` ((n,) int64, -1 outside every compartment), plus
        what the terms `Term.provide`; with a trend scale also ``"trend_cell"``
        and ``"trend_w"``, the (n, 4) bilinear cells and weights of every
        location on the smoothing raster.

        Raises
        ------
        ValueError
            If a term reads an input no term provides, or a provided input
            does not have first axis n.
        """
        xy = np.asarray(xy, dtype=np.float64)
        if xy.size == 0:
            xy = xy.reshape(0, 2)
        out = self._raw_inputs(xy)
        if self._smoother is not None:
            out |= self._smoother.locate(xy)
        missing = [k for k in self.input_names if k not in out]
        if missing:
            raise ValueError(f"no term provides the inputs {missing}")
        return out

    def log_lambda_inputs(self, inputs: Mapping[str, Tensor | np.ndarray]) -> Tensor:
        """(n, T) float64 ``log lambda_c`` from per-location inputs.

        Without a trend scale, `_raw_log_lambda` of the inputs. With one, the
        model is evaluated at all nodes of the grid (one evaluation, one draw
        of a latent field), smoothed (`TrendSmoother.smooth`) and read at the
        locations from their ``"trend_cell"`` and ``"trend_w"`` inputs; a type
        not allowed in a location's region is ``-inf`` there, as without.
        """
        if self._smoother is None:
            return self._raw_log_lambda(inputs)
        for k in ("region", "trend_cell", "trend_w"):
            if k not in inputs:
                raise ValueError(f"inputs must contain {k!r} (built by inputs())")
        device = self.base.device
        r = torch.as_tensor(inputs["region"], device=device).to(torch.int64)
        if r.numel() and (r.min() < 0 or r.max() >= len(self.regions)):
            raise ValueError(f"region indices must lie in [0, {len(self.regions)})")
        nodes = self._raw_log_lambda(self._grid_inputs)  # (M, T)
        smoothed = self._smoother.smooth(nodes)  # (pairs + 1, H * W)
        out = self._smoother.read(smoothed, inputs["trend_cell"], inputs["trend_w"], r)
        allowed = self.allowed_rt[r]
        return torch.where(allowed, out, torch.full_like(out, -math.inf))

    def _raw_log_lambda(self, inputs: Mapping[str, Tensor | np.ndarray]) -> Tensor:
        """(n, T) float64 unsmoothed ``log lambda_c`` from per-location inputs.

        Differentiable with respect to the trainable parameters; ``-inf``
        where a type is not allowed, with a zero gradient there.

        Parameters
        ----------
        inputs : mapping of str to Tensor or array
            At least ``"region"`` ((n,) indices in ``[0, R)``) and every
            input a term reads, each with first axis n.

        Raises
        ------
        ValueError
            If ``"region"`` is missing, not 1-D or out of range.
        """
        device = self.base.device
        if "region" not in inputs:
            raise ValueError("inputs must contain 'region'")
        x = {k: torch.as_tensor(v, device=device) for k, v in inputs.items()}
        r = x["region"] = x["region"].to(torch.int64)
        if r.ndim != 1:
            raise ValueError(f"region must have shape (n,), got {tuple(r.shape)}")
        if r.numel() and (r.min() < 0 or r.max() >= len(self.regions)):
            raise ValueError(f"region indices must lie in [0, {len(self.regions)})")
        n, t_types = r.shape[0], len(self.vocab)
        g = torch.zeros(n, dtype=torch.float64, device=device)
        m = torch.zeros(n, t_types, dtype=torch.float64, device=device)
        for i, term in enumerate(self.terms):
            gt, mt = term(x)
            g, m = (gt.double(), mt.double()) if i == 0 else (g + gt, m + mt)
        allowed = self.allowed_rt[r]
        logits = self.log_pi + m
        logits = torch.where(allowed, logits, torch.full_like(logits, _MASKED))
        log_p = torch.log_softmax(logits, dim=1)
        out = (self.base[r] + g)[:, None] + log_p
        return torch.where(allowed, out, torch.full_like(out, -math.inf))

    @torch.no_grad()
    def log_lambda(self, xy: np.ndarray) -> np.ndarray:
        """(n, T) float64 ``log lambda_c(u)``, the `Intensity` protocol; no gradient.

        ``log_lambda_inputs(inputs(xy))`` in eval mode (a latent field at its
        posterior mean, whatever the module's mode); rows outside every
        compartment are ``-inf``.
        """
        inputs = self.inputs(xy)
        inside = inputs["region"] >= 0
        out = np.full((len(inside), len(self.vocab)), -np.inf)
        if inside.any():
            sub = {k: v[inside] for k, v in inputs.items()}
            was_training = self.training
            self.eval()
            try:
                out[inside] = self.log_lambda_inputs(sub).cpu().numpy()
            finally:
                self.train(was_training)
        return out

    @property
    def loss_weights(self) -> dict[str, float]:
        """Weights of the named loss terms of all terms, and of ``"calib"`` if on."""
        out: dict[str, float] = {}
        for term in self.terms:
            out.update(term.loss_weights)
        if self.calib_weight > 0:
            out["calib"] = self.calib_weight
        return out

    def penalty(self) -> Tensor:
        """0-dim float64 sum of the penalties of the terms."""
        total = _zero()
        for term in self.terms:
            total = total + term.penalty()
        return total

    def __repr__(self) -> str:
        n = sum(p.numel() for p in self.parameters())
        lam = torch.exp(self.base).cpu().numpy() * 1e6
        regions = ", ".join(f"{r}: {v:,.0f} /mm²" for r, v in zip(self.regions, lam))
        terms = ", ".join(type(t).__name__ for t in self.terms) or "none"
        return (
            f"GroundMarkIntensity(T={len(self.vocab)}, terms [{terms}], "
            f"{n:,} parameters; start {regions})"
        )


class GibbsModel(nn.Module):
    """An interaction and a first-order intensity, fitted together.

    Fit with ``loss = pseudo_nll(model, design) + model.penalty() /
    design.n_points``: `pseudo_nll` is the data term per point, and `penalty`
    collects the regularisers of the interaction and the intensity terms on
    the scale of the summed negative log pseudolikelihood (0 unless a
    strength of the interaction is set, see `BasisInteraction.penalty`). With terms that have
    `Term.loss_terms` (a latent field), use
    `smalti.model.likelihood.loss_terms` and `fit` with ``weights =
    model.loss_weights``.

    Parameters
    ----------
    interaction : nn.Module
        Interaction with ``vocab``: a `BasisInteraction` such as
        `LinearInteraction` or `EmbeddingInteraction`.
    intensity : Intensity
        A `GroundMarkIntensity` (trainable) or a fixed intensity such as
        `HomogeneousIntensity` (then the design's fixed log lambda is used).
    train_intensity : bool
        False freezes the intensity parameters (``requires_grad=False``), so
        that `fit` only trains the interaction (two-stage fitting).

    Raises
    ------
    ValueError
        If the vocabularies of the two parts differ.
    """

    def __init__(
        self, interaction: nn.Module, intensity: Intensity, *, train_intensity: bool = True
    ) -> None:
        super().__init__()
        if tuple(interaction.vocab) != tuple(intensity.vocab):
            raise ValueError("interaction and intensity must have the same vocab")
        self.vocab: Vocab = tuple(interaction.vocab)
        self.interaction = interaction
        self.intensity = intensity
        self.train_intensity = bool(train_intensity)
        if isinstance(intensity, nn.Module) and not self.train_intensity:
            intensity.requires_grad_(False)

    @property
    def trainable_intensity(self) -> bool:
        """Whether log lambda comes from the intensity on every call."""
        return isinstance(self.intensity, GroundMarkIntensity)

    def forward(self, n: Tensor) -> Tensor:
        """The interaction ``S`` for (m, K, T) neighbour sums."""
        return self.interaction(n)

    @property
    def loss_weights(self) -> dict[str, float]:
        """Weights of the named loss terms of the intensity terms; empty for a fixed intensity."""
        return dict(getattr(self.intensity, "loss_weights", {}))

    def penalty(self) -> Tensor:
        """0-dim float64 penalty of the interaction plus that of the intensity."""
        total = _zero()
        for part in (self.interaction, self.intensity):
            fn = getattr(part, "penalty", None)
            if callable(fn):
                total = total + fn().double()
        return total
