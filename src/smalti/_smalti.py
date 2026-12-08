"""`Smalti`: one object for the standard analysis (points + domain -> fit -> curves).

A thin wrapper around the building blocks of `smalti.model` and `smalti.pp`;
it adds no model behaviour. The defaults are those of
``examples/ntekas/fit_latent.py``, so the same settings give the same numbers.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model.basis import RadialBasis
from smalti.model.ground_mark import GibbsModel, GroundMarkIntensity, Region
from smalti.model.hardcore import HardCore, hard_core_mask
from smalti.model.interaction import (
    PENALTIES,
    BasisInteraction,
    EmbeddingInteraction,
    LinearInteraction,
    Pin,
    PinnedInteraction,
)
from smalti.model.latent import RECON_CHANNELS, Latent
from smalti.model.likelihood import GibbsDesign, gibbs_design, loss_terms, pseudo_nll
from smalti.model.quadrature import Quadrature, quadrature
from smalti.model.saturation import Saturation
from smalti.model.simulate import birth_death
from smalti.model.training import Ramp, fit
from smalti.pp.check import check_alignment
from smalti.pp.covariates import Covariates
from smalti.pp.split import Split, thin

#: Latent defaults: a tanh mark net and a mark cross-entropy of weight 5 without
#: class balancing. The cross-entropy was chosen in ``studies/latent/`` (variant A5,
#: Ntekas reference split, 3 seeds): the validation PNLL of the previous default
#: (weight 20, class-balanced) drops from 10.491 to 10.388, the fitted type shares
#: match the observed ones (the class-balancing pulled them towards uniform), and
#: the envelopes keep the Mesothelial x TA structure that a field without
#: cross-entropy loses. Tanh in the mark net improved the test PNLL over a SIREN of
#: matched capacity (see `Latent`); the poster model and the workshop paper used a
#: SIREN with ``w0 = 5`` (``latent_kw={"mark_siren_w0": 5.0}``).
LATENT_DEFAULTS = {"mark_siren_w0": None, "mark_ce_weight": 5.0, "class_balanced": False}
#: The previous latent defaults (weight 20, class-balanced cross-entropy), those of
#: Latent-rec in st-analysis notebook 68, ``examples/ntekas/fit_latent.py`` and the
#: workshop paper (Schwarzmeier & Müller, 2026). Pass them as ``latent_kw`` to
#: reproduce those fits: ``Smalti(..., latent_kw=LATENT_NB68 | {...})``.
LATENT_NB68 = {
    "mark_siren_w0": 5.0,
    "mark_ce_weight": 20.0,
    "class_balanced": True,
    "recon_channels": None,  # reconstruction weight 1 (or weights["recon"]), as then
}
#: PNLL weight of a latent fit: 0 for 150 epochs, then ramped in over 150
LATENT_RAMP = Ramp(warmup=150, ramp=150, weight=1.0)
DEFAULT_FRACS = {"fit": 0.5, "val": 0.2, "test": 0.3}
#: Default interaction basis: 8 bumps up to R = 90 µm (``studies/scales``, Part D:
#: the interaction is short-ranged and a shorter R separates it from the trend)
DEFAULT_R_MAX = 90.0
#: ``hard_core="auto"``: the exclusion radius of block ``"cell"``, cut to the
#: smallest observed distance of two cells (rounded down to 0.1 µm)
DEFAULT_HARD_CORE_UM = 8.4
#: ``latent_kw["private_dims"]`` by default when the pattern has a block ``"microbe"``
DEFAULT_PRIVATE_DIMS = {"microbe": 16}
#: Offset of the seed of a built `EmbeddingInteraction` from ``Smalti.seed``
INTERACTION_SEED_OFFSET = 2


def interaction_seed(seed: int) -> int:
    """Seed of the `EmbeddingInteraction` a `Smalti` with ``seed`` builds: ``seed + 2``.

    Deterministic, and never the seed of the latent field (``seed`` itself), so
    the two networks do not start from the same random stream. Seed 0 gives 2,
    the default of `EmbeddingInteraction`, so fits with the default seed are
    those from before the seed was passed on.
    """
    return int(seed) + INTERACTION_SEED_OFFSET


_FORMAT = "smalti.Smalti/1"


class Smalti:
    """Points and a domain in, a fitted marked Gibbs model out.

    Builds the split, the quadrature, the interaction and the first-order
    intensity from the building blocks, fits them jointly with early stopping
    on the ``"val"`` part, and gives the PNLL per part, the pair potentials,
    pins, simulation and saving. Everything is the existing smalti code
    (`quadrature`, `gibbs_design`, `fit`, `pseudo_nll`, ...). The defaults are
    the model of the ml4spatialbio workshop poster (smalti v0.2.0) with a tanh
    instead of a SIREN mark net: with ``covariates`` (e.g.
    `smalti.pp.expression_field`), ``Smalti(pattern, domain, support,
    covariates=cov, split=split, latent_kw={"mark_siren_w0": 5.0})`` is that
    model. Only the split is the dataset's own (the poster used the fixed split
    of the st-analysis export; the default is a random thinning).

    Parameters
    ----------
    pattern : PointPattern
        The whole pattern, before splitting.
    domain : Domain
        The observation window with its compartments.
    support : mapping of str to str or sequence of str
        Compartment name(s) per block, as in `quadrature`.
    hard_core : HardCore, mapping of str to float, "auto" or None
        Exclusion radius per block (a mapping becomes ``HardCore(mapping)``);
        checked on the whole ``pattern``. ``"auto"`` (default): 8.4 µm for
        the block ``"cell"`` if the pattern has one, but below the smallest
        distance of two cells of ``pattern`` (rounded down to 0.1 µm; a
        warning says so, e.g. 7.6 µm on the tumour section E514, whose closest
        cells lie 7.66 µm apart); no other block has one. None: no hard core.
    intensity : {"auto", "region", "latent"}
        ``"region"``: one level per compartment (`Region`). ``"latent"``: a
        latent field on ``covariates`` (`Latent`). ``"auto"`` (default):
        ``"latent"`` if ``covariates`` are given, else ``"region"``.
    interaction : {"embedding", "linear"} or BasisInteraction
        `EmbeddingInteraction` (its default widths and seed) or
        `LinearInteraction`, both with ``basis`` and ``saturation``; or an
        interaction object, used as given (its vocab must be that of the
        pattern, its basis ``basis``; its own saturation applies).
    covariates : Covariates or callable, optional
        Required for ``intensity="latent"``, not allowed otherwise. A callable
        is called as ``covariates(quad, split)``; the result must be on the
        nodes of ``quad``.
    split : Split or mapping of str to float, optional
        A `Split` of ``pattern``, or fractions for ``thin(pattern, fracs,
        seed=seed)``; default ``{"fit": 0.5, "val": 0.2, "test": 0.3}``. Must
        have ``"fit"`` and ``"val"`` (early stopping).
    basis : RadialBasis, optional
        Default ``RadialBasis.quadratic(90.0, 8)`` (R = 90 µm), or the basis
        of an ``interaction`` object. ``RadialBasis.quadratic(120.0, 8)`` is the
        basis of the workshop paper (Schwarzmeier & Müller, 2026).
    saturation : Saturation or None or "default"
        ``"default"`` is ``Saturation(3.0, "soft")``; None leaves ``S``
        unbounded.
    spacing_um : float
        Node spacing of the quadrature.
    latent_kw : mapping, optional
        Keyword arguments of `Latent`, over the defaults `LATENT_DEFAULTS`
        (``mark_siren_w0=None``, a tanh mark net; ``mark_ce_weight=5``,
        ``class_balanced=False``); ``{"mark_siren_w0": 5.0}`` gives the SIREN
        mark net of the poster model;
        `LATENT_NB68` are the previous ones (weight 20, class-balanced), for
        reproducing st-analysis nb68 and the workshop paper. Two defaults
        depend on the data and are resolved here (and saved): ``private_dims``
        is ``{"microbe": 16}`` if the pattern has a block ``"microbe"``, else
        none; ``recon_channels`` is 9 (reconstruction weight ``9 / F``, see
        `Latent`) unless ``weights["recon"]`` is given.
    calib_weight : float, optional
        Mass calibration weight of `GroundMarkIntensity`; default 1.0 for
        ``"latent"``, 0 for ``"region"``.
    ridge, group, smooth, ridge_curve, group_curve : float
        Penalty strengths on the interaction curves, >= 0; 0 (none) by
        default. Passed to the interaction (see `BasisInteraction.penalty`);
        for an interaction object set them on the object instead. The fit
        minimises ``pseudo_nll + penalty / n_fit`` with ``n_fit`` the number
        of points in the fit part, so a strength means the same for any
        number of points.
    mask_hard_core : bool or {"centre", "half_width"}
        Fix at 0 the coefficients of the bumps inside the hard core of each
        pair with one (`hard_core_mask`; True means ``"centre"``); pairs
        without a hard core keep all bumps. False (default): no mask. Needs
        ``hard_core``; for an interaction object set ``coef_mask`` on it
        instead.
    trend_scale_um : float, optional
        Fix the spatial scale of the trend (Region or latent): its final
        ``log lambda_c`` is smoothed with a Gaussian kernel of this standard
        deviation (µm) on the quadrature grid, within every region of the
        domain and per support with an edge correction, and every point reads
        the smoothed grid of its own region bilinearly (see
        `GroundMarkIntensity`). The boundaries of the domain stay sharp, so a
        density that jumps there (microbes at the lumen) does not leak across. Fitting, PNLL, fields, type prediction and
        simulation all use the smoothed trend. None (default): no smoothing.
    seed : int
        Seed of the split (if drawn), of the model's initial weights (built
        inside ``torch.random.fork_rng`` after ``torch.manual_seed(seed)``) and
        of the fit (``torch.manual_seed(seed)`` before it). A built
        `EmbeddingInteraction` gets ``seed + 2`` (`interaction_seed`; 2 for the
        default seed 0, the class default), the latent field ``seed``; an
        interaction object keeps its own seed. A `LinearInteraction` starts at
        zero, so a Region fit with it does not depend on the seed.

    Attributes
    ----------
    pattern, domain, support, split, quad, basis, hard_core
        The inputs and what was built from them.
    model : GibbsModel
        Interaction and intensity.
    trace_ : pd.DataFrame or None
        The trace of the last `fit`; None before.

    Raises
    ------
    ValueError
        For an unknown option, a split without ``"fit"`` or ``"val"``, missing
        or misplaced covariates, covariates on other nodes, or an interaction
        object with another vocab or basis.
    TypeError
        If ``interaction`` is neither a known name nor a `BasisInteraction`,
        or is a `PinnedInteraction` (use `pin`).

    Examples
    --------
    >>> sm = Smalti(pp, domain, {"cell": "tissue", "microbe": ["tissue", "lumen"]},
    ...             hard_core={"cell": 8.4})
    >>> sm.fit()
    >>> sm.pnll()
    {'fit': ..., 'val': ..., 'test': ...}
    >>> phi = sm.profile(("cell", "T cells"), ("microbe", "Duncaniella"), np.linspace(0, 120, 241))
    >>> sm.pin([(("cell", "T cells"), ("microbe", "Duncaniella"), 30.0, 0.0)])
    >>> sm.save("analysis.pt"); sm2 = Smalti.load("analysis.pt")
    """

    def __init__(
        self,
        pattern: PointPattern,
        domain: Domain,
        support: Mapping[str, str | Sequence[str]],
        *,
        hard_core: HardCore | Mapping[str, float] | Literal["auto"] | None = "auto",
        intensity: Literal["auto", "region", "latent"] = "auto",
        interaction: Literal["embedding", "linear"] | BasisInteraction = "embedding",
        covariates: Covariates | Callable[[Quadrature, Split], Covariates] | None = None,
        split: Split | Mapping[str, float] | None = None,
        basis: RadialBasis | None = None,
        saturation: Saturation | None | Literal["default"] = "default",
        spacing_um: float = 20.0,
        latent_kw: Mapping | None = None,
        calib_weight: float | None = None,
        ridge: float = 0.0,
        group: float = 0.0,
        smooth: float = 0.0,
        ridge_curve: float = 0.0,
        group_curve: float = 0.0,
        mask_hard_core: bool | Literal["centre", "half_width"] = False,
        seed: int = 0,
        trend_scale_um: float | None = None,
    ) -> None:
        if intensity == "auto":
            intensity = "latent" if covariates is not None else "region"
        if intensity not in ("region", "latent"):
            raise ValueError(f"intensity must be 'auto', 'region' or 'latent', got {intensity!r}")
        if isinstance(interaction, str) and interaction not in ("embedding", "linear"):
            raise ValueError(
                f"interaction must be 'embedding', 'linear' or a BasisInteraction, "
                f"got {interaction!r}"
            )
        if not isinstance(interaction, (str, BasisInteraction)):
            raise TypeError(
                f"interaction must be 'embedding', 'linear' or a BasisInteraction, "
                f"got {type(interaction).__name__}"
            )
        if intensity == "region" and covariates is not None:
            raise ValueError("covariates are for intensity='latent'; the Region model has none")
        if intensity == "latent" and covariates is None:
            raise ValueError("intensity='latent' needs covariates")
        if intensity == "region" and latent_kw:
            raise ValueError("latent_kw is for intensity='latent'")
        if isinstance(saturation, str) and saturation != "default":
            raise ValueError(
                f"saturation must be a Saturation, None or 'default', got {saturation!r}"
            )
        if isinstance(interaction, PinnedInteraction):
            raise TypeError("pass the unpinned interaction and use Smalti.pin")
        self._penalty_kw = dict(
            zip(PENALTIES, (ridge, group, smooth, ridge_curve, group_curve), strict=True)
        )
        if isinstance(interaction, BasisInteraction) and any(self._penalty_kw.values()):
            raise ValueError(
                f"{', '.join(PENALTIES)} are for interaction='embedding' or 'linear'; "
                "set them on the interaction object instead"
            )
        if mask_hard_core is True:
            mask_hard_core = "centre"
        if mask_hard_core not in (False, "centre", "half_width"):
            raise ValueError(
                f"mask_hard_core must be True, False, 'centre' or 'half_width', "
                f"got {mask_hard_core!r}"
            )
        if mask_hard_core and hard_core is None:
            raise ValueError("mask_hard_core needs a hard_core")
        if mask_hard_core and isinstance(interaction, BasisInteraction):
            raise ValueError(
                "mask_hard_core is for interaction='embedding' or 'linear'; "
                "set coef_mask on the interaction object instead"
            )
        self.mask_hard_core = mask_hard_core
        self.trend_scale_um = None if trend_scale_um is None else float(trend_scale_um)

        self.pattern = pattern
        self.domain = domain
        self.support = {b: v if isinstance(v, str) else tuple(v) for b, v in support.items()}
        self.seed = int(seed)
        self.intensity_kind = intensity
        self.spacing_um = float(spacing_um)
        self.latent_kw = _thaw(latent_kw or {})  # plain dicts (picklable)
        if intensity == "latent":  # resolve the pattern-dependent defaults, so save stores them
            if "private_dims" not in self.latent_kw:
                has_microbes = "microbe" in pattern.blocks
                self.latent_kw["private_dims"] = dict(DEFAULT_PRIVATE_DIMS) if has_microbes else {}
            if "recon_channels" not in self.latent_kw and "recon" not in self.latent_kw.get(
                "weights", {}
            ):
                self.latent_kw["recon_channels"] = float(RECON_CHANNELS)
        self.calib_weight = float(
            calib_weight if calib_weight is not None else (1.0 if intensity == "latent" else 0.0)
        )

        if isinstance(hard_core, str):
            if hard_core != "auto":
                raise ValueError(
                    f"hard_core must be 'auto', None, a mapping or a HardCore, got {hard_core!r}"
                )
            hard_core = _auto_hard_core(pattern)
        if isinstance(hard_core, Mapping):
            hard_core = HardCore(hard_core)
        self.hard_core = hard_core
        if hard_core is not None:
            hard_core.check(pattern)
        check_alignment(pattern, domain, self.support)  # warns; filters nothing

        if split is None:
            split = thin(pattern, DEFAULT_FRACS, seed=self.seed)
        elif isinstance(split, Mapping):
            split = thin(pattern, split, seed=self.seed)
        elif not isinstance(split, Split):
            raise ValueError(f"split must be a Split or a mapping, got {type(split).__name__}")
        if "val" not in split.names:
            raise ValueError(
                f"the split needs a 'val' part for early stopping; it has {list(split.names)}"
            )
        self.split = split
        fit_pp = split.fit
        self.quad = quadrature(domain, fit_pp, self.support, spacing_um=self.spacing_um)

        if isinstance(interaction, BasisInteraction):
            if tuple(interaction.vocab) != tuple(fit_pp.vocab):
                raise ValueError("the interaction's vocab differs from the pattern's")
            if basis is None:
                basis = interaction.basis
            elif not _same_basis(basis, interaction.basis):
                raise ValueError("the interaction's basis differs from basis")
        self.basis = RadialBasis.quadratic(DEFAULT_R_MAX, 8) if basis is None else basis
        self.saturation = Saturation(3.0, "soft") if saturation == "default" else saturation
        self.interaction_kind = interaction if isinstance(interaction, str) else "object"

        cov = None
        if intensity == "latent":
            cov = covariates(self.quad, split) if callable(covariates) else covariates
            if not isinstance(cov, Covariates):
                raise ValueError(f"covariates must give a Covariates, got {type(cov).__name__}")
            if not _same_nodes(cov.quad, self.quad):
                raise ValueError(
                    "the covariates are on other nodes than the quadrature "
                    f"({len(cov.quad.xy):,} vs {len(self.quad.xy):,} nodes, spacing "
                    f"{cov.quad.spacing_um:g} vs {self.quad.spacing_um:g} µm); build them on "
                    "Smalti's quad, e.g. pass a callable covariates(quad, split)"
                )
        self.covariates = cov

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            if intensity == "latent":
                terms = [Latent(cov, seed=self.seed, **(LATENT_DEFAULTS | self.latent_kw))]
            else:
                terms = [Region()]
            inter = (
                interaction
                if isinstance(interaction, BasisInteraction)
                else self._make_interaction(interaction)
            )
            self.model = GibbsModel(
                inter,
                GroundMarkIntensity.from_pattern(
                    fit_pp,
                    domain,
                    self.support,
                    quad=self.quad,
                    terms=terms,
                    calib_weight=self.calib_weight,
                    trend_scale_um=trend_scale_um,
                ),
            )
        self._base: BasisInteraction = inter
        self._pins: list[Pin] = []
        self._designs: dict[str, GibbsDesign] = {}
        self.trace_: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # building blocks

    def _make_interaction(self, kind: str) -> BasisInteraction:
        cls = EmbeddingInteraction if kind == "embedding" else LinearInteraction
        mask = None
        if self.mask_hard_core:
            mask = hard_core_mask(
                self.split.fit.vocab, self.basis, self.hard_core, rule=self.mask_hard_core
            )
        extra = {"seed": interaction_seed(self.seed)} if cls is EmbeddingInteraction else {}
        return cls(
            self.split.fit.vocab,
            self.basis,
            saturation=self.saturation,
            coef_mask=mask,
            **self._penalty_kw,
            **extra,
        )

    def design(self, part: str) -> GibbsDesign:
        """The `gibbs_design` of one part of the split, built on first use and cached.

        The designs depend on the basis and the intensity, not on the
        interaction, so pinning keeps them.
        """
        if part not in self._designs:
            self._designs[part] = gibbs_design(
                self.split[part],
                self.split.fit,
                self.quad,
                self.basis,
                self.model.intensity,
                offset=self.split.offset(part),
                domain=self.domain,
                support=self.support,
                hard_core=self.hard_core,
            )
        return self._designs[part]

    # ------------------------------------------------------------------
    # fit and evaluation

    def fit(
        self,
        epochs: int = 500,
        lr: float = 0.01,
        *,
        early_stopping: bool = True,
        weight_decay_latent: float = 0.0,
        log_every: int = 0,
        **fit_kw: Any,
    ) -> pd.DataFrame:
        """Fit interaction and intensity jointly, early stopping on ``"val"``.

        ``torch.manual_seed(seed)``, then `fit`. Region: loss ``pseudo_nll +
        penalty / n_fit`` (``n_fit`` points in the fit part). Latent: the
        named `loss_terms` (which divide the penalty the same way) with
        ``model.loss_weights``, the PNLL ramped in by ``Ramp(150, 150, 1.0)``
        and the epoch selected from the end of the ramp on. ``fit_kw`` go to
        `fit` and override these defaults (e.g. ``pp_weight``,
        ``select_from``).

        Parameters
        ----------
        epochs : int
            Number of Adam steps.
        lr : float
            Learning rate.
        early_stopping : bool
            True (default): keep the parameters of the epoch with the smallest
            ``"val"`` PNLL. False: keep those of the last epoch
            (``restore_best=False``); the trace then marks the last epoch as
            selected.
        weight_decay_latent : float
            Adam's L2 penalty on the parameters of the latent field only (see
            `fit`); 0 (default) leaves them as all others. Needs
            ``intensity="latent"`` when > 0.
        log_every : int
            Print a line every ``log_every`` epochs; 0 prints nothing.

        Returns
        -------
        pd.DataFrame
            The trace, also kept as ``trace_``.
        """
        model = self.model
        d_fit, d_val = self.design("fit"), self.design("val")
        kw: dict = {"lr": lr, "epochs": epochs, "log_every": log_every}
        if weight_decay_latent:
            kw["weight_decay_latent"] = weight_decay_latent
        if not early_stopping:
            kw["restore_best"] = False
        if self.intensity_kind == "latent":
            kw |= {
                "weights": model.loss_weights,
                "pp_weight": LATENT_RAMP,
                "select_from": LATENT_RAMP.ready,
            }

            def loss():
                return loss_terms(model, d_fit)
        else:

            def loss():
                return pseudo_nll(model, d_fit) + model.penalty() / max(d_fit.n_points, 1)

        torch.manual_seed(self.seed)
        kw |= fit_kw
        trace = fit(model, loss, lambda: pseudo_nll(model, d_val), **kw)
        if not kw.get("restore_best", True):
            trace["best"] = trace.epoch == trace.epoch.max()  # the parameters kept
        self.trace_ = trace
        return self.trace_

    def pnll(self, parts: Sequence[str] | None = None) -> dict[str, float]:
        """PNLL per point on each part (a latent field at its posterior mean).

        Parameters
        ----------
        parts : sequence of str, optional
            Parts of the split; all by default.
        """
        parts = self.split.names if parts is None else tuple(parts)
        self.model.eval()
        with torch.no_grad():
            return {p: pseudo_nll(self.model, self.design(p)).item() for p in parts}

    def profile(
        self,
        type_a: tuple[str, str],
        type_b: tuple[str, str],
        r: np.ndarray | Sequence[float] | float,
    ) -> np.ndarray:
        """Pair potential ``phi(r)`` of two types, unsaturated, without hard core.

        Returns
        -------
        np.ndarray
            (n,) ``phi`` at the distances ``r`` (µm).
        """
        vocab = list(self.split.fit.vocab)
        idx = []
        for t in (type_a, type_b):
            if tuple(t) not in vocab:
                raise ValueError(f"unknown type {t!r}; types are (block, mark) of the vocab")
            idx.append(vocab.index(tuple(t)))
        return self.model.interaction.profile(r)[:, idx[0], idx[1]]

    # ------------------------------------------------------------------
    # pins

    def pin(self, pins: Sequence[Pin]) -> None:
        """Add pins ``(type_a, type_b, r_um, value)``; see `PinnedInteraction`.

        The interaction becomes a `PinnedInteraction` over the unpinned one
        with all pins so far.
        """
        new = self._pins + [tuple(p) for p in pins]
        self.model.interaction = PinnedInteraction(self._base, new)
        self._pins = list(self.model.interaction.pins)

    def unpin(self) -> None:
        """Remove all pins (the trained parameters of the interaction stay)."""
        self.model.interaction = self._base
        self._pins = []

    @property
    def pins(self) -> list[Pin]:
        """The current pins."""
        return list(self._pins)

    # ------------------------------------------------------------------
    # simulation

    def simulate(self, **kw: Any) -> tuple[PointPattern, pd.DataFrame]:
        """`birth_death` of the model; returns ``(pattern, trace)``.

        Defaults: ``quad=self.quad``, ``pattern=split.fit`` (vocabulary and
        conditioning pattern of the fit), ``hard_core=self.hard_core``,
        ``rng=np.random.default_rng(seed)``; every keyword of `birth_death`
        overrides them.
        """
        args = {
            "quad": self.quad,
            "pattern": self.split.fit,
            "hard_core": self.hard_core,
            "rng": np.random.default_rng(self.seed),
        } | kw
        self.model.eval()
        return birth_death(self.model, **args)

    # ------------------------------------------------------------------
    # evaluation

    def envelope(
        self,
        statistic: Literal["G", "K", "L", "g", "pcf"] = "pcf",
        pairs: Sequence | None = None,
        n_sim: int = 39,
        r: np.ndarray | Sequence[float] | None = None,
        *,
        correction: str | None = None,
        bandwidth: float | None = None,
        part: str = "fit",
        alpha: float = 0.05,
        r_range: tuple[float, float] | None = None,
        seed: int = 0,
        n_jobs: int | None = None,
        simulated: Sequence[PointPattern] | None = None,
        **birth_death_kw: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Envelope of a summary statistic from simulations of the model.

        A thin wrapper: `smalti.evaluate.simulate_many` (``n_sim`` chains),
        the statistic of `smalti.evaluate.stats` on the part ``part`` of the
        split and on every simulation, and `smalti.evaluate.envelope`.

        Parameters
        ----------
        statistic : {"G", "K", "L", "g", "pcf"}
            `nearest_neighbour_G`, `k_function`, `l_function`, or
            `pair_correlation` for both ``"g"`` and ``"pcf"``.
        pairs : sequence of (type, type)
            Types as ``(block, mark)``, a unique mark or ``"block:<name>"``.
        n_sim : int
            Number of simulations (ignored with ``simulated``); 39 by default
            (smallest p of the rank test ``1 / (n_sim + 1) = 0.025``), enough
            for one pair at ``alpha = 0.05`` and affordable on a whole section.
            For a Benjamini-Hochberg correction over many pairs use more:
            `smalti.evaluate.envelope` warns and names the number needed
            (199 for 10 pairs at 0.05).
        r : array, optional
            Distances; by default `smalti.evaluate.stats.default_r` per pair.
        correction : str, optional
            Edge correction; the default of the statistic.
        bandwidth : float, optional
            Kernel half-width of ``"pcf"``.
        part : str
            The observed pattern: ``"fit"`` (default) is at the intensity the
            model simulates. Another part is thinned with another fraction, so
            the simulations have another density than the observed pattern and
            the comparison is biased; a warning says so.
        alpha, r_range
            See `smalti.evaluate.envelope`.
        seed, n_jobs, **birth_death_kw
            See `smalti.evaluate.simulate_many`. By default the simulations
            use all available cores; limit them with ``n_jobs`` or the
            environment variable ``SMALTI_JOBS``.
        simulated : sequence of PointPattern, optional
            Simulations to reuse (e.g. for several statistics).

        Returns
        -------
        curves, tests : pd.DataFrame
            See `smalti.evaluate.envelope`.

        Examples
        --------
        >>> curves, tests = sm.envelope("pcf", [("block:cell", "block:cell")])
        >>> sm.pl.envelope(curves, tests)
        """
        from functools import partial

        from smalti.evaluate import envelopes, stats

        funcs = {
            "G": stats.nearest_neighbour_G,
            "K": stats.k_function,
            "L": stats.l_function,
            "g": stats.pair_correlation,
            "pcf": stats.pair_correlation,
        }
        if statistic not in funcs:
            raise ValueError(f"statistic must be one of {list(funcs)}, got {statistic!r}")
        if not pairs:
            raise ValueError("give the pairs of types, e.g. [('block:cell', 'block:cell')]")
        if part != "fit":
            import warnings

            warnings.warn(
                f"part={part!r}: the simulations have the density of the fit part "
                f"({self.split.fracs.get('fit', float('nan')):g} of the points), the "
                f"{part!r} part another thinning ({self.split.fracs.get(part, float('nan')):g}); "
                "the comparison is biased, use part='fit'",
                stacklevel=2,
            )
        kw = {"domain": self.domain, "support": self.support, "pairs": pairs, "r": r}
        if correction is not None:
            kw["correction"] = correction
        if statistic != "G":
            kw["bandwidth"] = bandwidth
        stat = partial(funcs[statistic], **kw)
        if simulated is None:
            simulated = envelopes.simulate_many(
                self, n_sim, seed=seed, n_jobs=n_jobs, **birth_death_kw
            )
        return envelopes.envelope(stat, self.split[part], simulated, alpha=alpha, r_range=r_range)

    def mark_accuracy(
        self,
        part: str = "test",
        by: Literal["compartment"] | None = None,
        top_k: Sequence[int] = (1, 3, 5),
        within: Literal["block", "all"] = "block",
    ) -> pd.DataFrame:
        """Accuracy of the type prediction ``p(c | u)`` against the base rate.

        See `smalti.evaluate.mark_accuracy`; ``within="all"`` ranks the types
        of all blocks allowed at the point.

        Examples
        --------
        >>> sm.mark_accuracy("test", by="compartment")
        """
        from smalti.evaluate.marks import mark_accuracy

        return mark_accuracy(self, part, by=by, top_k=top_k, within=within)

    def block_accuracy(
        self, part: str = "test", by: Literal["compartment"] | None = None
    ) -> pd.DataFrame:
        """Accuracy of the block prediction ``p(B | u)`` where two or more blocks are allowed.

        See `smalti.evaluate.block_accuracy`.

        Examples
        --------
        >>> sm.block_accuracy("test", by="compartment")
        """
        from smalti.evaluate.marks import block_accuracy

        return block_accuracy(self, part, by=by)

    # ------------------------------------------------------------------
    # trend and latent field

    def fields(self, *, scale: str = "fit") -> pd.DataFrame:
        """The fitted trend ``lambda_c(u)`` (and ``z(u)``) at the nodes; see `smalti.tl.fields`.

        Examples
        --------
        >>> f = sm.fields()
        """
        from smalti import tl

        return tl.fields(self, scale=scale)

    def latent_umap(self, **kw: Any) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """UMAP of the latent field at the nodes; see `smalti.tl.latent_umap`.

        Raises
        ------
        ValueError
            For a model without a latent field.

        Examples
        --------
        >>> emb = sm.latent_umap(seed=0)
        """
        from smalti import tl

        return tl.latent_umap(self, **kw)

    def latent_clusters(self, **kw: Any) -> tuple[np.ndarray, pd.DataFrame]:
        """Clusters of the latent field, numbered along its PC1; see `smalti.tl.latent_clusters`.

        Raises
        ------
        ValueError
            For a model without a latent field.

        Examples
        --------
        >>> labels, table = sm.latent_clusters(k=8, embedding=sm.latent_umap())
        """
        from smalti import tl

        return tl.latent_clusters(self, **kw)

    # ------------------------------------------------------------------
    # save / load

    def save(self, path: str | Path) -> None:
        """Write everything to rebuild this object with `load` (``torch.save`` of a dict).

        Pattern, domain, support, split assignment, settings, covariate
        values, the parameters, the trace and the pins; not the designs, which
        `load` rebuilds. Only plain types and tensors, so `load` reads it with
        ``weights_only=True``. An interaction object is saved only if it is a
        `LinearInteraction` or an `EmbeddingInteraction`.
        """
        base = self._base
        if type(base) is LinearInteraction:
            inter = {"class": "linear"}
        elif type(base) is EmbeddingInteraction:
            inter = {
                "class": "embedding",
                "embed_dim": base.embed_dim,
                "hidden_pair": list(base.hidden_pair),
                "seed": base.seed,
            }
        else:
            raise NotImplementedError(f"cannot save a {type(base).__name__} interaction")
        inter["saturation"] = _sat_dict(base.saturation)
        inter |= base.penalty_strengths
        mask = base._mask_array()
        inter["coef_mask"] = None if mask is None else torch.as_tensor(mask)
        cov = self.covariates
        state = {
            "format": _FORMAT,
            "pattern": _pattern_dict(self.pattern),
            "domain": {
                "labels": torch.as_tensor(np.asarray(self.domain.labels)),
                "px_um": self.domain.px_um,
                "origin": list(self.domain.origin),
                "names": dict(self.domain.names),
                "name": self.domain.name,
            },
            "support": {b: v if isinstance(v, str) else list(v) for b, v in self.support.items()},
            "split": {
                "assignment": torch.as_tensor(np.asarray(self.split.assignment)),
                "names": list(self.split.names),
                "fracs": dict(self.split.fracs),
                "seed": self.split.seed,
                "groups": None
                if self.split.groups is None
                else _array_dict(np.asarray(self.split.groups)),
            },
            "settings": {
                "intensity": self.intensity_kind,
                "interaction": inter,
                "hard_core": None
                if self.hard_core is None
                else {"r0": dict(self.hard_core.r0), "penalty": self.hard_core.penalty},
                "basis": {
                    "centres": self.basis.centres.tolist(),
                    "widths": self.basis.widths.tolist(),
                    "r_max": self.basis.r_max,
                },
                "spacing_um": self.spacing_um,
                "latent_kw": _plain(self.latent_kw),
                # the defaults latent_kw was applied over (they changed once; files
                # without this key were written under LATENT_NB68)
                "latent_defaults": _plain(LATENT_DEFAULTS),
                "calib_weight": self.calib_weight,
                "seed": self.seed,
                "mask_hard_core": self.mask_hard_core,
                "trend_scale_um": self.trend_scale_um,
            },
            "covariates": None
            if cov is None
            else {"values": torch.as_tensor(cov.values), "names": list(cov.names)},
            "interaction_state": base.state_dict(),
            "intensity_state": self.model.intensity.state_dict(),
            "trace": None if self.trace_ is None else self.trace_.to_dict("list"),
            "pins": [[list(a), list(b), r, v] for a, b, r, v in self._pins],
        }
        torch.save(state, path)

    @classmethod
    def load(cls, path: str | Path) -> Smalti:
        """Rebuild a `Smalti` written by `save`."""
        state = torch.load(path, weights_only=True)
        if state.get("format") != _FORMAT:
            raise ValueError(f"{path} is not a file written by Smalti.save")
        s = state["settings"]
        pattern = _pattern_from(state["pattern"])
        dom = state["domain"]
        domain = Domain(
            dom["labels"].numpy(),
            px_um=dom["px_um"],
            origin=tuple(dom["origin"]),
            names={int(k): v for k, v in dom["names"].items()},
            name=dom["name"],
        )
        sp = state["split"]
        split = Split(
            pattern,
            sp["assignment"].numpy(),
            tuple(sp["names"]),
            sp["fracs"],
            sp["seed"],
            None if sp["groups"] is None else _array_from(sp["groups"]),
        )
        latent_kw = s["latent_kw"]
        if s["intensity"] == "latent":
            # the defaults of the time of saving, so a file loads as it was fitted
            latent_kw = dict(s.get("latent_defaults", LATENT_NB68)) | dict(latent_kw)
            # files from before v0.2.0 resolved neither key: no private columns
            # unless given, and reconstruction weight 1 unless given
            latent_kw.setdefault("private_dims", {})
            if "recon" not in latent_kw.get("weights", {}):
                latent_kw.setdefault("recon_channels", None)
        hc = s["hard_core"]
        basis = RadialBasis(np.array(s["basis"]["centres"]), np.array(s["basis"]["widths"]),
                            s["basis"]["r_max"])  # fmt: skip
        it = s["interaction"]
        sat = _sat_from(it["saturation"])
        pen = {k: float(it.get(k, 0.0)) for k in PENALTIES}  # 0 where an old file has none
        mask = it.get("coef_mask")  # None in old files: no mask
        pen["coef_mask"] = None if mask is None else mask.numpy()
        if it["class"] == "linear":
            inter = LinearInteraction(split.fit.vocab, basis, saturation=sat, **pen)
        else:
            inter = EmbeddingInteraction(
                split.fit.vocab,
                basis,
                saturation=sat,
                **pen,
                embed_dim=it["embed_dim"],
                hidden_pair=tuple(it["hidden_pair"]),
                seed=it["seed"],
            )
        cov = state["covariates"]
        covariates = None
        if cov is not None:
            names = tuple(cov["names"])
            values = cov["values"].numpy()

            def covariates(quad, split, names=names, values=values):
                return Covariates(values, names, quad)

        out = cls(
            pattern,
            domain,
            state["support"],
            hard_core=None if hc is None else HardCore(hc["r0"], hc["penalty"]),
            intensity=s["intensity"],
            interaction=inter,
            covariates=covariates,
            split=split,
            basis=basis,
            spacing_um=s["spacing_um"],
            latent_kw=latent_kw,
            calib_weight=s["calib_weight"],
            seed=s["seed"],
            trend_scale_um=s.get("trend_scale_um"),  # None in files from before the option
        )
        out.interaction_kind = it["class"]
        out.mask_hard_core = s.get("mask_hard_core", False)
        out._base.load_state_dict(state["interaction_state"])
        out.model.intensity.load_state_dict(state["intensity_state"])
        if state["trace"] is not None:
            out.trace_ = pd.DataFrame(state["trace"])
        if state["pins"]:
            out.pin([(tuple(a), tuple(b), r, v) for a, b, r, v in state["pins"]])
        return out

    # ------------------------------------------------------------------
    # comparison

    def curves(self, r: np.ndarray | Sequence[float] | None = None) -> pd.DataFrame:
        """``phi(r)`` of every type pair, from ``sm.hard_core`` on; see `smalti.compare.curves`."""
        from smalti import compare

        return compare.curves(self, r)

    # ------------------------------------------------------------------
    # plots

    @property
    def pl(self) -> _SmaltiPlots:
        """The plots of `smalti.pl`, with the data of this object filled in."""
        return _SmaltiPlots(self)

    def __repr__(self) -> str:
        fit_pp = self.split.fit
        counts = ", ".join(f"{n} {len(self.split[n].xy):,}" for n in self.split.names)
        inter = type(self._base).__name__ + (f" + {len(self._pins)} pins" if self._pins else "")
        lines = [
            (
                f"Smalti({self.pattern.n:,} points, {fit_pp.n_types} types in "
                f"{len(fit_pp.blocks)} blocks; split {counts})"
            ),
            f"  intensity {self.intensity_kind}, {inter}, {self.saturation}"
            + self._base._repr_penalty()
            + (f", hard-core mask ({self.mask_hard_core})" if self.mask_hard_core else ""),
        ]
        if self.trace_ is None:
            lines.append("  not fitted")
        else:
            best = self.trace_.epoch[self.trace_.best] if "best" in self.trace_ else None
            sel = "" if best is None or best.empty else f", selected epoch {int(best.iloc[0])}"
            pn = ", ".join(f"{k} {v:.5f}" for k, v in self.pnll().items())
            lines.append(f"  fitted, {int(self.trace_.epoch.max())} epochs{sel}; PNLL {pn}")
        return "\n".join(lines)


# ----------------------------------------------------------------------
# helpers


class _SmaltiPlots:
    """`smalti.pl` with the data of a `Smalti` filled in (``sm.pl``); no drawing here."""

    def __init__(self, sm: Smalti) -> None:
        self._sm = sm

    def pattern(self, **kw):
        """`smalti.pl.pattern` of ``sm.pattern`` on ``sm.domain``."""
        from smalti import pl

        return pl.pattern(self._sm.pattern, self._sm.domain, **kw)

    def domain(self, **kw):
        """`smalti.pl.domain` of ``sm.domain`` with ``sm.pattern``."""
        from smalti import pl

        return pl.domain(self._sm.domain, self._sm.pattern, **kw)

    def interaction(self, pairs, **kw):
        """`smalti.pl.interaction` of ``sm.model.interaction`` with ``sm.hard_core``."""
        from smalti import pl

        return pl.interaction(
            self._sm.model.interaction, pairs, **({"hard_core": self._sm.hard_core} | kw)
        )

    def trace(self, **kw):
        """`smalti.pl.trace` of ``sm.trace_``, the end of the ramp marked for a latent fit.

        Raises
        ------
        ValueError
            Before `Smalti.fit`.
        """
        from smalti import pl

        sm = self._sm
        if sm.trace_ is None:
            raise ValueError("not fitted yet; call fit() first")
        select_from = LATENT_RAMP.ready if sm.intensity_kind == "latent" else None
        return pl.trace(sm.trace_, **({"select_from": select_from} | kw))

    def interaction_heatmap(self, *, window=None, sizes=None, n_x: int = 400, **kw):
        """`smalti.pl.interaction_heatmap` of `smalti.compare.interaction_strength` of ``sm``.

        ``window``, ``sizes`` and ``n_x`` go to `interaction_strength` (with
        ``hard_core=sm.hard_core``), ``**kw`` to the heatmap.
        """
        from smalti import compare, pl

        table = compare.interaction_strength(
            self._sm, window=window, sizes=sizes, hard_core=self._sm.hard_core, n_x=n_x
        )
        return pl.interaction_heatmap(table, **kw)

    def field(self, column: str, *, fields: pd.DataFrame | None = None, **kw):
        """`smalti.pl.field` of a column of ``sm.fields()`` (or ``fields``) on ``sm.domain``."""
        from smalti import pl

        f = self._sm.fields() if fields is None else fields
        return pl.field(f, column, **({"domain": self._sm.domain} | kw))

    def dominant(self, block: str, *, fields: pd.DataFrame | None = None, **kw):
        """`smalti.pl.dominant` of ``sm.fields()`` (or ``fields``) on ``sm.domain``."""
        from smalti import pl

        f = self._sm.fields() if fields is None else fields
        return pl.dominant(f, block, **({"domain": self._sm.domain} | kw))

    def latent_umap(self, embedding, clusters, **kw):
        """`smalti.pl.latent_umap` (the embedding and clusters of `Smalti.latent_umap` /
        `Smalti.latent_clusters`)."""
        from smalti import pl

        return pl.latent_umap(embedding, clusters, **kw)

    def envelope(self, curves, tests=None, **kw):
        """`smalti.pl.envelope` of the result of `Smalti.envelope`."""
        from smalti import pl

        return pl.envelope(curves, tests, **kw)

    def clusters_on_section(self, clusters, *, fields: pd.DataFrame | None = None, **kw):
        """`smalti.pl.clusters_on_section` on ``sm.fields()`` (or ``fields``) and ``sm.domain``."""
        from smalti import pl

        f = self._sm.fields() if fields is None else fields
        return pl.clusters_on_section(f, clusters, **({"domain": self._sm.domain} | kw))


def _same_basis(a: RadialBasis, b: RadialBasis) -> bool:
    return (
        type(a) is type(b)
        and a.r_max == b.r_max
        and np.array_equal(a.centres, b.centres)
        and np.array_equal(a.widths, b.widths)
    )


def _same_nodes(a: Quadrature, b: Quadrature) -> bool:
    return a.spacing_um == b.spacing_um and np.array_equal(a.xy, b.xy)


def _sat_dict(sat: Saturation | None) -> dict | None:
    return None if sat is None else {"bound": sat.bound, "mode": sat.mode}


def _sat_from(d: dict | None) -> Saturation | None:
    return None if d is None else Saturation(d["bound"], d["mode"])


def _array_dict(a: np.ndarray) -> dict:
    """An array as plain types: numeric ones as tensors, others as lists."""
    if a.dtype.kind in "biuf":
        return {"tensor": torch.as_tensor(a)}
    return {"list": a.tolist(), "dtype": "object" if a.dtype == object else a.dtype.str}


def _array_from(d: dict) -> np.ndarray:
    if "tensor" in d:
        return d["tensor"].numpy()
    return np.array(d["list"], dtype=object if d["dtype"] == "object" else d["dtype"])


def _pattern_dict(p: PointPattern) -> dict:
    return {
        "xy": torch.as_tensor(p.xy),
        "mark": torch.as_tensor(p.mark),
        "vocab": [list(t) for t in p.vocab],
        "weight": None if p.weight is None else torch.as_tensor(p.weight),
        "point_id": None if p.point_id is None else _array_dict(np.asarray(p.point_id)),
        "name": p.name,
    }


def _pattern_from(d: dict) -> PointPattern:
    return PointPattern(
        d["xy"].numpy(),
        d["mark"].numpy(),
        tuple(tuple(t) for t in d["vocab"]),
        None if d["weight"] is None else d["weight"].numpy(),
        None if d["point_id"] is None else _array_from(d["point_id"]),
        d["name"],
    )


def _auto_hard_core(pattern: PointPattern) -> HardCore | None:
    """``hard_core="auto"``: `DEFAULT_HARD_CORE_UM` for block ``"cell"``, at most the
    smallest observed distance of two cells rounded down to 0.1 µm (and below it)."""
    if "cell" not in pattern.blocks:
        return None
    if not (pattern.point_block == pattern.blocks.index("cell")).any():
        return None
    d_min = pattern.min_distance("cell")
    r0 = DEFAULT_HARD_CORE_UM
    if d_min <= r0:
        r0 = math.floor(d_min * 10.0) / 10.0
        if r0 >= d_min:  # d_min on the 0.1 µm grid: stay below it
            r0 = round(r0 - 0.1, 1)
        if r0 <= 0:
            warnings.warn(
                f"hard_core='auto': two cells lie {d_min:.4g} µm apart, so no hard core "
                "is used; pass hard_core explicitly to set one",
                UserWarning,
                stacklevel=3,
            )
            return None
        warnings.warn(
            f"hard_core='auto': the hard core of the cells is {r0:g} µm instead of "
            f"{DEFAULT_HARD_CORE_UM:g} µm, since two cells lie {d_min:.4g} µm apart",
            UserWarning,
            stacklevel=3,
        )
    return HardCore({"cell": r0})


def _thaw(x):
    """Mappings (also read-only ones) as dicts, recursively."""
    if isinstance(x, Mapping):
        return {k: _thaw(v) for k, v in x.items()}
    return x


def _plain(x):
    """Mappings and sequences as dicts and lists (for ``weights_only`` loading)."""
    if isinstance(x, Mapping):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x
