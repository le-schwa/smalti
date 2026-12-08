"""Pairwise interaction linear in the neighbour sums.

The conditional intensity of a marked Gibbs process is factored as
``lambda*(u, c) = lambda_c(u) * exp(S(u, c))`` with the interaction

    S(u, c) = sum_{k, t} theta[k, c, t] * N[u, k, t],

where ``N`` are the neighbour sums of `smalti.model.neighbour_sums`. The
pair potential between a type-``c`` location and a type-``t`` point at
distance ``r`` is then ``phi(r, c, t) = sum_k theta[k, c, t] * B_k(r)``.
An optional `Saturation` bounds the finished sum ``S`` from above. This
module holds ``theta`` and evaluates ``S``; it estimates nothing.

Two interactions share this interface (`BasisInteraction`): `LinearInteraction`
with a free symmetric table ``theta``, and `EmbeddingInteraction`, the
parametrisation of the workshop paper (Schwarzmeier & Müller, 2026), where
``theta`` comes from mark embeddings and a small pair network.
`PinnedInteraction` wraps either and fixes single curves ``phi`` at given radii.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from smalti.data.pattern import Vocab, _check_vocab, _normalise_vocab
from smalti.model.basis import BinBasis, RadialBasis
from smalti.model.saturation import Saturation

#: keeps the gradient of the group penalties finite at a zero curve
_GROUP_EPS = 1e-12
#: points of the trapezoidal rule for ``G`` and ``Omega`` on ``[0, r_max]``
_GRAM_POINTS = 4001
#: the penalty strengths of `BasisInteraction`, in this order
PENALTIES = ("ridge", "group", "smooth", "ridge_curve", "group_curve")


def _trapezoid_gram(basis: RadialBasis, values) -> np.ndarray:
    """(K, K) float64 ``int_0^r_max f_k(r) f_l(r) dr`` for ``f = values(r)`` (n, K).

    Trapezoidal rule on ``_GRAM_POINTS`` points of ``[0, r_max]``; the one grid
    of the Gram matrix ``G`` and the roughness ``Omega``.
    """
    r = np.linspace(0.0, basis.r_max, _GRAM_POINTS)
    f = values(r)
    w = np.full(r.size, r[1] - r[0])
    w[[0, -1]] /= 2
    return f.T @ (w[:, None] * f)


def _gram(basis: RadialBasis) -> np.ndarray:
    """(K, K) float64 ``G_kl = int_0^r_max B_k(r) B_l(r) dr``, so ``m^T G m = int phi^2 dr``."""
    return _trapezoid_gram(basis, basis)


def _roughness(basis: RadialBasis) -> np.ndarray:
    """(K, K) float64 ``Omega_kl = int_0^r_max B_k''(r) B_l''(r) dr`` (trapezoidal rule).

    ``B_k'' = B_k * ((r - c_k)^2 / w_k^4 - 1 / w_k^2)`` for the Gaussian bumps,
    zero beyond ``r_max`` as the bumps themselves. Zero for a `BinBasis`, whose
    indicators have no second derivative (``smooth`` is not allowed with bins).
    """
    if isinstance(basis, BinBasis):
        return np.zeros((basis.n_basis, basis.n_basis))

    def second(r):
        z = (r[:, None] - basis.centres) / basis.widths
        return basis(r) * (z**2 - 1.0) / basis.widths**2

    return _trapezoid_gram(basis, second)


class BasisInteraction(nn.Module):
    """Shared part of the interactions ``phi(r, c, t) = sum_k theta[k, c, t] * B_k(r)``.

    A subclass only says where ``theta`` (K, T, T), symmetric in the last two
    axes, comes from (`theta`, `n_free`); evaluating ``S`` (`raw`,
    `forward`), the saturation, `profile` and `penalty` live here once, so
    the interactions cannot drift apart. Everything in smalti that takes an
    interaction (`pseudo_nll`, `saturation_report`, `birth_death`,
    `GibbsModel`) uses only this interface: ``vocab``, ``basis``,
    ``saturation``, ``n_types``, ``n_basis``, ``theta()``, ``raw``,
    ``forward``, ``profile`` and ``penalty``.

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
    ridge, group, smooth, ridge_curve, group_curve : float
        Strengths of the penalties on the curves, finite and >= 0; 0 (no
        penalty) by default. See `penalty`.
    coef_mask : np.ndarray, optional
        (K, T, T) bool, symmetric in the last two axes: True where a
        coefficient is free, False where it is fixed at 0 (e.g.
        `smalti.model.hard_core_mask`, the bumps inside the hard core of a
        pair). None (default): all free. `theta` is the unmasked weights times
        the mask, so the fixed coefficients are exactly 0 and get no gradient.

    Raises
    ------
    ValueError
        If ``vocab`` is not a valid vocabulary, a penalty strength is
        negative or not finite, or ``coef_mask`` is not a symmetric (K, T, T)
        bool array.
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

    The penalties act on each curve (unordered pair) separately, so a pair
    the data determine poorly is pulled towards 0 while a well determined
    one keeps its shape; this is their difference to early stopping, which
    stops all curves at the same epoch.
    """

    def __init__(
        self,
        vocab: Sequence[tuple[str, str]],
        basis: RadialBasis,
        *,
        saturation: Saturation | None = None,
        ridge: float = 0.0,
        group: float = 0.0,
        smooth: float = 0.0,
        ridge_curve: float = 0.0,
        group_curve: float = 0.0,
        coef_mask: np.ndarray | None = None,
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
        given = (ridge, group, smooth, ridge_curve, group_curve)
        strengths = {}
        for name, v in zip(PENALTIES, given):
            v = float(v)
            if not (np.isfinite(v) and v >= 0):
                raise ValueError(f"{name} must be finite and >= 0, got {v!r}")
            strengths[name] = v
        if isinstance(basis, BinBasis) and strengths["smooth"] > 0:
            raise ValueError("smooth is not defined for a BinBasis (indicator bins)")
        self.vocab: Vocab = vocab
        self.basis = basis
        self.saturation = saturation
        self.n_types = len(vocab)
        self.n_basis = basis.n_basis
        self.ridge = strengths["ridge"]
        self.group = strengths["group"]
        self.smooth = strengths["smooth"]
        self.ridge_curve = strengths["ridge_curve"]
        self.group_curve = strengths["group_curve"]
        # Omega_kl = int_0^r_max B_k'' B_l'' dr, so that m^T Omega m = int phi''^2 dr,
        # and G_kl = int_0^r_max B_k B_l dr, so that m^T G m = int phi^2 dr; not in
        # the state dict, they follow from the basis
        self.register_buffer("omega", torch.as_tensor(_roughness(basis)), persistent=False)
        self.register_buffer("gram", torch.as_tensor(_gram(basis)), persistent=False)
        iu = torch.triu_indices(self.n_types, self.n_types)
        self.register_buffer("pair_rows", iu[0], persistent=False)
        self.register_buffer("pair_cols", iu[1], persistent=False)
        if coef_mask is not None:
            coef_mask = np.asarray(coef_mask)
            shape = (self.n_basis, self.n_types, self.n_types)
            if coef_mask.dtype != bool or coef_mask.shape != shape:
                raise ValueError(
                    f"coef_mask must be a bool array of shape {shape}, got "
                    f"{coef_mask.dtype} {coef_mask.shape}"
                )
            if not np.array_equal(coef_mask, coef_mask.transpose(0, 2, 1)):
                raise ValueError("coef_mask must be symmetric in the last two axes")
            coef_mask = torch.as_tensor(coef_mask.copy())
        # not in the state dict: it follows from the settings (e.g. the hard core)
        self.register_buffer("coef_mask", coef_mask, persistent=False)

    def _theta(self) -> Tensor:
        """(K, T, T) unmasked weights, symmetric in the last two axes; set by a subclass."""
        raise NotImplementedError

    def theta(self) -> Tensor:
        """(K, T, T) weights, symmetric in the last two axes; 0 where ``coef_mask`` is False."""
        th = self._theta()
        if self.coef_mask is None:
            return th
        return th * self.coef_mask.to(th.dtype)  # out of place: no gradient where fixed

    @property
    def n_free(self) -> int:
        """Number of free parameters."""
        raise NotImplementedError

    def _param(self) -> Tensor:
        """A parameter, for the dtype and device of the model."""
        return next(self.parameters())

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
        dtype = self._param().dtype
        if n.dtype != dtype:
            raise ValueError(f"n has dtype {n.dtype}, the model has {dtype}")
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

    def _mask_array(self) -> np.ndarray | None:
        """``coef_mask`` as a numpy bool array, or None."""
        return None if self.coef_mask is None else self.coef_mask.cpu().numpy().copy()

    @property
    def penalty_strengths(self) -> dict[str, float]:
        """The penalty strengths, ``{name: value}`` in the order of `PENALTIES`."""
        return {name: getattr(self, name) for name in PENALTIES}

    @property
    def has_penalty(self) -> bool:
        """Whether any penalty strength is > 0."""
        return any(v > 0 for v in self.penalty_strengths.values())

    def penalty(self) -> Tensor:
        """0-dim float64 penalty on the curves, summed over the unordered pairs.

        With ``m = theta[:, c, t]`` the coefficients of one pair ``c <= t``
        (the diagonal once),

            ridge       * sum_{c<=t} sum_k m_k^2
          + group       * sum_{c<=t} sqrt(sum_k m_k^2 + eps)
          + smooth      * sum_{c<=t} m^T Omega m
          + ridge_curve * sum_{c<=t} m^T G m
          + group_curve * sum_{c<=t} sqrt(m^T G m + eps),

        with ``Omega_kl = int_0^r_max B_k''(r) B_l''(r) dr`` and ``G_kl =
        int_0^r_max B_k(r) B_l(r) dr``, so ``m^T Omega m = int_0^r_max
        phi''(r)^2 dr`` and ``m^T G m = int_0^r_max phi(r)^2 dr`` per pair (both
        with the trapezoidal rule on 4001 points, ``B''`` analytic; ``G`` is
        the Gram matrix of `PinnedInteraction` and the norm of
        `smalti.compare.compare_curves`). ``eps = 1e-12`` keeps the gradient of
        the group terms finite at 0.

        ``ridge`` and ``group`` measure a curve by its coefficients, every
        bump alike, although the bumps differ in width (narrow at small
        ``r``, wide at large ``r``) and overlap. ``ridge_curve`` and
        ``group_curve`` measure the curve itself, ``int phi^2 dr``,
        independent of the widths and the overlap: two overlapping bumps with
        opposite coefficients are large for ``ridge`` but small for
        ``ridge_curve``, and a wide bump counts more than a narrow one with
        the same coefficient.

        The penalty is on the scale of the summed negative log
        pseudolikelihood, not of the per-point `pseudo_nll`: the loss is
        ``pseudo_nll(model, design) + model.penalty() / design.n_points``
        (what `Smalti.fit` and `loss_terms` do), so that a strength means the
        same for any number of points.

        Returns
        -------
        Tensor
            0-dim float64; differentiable in the parameters if a strength is
            > 0, otherwise a constant 0 (and ``theta`` is not evaluated).

        Notes
        -----
        The group terms (a group lasso over the K coefficients of a curve,
        or in the norm of the curve) make poorly determined curves small, but
        with Adam not exactly 0; exact zeros need a proximal step, which `fit`
        does not take.
        """
        if not self.has_penalty:
            return torch.zeros((), dtype=torch.float64, device=self._param().device)
        theta = self.theta().double()
        m = theta[:, self.pair_rows, self.pair_cols]  # (K, P), one column per pair c <= t
        sq = (m * m).sum(dim=0)  # (P,)
        total = torch.zeros((), dtype=torch.float64, device=theta.device)
        if self.ridge > 0:
            total = total + self.ridge * sq.sum()
        if self.group > 0:
            total = total + self.group * torch.sqrt(sq + _GROUP_EPS).sum()
        if self.smooth > 0:
            omega = self.omega.to(dtype=torch.float64, device=theta.device)
            total = total + self.smooth * torch.einsum("kp,kl,lp->", m, omega, m)
        if self.ridge_curve > 0 or self.group_curve > 0:
            gram = self.gram.to(dtype=torch.float64, device=theta.device)
            # int phi^2 dr per pair; >= 0 up to rounding, clamped for the square root
            q = torch.einsum("kp,kl,lp->p", m, gram, m).clamp_min(0.0)
            if self.ridge_curve > 0:
                total = total + self.ridge_curve * q.sum()
            if self.group_curve > 0:
                total = total + self.group_curve * torch.sqrt(q + _GROUP_EPS).sum()
        return total

    def _repr_extra(self) -> str:
        return ""

    def _repr_penalty(self) -> str:
        parts = [f"{n}={v:g}" for n, v in self.penalty_strengths.items() if v > 0]
        return "".join(f", {p}" for p in parts)

    def __repr__(self) -> str:
        sat = "" if self.saturation is None else f", {self.saturation}"
        return (
            f"{type(self).__name__}(T={self.n_types}, K={self.n_basis}, "
            f"{self._repr_extra()}{self.n_free:,} free parameters{sat}{self._repr_penalty()})"
        )


class LinearInteraction(BasisInteraction):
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
    ridge, group, smooth, ridge_curve, group_curve : float
        Penalty strengths, >= 0; 0 by default. See `BasisInteraction.penalty`.
    coef_mask : np.ndarray, optional
        Fixed-zero coefficients; see `BasisInteraction`.

    Raises
    ------
    ValueError
        If ``vocab`` is not a valid vocabulary, or a penalty strength is
        negative or not finite.
    TypeError
        If ``basis`` is not a `RadialBasis` or ``saturation`` is neither None
        nor a `Saturation`.

    Notes
    -----
    `raw`, `forward`, `profile` and `penalty` are those of
    `BasisInteraction`: the bound acts on ``S``, the hard core is added by
    `pseudo_nll` after it, and `profile` is the unsaturated ``phi`` without
    hard core.
    """

    def __init__(
        self,
        vocab: Sequence[tuple[str, str]],
        basis: RadialBasis,
        *,
        saturation: Saturation | None = None,
        ridge: float = 0.0,
        group: float = 0.0,
        smooth: float = 0.0,
        ridge_curve: float = 0.0,
        group_curve: float = 0.0,
        coef_mask: np.ndarray | None = None,
    ) -> None:
        super().__init__(
            vocab,
            basis,
            saturation=saturation,
            ridge=ridge,
            group=group,
            smooth=smooth,
            ridge_curve=ridge_curve,
            group_curve=group_curve,
            coef_mask=coef_mask,
        )
        self.A = nn.Parameter(
            torch.zeros(self.n_basis, self.n_types, self.n_types, dtype=torch.float32)
        )

    def _theta(self) -> Tensor:
        """(K, T, T) unmasked weights ``(A + A^T) / 2``."""
        return (self.A + self.A.transpose(1, 2)) / 2

    @property
    def n_free(self) -> int:
        """Number of free parameters, ``K * T * (T + 1) / 2``."""
        return self.n_basis * self.n_types * (self.n_types + 1) // 2


class EmbeddingInteraction(BasisInteraction):
    """``theta`` from mark embeddings and a pair network.

    Every type ``c`` has an embedding ``e_c`` (``embed_dim``), and

        theta[:, c, t] = pair_net([e_c + e_t, e_c * e_t])   (K,),

    with ``pair_net`` a Linear + Tanh per entry of ``hidden_pair`` and a
    linear head to K outputs. The input is symmetric in ``(c, t)``, so
    ``theta[:, c, t] == theta[:, t, c]`` holds exactly, by construction. The
    head's weight and bias start at zero, so ``theta == 0`` and ``S == 0`` at
    the start, exactly as `LinearInteraction`; the embeddings start at
    ``N(0, 0.5^2)``.

    Parameters
    ----------
    vocab : sequence of (str, str)
        Types as ``(block, mark)`` pairs.
    basis : RadialBasis
        The basis the neighbour sums were computed with.
    saturation : Saturation, optional
        Upper bound on the finished sum ``S``.
    ridge, group, smooth, ridge_curve, group_curve : float
        Penalty strengths on ``theta`` (the curves, not the network weights),
        >= 0; 0 by default. See `BasisInteraction.penalty`.
    coef_mask : np.ndarray, optional
        Fixed-zero coefficients; see `BasisInteraction`.
    embed_dim : int
        Width of the embeddings, >= 1; 8.
    hidden_pair : sequence of int
        Hidden widths of the pair network; (32,).
    seed : int
        ``torch.manual_seed(seed)`` before the embedding, then the layers in
        order; the initialisation order is fixed so that a seed gives the same
        parameters in every version. Inside ``torch.random.fork_rng``, so the
        global RNG state is not changed. The default 2 gives the initial
        weights of the workshop paper's fits (Schwarzmeier & Müller, 2026).

    Raises
    ------
    ValueError
        As `BasisInteraction`, or if ``embed_dim`` or a hidden width is not an
        integer >= 1.
    TypeError
        As `BasisInteraction`.

    Notes
    -----
    The parameters are float32, as those of `LinearInteraction`;
    ``.double()`` casts them. `n_free` is the number of parameters
    (embedding plus pair network), not ``K * T * (T + 1) / 2``. `to_linear`
    gives a `LinearInteraction` with the current ``theta``, e.g. to edit
    single curves.
    """

    def __init__(
        self,
        vocab: Sequence[tuple[str, str]],
        basis: RadialBasis,
        *,
        saturation: Saturation | None = None,
        ridge: float = 0.0,
        group: float = 0.0,
        smooth: float = 0.0,
        ridge_curve: float = 0.0,
        group_curve: float = 0.0,
        coef_mask: np.ndarray | None = None,
        embed_dim: int = 8,
        hidden_pair: Sequence[int] = (32,),
        seed: int = 2,
    ) -> None:
        super().__init__(
            vocab,
            basis,
            saturation=saturation,
            ridge=ridge,
            group=group,
            smooth=smooth,
            ridge_curve=ridge_curve,
            group_curve=group_curve,
            coef_mask=coef_mask,
        )
        if int(embed_dim) != embed_dim or embed_dim < 1:
            raise ValueError(f"embed_dim must be an integer >= 1, got {embed_dim!r}")
        hidden = tuple(int(h) for h in hidden_pair)
        if any(h < 1 for h in hidden):
            raise ValueError(f"hidden_pair widths must be >= 1, got {tuple(hidden_pair)!r}")
        self.embed_dim = int(embed_dim)
        self.hidden_pair = hidden
        self.seed = int(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.embed = nn.Embedding(self.n_types, self.embed_dim)
            nn.init.normal_(self.embed.weight, std=0.5)
            layers: list[nn.Module] = []
            width = 2 * self.embed_dim
            for h in self.hidden_pair:
                layers += [nn.Linear(width, h), nn.Tanh()]
                width = h
            head = nn.Linear(width, self.n_basis)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            self.pair_net = nn.Sequential(*layers, head)
        idx = torch.arange(self.n_types)
        self.register_buffer("ii", idx.repeat_interleave(self.n_types), persistent=False)
        self.register_buffer("jj", idx.repeat(self.n_types), persistent=False)

    def _theta(self) -> Tensor:
        """(K, T, T) unmasked ``pair_net([e_c + e_t, e_c * e_t])``, symmetric."""
        e = self.embed.weight
        a, b = e[self.ii], e[self.jj]
        m = self.pair_net(torch.cat([a + b, a * b], dim=-1))  # symmetric inputs
        # contiguous, so that S and profile take the same kernels as a LinearInteraction
        return m.view(self.n_types, self.n_types, self.n_basis).permute(2, 0, 1).contiguous()

    @property
    def n_free(self) -> int:
        """Number of parameters (embedding and pair network)."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def to_linear(self) -> LinearInteraction:
        """A `LinearInteraction` with ``theta`` equal to the current one.

        Same vocab, basis, saturation, penalty strengths and ``coef_mask``,
        same dtype and device; ``A`` is a detached copy of ``theta``
        (symmetric, so ``(A + A^T) / 2 == theta`` exactly). Independent of
        this model.
        """
        theta = self.theta().detach().clone()
        out = LinearInteraction(
            self.vocab,
            self.basis,
            saturation=self.saturation,
            coef_mask=self._mask_array(),
            **self.penalty_strengths,
        )
        out = out.to(dtype=theta.dtype, device=theta.device)
        out.A.copy_(theta)
        return out

    def _repr_extra(self) -> str:
        return f"embed_dim={self.embed_dim}, hidden_pair={self.hidden_pair}, "


Type = tuple[str, str]
Pin = tuple[Type, Type, float, float]

#: largest condition number of ``A G^-1 A^T`` that `PinnedInteraction` accepts
_MAX_COND = 1e8


class PinnedInteraction(BasisInteraction):
    """Wraps any `BasisInteraction`; ``theta()`` is ``base.theta()`` with pinned pairs projected.

    A pin ``(type_a, type_b, r, v)`` asks for ``phi(r, a, b) == v``. For each
    pinned (unordered) pair with coefficients ``m = theta[:, a, b]`` and pins
    ``(r_i, v_i)``, ``A_ik = B_k(r_i)``, ``G_kl = int_0^r_max B_k B_l dr`` and
    ``K_pin = G^-1 A^T (A G^-1 A^T)^-1``, the projection

        P(m) = m + K_pin (v - A m) = (I - K_pin A) m + K_pin v

    satisfies ``A P(m) == v`` for every ``m`` and is the curve closest to
    ``m`` in ``int_0^r_max (phi' - phi)^2 dr`` among those that meet the pins.
    It is applied in every call of `theta`, so the pins hold exactly while
    ``base`` is trained further; ``P`` is affine, so the gradient flows into
    the parameters of ``base``. All other pairs are ``base.theta()``
    unchanged, bit for bit.

    With a ``coef_mask`` on ``base``, the projection of a pinned pair runs
    over its free coefficients ``F`` only (``A_F``, ``G_FF``): the fixed
    coefficients stay exactly 0 and the pins still hold exactly, by the
    curve closest to ``m`` within the free bumps.

    Parameters
    ----------
    base : BasisInteraction
        The interaction to pin, e.g. a `LinearInteraction` or an
        `EmbeddingInteraction`; a submodule, its parameters stay trainable.
        ``vocab``, ``basis`` and ``saturation`` are those of ``base`` (the same
        objects).
    pins : sequence of (type, type, float, float)
        ``(type_a, type_b, r_um, value)``, types as in ``base.vocab``, e.g.
        ``(("cell", "T cell"), ("microbe", "Duncaniella"), 30.0, 0.0)``. The
        order of the two types does not matter.

    Raises
    ------
    TypeError
        If ``base`` is not a `BasisInteraction`.
    ValueError
        If a type is not in the vocab, a radius is outside ``[0, r_max]``, a
        radius or value is not finite, a pair has two pins at the same radius
        or more pins than free coefficients (K without a mask), or ``A G^-1
        A^T`` of a pair is ill-conditioned (its pins are too close together,
        or lie where the free bumps are ~0).

    Notes
    -----
    The pins act on ``phi``, before the saturation (which bounds the sum
    ``S``, not ``phi``). A pin inside the hard core of the pair has no effect
    on the likelihood, where the hard core excludes the pair anyway. ``G`` is
    computed with the trapezoidal rule on 4001 points in float64; the
    projections are kept as float64 buffers (not in the state dict, they
    follow from the pins) and cast to the dtype of ``theta`` on use.
    `penalty` is that of ``base`` (its strengths are copied to this object
    for display only); `n_free` is that of ``base`` (the pins are
    constraints, not parameters).
    """

    def __init__(self, base: BasisInteraction, pins: Sequence[Pin]) -> None:
        if not isinstance(base, BasisInteraction):
            raise TypeError(f"base must be a BasisInteraction, got {type(base).__name__}")
        super().__init__(
            base.vocab,
            base.basis,
            saturation=base.saturation,
            coef_mask=base._mask_array(),
            **base.penalty_strengths,
        )
        self.basis = base.basis  # the same objects, not normalised copies
        self.saturation = base.saturation
        self.base = base
        index = {t: i for i, t in enumerate(self.vocab)}
        r_max = self.basis.r_max
        groups: dict[tuple[int, int], list[tuple[float, float]]] = {}
        clean: list[Pin] = []
        for pin in pins:
            if len(pin) != 4:
                raise ValueError(f"a pin is (type_a, type_b, r_um, value), got {pin!r}")
            a, b, r, v = pin
            ij = []
            for t in (a, b):
                key = tuple(t) if isinstance(t, (tuple, list)) else t
                if key not in index:
                    raise ValueError(f"unknown type {t!r}; types are (block, mark) of the vocab")
                ij.append(index[key])
            r, v = float(r), float(v)
            if not np.isfinite(r) or not 0.0 <= r <= r_max:
                raise ValueError(
                    f"pin radius must be finite and in [0, r_max = {r_max:g}], got {r!r}"
                )
            if not np.isfinite(v):
                raise ValueError(f"pin value must be finite, got {v!r}")
            i, j = min(ij), max(ij)
            if any(r == r0 for r0, _ in groups.get((i, j), [])):
                raise ValueError(
                    f"two pins of {self.vocab[i]} x {self.vocab[j]} at the same radius {r:g} µm"
                )
            groups.setdefault((i, j), []).append((r, v))
            clean.append((self.vocab[ij[0]], self.vocab[ij[1]], r, v))
        self._pins: tuple[Pin, ...] = tuple(clean)

        g = _gram(self.basis)
        k = self.n_basis
        mask = base._mask_array()
        ms, bs, pair_idx = [], [], []
        for (i, j), rv in groups.items():
            name = f"{self.vocab[i]} x {self.vocab[j]}"
            free = np.ones(k, dtype=bool) if mask is None else mask[:, i, j]
            n_free = int(free.sum())
            if len(rv) > n_free:
                most = f"K = {k}" if mask is None else f"{n_free} (its free coefficients)"
                raise ValueError(f"{name} has {len(rv)} pins, at most {most}")
            r = np.array([p[0] for p in rv])
            v = np.array([p[1] for p in rv])
            a_mat = self.basis(r)[:, free]  # (p, F)
            g_ff = g[np.ix_(free, free)]
            ginv_at = np.linalg.solve(g_ff, a_mat.T)  # (F, p)
            s = a_mat @ ginv_at  # (p, p)
            if np.linalg.cond(s) > _MAX_COND:
                raise ValueError(
                    f"the pins of {name} at {r.tolist()} µm are too close together "
                    "(A G^-1 A^T is ill-conditioned)"
                )
            k_pin = np.linalg.solve(s, ginv_at.T).T  # G^-1 A^T S^-1, S symmetric
            # on the free coefficients; the fixed ones map to 0 (rows and columns 0)
            m_full = np.zeros((k, k))
            m_full[np.ix_(free, free)] = np.eye(n_free) - k_pin @ a_mat
            b_full = np.zeros(k)
            b_full[free] = k_pin @ v
            ms.append(m_full)
            bs.append(b_full)
            pair_idx.append((i, j))
        t = self.n_types
        flat = [i * t + j for i, j in pair_idx]  # theta[:, i, j] in the (K, T*T) view
        mirror = [j * t + i for i, j in pair_idx if i != j]  # theta[:, j, i], off-diagonal only
        off = [n for n, (i, j) in enumerate(pair_idx) if i != j]
        self.register_buffer(
            "proj", torch.as_tensor(np.array(ms).reshape(-1, k, k)), persistent=False
        )
        self.register_buffer(
            "shift", torch.as_tensor(np.array(bs).reshape(-1, k)), persistent=False
        )
        self.register_buffer(
            "cols", torch.as_tensor(flat + mirror, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "rows",
            torch.as_tensor(list(range(len(flat))) + off, dtype=torch.long),
            persistent=False,
        )
        self.n_pairs = len(pair_idx)

    @property
    def pins(self) -> list[Pin]:
        """The pins, ``(type_a, type_b, r_um, value)``, in the order given."""
        return list(self._pins)

    @property
    def n_pins(self) -> int:
        """Number of pins."""
        return len(self._pins)

    def theta(self) -> Tensor:
        """(K, T, T) ``base.theta()`` with every pinned pair projected, symmetric."""
        th = self.base.theta()
        if self.n_pairs == 0:
            return th.contiguous()
        k, t = self.n_basis, self.n_types
        flat = th.reshape(k, t * t)
        m = flat[:, self.cols[: self.n_pairs]].T  # (P, K) coefficients of the pinned pairs
        proj = self.proj.to(dtype=th.dtype, device=th.device)
        shift = self.shift.to(dtype=th.dtype, device=th.device)
        new = torch.einsum("pkl,pl->pk", proj, m) + shift  # (P, K)
        out = flat.index_copy(1, self.cols, new[self.rows].T)  # out of place, for autograd
        return out.view(k, t, t).contiguous()

    @property
    def n_free(self) -> int:
        """Number of free parameters of ``base``."""
        return self.base.n_free

    def penalty(self) -> Tensor:
        """The penalty of ``base``, on ``base.theta()`` (before the pins are projected)."""
        return self.base.penalty()

    def _repr_extra(self) -> str:
        return f"base={type(self.base).__name__}, {self.n_pins} pins on {self.n_pairs} pairs, "


class FreeFormInteraction(BasisInteraction):
    """``phi(r, c, t)`` from one MLP, without a radial basis: the free-form ablation.

    ``phi(r, c, t) = f([gamma(r), e_c + e_t, e_c * e_t])``, with ``e`` a type
    embedding, ``gamma(r)`` the Fourier features of ``u = r / r_max`` (``u``
    and ``sin, cos(2 pi 2^j u)`` for ``j < octaves``) and ``f`` an MLP with
    tanh hidden layers and a zero-initialised linear output layer, so
    ``phi == 0`` at the start, as in `EmbeddingInteraction`. The input is
    symmetric in ``(c, t)``, so ``phi`` is symmetric by construction. Nothing
    of ``r`` factorises out of the pair: any shape the net can express is
    available at any ``r``, and there is no smoothness penalty.

    It needs a `BinBasis`: the neighbour sums are then exact neighbour counts
    per bin, and ``S(u, c) = sum_{k, t} N[u, k, t] phi(r_k, c, t)`` with
    ``r_k`` the bin centres, i.e. `theta` is ``f`` at the bin centres. The
    only approximation is the position of a neighbour within its bin (a
    quadrature error, controlled by the bin width). `profile` evaluates ``f``
    at the requested ``r`` directly (0 beyond ``r_max``).

    Parameters
    ----------
    vocab : sequence of (str, str)
        Types as ``(block, mark)`` pairs.
    basis : BinBasis
        The bins the neighbour sums were computed with.
    saturation : Saturation, optional
        Upper bound on the finished sum ``S``.
    embed_dim : int
        Width of the embeddings, >= 1; 8.
    embed_std : float
        Standard deviation of the initial embeddings, > 0; 0.5 (as
        `EmbeddingInteraction`).
    hidden : sequence of int
        Hidden widths of ``f``; (30,) matches the number of free parameters
        of the default `EmbeddingInteraction` (8 bumps, ``embed_dim`` 8,
        ``hidden_pair`` (32,)) for 34 types within 1 %.
    octaves : int
        Number of Fourier octaves of ``gamma``, >= 0; 4.
    seed : int
        ``torch.manual_seed(seed)`` for the initialisation (embedding, then
        the layers), inside ``torch.random.fork_rng``.

    Raises
    ------
    TypeError
        If ``basis`` is not a `BinBasis`, or as `BasisInteraction`.
    ValueError
        As `BasisInteraction`, or for invalid sizes.

    Notes
    -----
    No penalties and no ``coef_mask``. `birth_death` and `Smalti.save` do not
    support this class; it is meant for fitting and comparing curves.
    """

    #: rows of the r grid per forward pass in `profile`
    _CHUNK = 64

    def __init__(
        self,
        vocab: Sequence[tuple[str, str]],
        basis: BinBasis,
        *,
        saturation: Saturation | None = None,
        embed_dim: int = 8,
        embed_std: float = 0.5,
        hidden: Sequence[int] = (30,),
        octaves: int = 4,
        seed: int = 2,
    ) -> None:
        if not isinstance(basis, BinBasis):
            raise TypeError(f"FreeFormInteraction needs a BinBasis, got {type(basis).__name__}")
        super().__init__(vocab, basis, saturation=saturation)
        if int(embed_dim) != embed_dim or embed_dim < 1:
            raise ValueError(f"embed_dim must be an integer >= 1, got {embed_dim!r}")
        if not (np.isfinite(embed_std) and embed_std > 0):
            raise ValueError(f"embed_std must be finite and > 0, got {embed_std!r}")
        if int(octaves) != octaves or octaves < 0:
            raise ValueError(f"octaves must be an integer >= 0, got {octaves!r}")
        hidden = tuple(int(h) for h in hidden)
        if any(h < 1 for h in hidden):
            raise ValueError(f"hidden widths must be >= 1, got {hidden!r}")
        self.embed_dim, self.embed_std = int(embed_dim), float(embed_std)
        self.hidden, self.octaves, self.seed = hidden, int(octaves), int(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.embed = nn.Embedding(self.n_types, self.embed_dim)
            nn.init.normal_(self.embed.weight, std=self.embed_std)
            layers: list[nn.Module] = []
            width = 1 + 2 * self.octaves + 2 * self.embed_dim
            for h in self.hidden:
                layers += [nn.Linear(width, h), nn.Tanh()]
                width = h
            head = nn.Linear(width, 1)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            self.phi_net = nn.Sequential(*layers, head)
        idx = torch.arange(self.n_types)
        self.register_buffer("ii", idx.repeat_interleave(self.n_types), persistent=False)
        self.register_buffer("jj", idx.repeat(self.n_types), persistent=False)
        freq = 2.0 * np.pi * 2.0 ** np.arange(self.octaves)
        self.register_buffer("freq", torch.as_tensor(freq, dtype=torch.float32), persistent=False)
        self.register_buffer("r_nodes", torch.tensor(np.array(basis.centres), dtype=torch.float32),
                             persistent=False)  # fmt: skip

    def _features(self, r: Tensor) -> Tensor:
        """(n, 1 + 2 octaves) ``gamma(r)``."""
        u = (r / self.basis.r_max).reshape(-1, 1)
        a = u * self.freq.to(u.dtype)
        return torch.cat([u, torch.sin(a), torch.cos(a)], dim=1)

    def _phi(self, r: Tensor) -> Tensor:
        """(n, T, T) ``f`` at the distances ``r`` (n,)."""
        g = self._features(r)
        e = self.embed.weight
        a, b = e[self.ii], e[self.jj]
        pair = torch.cat([a + b, a * b], dim=-1)  # (T*T, 2E), symmetric in (c, t)
        n, m = g.shape[0], pair.shape[0]
        x = torch.cat([g[:, None, :].expand(n, m, g.shape[1]),
                       pair[None, :, :].expand(n, m, pair.shape[1])], dim=-1)  # fmt: skip
        return self.phi_net(x).view(n, self.n_types, self.n_types)

    def _theta(self) -> Tensor:
        """(K, T, T) ``f`` at the bin centres."""
        return self._phi(self.r_nodes.to(self._param().dtype)).contiguous()

    @property
    def n_free(self) -> int:
        """Number of parameters (embedding and MLP)."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def profile(self, r: np.ndarray | Sequence[float] | float) -> np.ndarray:
        """``phi(r, c, t)``: ``f`` evaluated at ``r`` itself (not at the bin centres).

        Parameters
        ----------
        r : float or array of float
            Distances in µm; flattened to (n,).

        Returns
        -------
        np.ndarray
            (n, T, T), symmetric in the last two axes; 0 where ``r > r_max``.
        """
        r = np.array(r, dtype=np.float64).reshape(-1)  # a writable copy for torch
        dtype = self._param().dtype
        out = np.empty((r.size, self.n_types, self.n_types), dtype=np.float64)
        for s in range(0, r.size, self._CHUNK):
            rr = torch.as_tensor(r[s:s + self._CHUNK], dtype=dtype, device=self._param().device)
            out[s:s + self._CHUNK] = self._phi(rr).cpu().numpy()
        out[r > self.basis.r_max] = 0.0
        return out

    def _repr_extra(self) -> str:
        return (f"embed_dim={self.embed_dim}, embed_std={self.embed_std:g}, hidden={self.hidden}, "
                f"octaves={self.octaves}, ")  # fmt: skip
