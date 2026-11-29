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
reference's parametrisation (st-analysis, ``neural_gibbs.Interaction``), where
``theta`` comes from mark embeddings and a small pair network.
`PinnedInteraction` wraps either and fixes single curves ``phi`` at given radii.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from smalti.data.pattern import Vocab, _check_vocab, _normalise_vocab
from smalti.model.basis import RadialBasis
from smalti.model.saturation import Saturation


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

    def theta(self) -> Tensor:
        """(K, T, T) weights, symmetric in the last two axes."""
        raise NotImplementedError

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

    def penalty(self) -> Tensor:
        """0-dim float64 penalty on ``theta``; 0 (no regulariser yet).

        Callers add it to the data term, ``pseudo_nll(...) + model.penalty()``.
        """
        return torch.zeros((), dtype=torch.float64, device=self._param().device)

    def _repr_extra(self) -> str:
        return ""

    def __repr__(self) -> str:
        sat = "" if self.saturation is None else f", {self.saturation}"
        return (
            f"{type(self).__name__}(T={self.n_types}, K={self.n_basis}, "
            f"{self._repr_extra()}{self.n_free:,} free parameters{sat})"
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

    Raises
    ------
    ValueError
        If ``vocab`` is not a valid vocabulary.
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
    ) -> None:
        super().__init__(vocab, basis, saturation=saturation)
        self.A = nn.Parameter(
            torch.zeros(self.n_basis, self.n_types, self.n_types, dtype=torch.float32)
        )

    def theta(self) -> Tensor:
        """(K, T, T) weights, symmetric in the last two axes."""
        return (self.A + self.A.transpose(1, 2)) / 2

    @property
    def n_free(self) -> int:
        """Number of free parameters, ``K * T * (T + 1) / 2``."""
        return self.n_basis * self.n_types * (self.n_types + 1) // 2


class EmbeddingInteraction(BasisInteraction):
    """``theta`` from mark embeddings and a pair network (the reference's interaction).

    A port of st-analysis's ``neural_gibbs.Interaction`` (``matrices``): every
    type ``c`` has an embedding ``e_c`` (``embed_dim``), and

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
    embed_dim : int
        Width of the embeddings, >= 1; 8 (``GibbsParams.embed_dim``).
    hidden_pair : sequence of int
        Hidden widths of the pair network; (32,) (``GibbsParams.hidden_pair``).
    seed : int
        ``torch.manual_seed(seed)`` before the embedding, then the layers in
        order, as the reference; inside ``torch.random.fork_rng``, so the
        global RNG state is not changed. The default 2 is the reference's
        ``seed + 2`` of ``Sivae(..., seed=0)``, so a fresh model has the
        initial weights of the reference fits.

    Raises
    ------
    ValueError
        As `BasisInteraction`, or if ``embed_dim`` or a hidden width is not an
        integer >= 1.
    TypeError
        As `BasisInteraction`.

    Notes
    -----
    The parameters are float32, as those of `LinearInteraction` and of the
    reference; ``.double()`` casts them. `n_free` is the number of parameters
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
        embed_dim: int = 8,
        hidden_pair: Sequence[int] = (32,),
        seed: int = 2,
    ) -> None:
        super().__init__(vocab, basis, saturation=saturation)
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

    def theta(self) -> Tensor:
        """(K, T, T) ``pair_net([e_c + e_t, e_c * e_t])``, symmetric in the last two axes."""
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

        Same vocab, basis and saturation, same dtype and device; ``A`` is a
        detached copy of ``theta`` (symmetric, so ``(A + A^T) / 2 == theta``
        exactly). Independent of this model.
        """
        theta = self.theta().detach().clone()
        out = LinearInteraction(self.vocab, self.basis, saturation=self.saturation)
        out = out.to(dtype=theta.dtype, device=theta.device)
        out.A.copy_(theta)
        return out

    def _repr_extra(self) -> str:
        return f"embed_dim={self.embed_dim}, hidden_pair={self.hidden_pair}, "


Type = tuple[str, str]
Pin = tuple[Type, Type, float, float]

#: points of the trapezoidal rule for the Gram matrix ``G`` on ``[0, r_max]``
_GRAM_POINTS = 4001
#: largest condition number of ``A G^-1 A^T`` that `PinnedInteraction` accepts
_MAX_COND = 1e8


def _gram(basis: RadialBasis) -> np.ndarray:
    """(K, K) float64 ``G_kl = int_0^r_max B_k(r) B_l(r) dr`` (trapezoidal rule)."""
    r = np.linspace(0.0, basis.r_max, _GRAM_POINTS)
    b = basis(r)
    w = np.full(r.size, r[1] - r[0])
    w[[0, -1]] /= 2
    return b.T @ (w[:, None] * b)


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
        or more than K pins, or ``A G^-1 A^T`` of a pair is ill-conditioned
        (its pins are too close together).

    Notes
    -----
    The pins act on ``phi``, before the saturation (which bounds the sum
    ``S``, not ``phi``). A pin inside the hard core of the pair has no effect
    on the likelihood, where the hard core excludes the pair anyway. ``G`` is
    computed with the trapezoidal rule on 4001 points in float64; the
    projections are kept as float64 buffers (not in the state dict, they
    follow from the pins) and cast to the dtype of ``theta`` on use.
    `penalty` is that of ``base``; `n_free` is that of ``base`` (the pins are
    constraints, not parameters).
    """

    def __init__(self, base: BasisInteraction, pins: Sequence[Pin]) -> None:
        if not isinstance(base, BasisInteraction):
            raise TypeError(f"base must be a BasisInteraction, got {type(base).__name__}")
        super().__init__(base.vocab, base.basis, saturation=base.saturation)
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
        ms, bs, pair_idx = [], [], []
        for (i, j), rv in groups.items():
            name = f"{self.vocab[i]} x {self.vocab[j]}"
            if len(rv) > k:
                raise ValueError(f"{name} has {len(rv)} pins, at most K = {k}")
            r = np.array([p[0] for p in rv])
            v = np.array([p[1] for p in rv])
            a_mat = self.basis(r)  # (p, K)
            ginv_at = np.linalg.solve(g, a_mat.T)  # (K, p)
            s = a_mat @ ginv_at  # (p, p)
            if np.linalg.cond(s) > _MAX_COND:
                raise ValueError(
                    f"the pins of {name} at {r.tolist()} µm are too close together "
                    "(A G^-1 A^T is ill-conditioned)"
                )
            k_pin = np.linalg.solve(s, ginv_at.T).T  # G^-1 A^T S^-1, S symmetric
            ms.append(np.eye(k) - k_pin @ a_mat)
            bs.append(k_pin @ v)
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
        """The penalty of ``base``."""
        return self.base.penalty()

    def _repr_extra(self) -> str:
        return f"base={type(self.base).__name__}, {self.n_pins} pins on {self.n_pairs} pairs, "
