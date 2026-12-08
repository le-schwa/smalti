"""Radial basis and neighbour sums: the features of a pairwise interaction.

A pairwise interaction between a location ``u`` and a point of type ``t`` at
distance ``r`` is expanded in a fixed radial basis,
``phi_t(r) = sum_k theta_{k,t} B_k(r)``. The model then only needs, for every
location, the neighbour sums

    N[u, k, t] = sum over points j of type t with |u - x_j| <= r_max of B_k(|u - x_j|),

which `neighbour_sums` computes once, before any fitting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from smalti.data.pattern import PointPattern

ArrayLike = np.ndarray | list[float] | tuple[float, ...]


@dataclass(frozen=True, eq=False)
class RadialBasis:
    """Gaussian bumps ``B_k(r) = exp(-0.5 ((r - c_k) / w_k)^2)`` on ``[0, r_max]``.

    Every bump is zero beyond ``r_max``; at ``r == r_max`` it is kept. The
    arrays are copied on construction and set read-only.

    Parameters
    ----------
    centres : np.ndarray
        (K,) bump centres in µm, sorted, in ``[0, r_max]``.
    widths : np.ndarray
        (K,) bump widths (standard deviations) in µm, > 0.
    r_max : float
        Interaction range in µm, > 0.

    Raises
    ------
    ValueError
        If any of the invariants above is violated.

    See Also
    --------
    RadialBasis.quadratic : the default basis.
    RadialBasis.from_centres : widths from given centres.
    """

    centres: np.ndarray  # (K,) float64, µm
    widths: np.ndarray  # (K,) float64, µm
    r_max: float  # µm

    def __post_init__(self) -> None:
        r_max = float(self.r_max)
        if not (np.isfinite(r_max) and r_max > 0):
            raise ValueError(f"r_max must be finite and > 0, got {self.r_max!r}")
        centres = np.array(self.centres, dtype=np.float64)
        widths = np.array(self.widths, dtype=np.float64)
        for what, arr in (("centres", centres), ("widths", widths)):
            if arr.ndim != 1 or arr.size == 0:
                raise ValueError(f"{what} must be a non-empty 1-D array, got shape {arr.shape}")
            if not np.isfinite(arr).all():
                raise ValueError(f"{what} contains non-finite values")
        if centres.shape != widths.shape:
            raise ValueError(
                f"centres and widths must have the same length, got {centres.size} and "
                f"{widths.size}"
            )
        if (widths <= 0).any():
            raise ValueError("widths must be > 0")
        if (np.diff(centres) < 0).any():
            raise ValueError("centres must be sorted")
        if centres[0] < 0 or centres[-1] > r_max:
            raise ValueError(f"centres must lie in [0, r_max] = [0, {r_max:g}]")
        for arr in (centres, widths):
            arr.setflags(write=False)
        object.__setattr__(self, "centres", centres)
        object.__setattr__(self, "widths", widths)
        object.__setattr__(self, "r_max", r_max)

    # ------------------------------------------------------------------
    # Constructors

    @classmethod
    def quadratic(
        cls,
        r_max: float = 120.0,
        n: int = 8,
        width_scale: float = 1.0,
        min_width: float | None = None,
    ) -> RadialBasis:
        """Quadratically spaced bumps, dense at short range: ``r_max * linspace(0, 1, n)**2``.

        The default (``r_max=120``, ``n=8``) is the basis of the workshop paper
        (Schwarzmeier & Müller, 2026).
        Widths follow the rule of `from_centres`.

        Parameters
        ----------
        r_max : float
            Interaction range in µm.
        n : int
            Number of bumps, >= 1.
        width_scale, min_width
            See `from_centres`.

        Returns
        -------
        RadialBasis
        """
        if int(n) != n or n < 1:
            raise ValueError(f"n must be an integer >= 1, got {n!r}")
        centres = float(r_max) * np.linspace(0.0, 1.0, int(n)) ** 2
        return cls.from_centres(centres, r_max, width_scale=width_scale, min_width=min_width)

    @classmethod
    def from_centres(
        cls,
        centres: ArrayLike,
        r_max: float,
        width_scale: float = 1.0,
        min_width: float | None = None,
    ) -> RadialBasis:
        """Bumps at given centres, each as wide as its gap to the nearer neighbour.

        The centres are sorted first. The width of bump ``k`` is
        ``width_scale`` times the smaller of its gaps to the previous and the
        next centre (the last bump uses the gap to ``r_max``; a zero gap to the
        previous centre is ignored), floored at ``min_width``.

        Parameters
        ----------
        centres : array of float
            (K,) bump centres in µm, in ``[0, r_max]``.
        r_max : float
            Interaction range in µm.
        width_scale : float
            Width as a fraction of the local gap, > 0. 1 lets neighbouring
            bumps just touch; < 1 leaves gaps of low resolution between them.
        min_width : float, optional
            Floor under every width in µm, > 0. ``None`` uses
            ``r_max / (2 K)``.

        Returns
        -------
        RadialBasis
        """
        c = np.sort(np.asarray(centres, dtype=np.float64))
        if c.ndim != 1 or c.size == 0:
            raise ValueError(f"centres must be a non-empty 1-D array, got shape {c.shape}")
        if not (np.isfinite(width_scale) and width_scale > 0):
            raise ValueError(f"width_scale must be finite and > 0, got {width_scale!r}")
        if min_width is not None and not (np.isfinite(min_width) and min_width > 0):
            raise ValueError(f"min_width must be finite and > 0, got {min_width!r}")
        r_max = float(r_max)
        floor = r_max / (2 * c.size) if min_width is None else float(min_width)
        next_gap = np.diff(np.concatenate([c, [r_max]]))
        prev_gap = np.diff(np.concatenate([c[:1], c]))
        local = np.minimum(next_gap, np.where(prev_gap > 0, prev_gap, next_gap))
        widths = np.maximum(width_scale * local, floor)
        return cls(c, widths, r_max)

    @classmethod
    def bins(cls, r_max: float = 90.0, n: int = 24) -> BinBasis:
        """``n`` equal indicator bins on ``[0, r_max]`` (a `BinBasis`).

        Parameters
        ----------
        r_max : float
            Interaction range in µm.
        n : int
            Number of bins, >= 1.

        Returns
        -------
        BinBasis
        """
        if int(n) != n or n < 1:
            raise ValueError(f"n must be an integer >= 1, got {n!r}")
        h = float(r_max) / int(n)
        centres = (np.arange(int(n)) + 0.5) * h
        return BinBasis(centres, np.full(int(n), h / 2), float(r_max))

    # ------------------------------------------------------------------
    # Evaluation

    @property
    def n_basis(self) -> int:
        """Number of bumps K."""
        return int(self.centres.size)

    def __call__(self, r: ArrayLike | float) -> np.ndarray:
        """Evaluate all bumps at the distances ``r``.

        Parameters
        ----------
        r : float or array of float
            Distances in µm; flattened to (n,).

        Returns
        -------
        np.ndarray
            (n, K) float64; rows with ``r > r_max`` are zero.
        """
        r = np.asarray(r, dtype=np.float64).reshape(-1, 1)
        out = np.exp(-0.5 * ((r - self.centres) / self.widths) ** 2)
        out[r[:, 0] > self.r_max] = 0.0
        return out

    def __repr__(self) -> str:
        def fmt(a: np.ndarray) -> str:
            return "[" + ", ".join(f"{v:.3g}" for v in a) + "]"

        return (
            f"RadialBasis({self.n_basis} bumps, r_max={self.r_max:g} µm, "
            f"centres={fmt(self.centres)}, widths={fmt(self.widths)})"
        )


@dataclass(frozen=True, eq=False)
class BinBasis(RadialBasis):
    """Disjoint indicator bins on ``[0, r_max]``: ``B_k(r) = 1`` for ``r`` in bin ``k``.

    Bin ``k`` is ``[c_k - w_k, c_k + w_k)`` with ``centres`` ``c_k`` and
    ``widths`` ``w_k`` the half-widths; the last bin also contains ``r_max``.
    The bins must tile ``[0, r_max]`` without gaps or overlaps. With this basis
    `neighbour_sums` gives, for every location, bin and type, the exact
    **count** of neighbours in the bin, and ``phi`` is the step function
    ``phi(r) = theta[k(r)]`` (or, with `FreeFormInteraction`, a function
    evaluated at the bin centres). The rest of the model (likelihood, hard
    core, saturation, split offset) is unchanged.

    No smoothness penalty is defined for bins, and `birth_death` does not
    support them.

    Parameters
    ----------
    centres : np.ndarray
        (K,) bin midpoints in µm.
    widths : np.ndarray
        (K,) half-widths in µm.
    r_max : float
        Interaction range in µm, the upper edge of the last bin.

    See Also
    --------
    RadialBasis.bins : equal bins.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        lo, hi = self.lower, self.upper
        tol = 1e-9 * self.r_max
        if abs(lo[0]) > tol or abs(hi[-1] - self.r_max) > tol or (np.abs(lo[1:] - hi[:-1]) > tol).any():
            raise ValueError("bins must tile [0, r_max] without gaps or overlaps")

    @property
    def lower(self) -> np.ndarray:
        """(K,) lower bin edges in µm."""
        return self.centres - self.widths

    @property
    def upper(self) -> np.ndarray:
        """(K,) upper bin edges in µm."""
        return self.centres + self.widths

    def __call__(self, r: ArrayLike | float) -> np.ndarray:
        """Indicator of the bin of each distance.

        Parameters
        ----------
        r : float or array of float
            Distances in µm; flattened to (n,).

        Returns
        -------
        np.ndarray
            (n, K) float64 with one 1 per row for ``0 <= r <= r_max`` (``r_max``
            itself in the last bin), rows of zeros otherwise.
        """
        r = np.asarray(r, dtype=np.float64).reshape(-1)
        k = np.searchsorted(self.upper, r, side="right")
        k = np.where(r == self.r_max, self.n_basis - 1, k)
        out = np.zeros((r.size, self.n_basis), dtype=np.float64)
        ok = (r >= 0) & (r <= self.r_max) & (k < self.n_basis)
        out[np.flatnonzero(ok), k[ok]] = 1.0
        return out

    def __repr__(self) -> str:
        return f"BinBasis({self.n_basis} bins, r_max={self.r_max:g} µm, width {2 * self.widths[0]:.3g} µm)"


@dataclass(frozen=True, eq=False)
class NeighbourSums:
    """Neighbour sums ``N[u, k, t]``, stored only for locations with a neighbour.

    With an interaction range of ~100 µm most quadrature nodes far from the
    points have no neighbour at all; their rows are zero and not stored.

    Parameters
    ----------
    active : np.ndarray
        (n_active,) int64, sorted indices into the locations with at least one
        pair.
    values : np.ndarray
        (n_active, K, T) float32 neighbour sums of the active locations.
    n_locations : int
        Number of locations, active or not.
    n_types : int
        Number of types T (``pattern.n_types`` of the conditioning pattern).
    basis : RadialBasis
        The basis the sums are taken in.

    Raises
    ------
    ValueError
        If the shapes do not fit together.
    """

    active: np.ndarray  # (n_active,) int64
    values: np.ndarray  # (n_active, K, T) float32
    n_locations: int
    n_types: int
    basis: RadialBasis

    def __post_init__(self) -> None:
        active = np.array(self.active, dtype=np.int64).reshape(-1)
        values = np.array(self.values, dtype=np.float32)
        n_locations, n_types = int(self.n_locations), int(self.n_types)
        shape = (active.size, self.basis.n_basis, n_types)
        if values.shape != shape:
            raise ValueError(f"values must have shape {shape}, got {values.shape}")
        if active.size and (
            active.min() < 0 or active.max() >= n_locations or (np.diff(active) <= 0).any()
        ):
            raise ValueError(f"active must be strictly increasing indices in [0, {n_locations})")
        for arr in (active, values):
            arr.setflags(write=False)
        object.__setattr__(self, "active", active)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "n_locations", n_locations)
        object.__setattr__(self, "n_types", n_types)

    @property
    def n_active(self) -> int:
        """Number of locations with at least one pair."""
        return int(self.active.size)

    @property
    def n_basis(self) -> int:
        """Number of bumps K."""
        return self.basis.n_basis

    def dense(self) -> np.ndarray:
        """All locations as a new (n_locations, K, T) float32 array, zero where inactive."""
        out = np.zeros((self.n_locations, self.n_basis, self.n_types), dtype=np.float32)
        out[self.active] = self.values
        return out

    def __repr__(self) -> str:
        mb = (self.values.nbytes + self.active.nbytes) / 1e6
        return (
            f"NeighbourSums({self.n_active:,} of {self.n_locations:,} locations active, "
            f"K={self.n_basis}, T={self.n_types}, {mb:.1f} MB)"
        )


def neighbour_sums(
    where: np.ndarray,
    pattern: PointPattern,
    basis: RadialBasis,
    *,
    exclude_zero: bool = False,
    zero_tol: float = 1e-9,
) -> NeighbourSums:
    """Basis-weighted counts of the points of each type around each location.

    ``N[u, k, t] = sum_j B_k(|u - x_j|)`` over the points ``j`` of
    ``pattern`` with type ``t`` and ``|u - x_j| <= r_max``. Unweighted:
    ``pattern.weight`` is not used.

    Parameters
    ----------
    where : np.ndarray
        (m, 2) locations in µm, e.g. data points or quadrature nodes.
    pattern : PointPattern
        The conditioning points. Types are the indices of ``pattern.vocab``;
        types without points get zero slices.
    basis : RadialBasis
        Radial basis; its ``r_max`` is the neighbour radius.
    exclude_zero : bool
        Drop every pair at distance <= ``zero_tol``. Set it when ``where`` are
        the points of ``pattern`` themselves (the Papangelou intensity at a
        data point): it removes each point's self pair, but also every other
        point at the same location, e.g. other genera in the same bin. With
        ``False`` (default) coincident points count with
        ``B_k(0)``.
    zero_tol : float
        Distance in µm up to which a pair counts as coincident, >= 0.

    Returns
    -------
    NeighbourSums
        Values in float32, the dtype of the interaction parameters.

    Examples
    --------
    >>> basis = RadialBasis.quadratic()
    >>> nb = neighbour_sums(pattern.xy, pattern, basis, exclude_zero=True)
    """
    where = np.asarray(where, dtype=np.float64)
    if where.size == 0:
        where = where.reshape(0, 2)
    if where.ndim != 2 or where.shape[1] != 2:
        raise ValueError(f"where must have shape (m, 2), got {where.shape}")
    if not np.isfinite(where).all():
        raise ValueError("where contains non-finite values")
    if not (np.isfinite(zero_tol) and zero_tol >= 0):
        raise ValueError(f"zero_tol must be finite and >= 0, got {zero_tol!r}")

    rows, cols, r = _pairs(where, pattern.xy, basis.r_max)
    if exclude_zero:
        keep = r > zero_tol
        rows, cols, r = rows[keep], cols[keep], r[keep]

    k, t = basis.n_basis, pattern.n_types
    active, inv = np.unique(rows, return_inverse=True)
    values = _accumulate(inv, pattern.mark[cols], basis(r), len(active), t)
    return NeighbourSums(active, values.reshape(len(active), k, t), len(where), t, basis)


# ----------------------------------------------------------------------
# Helpers


def _pairs(
    where: np.ndarray, xy: np.ndarray, r_max: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All (location, point, distance) pairs with distance <= ``r_max``.

    ``sparse_distance_matrix`` with ``output_type="ndarray"`` returns pairs at
    distance exactly 0 as well (unlike its sparse-matrix outputs, which drop
    zero entries); ``test_basis`` checks this.
    """
    if len(where) == 0 or len(xy) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0, dtype=np.float64)
    pairs = cKDTree(where).sparse_distance_matrix(
        cKDTree(xy), max_distance=r_max, output_type="ndarray"
    )
    return pairs["i"].astype(np.int64), pairs["j"].astype(np.int64), pairs["v"]


def _accumulate(
    inv: np.ndarray, code: np.ndarray, b: np.ndarray, n_active: int, n_types: int
) -> np.ndarray:
    """(n_active, K * T) float32 sums of the basis rows ``b`` per (location, type)."""
    k = b.shape[1]
    cell = inv * n_types + code  # (location, type) of each pair
    out = np.empty((n_active * n_types, k), dtype=np.float64)
    for col in range(k):
        out[:, col] = np.bincount(cell, weights=b[:, col], minlength=n_active * n_types)
    # (location, type, k) -> (location, k, type)
    return out.reshape(n_active, n_types, k).transpose(0, 2, 1).astype(np.float32)
