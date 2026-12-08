"""Hard core: a fixed exclusion of points of the same block closer than r0.

The radial basis is smooth and coarse between its bumps (0, 2.4, 9.8, 22 µm,
... at the defaults), so it can only smear out a physical exclusion such as the
minimum distance of ~8.4 µm between two nuclei. The hard core adds it as a
fixed term without parameters,

    log lambda*(u, c) = log lambda_c(u) + S(u, c) - penalty * h_b(u),

for every type ``c`` of block ``b``, where ``h_b(u)`` counts the conditioning
points of block ``b`` closer than ``r0_b`` to ``u``. The penalty is large but
finite: ``exp(-30)`` is ~1e-13, indistinguishable from exclusion at any
intensity the model reaches, and it keeps values and gradients finite.
`smalti.model.pseudo_nll` adds it after the interaction (and after any later
saturation, so that a bound on ``S`` can never cap the exclusion).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from smalti.data.pattern import PointPattern
from smalti.model.basis import RadialBasis, _pairs

ZERO_TOL = 1e-9  # distance up to which a pair counts as coincident, as in neighbour_sums


@dataclass(frozen=True, eq=False)
class HardCore:
    """Exclusion radius per block and the penalty per excluding neighbour.

    Parameters
    ----------
    r0 : mapping of str to float
        Radius in µm per block, > 0, e.g. ``{"cell": 8.4}``. Blocks without an
        entry have no hard core. A pair counts if its distance is strictly
        below ``r0``.
    penalty : float
        Log-intensity penalty per neighbour inside ``r0``, > 0.

    Raises
    ------
    ValueError
        If a radius or the penalty is not finite and > 0.

    Notes
    -----
    ``r0`` must lie below the smallest distance between two points of the
    block, or real points get an intensity of ~0; `check` tests this.
    """

    r0: Mapping[str, float]
    penalty: float = 30.0

    def __post_init__(self) -> None:
        r0 = {str(b): float(v) for b, v in dict(self.r0).items()}
        bad = {b: v for b, v in r0.items() if not (math.isfinite(v) and v > 0)}
        if bad:
            raise ValueError(f"r0 must be finite and > 0 for every block, got {bad}")
        penalty = float(self.penalty)
        if not (math.isfinite(penalty) and penalty > 0):
            raise ValueError(f"penalty must be finite and > 0, got {self.penalty!r}")
        object.__setattr__(self, "r0", MappingProxyType(r0))
        object.__setattr__(self, "penalty", penalty)

    def counts(
        self, where: np.ndarray, pattern: PointPattern, *, exclude_zero: bool = False
    ) -> np.ndarray:
        """Number of points of each block closer than its ``r0`` to each location.

        Parameters
        ----------
        where : np.ndarray
            (m, 2) locations in µm.
        pattern : PointPattern
            The points that exclude (the conditioning, i.e. the fit part).
        exclude_zero : bool
            Drop pairs at distance <= 1e-9 µm, as `neighbour_sums` does; set it
            when ``where`` are the points of ``pattern`` themselves.

        Returns
        -------
        np.ndarray
            (m, B) float32, columns in the order of ``pattern.blocks``; 0 for
            blocks without ``r0``.

        Raises
        ------
        ValueError
            If ``where`` does not have shape (m, 2) or has non-finite values, or
            ``r0`` names a block that ``pattern`` does not have.
        """
        where = np.asarray(where, dtype=np.float64)
        if where.size == 0:
            where = where.reshape(0, 2)
        if where.ndim != 2 or where.shape[1] != 2:
            raise ValueError(f"where must have shape (m, 2), got {where.shape}")
        if not np.isfinite(where).all():
            raise ValueError("where contains non-finite values")
        self._check_blocks(pattern)

        n_blocks = len(pattern.blocks)
        out = np.zeros((len(where), n_blocks), dtype=np.float32)
        if not self.r0:
            return out
        r0 = np.array([self.r0.get(b, 0.0) for b in pattern.blocks])  # 0: never counts
        rows, cols, r = _pairs(where, pattern.xy, float(r0.max()))
        block = pattern.point_block[cols]
        keep = r < r0[block]
        if exclude_zero:
            keep &= r > ZERO_TOL
        cell = rows[keep] * n_blocks + block[keep]
        out[:] = np.bincount(cell, minlength=len(where) * n_blocks).reshape(-1, n_blocks)
        return out

    def check(self, pattern: PointPattern) -> None:
        """Raise if two points of a block with ``r0`` are not farther apart than ``r0``.

        Call it on the **whole** pattern, before it is split: a pair of points
        from different parts (a val point near a fit point) is a pair of the
        whole pattern too, so the minimum over the whole pattern bounds every
        part and every part-against-fit design, while the minimum within the
        fit part alone can be larger than that bound.

        Raises
        ------
        ValueError
            If ``r0`` names a block that ``pattern`` does not have, or the
            smallest distance within a block is <= its ``r0``.
        """
        self._check_blocks(pattern)
        for block, r0 in self.r0.items():
            d_min = pattern.min_distance(block)
            if d_min <= r0:
                raise ValueError(
                    f"block {block!r}: the smallest distance between two points is "
                    f"{d_min:.4g} µm, not above r0 = {r0:g} µm; real points would get an "
                    "intensity of ~0 (a log pseudolikelihood of ~-penalty per pair). Choose "
                    "r0 below the minimum of the whole pattern"
                )

    def pair_r0(self, type_a: tuple[str, str], type_b: tuple[str, str]) -> float | None:
        """Radius of the exclusion between two types, or None.

        A point of block ``b`` is penalised only for points of the same block
        closer than ``r0_b`` (`counts`, as `pseudo_nll` uses them), so a pair
        ``((b, x), (b', y))`` has the radius ``r0_b`` if ``b == b'`` and ``b``
        has one, and none otherwise (also for two blocks that both have one).

        Parameters
        ----------
        type_a, type_b : tuple of (str, str)
            The types as ``(block, mark)``.

        Returns
        -------
        float or None

        Examples
        --------
        >>> HardCore({"cell": 8.4}).pair_r0(("cell", "B cells"), ("cell", "T cells"))
        8.4
        """
        if type_a[0] != type_b[0]:
            return None
        r0 = self.r0.get(type_a[0])
        return None if r0 is None else float(r0)

    def __repr__(self) -> str:
        radii = ", ".join(f"{b}: {v:g} µm" for b, v in self.r0.items()) or "no blocks"
        return f"HardCore({radii}, penalty {self.penalty:g})"

    def _check_blocks(self, pattern: PointPattern) -> None:
        unknown = [b for b in self.r0 if b not in pattern.blocks]
        if unknown:
            raise ValueError(f"unknown blocks {unknown}; blocks are {list(pattern.blocks)}")


def hard_core_mask(
    vocab: Sequence[tuple[str, str]],
    basis: RadialBasis,
    hard_core: HardCore | None,
    rule: str = "centre",
) -> np.ndarray:
    """Which coefficients of the interaction are free, given the hard core of each pair.

    Below ``r0`` no pair of a hard-core pair is ever observed, so a bump that
    lies inside the hard core is determined only by its tail beyond ``r0``,
    i.e. poorly. The mask fixes such coefficients at 0 for the pairs with a
    hard core (`HardCore.pair_r0`); pairs without one (e.g. every pair with a
    microbe in the Ntekas data) keep all bumps. Pass it as ``coef_mask`` of an
    interaction, or use ``Smalti(..., mask_hard_core=True)``.

    Parameters
    ----------
    vocab : sequence of (str, str)
        Types as ``(block, mark)``, in the order of the interaction.
    basis : RadialBasis
        The basis of the interaction.
    hard_core : HardCore or None
        The exclusion radii; None gives an all-True mask.
    rule : {"centre", "half_width"}
        ``"centre"``: bump ``k`` is fixed if its centre ``c_k < r0``.
        ``"half_width"``: fixed if ``c_k + w_k / 2 < r0`` (fixes fewer bumps).

    Returns
    -------
    np.ndarray
        (K, T, T) bool, True where a coefficient is free, symmetric in the
        last two axes.

    Raises
    ------
    ValueError
        If ``rule`` is unknown, or a pair would have no free bump left.

    Notes
    -----
    The mask lives here, not in `smalti.model.interaction`: it is a property
    of the hard core (which pairs have one, and its radius) applied to a
    basis, and the interaction knows nothing of the hard core.

    Examples
    --------
    >>> basis = RadialBasis.quadratic(120.0, 8)   # centres 0, 2.4, 9.8, ... µm
    >>> m = hard_core_mask([("cell", "A"), ("microbe", "x")], basis, HardCore({"cell": 8.4}))
    >>> m[:, 0, 0]          # cell x cell: the bumps at 0 and 2.4 µm are fixed
    array([False, False,  True,  True,  True,  True,  True,  True])
    >>> bool(m[:, 0, 1].all())    # cell x microbe: no hard core, all free
    True
    """
    if rule not in ("centre", "half_width"):
        raise ValueError(f"rule must be 'centre' or 'half_width', got {rule!r}")
    vocab = [tuple(t) for t in vocab]
    k, t = basis.n_basis, len(vocab)
    mask = np.ones((k, t, t), dtype=bool)
    if hard_core is None:
        return mask
    reach = basis.centres + (basis.widths / 2 if rule == "half_width" else 0.0)
    for i, a in enumerate(vocab):
        for j in range(i, t):
            r0 = hard_core.pair_r0(a, vocab[j])
            if r0 is None:
                continue
            free = reach >= r0
            if not free.any():
                raise ValueError(
                    f"every bump of {a} x {vocab[j]} lies inside its hard core "
                    f"(r0 = {r0:g} µm, rule {rule!r})"
                )
            mask[:, i, j] = mask[:, j, i] = free
    return mask
