"""Quadrature nodes for the integral term of the pseudolikelihood.

The log pseudolikelihood of a marked Gibbs process,
``sum_i log lambda*(x_i, c_i) - sum_c integral lambda*(u, c) du``, needs the
integral over the support of each type. `quadrature` approximates it by a
regular grid: one node at the centre of every grid cell of side ``spacing_um``,
each node standing for the area ``spacing_um**2``. A node enters the integral of a
type only if it lies in the support of that type's block.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from smalti._support import UNOBSERVED, Support, allowed_table, resolve_support
from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern


@dataclass(frozen=True, eq=False)
class Quadrature:
    """Grid nodes with the support of each block.

    Arrays are copied on construction and set read-only.

    Parameters
    ----------
    xy : np.ndarray
        (M, 2) node centres in µm.
    spacing_um : float
        Grid spacing in µm, > 0; every node stands for ``spacing_um**2``.
    blocks : tuple of str
        Unique block names, in the order of the columns of ``in_support``.
    in_support : np.ndarray
        (M, B) bool, whether node ``j`` lies in the support of block ``b``.
        Every node lies in the support of at least one block.

    Raises
    ------
    ValueError
        If any of the invariants above is violated.

    See Also
    --------
    quadrature : builds the nodes from a domain.
    """

    xy: np.ndarray  # (M, 2) float64, µm
    spacing_um: float  # grid spacing in µm
    blocks: tuple[str, ...]  # column order of `in_support`
    in_support: np.ndarray  # (M, B) bool

    def __post_init__(self) -> None:
        spacing_um = float(self.spacing_um)
        if not (math.isfinite(spacing_um) and spacing_um > 0):
            raise ValueError(f"spacing_um must be finite and > 0, got {self.spacing_um!r}")
        xy = np.array(self.xy, dtype=np.float64)
        if xy.size == 0:
            xy = xy.reshape(0, 2)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError(f"xy must have shape (M, 2), got {xy.shape}")
        if not np.isfinite(xy).all():
            raise ValueError("xy contains non-finite values")
        blocks = tuple(str(b) for b in self.blocks)
        if len(set(blocks)) != len(blocks):
            raise ValueError(f"block names must be unique, got {list(blocks)}")
        in_support = np.array(self.in_support)
        if in_support.dtype != bool:
            raise ValueError(f"in_support must be a bool array, got {in_support.dtype}")
        shape = (len(xy), len(blocks))
        if in_support.size == 0:
            in_support = in_support.reshape(shape)
        if in_support.shape != shape:
            raise ValueError(f"in_support must have shape {shape}, got {in_support.shape}")
        if not in_support.any(axis=1).all():
            raise ValueError("every node must lie in the support of at least one block")
        for arr in (xy, in_support):
            arr.setflags(write=False)
        object.__setattr__(self, "xy", xy)
        object.__setattr__(self, "spacing_um", spacing_um)
        object.__setattr__(self, "blocks", blocks)
        object.__setattr__(self, "in_support", in_support)

    @property
    def n_nodes(self) -> int:
        """Number of nodes M."""
        return len(self.xy)

    @property
    def weight(self) -> float:
        """Area in µm² that each node stands for."""
        return self.spacing_um**2

    def area(self, block: str | None = None) -> float:
        """Area in µm² of the support of ``block``, or of all nodes by default.

        Raises
        ------
        ValueError
            If ``block`` is not one of `blocks`.
        """
        if block is None:
            return self.weight * self.n_nodes
        return self.weight * int(self.in_support[:, self._block_index(block)].sum())

    def type_support(self, pattern: PointPattern) -> np.ndarray:
        """(M, T) bool support of every type of ``pattern``.

        The columns follow ``pattern.vocab``; blocks are matched by name, so
        the block order of ``pattern`` may differ from `blocks`.

        Raises
        ------
        ValueError
            If a block of ``pattern`` is not one of `blocks`.
        """
        cols = np.array([self._block_index(b) for b in pattern.blocks], dtype=np.int64)
        return self.in_support[:, cols[pattern.type_block]]

    def __repr__(self) -> str:
        areas = ", ".join(f"{b}: {self.area(b) / 1e6:.1f} mm²" for b in self.blocks)
        return f"Quadrature({self.n_nodes:,} nodes at {self.spacing_um:g} µm, {areas})"

    def _block_index(self, name: str) -> int:
        try:
            return self.blocks.index(name)
        except ValueError:
            raise ValueError(f"unknown block {name!r}; blocks are {list(self.blocks)}") from None


def quadrature(
    domain: Domain,
    pattern: PointPattern,
    support: Support | None = None,
    spacing_um: float = 20.0,
) -> Quadrature:
    """Grid nodes over the domain, kept where they lie in a block's support.

    Node centres lie at ``(k + 0.5) * spacing_um`` for integer ``k``, i.e. the grid
    is aligned to absolute multiples of ``spacing_um``, not to the domain origin.
    The label of a node is the label of the domain pixel under its centre;
    nodes in no block's support (unobserved, empty, or a compartment no block
    may use) are dropped, since they contribute to no integral.

    Parameters
    ----------
    domain : Domain
        Label raster in the same coordinates as ``pattern``.
    pattern : PointPattern
        Gives the blocks.
    support : mapping of str to str or sequence of str, optional
        Compartment name(s) per block, as in `smalti.pp.check_alignment`. A
        block not in the mapping, or ``support=None``, may lie in every
        compartment (any label >= 1).
    spacing_um : float
        Grid spacing in µm, > 0. The workshop paper (Schwarzmeier & Müller,
        2026) uses 20.

    Returns
    -------
    Quadrature
        Nodes in row-major order (y outer, x inner); ``blocks`` is
        ``pattern.blocks``.

    Raises
    ------
    ValueError
        If ``spacing_um`` is not finite and > 0, ``support`` names an unknown block
        or compartment, or no node lies in any support.

    Warns
    -----
    UserWarning
        If ``spacing_um`` is smaller than ``domain.px_um`` (nodes finer than the
        raster they are labelled from).

    Examples
    --------
    >>> support = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
    >>> quad = quadrature(domain, pattern, support, spacing_um=20.0)
    >>> quad.type_support(pattern).dtype  # (M, T) bool
    dtype('bool')
    """
    spacing_um = float(spacing_um)
    if not (math.isfinite(spacing_um) and spacing_um > 0):
        raise ValueError(f"spacing_um must be finite and > 0, got {spacing_um!r}")
    if spacing_um < domain.px_um:
        warnings.warn(
            f"spacing_um={spacing_um:g} µm is finer than the domain raster "
            f"({domain.px_um:g} µm); "
            "neighbouring nodes share a pixel's label",
            UserWarning,
            stacklevel=2,
        )
    allowed = resolve_support(pattern.blocks, domain, support)

    xmin, ymin, xmax, ymax = domain.extent
    xs, ys = _aligned_axis(xmin, xmax, spacing_um), _aligned_axis(ymin, ymax, spacing_um)
    gx, gy = np.meshgrid(xs, ys)
    xy = np.column_stack([gx.ravel(), gy.ravel()])

    labels = domain.label_at(xy)
    in_support = allowed_table(allowed, domain)[:, labels - UNOBSERVED].T
    keep = in_support.any(axis=1)
    if not keep.any():
        raise ValueError("no quadrature node lies in the support of any block")
    return Quadrature(xy[keep], spacing_um, pattern.blocks, in_support[keep])


# ----------------------------------------------------------------------
# Helpers


def _aligned_axis(lo: float, hi: float, spacing_um: float) -> np.ndarray:
    """Centres ``(k + 0.5) * spacing_um`` of the grid cells overlapping ``[lo, hi)``."""
    k0 = math.floor(round(lo / spacing_um, 9))
    k1 = math.ceil(round(hi / spacing_um, 9))
    return (np.arange(k0, max(k1, k0 + 1)) + 0.5) * spacing_um
