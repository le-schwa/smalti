"""Summary statistics of a marked point pattern in a masked window.

Nearest-neighbour distribution `nearest_neighbour_G`, Ripley's `k_function`,
`l_function` and the pair correlation `pair_correlation`, for pairs of types
``(a, b)`` (``a == b`` allowed), each type observed in its own window: the
support of its block in the domain (``W_a``, a pixel mask). All functions
return one long table with the columns `COLUMNS`, so that `envelope` and
`smalti.pl.envelope` take any of them.

A type is ``(block, mark)``, a mark name that is unique in the vocabulary, or
``"block:<name>"`` for all points of a block taken as one type (e.g. all
cells). Points outside the window of their type are dropped with a warning.

Distances
---------
The default ``r`` runs from 0 to ``min(120 µm, a quarter of the shorter side
of the bounding box of W_a ∩ W_b)`` in steps of 0.5 µm: beyond about a quarter
of the window the estimators get too few pairs to be reliable (the rule of
thumb of Baddeley, Rubak & Turner 2015, *Spatial Point Patterns*, sec. 7.3).

Implementation
--------------
The pairs ``(i in a, j in b, i != j)`` closer than the largest distance needed
come from a KD-tree, in chunks over the ``a`` points: each chunk is added into
difference arrays over ``r`` and discarded, so the pairs are never all in
memory at once. The estimators are computed directly from their definitions,
with the weights of the edge correction (no smoothing other than the kernel of
`pair_correlation`).

The isotropic (Ripley) correction is not implemented: on a pixel mask it needs
the length of every circle ``b(x_i, d_ij)`` inside the window, one boundary
intersection per pair, while the translation correction needs one table
``gamma_ab(h)`` for all pairs; on rectangles the two are close (Baddeley et al.
2015, sec. 7.4).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import fft as sfft
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from smalti._support import Support, resolve_support
from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern

COLUMNS = [
    "statistic",
    "type_a",
    "type_b",
    "r",
    "value",
    "correction",
    "n_a",
    "n_b",
    "lambda_a",
    "lambda_b",
]
TypeSpec = str | tuple[str, str]
Pairs = Sequence[tuple[TypeSpec, TypeSpec]]

R_MAX_UM = 120.0
R_STEP_UM = 0.5
STOYAN = 0.15
#: pairs per chunk of the pair search
_CHUNK_PAIRS = 2_000_000
#: expected number of pairs above which a warning suggests `pp.subsample`
WARN_PAIRS = 200_000_000

__all__ = [
    "COLUMNS",
    "default_r",
    "k_function",
    "l_function",
    "nearest_neighbour_G",
    "pair_correlation",
]


# ----------------------------------------------------------------------
# types and windows


@dataclass(frozen=True)
class _Type:
    """One type of a pair: its points (global indices into the pattern) and window."""

    label: str
    xy: np.ndarray  # (n, 2)
    gid: np.ndarray  # (n,) index of every point in the pattern
    mask: np.ndarray  # (H, W) bool window
    area: float  # |W| in µm²

    @property
    def n(self) -> int:
        return len(self.xy)

    @property
    def intensity(self) -> float:
        return self.n / self.area if self.area > 0 else math.nan


def _label(pattern: PointPattern, block: str, mark: str) -> str:
    marks = [m for _, m in pattern.vocab]
    return mark if marks.count(mark) == 1 else f"{block}/{mark}"


def _resolve(pattern: PointPattern, spec: TypeSpec) -> tuple[str, np.ndarray, str]:
    """``(label, point mask, block)`` of one type spec."""
    vocab = list(pattern.vocab)
    if isinstance(spec, str) and spec.startswith("block:"):
        block = spec[len("block:") :]
        if block not in pattern.blocks:
            raise ValueError(f"unknown block {block!r} in {spec!r}; blocks are {pattern.blocks}")
        return spec, pattern.point_block == pattern.blocks.index(block), block
    if isinstance(spec, str):
        hits = [t for t in vocab if t[1] == spec]
        if not hits:
            raise ValueError(f"unknown type {spec!r}; give (block, mark), a mark or 'block:<name>'")
        if len(hits) > 1:
            raise ValueError(f"mark {spec!r} is in several blocks {hits}; give (block, mark)")
        t = hits[0]
    else:
        t = tuple(spec)
        if t not in vocab:
            raise ValueError(f"unknown type {spec!r}; types are (block, mark) of the vocab")
    return _label(pattern, *t), pattern.mark == vocab.index(t), t[0]


def _window(domain: Domain, support: Support | None, blocks: Sequence[str], block: str):
    allowed = resolve_support(blocks, domain, support)[list(blocks).index(block)]
    return np.isin(domain.labels, sorted(allowed))


def _types(pattern, domain, support, specs) -> dict:
    """``{spec: _Type}``; points outside the window of their type are dropped."""
    out = {}
    blocks = pattern.blocks
    windows: dict[str, np.ndarray] = {}
    for spec in specs:
        key = spec if isinstance(spec, str) else tuple(spec)
        if key in out:
            continue
        label, sel, block = _resolve(pattern, spec)
        if block not in windows:
            windows[block] = _window(domain, support, blocks, block)
        mask = windows[block]
        gid = np.flatnonzero(sel)
        xy = pattern.xy[gid]
        row, col, inside = domain.to_pixels(xy)
        ok = inside.copy()
        ok[inside] = mask[row[inside], col[inside]]
        if not ok.all():
            warnings.warn(
                f"{label}: {int((~ok).sum()):,} of {len(ok):,} points lie outside the window "
                "of their block and are left out",
                stacklevel=3,
            )
        area = float(mask.sum()) * domain.pixel_area
        out[key] = _Type(label, xy[ok], gid[ok], mask, area)
    return out


def _key(spec: TypeSpec):
    return spec if isinstance(spec, str) else tuple(spec)


def _check_pairs(pairs: Pairs) -> list[tuple[TypeSpec, TypeSpec]]:
    pairs = [tuple(p) for p in pairs]
    if not pairs or any(len(p) != 2 for p in pairs):
        raise ValueError("pairs must be a non-empty list of (type_a, type_b)")
    return pairs


def _bbox_side(mask: np.ndarray, px_um: float) -> float:
    """Shorter side of the bounding box of a mask, in µm; 0 if empty."""
    if not mask.any():
        return 0.0
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return min(rows[-1] - rows[0] + 1, cols[-1] - cols[0] + 1) * px_um


def default_r(domain: Domain, mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """Default distances: 0 to ``min(120 µm, side / 4)`` in 0.5-µm steps.

    ``side`` is the shorter side of the bounding box of ``W_a ∩ W_b`` (see the
    module docstring).
    """
    r_max = min(R_MAX_UM, _bbox_side(mask_a & mask_b, domain.px_um) / 4)
    n = math.floor(r_max / R_STEP_UM + 1e-9)
    return np.arange(n + 1) * R_STEP_UM


def _r_grid(r, domain, ta, tb) -> np.ndarray:
    if r is None:
        return default_r(domain, ta.mask, tb.mask)
    r = np.atleast_1d(np.asarray(r, dtype=np.float64))
    if r.ndim != 1 or not len(r) or not np.isfinite(r).all() or (r < 0).any():
        raise ValueError("r must be a non-empty 1-D array of finite distances >= 0")
    if (np.diff(r) <= 0).any():
        raise ValueError("r must be strictly increasing")
    return r


def _boundary_distance(domain: Domain, mask: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Distance (µm) of every point to the boundary of the window ``mask``.

    From the Euclidean distance transform of the mask (padded, so the edge of
    the raster is boundary too): the distance of the pixel centre to the
    nearest pixel centre outside, less half a pixel. Exact up to the pixel
    size; 0 for points outside the mask.
    """
    edt = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    row, col, inside = domain.to_pixels(xy)
    out = np.zeros(len(xy))
    d = edt[row[inside], col[inside]]
    out[inside] = np.where(d > 0, (d - 0.5) * domain.px_um, 0.0)
    return out


# ----------------------------------------------------------------------
# translation correction: gamma_ab(h) = |W_a ∩ (W_b - h)|


class _Overlap:
    """``gamma_ab(h) = |W_a ∩ (W_b - h)|`` for ``|h| <= reach``, by FFT, with bilinear lookup.

    ``gamma(h) = px² · sum_x A[x] B[x + h]`` on the pixel lattice, the
    cross-correlation of the two masks, computed once per pair of windows by
    FFT on the bounding box of ``A ∪ B``, zero-padded by the reach so the
    cyclic correlation does not wrap; rounded to whole pixels (it counts
    pixels). Between lattice offsets the overlap area of two unions of pixels
    is exactly the bilinear interpolation of the lattice values (the overlap of
    two unit squares shifted by ``(u, v)`` is ``(1 - |u|)(1 - |v|)``), so the
    lookup is exact for the pixelated windows.
    """

    def __init__(self, domain: Domain, mask_a: np.ndarray, mask_b: np.ndarray, reach: float):
        self.px = domain.px_um
        self.origin = domain.origin
        both = mask_a | mask_b
        if not both.any():
            raise ValueError("empty windows")
        rows, cols = np.flatnonzero(both.any(axis=1)), np.flatnonzero(both.any(axis=0))
        a = mask_a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].astype(np.float64)
        b = mask_b[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].astype(np.float64)
        k = math.ceil(reach / self.px) + 1
        shape = [sfft.next_fast_len(s + k, real=True) for s in a.shape]
        fa = sfft.rfft2(a, shape, workers=-1)
        fb = sfft.rfft2(b, shape, workers=-1)
        corr = sfft.irfft2(np.conj(fa) * fb, shape, workers=-1)  # corr[h] = sum_x A[x] B[x+h]
        del fa, fb
        idx = np.r_[np.arange(-k, 0) % shape[0], np.arange(0, k + 1)]
        jdx = np.r_[np.arange(-k, 0) % shape[1], np.arange(0, k + 1)]
        # table[k + dy, k + dx] = gamma at (row offset dy, column offset dx), in pixels
        self.table = np.rint(corr[np.ix_(idx, jdx)]) * self.px**2
        self.k = k

    def __call__(self, dxy: np.ndarray) -> np.ndarray:
        """``gamma_ab`` (µm²) at offsets ``dxy`` (m, 2) in µm (x, y)."""
        u = dxy[:, 1] / self.px + self.k  # rows follow y
        v = dxy[:, 0] / self.px + self.k
        i0, j0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        fu, fv = u - i0, v - j0
        t = self.table
        return (
            t[i0, j0] * (1 - fu) * (1 - fv)
            + t[i0 + 1, j0] * fu * (1 - fv)
            + t[i0, j0 + 1] * (1 - fu) * fv
            + t[i0 + 1, j0 + 1] * fu * fv
        )


def overlap_area(
    domain: Domain,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    dxy: np.ndarray | Sequence[float],
    reach: float | None = None,
) -> np.ndarray:
    """``gamma_ab(h) = |W_a ∩ (W_b - h)|`` in µm² at offsets ``h`` = ``dxy`` (m, 2) µm.

    The area of the points ``x`` of ``W_a`` with ``x + h`` in ``W_b``: the
    area in which a pair ``(x in a, x + h in b)`` can be observed. Computed by
    FFT and bilinear lookup (exact for pixel masks); ``reach`` (µm) bounds
    ``|h|``, by default the largest offset asked for.
    """
    dxy = np.atleast_2d(np.asarray(dxy, dtype=np.float64))
    if reach is None:
        reach = float(np.abs(dxy).max(initial=0.0)) * math.sqrt(2)
    return _Overlap(domain, np.asarray(mask_a, bool), np.asarray(mask_b, bool), reach)(dxy)


# ----------------------------------------------------------------------
# pairs


def _pairs_in_chunks(ta: _Type, tb: _Type, reach: float):
    """Yield ``(i, j, d)`` (index into a, index into b, distance) with ``d <= reach``, ``i != j``.

    ``i != j`` means different points of the pattern (global indices), so a
    type and a block containing it never pair a point with itself.
    """
    if ta.n == 0 or tb.n == 0:
        return
    tree_b = cKDTree(tb.xy)
    expected = max(tb.n / max(tb.area, 1e-12) * math.pi * reach**2, 1.0)
    step = max(1, int(_CHUNK_PAIRS / expected))
    for s in range(0, ta.n, step):
        chunk = cKDTree(ta.xy[s : s + step])
        m = chunk.sparse_distance_matrix(tree_b, reach, output_type="ndarray")
        i, j, d = m["i"].astype(np.int64) + s, m["j"].astype(np.int64), m["v"]
        keep = ta.gid[i] != tb.gid[j]
        yield i[keep], j[keep], d[keep]


def _warn_size(ta: _Type, tb: _Type, reach: float) -> None:
    expected = ta.n * tb.intensity * math.pi * reach**2
    if expected > WARN_PAIRS:
        warnings.warn(
            f"{ta.label} x {tb.label}: about {expected:,.0f} pairs within {reach:g} µm; "
            "this is slow. Consider thinning the pattern first (smalti.pp.subsample) or a "
            "smaller r",
            stacklevel=4,
        )


def _same(ta: _Type, tb: _Type) -> bool:
    return ta.n == tb.n and np.array_equal(ta.gid, tb.gid)


def _lambda_product(ta: _Type, tb: _Type) -> float:
    """``lambda_a lambda_b``; ``n (n - 1) / |W|²`` for the same type (unbiased under Poisson)."""
    if _same(ta, tb):
        return ta.n * (ta.n - 1) / ta.area**2
    return ta.n * tb.n / (ta.area * tb.area)


def _lambda_b_for_border(ta: _Type, tb: _Type) -> float:
    """``lambda_b`` seen from an ``a`` point: ``(n_b - 1) / |W_b|`` for the same type."""
    return ((tb.n - 1) if _same(ta, tb) else tb.n) / tb.area


def _range_add(acc: np.ndarray, lo: np.ndarray, hi: np.ndarray, vals: np.ndarray) -> None:
    """Add ``vals[p]`` to ``acc[lo[p]:hi[p]]`` for every ``p`` (difference arrays)."""
    use = lo < hi
    n = acc.shape[-1]
    acc += np.bincount(lo[use], vals[use], minlength=n + 1)[:n]
    acc -= np.bincount(hi[use], vals[use], minlength=n + 1)[:n]


# ----------------------------------------------------------------------
# second-order sums


def _second_order(ta: _Type, tb: _Type, r, domain, correction, kernel_h):
    """Weighted pair sums over ``r`` and the normalising constant per ``r``.

    Without a kernel (``kernel_h`` None): ``A0[k] = sum w_ij 1(d_ij <= r_k)``.
    With the Epanechnikov kernel of half-width ``h``: ``A[p, k] = sum w_ij
    d_ij^p 1(|r_k - d_ij| <= h)`` for ``p = 0, 1, 2``, from which the kernel
    sum ``sum w_ij e_h(r_k - d_ij)`` is a polynomial in ``r_k`` (exact). For
    ``"border"`` a pair counts at ``r_k`` only if ``b_i >= r_k``.

    Returns ``(A, denom)`` with ``denom[k]`` the normaliser: ``lambda_a
    lambda_b`` for translation and none, ``lambda_b * #{i : b_i >= r_k}`` for
    border.
    """
    nr = len(r)
    reach = float(r[-1]) + (kernel_h or 0.0)
    _warn_size(ta, tb, reach)
    moments = 1 if kernel_h is None else 3
    acc = np.zeros((moments, nr))
    if correction == "translation":
        gamma = _Overlap(domain, ta.mask, tb.mask, reach)
    elif correction == "none":
        w_none = 1.0 / (float((ta.mask & tb.mask).sum()) * domain.pixel_area)
    border = correction == "border"
    if border:
        b_i = _boundary_distance(domain, tb.mask, ta.xy)
        kmax = np.searchsorted(r, b_i, side="right")  # r_k <= b_i  <=>  k < kmax
    for i, j, d in _pairs_in_chunks(ta, tb, reach):
        if correction == "translation":
            g = gamma(tb.xy[j] - ta.xy[i])
            w = np.where(g > 0, 1.0 / np.where(g > 0, g, 1.0), 0.0)
        elif correction == "none":
            w = np.full(len(d), w_none)
        else:
            w = np.ones(len(d))
        if kernel_h is None:
            lo = np.searchsorted(r, d, side="left")  # first r_k >= d
            hi = np.full(len(d), nr)
        else:
            lo = np.searchsorted(r, d - kernel_h, side="left")
            hi = np.searchsorted(r, d + kernel_h, side="right")
        if border:
            hi = np.minimum(hi, kmax[i])
        for p in range(moments):
            _range_add(acc[p], lo, hi, w * d**p)
    acc = np.cumsum(acc, axis=1)
    if border:
        eligible = (b_i[:, None] >= r[None, :]).sum(axis=0) if ta.n else np.zeros(nr)
        denom = _lambda_b_for_border(ta, tb) * eligible
    else:
        denom = np.full(nr, _lambda_product(ta, tb))
    return acc, denom


def _kernel_sum(acc: np.ndarray, r: np.ndarray, h: float) -> np.ndarray:
    """``sum w e_h(r - d)`` from the moments, ``e_h(x) = 3/(4h) (1 - x²/h²)`` on ``|x| <= h``."""
    a0, a1, a2 = acc
    return 0.75 / h * ((1 - r**2 / h**2) * a0 + (2 * r / h**2) * a1 - a2 / h**2)


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _check_correction(correction: str, allowed: tuple[str, ...]) -> None:
    if correction not in allowed:
        raise ValueError(f"correction must be one of {allowed}, got {correction!r}")


def _frame(stat, ta, tb, r, value, correction) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "statistic": stat,
            "type_a": ta.label,
            "type_b": tb.label,
            "r": r,
            "value": value,
            "correction": correction,
            "n_a": ta.n,
            "n_b": tb.n,
            "lambda_a": ta.intensity,
            "lambda_b": tb.intensity,
        }
    )


def _too_small(ta: _Type, tb: _Type) -> bool:
    small = ta.n == 0 or tb.n == 0 or (_same(ta, tb) and ta.n < 2)
    if small:
        warnings.warn(
            f"{ta.label} x {tb.label}: too few points ({ta.n} and {tb.n}); values are NaN",
            stacklevel=4,
        )
    return small


def _run(stat, pattern, domain, support, pairs, r, correction, bandwidth=None) -> pd.DataFrame:
    pairs = _check_pairs(pairs)
    types = _types(pattern, domain, support, [t for p in pairs for t in p])
    frames = []
    for a, b in pairs:
        ta, tb = types[_key(a)], types[_key(b)]
        rr = _r_grid(r, domain, ta, tb)
        if _too_small(ta, tb):
            frames.append(_frame(stat, ta, tb, rr, np.full(len(rr), np.nan), correction))
            continue
        if stat == "G":
            value = _nn_G(ta, tb, rr, domain, correction)
        elif stat in ("K", "L"):
            acc, den = _second_order(ta, tb, rr, domain, correction, None)
            value = _ratio(acc[0], den)
            if stat == "L":
                value = np.sqrt(value / math.pi)
        else:
            h = bandwidth if bandwidth is not None else stoyan_bandwidth(ta, tb)
            if not (h > 0 and math.isfinite(h)):
                raise ValueError(f"bandwidth must be finite and > 0, got {h!r}")
            acc, den = _second_order(ta, tb, rr, domain, correction, h)
            with np.errstate(divide="ignore", invalid="ignore"):
                value = _ratio(_kernel_sum(acc, rr, h), den * 2 * math.pi * rr)
            value[rr <= 0] = np.nan
        frames.append(_frame(stat, ta, tb, rr, value, correction))
    out = pd.concat(frames, ignore_index=True)
    return out[COLUMNS]


def stoyan_bandwidth(ta: _Type, tb: _Type) -> float:
    """Half-width ``0.15 / sqrt(lambda)`` of the Epanechnikov kernel (Stoyan & Stoyan 1994).

    ``lambda`` is the density of the points of both types together, ``(n_a +
    n_b) / |W_a ∪ W_b|``, or ``lambda_a`` for the same type.
    """
    if _same(ta, tb):
        lam = ta.intensity
    else:
        union = float((ta.mask | tb.mask).sum())
        px2 = ta.area / max(float(ta.mask.sum()), 1.0)
        lam = (ta.n + tb.n) / (union * px2)
    return STOYAN / math.sqrt(lam)


# ----------------------------------------------------------------------
# public functions


def _nn_G(ta: _Type, tb: _Type, r, domain, correction) -> np.ndarray:
    tree = cKDTree(tb.xy)
    k = 2 if np.isin(ta.gid, tb.gid).any() else 1
    k = min(k, tb.n)
    d, j = tree.query(ta.xy, k=k)
    d, j = d.reshape(ta.n, k), j.reshape(ta.n, k)
    if k == 2:  # skip the point itself
        self_hit = tb.gid[np.minimum(j[:, 0], tb.n - 1)] == ta.gid
        nn = np.where(self_hit, d[:, 1], d[:, 0])
    else:
        nn = d[:, 0]
    if correction == "none":
        return (nn[:, None] <= r[None, :]).mean(axis=0)
    b = _boundary_distance(domain, tb.mask, ta.xy)
    ok = b[:, None] >= r[None, :]
    return _ratio((ok & (nn[:, None] <= r[None, :])).sum(axis=0), ok.sum(axis=0))


def nearest_neighbour_G(
    pattern: PointPattern,
    domain: Domain,
    support: Support | None,
    pairs: Pairs,
    r: np.ndarray | Sequence[float] | None = None,
    *,
    correction: str = "border",
) -> pd.DataFrame:
    r"""Nearest-neighbour distance distribution ``G_ab(r)``.

    The share of the ``a`` points whose nearest ``b`` point is at most ``r``
    away (for ``a == b``, or ``a`` inside ``b``, the nearest other point):

    .. math:: \hat G_{ab}(r) = \frac{\#\{i : d_i \le r,\ b_i \ge r\}}{\#\{i : b_i \ge r\}}

    with ``d_i`` the distance of ``a`` point ``i`` to its nearest ``b``
    point and ``b_i`` its distance to the boundary of ``W_b`` (reduced
    sample, ``correction="border"``: only points whose disc of radius ``r``
    lies in ``W_b`` count). ``correction="none"`` uses all ``a`` points. For
    a Poisson pattern ``G(r) = 1 - exp(-lambda_b pi r²)``.

    Parameters
    ----------
    pattern : PointPattern
    domain : Domain
    support : mapping of str to str or sequence of str, or None
        Compartments of each block (as in `Smalti`); the window ``W_a`` of a
        type is the support of its block. None: every compartment.
    pairs : sequence of (type, type)
        Types as ``(block, mark)``, a unique mark name or ``"block:<name>"``.
    r : array, optional
        Increasing distances (µm), >= 0; by default `default_r` per pair.
    correction : {"border", "none"}

    Returns
    -------
    pd.DataFrame
        Columns `COLUMNS`, ``statistic = "G"``; NaN (with a warning) for a
        pair with too few points.

    Examples
    --------
    >>> G = nearest_neighbour_G(pp, domain, {"cell": "tissue"}, [("block:cell", "block:cell")])
    """
    _check_correction(correction, ("border", "none"))
    return _run("G", pattern, domain, support, pairs, r, correction)


_SECOND_ORDER_DOC = r"""
    Parameters
    ----------
    pattern : PointPattern
    domain : Domain
    support : mapping of str to str or sequence of str, or None
        Compartments of each block (as in `Smalti`); the window ``W_a`` of a
        type is the support of its block. None: every compartment.
    pairs : sequence of (type, type)
        Types as ``(block, mark)``, a unique mark name or ``"block:<name>"``.
    r : array, optional
        Increasing distances (µm), >= 0; by default `default_r` per pair.
    correction : {"translation", "border", "none"}
    bandwidth : float, optional
        Half-width (µm) of the Epanechnikov kernel of `pair_correlation`;
        default `stoyan_bandwidth`. Ignored by the K and L functions.

    Returns
    -------
    pd.DataFrame
        Columns `COLUMNS`; NaN (with a warning) for a pair with too few
        points.

    Notes
    -----
    Points of ``a`` are observed in ``W_a``, points of ``b`` in ``W_b``. For
    a stationary process with cross pair correlation ``g_ab`` and any ``f``,

    .. math:: E \sum_{i \in a} \sum_{j \in b, j \ne i} f(x_j - x_i)
              = \lambda_a \lambda_b \int f(h)\, g_{ab}(h)\, \gamma_{ab}(h)\, dh,
              \qquad \gamma_{ab}(h) = |W_a \cap (W_b - h)|,

    because a pair with offset ``h`` is observed iff ``x_i`` lies in ``W_a``
    and ``x_i + h`` in ``W_b``. Weighting each pair with ``1 /
    gamma_ab(x_j - x_i)`` (translation correction, Ohser & Stoyan 1981) and
    ``f(h) = 1(|h| <= r)`` gives the unbiased

    .. math:: \hat K_{ab}(r) = \frac{1}{\hat\lambda_a \hat\lambda_b}
              \sum_{i \in a} \sum_{j \in b, j \ne i}
              \frac{1(d_{ij} \le r)}{\gamma_{ab}(x_j - x_i)},

    with ``lambda_a = n_a / |W_a|`` and, for ``a == b``, ``lambda_a² = n_a
    (n_a - 1) / |W_a|²``. With one window for both types this is the usual
    estimator; ``K_ab = K_ba`` when ``W_a == W_b``. ``correction="none"``
    replaces ``gamma_ab(h)`` by ``gamma_ab(0) = |W_a ∩ W_b|``.
    ``correction="border"`` (reduced sample) keeps only ``a`` points at
    least ``r`` from the boundary of ``W_b``:

    .. math:: \hat K_{ab}(r) = \frac{\sum_{i: b_i \ge r} \#\{j \in b, j \ne i :
              d_{ij} \le r\}}{\hat\lambda_b \, \#\{i : b_i \ge r\}}.

    ``L(r) = sqrt(K(r) / pi)``. The pair correlation replaces ``1(d <= r)``
    by the Epanechnikov kernel ``e_h(r - d) = 3/(4h) (1 - (r - d)²/h²)`` on
    ``|r - d| <= h`` and divides by ``2 pi r``:

    .. math:: \hat g_{ab}(r) = \frac{1}{2\pi r\, \hat\lambda_a \hat\lambda_b}
              \sum_{i \in a} \sum_{j \in b, j \ne i}
              \frac{e_h(r - d_{ij})}{\gamma_{ab}(x_j - x_i)}

    (border: as for K, over the ``a`` points with ``b_i >= r``). Under
    complete spatial randomness ``K = pi r²``, ``L = r``, ``g = 1``.
"""


def k_function(
    pattern: PointPattern,
    domain: Domain,
    support: Support | None,
    pairs: Pairs,
    r: np.ndarray | Sequence[float] | None = None,
    *,
    correction: str = "translation",
    bandwidth: float | None = None,
) -> pd.DataFrame:
    _check_correction(correction, ("translation", "border", "none"))
    return _run("K", pattern, domain, support, pairs, r, correction)


def l_function(
    pattern: PointPattern,
    domain: Domain,
    support: Support | None,
    pairs: Pairs,
    r: np.ndarray | Sequence[float] | None = None,
    *,
    correction: str = "translation",
    bandwidth: float | None = None,
) -> pd.DataFrame:
    _check_correction(correction, ("translation", "border", "none"))
    return _run("L", pattern, domain, support, pairs, r, correction)


def pair_correlation(
    pattern: PointPattern,
    domain: Domain,
    support: Support | None,
    pairs: Pairs,
    r: np.ndarray | Sequence[float] | None = None,
    *,
    correction: str = "translation",
    bandwidth: float | None = None,
) -> pd.DataFrame:
    _check_correction(correction, ("translation", "border", "none"))
    return _run("g", pattern, domain, support, pairs, r, correction, bandwidth)


k_function.__doc__ = (
    """Ripley's cross K function ``K_ab(r)``, directly from the definition.
"""
    + _SECOND_ORDER_DOC
    + """
    Examples
    --------
    >>> K = k_function(pp, domain, {"cell": "tissue"}, [("T cells", "B cells")])
"""
)
l_function.__doc__ = (
    """Besag's ``L_ab(r) = sqrt(K_ab(r) / pi)``; see `k_function`.
"""
    + _SECOND_ORDER_DOC
    + """
    Examples
    --------
    >>> L = l_function(pp, domain, {"cell": "tissue"}, [("block:cell", "block:cell")])
"""
)
pair_correlation.__doc__ = (
    """Cross pair correlation ``g_ab(r)``, kernel estimate (Epanechnikov, Stoyan bandwidth).
"""
    + _SECOND_ORDER_DOC
    + """
    Examples
    --------
    >>> g = pair_correlation(pp, domain, {"cell": "tissue"}, [("block:cell", "block:cell")])
"""
)
