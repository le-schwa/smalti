"""Random subsampling of a point pattern, per block.

`subsample` reduces a large pattern (e.g. millions of microbe points) to a
manageable size before splitting and fitting. The result is an ordinary
`PointPattern` that replaces the original in later steps; the subsampling
fraction is not stored and not used as an offset.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from smalti.data.pattern import PointPattern
from smalti.pp.split import _group_codes


def subsample(
    pattern: PointPattern,
    n: int | Mapping[str, int] | None = None,
    frac: float | Mapping[str, float] | None = None,
    *,
    seed: int | None = 0,
    groups: ArrayLike | Literal["xy"] | None = None,
    xy_resolution: float = 1e-3,
    min_count: int = 5,
) -> PointPattern:
    """Randomly reduce the points of some or all blocks.

    Two modes, chosen per block:

    - ``n``: keep exactly ``n`` points, drawn without replacement (like
      ``microbe_points(n_max=...)`` in the reference analysis). A block with
      at most ``n`` points is kept completely.
    - ``frac``: keep each point independently with probability ``frac``
      (independent thinning), so the kept count is random.

    Every block draws from its own random stream, spawned from ``seed`` by
    `numpy.random.SeedSequence` and indexed by the block's position in
    ``pattern.blocks``; changing the specification of one block does not
    change the selection in another.

    Recommended order: restrict the pattern to the support first, then
    subsample, then split with `thin`.

    Parameters
    ----------
    pattern : PointPattern
        Pattern to subsample.
    n : int or mapping of str to int, optional
        Number of points to keep, >= 0. A scalar applies to every block, a
        mapping only to the named blocks. ``n=0`` removes all points of a
        block; its types stay in the vocabulary.
    frac : float or mapping of str to float, optional
        Probability of keeping a point, in (0, 1]; scalar or mapping as for
        ``n``. A block may be given ``n`` or ``frac``, not both. Blocks given
        neither (or None) are kept completely.
    seed : int, optional
        Seed for `numpy.random.SeedSequence`; None draws a fresh seed.
    groups : array-like or "xy", optional
        (n,) hashable label of each point, or ``"xy"`` to group points by
        location (as in `thin`). Groups are then kept or dropped as a whole:
        with ``frac`` each group is kept with probability ``frac``; with ``n``
        the groups are visited in random order and a group is kept if the
        running count stays <= ``n``, otherwise skipped. The result then has
        at most ``n`` points, usually close to but not exactly ``n``. Groups
        are evaluated per block, so a group spanning several blocks (e.g.
        one location) may be kept in one block and dropped in another.
    xy_resolution : float
        Distance in micrometres up to which coordinates count as the same
        location, for ``groups="xy"``.
    min_count : int
        Warn about types with fewer than this many points left.

    Returns
    -------
    PointPattern
        ``pattern.subset(keep)``: the same ``vocab`` and ``name``, with
        ``weight`` and ``point_id`` subset and the original point order.

    Raises
    ------
    ValueError
        If neither ``n`` nor ``frac`` is given, a block is given both, a
        block name is unknown, a value is invalid, or ``groups`` is invalid
        (see `thin`).

    Warns
    -----
    UserWarning
        If types that lost points are left with fewer than ``min_count``
        points, and separately if types lose all their points.

    Examples
    --------
    Reduce the microbe block to about 40,000 points, keeping each bin whole,
    then split:

    >>> small = subsample(pp, n={"microbe": 40_000}, seed=0, groups="xy")
    >>> sp = thin(small, seed=1, groups="xy")
    """
    spec = _resolve_spec(pattern.blocks, n, frac)
    codes = None if groups is None else _group_codes(pattern, groups, xy_resolution)[0]
    streams = np.random.SeedSequence(seed).spawn(len(pattern.blocks))

    keep = np.ones(pattern.n, dtype=bool)
    for k, block in enumerate(pattern.blocks):
        if block not in spec:
            continue
        mode, value = spec[block]
        idx = np.flatnonzero(pattern.point_block == k)
        if mode == "n" and value >= len(idx):
            continue
        rng = np.random.default_rng(streams[k])
        if codes is None:
            if mode == "n":
                sel = np.zeros(len(idx), dtype=bool)
                sel[rng.choice(len(idx), value, replace=False)] = True
            else:
                sel = rng.random(len(idx)) < value
        else:
            local, uniques = pd.factorize(codes[idx])
            if mode == "n":
                kept = _fill_groups(np.bincount(local, minlength=len(uniques)), value, rng)
            else:
                kept = rng.random(len(uniques)) < value
            sel = kept[local]
        keep[idx] = sel

    result = pattern.subset(keep)
    _warn_counts(pattern, result, min_count)
    return result


# ----------------------------------------------------------------------
# Helpers


def _resolve_spec(
    blocks: tuple[str, ...],
    n: int | Mapping[str, int] | None,
    frac: float | Mapping[str, float] | None,
) -> dict[str, tuple[str, float]]:
    """Map each block to subsample onto ``("n", count)`` or ``("frac", p)``."""
    if n is None and frac is None:
        raise ValueError("give n or frac")
    out: dict[str, tuple[str, float]] = {}
    for mode, value, check in (("n", n, _check_n), ("frac", frac, _check_frac)):
        if value is None:
            continue
        per_block = dict(value) if isinstance(value, Mapping) else dict.fromkeys(blocks, value)
        unknown = [b for b in per_block if b not in blocks]
        if unknown:
            raise ValueError(f"unknown blocks {unknown}; blocks are {list(blocks)}")
        for b, v in per_block.items():
            if v is None:
                continue
            if b in out:
                raise ValueError(f"block {b!r} is given both n and frac")
            out[b] = (mode, check(v, b))
    return out


def _check_n(value: object, block: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"n must be an integer >= 0, got {value!r} for block {block!r}")
    return int(value)


def _check_frac(value: object, block: str) -> float:
    try:
        p = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        p = np.nan
    if isinstance(value, bool) or not (np.isfinite(p) and 0 < p <= 1):
        raise ValueError(f"frac must be finite and in (0, 1], got {value!r} for block {block!r}")
    return p


def _fill_groups(size: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Groups to keep, visited in random order, while the running count stays <= ``n``.

    Equivalent to a loop over the shuffled groups that keeps a group if it
    still fits and skips it otherwise, but vectorised: each pass keeps the
    longest fitting prefix of the remaining groups that can still fit.
    """
    kept = np.zeros(len(size), dtype=bool)
    rest = rng.permutation(len(size))
    left = n
    while left > 0 and rest.size:
        rest = rest[size[rest] <= left]  # larger groups can never fit again
        if not rest.size:
            break
        cum = np.cumsum(size[rest])
        k = int(np.searchsorted(cum, left, side="right"))  # >= 1, since size[rest[0]] <= left
        kept[rest[:k]] = True
        left -= int(cum[k - 1])
        rest = rest[k:]
    return kept


def _warn_counts(before: PointPattern, after: PointPattern, min_count: int) -> None:
    """Warn about types that lost all points, or lost points and have fewer than ``min_count``."""
    old, new = before.counts(), after.counts()
    rare = (new < old) & (new > 0) & (new < min_count)
    gone = (old > 0) & (new == 0)
    for mask, counts, what in (
        (rare, new, f"have fewer than {min_count} points left after subsampling"),
        (gone, old, "lost all their points in subsampling (counts before)"),
    ):
        if mask.any():
            listed = ", ".join(f"{b}:{m} ({k})" for (b, m), k in counts[mask].items())
            warnings.warn(f"{int(mask.sum())} types {what}: {listed}", UserWarning, stacklevel=3)
