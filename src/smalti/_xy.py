"""Grouping of points by location."""

from __future__ import annotations

import numpy as np
import pandas as pd


def xy_codes(xy: np.ndarray, resolution: float = 1e-3) -> np.ndarray:
    """Integer code of each point's location, up to ``resolution``.

    Coordinates are rounded to a grid of spacing ``resolution`` anchored at
    the lower-left corner of the bounding box; points in the same grid cell
    get the same code. This is O(n) unless the grid is too large for one
    int64 key, in which case the cells are found by sorting.

    Parameters
    ----------
    xy : np.ndarray
        (n, 2) coordinates in micrometres.
    resolution : float
        Grid spacing in micrometres.

    Returns
    -------
    np.ndarray
        (n,) int64 code in ``[0, n_locations)``, numbered by first
        appearance; equal codes mean the same location.

    Raises
    ------
    ValueError
        If ``xy`` does not have shape (n, 2) or has non-finite values, or
        ``resolution`` is not finite and > 0 or too small to represent the
        extent of ``xy``.
    """
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"xy must have shape (n, 2), got {xy.shape}")
    if not np.isfinite(xy).all():
        raise ValueError("xy contains non-finite values")
    if not (np.isfinite(resolution) and resolution > 0):
        raise ValueError(f"resolution must be finite and > 0, got {resolution}")
    if len(xy) == 0:
        return np.zeros(0, dtype=np.int64)

    k = np.rint((xy - xy.min(axis=0)) / resolution)
    if not np.isfinite(k).all():
        raise ValueError(f"resolution {resolution} is too small for the extent of xy")
    kx_max, ky_max = k.max(axis=0)
    if (int(kx_max) + 1) * (int(ky_max) + 1) <= np.iinfo(np.int64).max:
        k = k.astype(np.int64)
        key = k[:, 0] * (int(ky_max) + 1) + k[:, 1]
    else:  # the grid has more cells than int64 keys
        _, key = np.unique(k, axis=0, return_inverse=True)
        key = key.reshape(-1)
    codes, _ = pd.factorize(key)
    return codes.astype(np.int64, copy=False)
