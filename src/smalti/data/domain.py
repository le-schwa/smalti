"""Observation window: where points could have been observed, divided into compartments."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

DEFAULT_COMPARTMENT = "window"


@dataclass(frozen=True, eq=False)
class Domain:
    """A pixel raster of compartment labels placed in micrometre coordinates.

    Each pixel carries one label: -1 = not observed, 0 = observed but empty,
    >= 1 = a compartment named in ``names``.

    Coordinate convention: with ``origin = (x0, y0)``, the pixel at row ``i``,
    column ``j`` covers ``x in [x0 + j*px_um, x0 + (j+1)*px_um)`` and
    ``y in [y0 + i*px_um, y0 + (i+1)*px_um)``. Rows follow y and columns
    follow x; y increases with the row index (no flip). A point exactly on a
    pixel edge belongs to the pixel with the higher index.

    ``labels`` is copied on construction, stored in the smallest signed integer
    dtype that holds its values (int8 for up to 127 compartments) and set
    read-only; ``names`` is stored as a read-only mapping.

    Parameters
    ----------
    labels : np.ndarray
        (H, W) integer label of each pixel. A boolean array is converted
        (False -> 0, True -> 1).
    px_um : float
        Edge length of one square pixel in micrometres.
    origin : tuple of float
        ``(x0, y0)`` in micrometres of the corner of pixel ``[0, 0]``.
    names : mapping of int to str
        Compartment name of each positive label. Labels that do not occur in
        the raster are allowed (zero area).
    name : str, optional
        Section name, for plots and messages.

    Raises
    ------
    ValueError
        If any of the invariants above is violated.
    """

    labels: np.ndarray  # (H, W) compact int, -1 unobserved, 0 empty, >= 1 compartment
    px_um: float  # pixel edge length in µm
    origin: tuple[float, float] = (0.0, 0.0)  # (x0, y0) in µm of the corner of pixel [0, 0]
    names: Mapping[int, str] = field(default_factory=dict)  # label -> compartment name
    name: str | None = None  # section name, for cohorts and plots

    def __post_init__(self) -> None:
        labels = np.array(self.labels)
        if labels.ndim != 2:
            raise ValueError(f"labels must be 2-D, got shape {labels.shape}")
        if labels.dtype == bool:
            labels = labels.astype(np.int8)
        elif not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"labels must be an integer or boolean array, got {labels.dtype}")
        if labels.size and labels.min() < -1:
            raise ValueError("labels must be >= -1")
        # `np.array` above already copied, so this never aliases the input.
        labels = labels.astype(_label_dtype(labels), copy=False)

        px_um = float(self.px_um)
        if not (math.isfinite(px_um) and px_um > 0):
            raise ValueError(f"px_um must be finite and > 0, got {self.px_um!r}")

        origin = tuple(float(v) for v in self.origin)
        if len(origin) != 2 or not all(math.isfinite(v) for v in origin):
            raise ValueError(f"origin must be two finite numbers, got {self.origin!r}")

        names = _check_names(self.names)
        unnamed = sorted(set(np.unique(labels[labels > 0]).tolist()) - set(names))
        if unnamed:
            raise ValueError(f"labels without a name: {unnamed}")

        labels.setflags(write=False)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "px_um", px_um)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "names", MappingProxyType(names))

    def __reduce__(self):
        """Pickle support: ``names`` is a read-only mapping proxy, which cannot be
        pickled itself; it is stored as a plain dict and wrapped again by
        ``__post_init__`` on load."""
        return (type(self), (self.labels, self.px_um, self.origin, dict(self.names), self.name))

    def __deepcopy__(self, memo: dict) -> Domain:
        """The domain itself: it is immutable, so a deep copy (e.g. of a model
        holding it) can share it instead of copying the raster."""
        return self

    # ------------------------------------------------------------------
    # Constructors

    @classmethod
    def from_labels(
        cls,
        labels: np.ndarray,
        px_um: float,
        origin: tuple[float, float] = (0.0, 0.0),
        names: Mapping[int, str] | None = None,
        name: str | None = None,
    ) -> Domain:
        """Build a domain from a label raster.

        Parameters
        ----------
        labels : np.ndarray
            (H, W) integer or boolean label raster; see `Domain`.
        px_um : float
            Pixel edge length in micrometres.
        origin : tuple of float
            ``(x0, y0)`` in micrometres of the corner of pixel ``[0, 0]``.
        names : mapping of int to str, optional
            Compartment name of each positive label. May be omitted if
            ``labels`` has no positive values, or if it is boolean (then
            ``names = {1: "window"}``).
        name : str, optional
            Section name.

        Returns
        -------
        Domain

        Raises
        ------
        ValueError
            If ``names`` is omitted although ``labels`` has positive integer
            values, or an invariant of `Domain` is violated.
        """
        labels = np.asarray(labels)
        if names is None:
            if labels.dtype == bool:
                names = {1: DEFAULT_COMPARTMENT}
            else:
                positive = np.unique(labels[labels > 0]).tolist() if labels.size else []
                if positive:
                    raise ValueError(f"names is required; unnamed labels: {positive}")
                names = {}
        return cls(labels, px_um, origin, names, name)

    @classmethod
    def rectangle(
        cls,
        width_um: float,
        height_um: float,
        px_um: float,
        origin: tuple[float, float] = (0.0, 0.0),
        name: str | None = None,
    ) -> Domain:
        """A rectangular window made of one compartment, ``"window"``.

        The extent is rounded up to whole pixels: the raster has
        ``ceil(width_um / px_um)`` columns and ``ceil(height_um / px_um)``
        rows, so it may be slightly larger than requested.

        Parameters
        ----------
        width_um, height_um : float
            Requested size in micrometres along x and y.
        px_um : float
            Pixel edge length in micrometres.
        origin : tuple of float
            ``(x0, y0)`` in micrometres of the lower corner.
        name : str, optional
            Section name.

        Returns
        -------
        Domain

        Raises
        ------
        ValueError
            If a size or ``px_um`` is not finite and > 0.
        """
        for what, v in (("width_um", width_um), ("height_um", height_um), ("px_um", px_um)):
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"{what} must be finite and > 0, got {v!r}")
        shape = (_n_pixels(height_um, px_um), _n_pixels(width_um, px_um))
        return cls(np.ones(shape, dtype=np.int64), px_um, origin, {1: DEFAULT_COMPARTMENT}, name)

    # ------------------------------------------------------------------
    # Properties

    @property
    def shape(self) -> tuple[int, int]:
        """Raster shape ``(H, W)``."""
        return self.labels.shape

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """Bounding box ``(xmin, ymin, xmax, ymax)`` in µm of the whole raster."""
        h, w = self.shape
        corners = self._index_to_um(np.array([0, 0, h, h]), np.array([0, w, 0, w]))
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))

    @property
    def pixel_area(self) -> float:
        """Area of one pixel in µm^2."""
        return self.px_um**2

    @property
    def compartments(self) -> tuple[str, ...]:
        """Compartment names ordered by label."""
        return tuple(self.names[k] for k in sorted(self.names))

    @property
    def has_unobserved(self) -> bool:
        """Whether any pixel is unobserved (label -1)."""
        return bool((self.labels == -1).any())

    # ------------------------------------------------------------------
    # Lookups

    def to_pixels(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixel containing each point.

        Parameters
        ----------
        xy : np.ndarray
            (n, 2) coordinates in micrometres.

        Returns
        -------
        row, col : np.ndarray
            (n,) int pixel indices; -1 for points off the raster.
        inside : np.ndarray
            (n,) bool, whether the point lies on the raster. Non-finite
            coordinates count as off the raster.

        Raises
        ------
        ValueError
            If ``xy`` does not have shape (n, 2).
        """
        xy = np.asarray(xy, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError(f"xy must have shape (n, 2), got {xy.shape}")
        row_f, col_f = self._um_to_index(xy)
        row_f, col_f = np.floor(row_f), np.floor(col_f)
        h, w = self.shape
        # NaN fails every comparison, so non-finite points end up outside.
        inside = (row_f >= 0) & (row_f < h) & (col_f >= 0) & (col_f < w)
        row = np.where(inside, row_f, -1).astype(np.int64)
        col = np.where(inside, col_f, -1).astype(np.int64)
        return row, col, inside

    def label_at(self, xy: np.ndarray) -> np.ndarray:
        """Label of the pixel under each point.

        Parameters
        ----------
        xy : np.ndarray
            (n, 2) coordinates in micrometres.

        Returns
        -------
        np.ndarray
            (n,) int label; -1 for points off the raster.
        """
        row, col, inside = self.to_pixels(xy)
        out = np.full(len(row), -1, dtype=np.int64)
        out[inside] = self.labels[row[inside], col[inside]]
        return out

    def mask(self, compartments: str | Sequence[str] | None = None) -> np.ndarray:
        """Pixels belonging to the given compartments.

        Parameters
        ----------
        compartments : str or sequence of str, optional
            One compartment name or several; all compartments (labels >= 1)
            by default.

        Returns
        -------
        np.ndarray
            (H, W) bool.

        Raises
        ------
        KeyError
            If a name is not a compartment of this domain.
        """
        if compartments is None:
            return self.labels >= 1
        if isinstance(compartments, str):
            compartments = [compartments]
        code = {v: k for k, v in self.names.items()}
        unknown = [c for c in compartments if c not in code]
        if unknown:
            raise KeyError(
                f"unknown compartments {unknown}; compartments are {list(self.compartments)}"
            )
        return np.isin(self.labels, [code[c] for c in compartments])

    def area(self, compartments: str | Sequence[str] | None = None) -> float:
        """Area in µm^2 of the given compartments.

        Parameters
        ----------
        compartments : str or sequence of str, optional
            See `mask`.

        Returns
        -------
        float

        Raises
        ------
        KeyError
            If a name is not a compartment of this domain.
        """
        return float(self.mask(compartments).sum()) * self.pixel_area

    def pixel_centres(self, mask: np.ndarray) -> np.ndarray:
        """Centres of the selected pixels.

        Parameters
        ----------
        mask : np.ndarray
            (H, W) bool selection of pixels, e.g. from `mask`.

        Returns
        -------
        np.ndarray
            (m, 2) coordinates in micrometres, in row-major pixel order.

        Raises
        ------
        ValueError
            If ``mask`` is not a boolean array of shape (H, W).
        """
        mask = np.asarray(mask)
        if mask.shape != self.shape:
            raise ValueError(f"mask must have shape {self.shape}, got {mask.shape}")
        if mask.dtype != bool:
            raise ValueError(f"mask must be boolean, got dtype {mask.dtype}")
        row, col = np.nonzero(mask)
        return self._index_to_um(row + 0.5, col + 0.5)

    def __repr__(self) -> str:
        head = "" if self.name is None else f"{self.name!r}: "
        h, w = self.shape
        comps = ", ".join(self.compartments) if self.names else "none"
        return f"Domain({head}{w}x{h} px at {self.px_um:g} µm, compartments: {comps})"

    # ------------------------------------------------------------------
    # Coordinate transform: the only place that uses `px_um` and `origin`
    # (besides `pixel_area`).

    def _um_to_index(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Continuous ``(row, col)`` of (n, 2) µm coordinates."""
        x0, y0 = self.origin
        return (xy[:, 1] - y0) / self.px_um, (xy[:, 0] - x0) / self.px_um

    def _index_to_um(self, row: np.ndarray, col: np.ndarray) -> np.ndarray:
        """(n, 2) µm coordinates of continuous pixel positions ``(row, col)``."""
        x0, y0 = self.origin
        return np.column_stack([x0 + col * self.px_um, y0 + row * self.px_um])


# ----------------------------------------------------------------------
# Helpers


def _check_names(names: Mapping[int, str]) -> dict[int, str]:
    """Copy of ``names`` with int keys; raise if keys or values are invalid."""
    out: dict[int, str] = {}
    for k, v in dict(names).items():
        if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 1:
            raise ValueError(f"names keys must be positive ints, got {k!r}")
        if not isinstance(v, str) or not v:
            raise ValueError(f"names values must be non-empty strings, got {v!r} for {k}")
        out[int(k)] = v
    if len(set(out.values())) != len(out):
        raise ValueError(f"compartment names must be unique, got {sorted(out.values())}")
    return out


def _label_dtype(labels: np.ndarray) -> type[np.signedinteger]:
    """Smallest signed integer dtype that holds every value of ``labels`` (>= -1)."""
    hi = int(labels.max()) if labels.size else 0
    for dtype in (np.int8, np.int16, np.int32):
        if hi <= np.iinfo(dtype).max:
            return dtype
    return np.int64


def _n_pixels(length_um: float, px_um: float) -> int:
    """Whole pixels needed to cover ``length_um``, ignoring float round-off."""
    return max(1, math.ceil(round(length_um / px_um, 9)))
