"""Random splits of a point pattern for point-process cross-validation.

`thin` assigns every point independently to one part (by default fit / val /
test) with fixed design probabilities. A model fitted on the fit part is
evaluated on part ``s`` with the log-intensity offset ``log(p_s / p_fit)``,
which depends only on the design fractions, never on realised counts, so no
information about held-out points leaks into the evaluation.

Notes
-----
Spatial block splits will be a separate function returning the same `Split`
class.

References
----------
Cronie, O., Moradi, M. & Biscio, C. A. N. (2024). A cross-validation-based
statistical theory for point processes. Biometrika.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from smalti._xy import xy_codes
from smalti.data.pattern import PointPattern

DEFAULT_FRACS: Mapping[str, float] = MappingProxyType({"fit": 0.5, "val": 0.2, "test": 0.3})

FIT = "fit"
FULL = "full"  # reserved: offset to the whole pattern


@dataclass(frozen=True, eq=False)
class Split:
    """A pattern divided into disjoint named parts.

    Every part is ``source.subset(assignment == k)``, so it keeps the
    ``vocab`` and ``point_id`` of the source.

    Parameters
    ----------
    source : PointPattern
        The original, unsplit pattern.
    assignment : np.ndarray
        (n,) int index of each point's part in ``names``.
    names : tuple of str
        Part names, in the order of ``fracs``.
    fracs : mapping of str to float
        Design fraction of each part; positive, summing to 1. Must contain
        ``"fit"`` and must not contain ``"full"``.
    seed : int, optional
        Seed the assignment was drawn with.
    groups : np.ndarray, optional
        (n,) int group code of each point, if whole groups were assigned.

    Raises
    ------
    ValueError
        If any of the invariants above is violated.
    """

    source: PointPattern
    assignment: np.ndarray  # (n,) int8, index into `names`
    names: tuple[str, ...]
    fracs: Mapping[str, float]  # design fraction of each part
    seed: int | None
    groups: np.ndarray | None = None  # (n,) int, group code of each point
    _parts: Mapping[str, PointPattern] = field(init=False, repr=False)
    _n_groups: int | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        fracs = _check_fracs(self.fracs)
        names = tuple(self.names)
        if len(set(names)) != len(names):
            raise ValueError(f"part names must be unique, got {names}")
        if names != tuple(fracs):
            raise ValueError(f"names {names} must equal the keys of fracs {tuple(fracs)}")
        n = self.source.n

        assignment = np.array(self.assignment)
        if assignment.size and not np.issubdtype(assignment.dtype, np.integer):
            raise ValueError(f"assignment must be an integer array, got dtype {assignment.dtype}")
        if assignment.shape != (n,):
            raise ValueError(f"assignment must have shape ({n},), got {assignment.shape}")
        if n and (assignment.min() < 0 or assignment.max() >= len(names)):
            raise ValueError(f"assignment values must lie in [0, {len(names)})")
        assignment = assignment.astype(np.int8)

        groups, n_groups = self.groups, None
        if groups is not None:
            groups = np.array(groups)
            if groups.shape != (n,):
                raise ValueError(f"groups must have shape ({n},), got {groups.shape}")
            groups.setflags(write=False)
            n_groups = len(pd.unique(groups))

        assignment.setflags(write=False)
        parts = {nm: self.source.subset(assignment == k) for k, nm in enumerate(names)}
        object.__setattr__(self, "assignment", assignment)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "fracs", MappingProxyType(fracs))
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "_parts", MappingProxyType(parts))
        object.__setattr__(self, "_n_groups", n_groups)

    def __getitem__(self, name: str) -> PointPattern:
        """The points of one part.

        Parameters
        ----------
        name : str
            Part name.

        Returns
        -------
        PointPattern

        Raises
        ------
        KeyError
            If there is no part ``name``.
        """
        try:
            return self._parts[name]
        except KeyError:
            raise KeyError(f"unknown part {name!r}; parts are {list(self.names)}") from None

    @property
    def fit(self) -> PointPattern:
        """The fit part."""
        return self["fit"]

    @property
    def val(self) -> PointPattern:
        """The validation part; KeyError if the split has none."""
        return self["val"]

    @property
    def test(self) -> PointPattern:
        """The test part; KeyError if the split has none."""
        return self["test"]

    def offset(self, name: str, ref: str = FIT) -> float:
        """Log-intensity offset for evaluating a model on another part.

        A model fitted on part ``ref`` estimates the intensity of a pattern
        thinned with probability ``p_ref``. Part ``name`` is thinned with
        ``p_name`` instead, so its intensity is the fitted one times
        ``p_name / p_ref``; on the log scale the offset is
        ``log(p_name / p_ref)``. It uses the design fractions only, never the
        realised counts. ``name="full"`` uses ``p = 1`` and rescales to the
        whole pattern, e.g. for intensity maps.

        Parameters
        ----------
        name : str
            Part to evaluate on, or ``"full"``.
        ref : str
            Part the model was fitted on; one of ``names``.

        Returns
        -------
        float

        Raises
        ------
        KeyError
            If ``name`` or ``ref`` is not a part (``"full"`` is allowed only
            as ``name``).
        """
        for what, part in (("name", name), ("ref", ref)):
            if part not in self.fracs and not (what == "name" and part == FULL):
                raise KeyError(f"unknown part {part!r}; parts are {list(self.names)}")
        p = 1.0 if name == FULL else self.fracs[name]
        return float(np.log(p / self.fracs[ref]))

    def counts(self) -> pd.DataFrame:
        """Number of points per type and part.

        Returns
        -------
        pd.DataFrame
            Rows indexed by ``(block, mark)`` in vocabulary order, including
            types with zero points; one column per part.
        """
        n_types = self.source.n_types
        data = np.column_stack(
            [
                np.bincount(self.source.mark[self.assignment == k], minlength=n_types)
                for k in range(len(self.names))
            ]
        )
        return pd.DataFrame(
            data,
            index=self.source.counts().index,
            columns=pd.Index(self.names, name="part"),
        )

    def __repr__(self) -> str:
        head = f"seed={self.seed}, n={self.source.n}"
        if self._n_groups is not None:
            head += f", groups={self._n_groups}"
        sizes = [self[nm].n for nm in self.names]
        w = max(len(nm) for nm in self.names)
        cw = max(len(str(s)) for s in sizes)
        rows = [
            f"  {nm:<{w}}  {self.fracs[nm]:.2f}   {s:>{cw}} points"
            for nm, s in zip(self.names, sizes)
        ]
        return "\n".join([f"Split({head})", *rows])


def thin(
    pattern: PointPattern,
    fracs: Mapping[str, float] | None = None,
    *,
    seed: int | None = 0,
    groups: ArrayLike | Literal["xy"] | None = None,
    xy_resolution: float = 1e-3,
    min_fit_count: int = 5,
) -> Split:
    """Split a pattern by independent random thinning.

    Each point (or each group of points, if ``groups`` is given) is assigned
    to part ``s`` with probability ``fracs[s]``, independently of all others.

    Parameters
    ----------
    pattern : PointPattern
        Pattern to split.
    fracs : mapping of str to float, optional
        Design fraction of each part; positive, summing to 1, containing
        ``"fit"`` and not ``"full"``. Defaults to
        ``{"fit": 0.5, "val": 0.2, "test": 0.3}``.
    seed : int, optional
        Seed for `numpy.random.default_rng`; None draws a fresh seed.
    groups : array-like or "xy", optional
        (n,) hashable label of each point. All points with the same label go
        to the same part, e.g. to keep transcripts of one cell together.
        Missing labels are not allowed. ``"xy"`` groups points by location,
        so points at the same place (e.g. several marks in one bin of binned
        data) stay in the same part.
    xy_resolution : float
        Distance in micrometres up to which coordinates count as the same
        location, for ``groups="xy"`` and the shared-coordinates warning;
        see `smalti._xy.xy_codes`.
    min_fit_count : int
        Warn about types with fewer points than this in the fit part.

    Returns
    -------
    Split

    Raises
    ------
    ValueError
        If ``fracs`` is invalid, ``groups`` has the wrong length or missing
        values, or ``groups`` is a string other than ``"xy"``.

    Warns
    -----
    UserWarning
        If ``groups`` is None and some points share identical coordinates
        (they can end up in different parts and leak information between fit
        and evaluation), or if a type present in ``pattern`` has fewer than
        ``min_fit_count`` points in the fit part.

    Examples
    --------
    >>> split = thin(pattern, seed=1)
    >>> train = split.fit
    >>> split.offset("test")  # log(0.3 / 0.5)
    -0.5108256237659907

    Keep points of one bin together:

    >>> split = thin(binned, seed=1, groups="xy")
    """
    fracs = _check_fracs(DEFAULT_FRACS if fracs is None else fracs)
    names = tuple(fracs)
    probs = np.array(list(fracs.values()))
    probs = probs / probs.sum()
    rng = np.random.default_rng(seed)
    n = pattern.n

    codes = None
    if groups is None:
        assignment = rng.choice(len(names), size=n, p=probs)
    else:
        codes, n_groups = _group_codes(pattern, groups, xy_resolution)
        draws = rng.choice(len(names), size=n_groups, p=probs)
        assignment = draws[codes]

    split = Split(pattern, assignment, names, fracs, seed, codes)

    if groups is None:
        n_dup = _count_shared_coordinates(pattern.xy, xy_resolution)
        if n_dup:
            warnings.warn(
                f"{n_dup} points share identical coordinates with another point; they may end "
                "up in different parts and leak information between fit and evaluation. "
                "Pass groups= to keep them together.",
                UserWarning,
                stacklevel=2,
            )

    counts = split.counts()
    rare = counts[(counts.sum(axis=1) > 0) & (counts[FIT] < min_fit_count)][FIT]
    if len(rare):
        listed = ", ".join(f"{b}:{m} ({k})" for (b, m), k in rare.items())
        warnings.warn(
            f"{len(rare)} types have fewer than {min_fit_count} points in the fit part: {listed}",
            UserWarning,
            stacklevel=2,
        )
    return split


# ----------------------------------------------------------------------
# Helpers


def _check_fracs(fracs: Mapping[str, float]) -> dict[str, float]:
    """Copy of ``fracs`` as a dict; raise if names or fractions are invalid."""
    out = {str(k): float(v) for k, v in dict(fracs).items()}
    if len(out) != len(fracs):
        raise ValueError(f"part names must be unique, got {list(fracs)}")
    if FIT not in out:
        raise ValueError(f"fracs must contain a {FIT!r} part, got {list(out)}")
    if FULL in out:
        raise ValueError(f"{FULL!r} is reserved and cannot be a part name")
    bad = {k: v for k, v in out.items() if not (np.isfinite(v) and v > 0)}
    if bad:
        raise ValueError(f"fractions must be finite and > 0, got {bad}")
    total = sum(out.values())
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"fractions must sum to 1, got {total}")
    if len(out) > np.iinfo(np.int8).max:
        raise ValueError(f"at most {np.iinfo(np.int8).max} parts are supported")
    return out


def _group_codes(
    pattern: PointPattern, groups: ArrayLike | str, xy_resolution: float
) -> tuple[np.ndarray, int]:
    """(n,) int group code of each point in ``[0, n_groups)``, and ``n_groups``.

    ``groups`` is ``"xy"`` (group by location, see `smalti._xy.xy_codes`) or
    an (n,) array of hashable labels without missing values.
    """
    n = pattern.n
    if isinstance(groups, str):
        if groups != "xy":
            raise ValueError(f"groups must be 'xy' or an array of labels, got {groups!r}")
        codes = xy_codes(pattern.xy, xy_resolution)
        return codes, int(codes.max()) + 1 if n else 0
    groups = np.asarray(groups)
    if groups.shape != (n,):
        raise ValueError(f"groups must have shape ({n},), got {groups.shape}")
    codes, uniques = pd.factorize(groups)
    if (codes < 0).any():
        raise ValueError("groups contains missing values")
    return codes, len(uniques)


def _count_shared_coordinates(xy: np.ndarray, resolution: float) -> int:
    """Number of points whose location is shared with at least one other point."""
    codes = xy_codes(xy, resolution)
    return int((np.bincount(codes)[codes] > 1).sum())
