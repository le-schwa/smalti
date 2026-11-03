"""Marked point pattern: the common data object every analysis consumes."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

Vocab = tuple[tuple[str, str], ...]

DEFAULT_BLOCK = "points"

_MAX_LOOKUP = 1 << 24  # largest dense (block, mark) lookup table in `_encode`


@dataclass(frozen=True, eq=False)
class PointPattern:
    """Points in the plane, each carrying one type from a fixed vocabulary.

    A type is the pair ``(block, mark)``; ``vocab`` fixes the order of the
    types, and entries of the same block are contiguous, so a block is a slice
    of type indices. Selections (`subset`, `block`) never change ``vocab``, so
    a type index means the same type in every derived pattern.

    All arrays are copied on construction and set read-only.

    Parameters
    ----------
    xy : np.ndarray
        (n, 2) float coordinates in micrometres.
    mark : np.ndarray
        (n,) int index of each point's type in ``vocab``.
    vocab : tuple of (str, str)
        Ordered types as ``(block, mark)`` pairs.
    weight : np.ndarray, optional
        (n,) non-negative multiplicity of each point (e.g. reads per bin).
    point_id : np.ndarray, optional
        (n,) stable ID linking each point back to the source table.
    name : str, optional
        Section name, for plots and messages.

    Raises
    ------
    ValueError
        If any of the invariants above is violated.
    """

    xy: np.ndarray  # (n, 2) float, coordinates in µm
    mark: np.ndarray  # (n,) int, index into `vocab`
    vocab: Vocab
    weight: np.ndarray | None = None  # (n,) float, multiplicity (e.g. reads per bin)
    point_id: np.ndarray | None = None  # (n,), link to the source (e.g. AnnData obs_names)
    name: str | None = None  # section name, for cohorts and plots

    def __post_init__(self) -> None:
        xy = np.array(self.xy, dtype=np.float64)
        if xy.size == 0:
            xy = xy.reshape(0, 2)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError(f"xy must have shape (n, 2), got {xy.shape}")
        if not np.isfinite(xy).all():
            raise ValueError("xy contains non-finite values")
        n = len(xy)

        vocab = _normalise_vocab(self.vocab)
        _check_vocab(vocab)

        mark = np.array(self.mark)
        if mark.size and not np.issubdtype(mark.dtype, np.integer):
            raise ValueError(f"mark must be an integer array, got dtype {mark.dtype}")
        mark = mark.astype(np.int64)
        if mark.shape != (n,):
            raise ValueError(f"mark must have shape ({n},), got {mark.shape}")
        if n and (mark.min() < 0 or mark.max() >= len(vocab)):
            raise ValueError(f"mark indices must lie in [0, {len(vocab)})")

        weight = self.weight
        if weight is not None:
            weight = np.array(weight, dtype=np.float64)
            if weight.shape != (n,):
                raise ValueError(f"weight must have shape ({n},), got {weight.shape}")
            if not np.isfinite(weight).all():
                raise ValueError("weight contains non-finite values")
            if (weight < 0).any():
                raise ValueError("weight must be >= 0")

        point_id = self.point_id
        if point_id is not None:
            point_id = np.array(point_id)
            if point_id.shape != (n,):
                raise ValueError(f"point_id must have shape ({n},), got {point_id.shape}")

        for arr in (xy, mark, weight, point_id):
            if arr is not None:
                arr.setflags(write=False)
        object.__setattr__(self, "xy", xy)
        object.__setattr__(self, "mark", mark)
        object.__setattr__(self, "vocab", vocab)
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "point_id", point_id)

    # ------------------------------------------------------------------
    # Constructors

    @classmethod
    def from_arrays(
        cls,
        xy: np.ndarray,
        marks: Sequence[str] | np.ndarray | pd.Categorical,
        blocks: Sequence[str] | np.ndarray | pd.Categorical | None = None,
        weight: np.ndarray | None = None,
        point_id: np.ndarray | None = None,
        name: str | None = None,
        vocab: Sequence[tuple[str, str]] | None = None,
        *,
        default_block: str | None = None,
    ) -> PointPattern:
        """Build a pattern from coordinates and string labels.

        Parameters
        ----------
        xy : np.ndarray
            (n, 2) coordinates in micrometres.
        marks : array of str or pd.Categorical
            (n,) mark name of each point. Labels are converted with `str`.
        blocks : array of str or pd.Categorical, optional
            (n,) block name of each point; if omitted, all points get
            ``default_block``.
        weight : np.ndarray, optional
            (n,) non-negative multiplicity of each point.
        point_id : np.ndarray, optional
            (n,) stable ID of each point.
        name : str, optional
            Section name.
        vocab : sequence of (str, str), optional
            Vocabulary to use exactly. By default, blocks are ordered by first
            appearance and marks sorted alphabetically within each block;
            only types that occur are included (unused categories of a
            categorical are ignored).
        default_block : str, optional
            Block of every point when ``blocks`` is omitted; ``"points"`` by
            default. Give different modalities different blocks, so that they
            stay apart when patterns are combined with ``+``.

        Returns
        -------
        PointPattern

        Raises
        ------
        ValueError
            If labels are missing, an input type is not in ``vocab``, both
            ``blocks`` and ``default_block`` are given, ``default_block`` is
            not a non-empty string, or an invariant of `PointPattern` is
            violated.

        Warns
        -----
        UserWarning
            If coordinates look like they are not in micrometres, or if points
            of one block share exact coordinates.

        Examples
        --------
        Two modalities measured without a block label:

        >>> host = PointPattern.from_arrays(host_xy, host_types, default_block="host")
        >>> microbe = PointPattern.from_arrays(mic_xy, mic_taxa, default_block="microbe")
        >>> both = host + microbe
        >>> both.blocks
        ('host', 'microbe')
        """
        pattern = cls._encode(
            xy, marks, blocks, weight, point_id, name, vocab, default_block=default_block
        )
        _warn_quality(pattern, stacklevel=3)
        return pattern

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        x: str,
        y: str,
        mark: str,
        block: str | None = None,
        weight: str | None = None,
        point_id: str | None = None,
        name: str | None = None,
        vocab: Sequence[tuple[str, str]] | None = None,
        *,
        default_block: str | None = None,
    ) -> PointPattern:
        """Build a pattern from the columns of a data frame.

        Parameters
        ----------
        df : pd.DataFrame
            One row per point.
        x, y : str
            Columns holding the coordinates in micrometres.
        mark : str
            Column holding the mark name of each point; categorical columns
            are encoded through their codes, which is faster.
        block : str, optional
            Column holding the block name; if omitted, all points get
            ``default_block``.
        weight : str, optional
            Column holding the non-negative multiplicity of each point.
        point_id : str, optional
            Column holding a stable ID of each point.
        name : str, optional
            Section name.
        vocab : sequence of (str, str), optional
            Vocabulary to use exactly; see `from_arrays`.
        default_block : str, optional
            Block of every point when ``block`` is omitted; see `from_arrays`.

        Returns
        -------
        PointPattern

        Raises
        ------
        ValueError
            See `from_arrays`.

        Warns
        -----
        UserWarning
            See `from_arrays`.

        Examples
        --------
        Two tables without a block column, one per modality:

        >>> host = PointPattern.from_dataframe(
        ...     host_df, "x", "y", "cell_type", default_block="host"
        ... )
        >>> microbe = PointPattern.from_dataframe(
        ...     microbe_df, "x", "y", "taxon", default_block="microbe"
        ... )
        >>> both = host + microbe
        >>> both.blocks
        ('host', 'microbe')
        """
        pattern = cls._encode(
            df[[x, y]].to_numpy(),
            df[mark],
            None if block is None else df[block],
            None if weight is None else df[weight].to_numpy(),
            None if point_id is None else df[point_id].to_numpy(),
            name,
            vocab,
            default_block=default_block,
        )
        _warn_quality(pattern, stacklevel=3)
        return pattern

    @classmethod
    def _encode(
        cls,
        xy: np.ndarray,
        marks: Sequence[str] | np.ndarray | pd.Series | pd.Categorical,
        blocks: Sequence[str] | np.ndarray | pd.Series | pd.Categorical | None,
        weight: np.ndarray | None,
        point_id: np.ndarray | None,
        name: str | None,
        vocab: Sequence[tuple[str, str]] | None,
        *,
        default_block: str | None = None,
    ) -> PointPattern:
        """Encode string labels as type indices, without quality warnings."""
        m_code, m_uniques, shape = _as_labels(marks, "marks")
        if default_block is not None:
            if blocks is not None:
                raise ValueError("pass either a block column/array or default_block, not both")
            if not isinstance(default_block, str) or not default_block:
                raise ValueError(f"default_block must be a non-empty string, got {default_block!r}")
        if blocks is None:
            fill = DEFAULT_BLOCK if default_block is None else default_block
            b_code, b_uniques = None, np.array([fill], dtype=object)
        else:
            b_code, b_uniques, b_shape = _as_labels(blocks, "blocks")
            if b_shape != shape:
                raise ValueError(f"blocks must have shape {shape}, got {b_shape}")

        # One int64 code per (block, mark) pair; only the few distinct pairs
        # are ever looked up as strings.
        n_m = len(m_uniques)
        pair = m_code if b_code is None else b_code * n_m + m_code
        occurring = np.unique(pair)
        occ_b, occ_m = np.divmod(occurring, max(n_m, 1))
        occ_types = [(b_uniques[b], m_uniques[m]) for b, m in zip(occ_b, occ_m)]

        if vocab is None:
            vocab = _default_vocab(occ_b, occ_types)
        else:
            vocab = _normalise_vocab(vocab)
            _check_vocab(vocab)

        index = {t: i for i, t in enumerate(vocab)}
        occ_code = np.array([index.get(t, -1) for t in occ_types], dtype=np.int64)
        if (occ_code < 0).any():
            missing = sorted(t for t, c in zip(occ_types, occ_code) if c < 0)
            raise ValueError(f"{len(missing)} input types are not in vocab: {_preview(missing)}")
        n_pairs = len(b_uniques) * n_m
        if n_pairs <= max(len(pair), _MAX_LOOKUP):
            lookup = np.full(n_pairs, -1, dtype=np.int64)
            lookup[occurring] = occ_code
            code = lookup[pair]
        else:  # too many label combinations for a dense table
            code = occ_code[np.searchsorted(occurring, pair)]
        return cls(xy, code, vocab, weight, point_id, name)

    # ------------------------------------------------------------------
    # Properties

    def __len__(self) -> int:
        return len(self.xy)

    @property
    def n(self) -> int:
        """Number of points."""
        return len(self.xy)

    @property
    def n_types(self) -> int:
        """Number of types in the vocabulary."""
        return len(self.vocab)

    @cached_property
    def blocks(self) -> tuple[str, ...]:
        """Block names in vocabulary order."""
        return tuple(dict.fromkeys(b for b, _ in self.vocab))

    @cached_property
    def type_block(self) -> np.ndarray:
        """(n_types,) int block index of each type."""
        index = {b: i for i, b in enumerate(self.blocks)}
        out = np.array([index[b] for b, _ in self.vocab], dtype=np.int64)
        out.setflags(write=False)
        return out

    @cached_property
    def point_block(self) -> np.ndarray:
        """(n,) int block index of each point."""
        out = self.type_block[self.mark]
        out.setflags(write=False)
        return out

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Bounding box ``(xmin, ymin, xmax, ymax)``; all NaN if empty."""
        if self.n == 0:
            return (np.nan, np.nan, np.nan, np.nan)
        lo, hi = self.xy.min(axis=0), self.xy.max(axis=0)
        return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))

    # ------------------------------------------------------------------
    # Selection and combination

    def subset(self, keep: np.ndarray | Sequence[int] | Sequence[bool]) -> PointPattern:
        """Select points, keeping the vocabulary unchanged.

        Parameters
        ----------
        keep : np.ndarray
            Boolean mask of length n, or integer index array.

        Returns
        -------
        PointPattern
            The selected points, with the same ``vocab`` and ``name``.

        Raises
        ------
        ValueError
            If a boolean mask has the wrong length.
        TypeError
            If ``keep`` is neither boolean nor integer.
        """
        keep = np.asarray(keep)
        if keep.dtype == bool:
            if keep.shape != (self.n,):
                raise ValueError(f"boolean mask must have shape ({self.n},), got {keep.shape}")
        elif keep.size == 0:
            keep = keep.astype(np.int64)
        elif not np.issubdtype(keep.dtype, np.integer):
            raise TypeError(f"keep must be a boolean mask or integer index, got dtype {keep.dtype}")
        return PointPattern(
            self.xy[keep],
            self.mark[keep],
            self.vocab,
            None if self.weight is None else self.weight[keep],
            None if self.point_id is None else self.point_id[keep],
            self.name,
        )

    def block(self, name: str) -> PointPattern:
        """Select the points of one block, keeping the vocabulary unchanged.

        Parameters
        ----------
        name : str
            Block name.

        Returns
        -------
        PointPattern

        Raises
        ------
        KeyError
            If ``name`` is not a block of the vocabulary.
        """
        return self.subset(self.point_block == self._block_index(name))

    def __add__(self, other: PointPattern) -> PointPattern:
        """Union of two patterns on a merged vocabulary.

        The merged vocabulary lists the blocks of ``self`` in order, then the
        new blocks of ``other``. A block present in both gets the sorted union
        of its marks; a block present in only one keeps its order.

        Parameters
        ----------
        other : PointPattern

        Returns
        -------
        PointPattern
            Points of ``self`` followed by points of ``other``, named
            ``self.name``.

        Raises
        ------
        ValueError
            If only one operand has ``weight`` or ``point_id``.

        Warns
        -----
        UserWarning
            If both operands use only the default block ``"points"``, which
            usually means ``default_block`` was forgotten for one modality.
        """
        if not isinstance(other, PointPattern):
            return NotImplemented
        if self.blocks == (DEFAULT_BLOCK,) and other.blocks == (DEFAULT_BLOCK,):
            warnings.warn(
                f"both patterns use only the default block {DEFAULT_BLOCK!r}, so they will be "
                "treated as one modality (same support, same hard core); if they are "
                "different modalities, pass default_block=... or a block column when "
                "creating them",
                UserWarning,
                stacklevel=2,
            )
        for attr in ("weight", "point_id"):
            if (getattr(self, attr) is None) != (getattr(other, attr) is None):
                raise ValueError(f"cannot add patterns where only one has {attr}")

        marks_a = _marks_by_block(self.vocab)
        marks_b = _marks_by_block(other.vocab)
        vocab: list[tuple[str, str]] = []
        for b in dict.fromkeys([*marks_a, *marks_b]):
            if b in marks_a and b in marks_b:
                ms = sorted(set(marks_a[b]) | set(marks_b[b]))
            else:
                ms = marks_a.get(b) or marks_b[b]
            vocab.extend((b, m) for m in ms)

        index = {t: i for i, t in enumerate(vocab)}
        recode_a = np.array([index[t] for t in self.vocab], dtype=np.int64)
        recode_b = np.array([index[t] for t in other.vocab], dtype=np.int64)
        return PointPattern(
            np.concatenate([self.xy, other.xy]),
            np.concatenate([recode_a[self.mark], recode_b[other.mark]]),
            tuple(vocab),
            None if self.weight is None else np.concatenate([self.weight, other.weight]),
            None if self.point_id is None else np.concatenate([self.point_id, other.point_id]),
            self.name,
        )

    def with_vocab(
        self,
        vocab: Sequence[tuple[str, str]],
        unknown: Literal["error", "drop", "other"] = "error",
    ) -> PointPattern:
        """Re-index the points onto another vocabulary.

        Parameters
        ----------
        vocab : sequence of (str, str)
            Target vocabulary.
        unknown : {"error", "drop", "other"}
            What to do with points whose type is not in ``vocab``: raise,
            remove them, or map them to ``(block, "other")``.

        Returns
        -------
        PointPattern

        Raises
        ------
        ValueError
            If ``unknown="error"`` and some points have a type not in
            ``vocab``, or ``unknown="other"`` and ``(block, "other")`` is
            missing from ``vocab`` for a block with unknown points.
        """
        if unknown not in ("error", "drop", "other"):
            raise ValueError(f"unknown must be 'error', 'drop' or 'other', got {unknown!r}")
        vocab = _normalise_vocab(vocab)
        index = {t: i for i, t in enumerate(vocab)}
        recode = np.array([index.get(t, -1) for t in self.vocab], dtype=np.int64)

        # Only types that actually occur matter; absent types may be dropped freely.
        present = np.bincount(self.mark, minlength=self.n_types) > 0
        missing = [t for t, r, p in zip(self.vocab, recode, present) if r < 0 and p]

        if missing and unknown == "error":
            raise ValueError(f"{len(missing)} types are not in vocab: {_preview(missing)}")
        if unknown == "other":
            for i, (b, m) in enumerate(self.vocab):
                if recode[i] < 0 and present[i]:
                    if (b, "other") not in index:
                        raise ValueError(f"vocab has no type ({b!r}, 'other') to map {m!r} to")
                    recode[i] = index[(b, "other")]

        mark = recode[self.mark]
        keep = mark >= 0
        return PointPattern(
            self.xy[keep],
            mark[keep],
            vocab,
            None if self.weight is None else self.weight[keep],
            None if self.point_id is None else self.point_id[keep],
            self.name,
        )

    # ------------------------------------------------------------------
    # Summaries and export

    def counts(self) -> pd.Series:
        """Number of points per type, including types with zero points.

        Weights are ignored.

        Returns
        -------
        pd.Series
            Integer counts indexed by a ``(block, mark)`` MultiIndex in
            vocabulary order.
        """
        return pd.Series(
            np.bincount(self.mark, minlength=self.n_types),
            index=_type_index(self.vocab),
            name="count",
        )

    def min_distance(self, block: str | None = None) -> float:
        """Smallest distance between two distinct points.

        Parameters
        ----------
        block : str, optional
            Restrict to the points of this block; all points by default.

        Returns
        -------
        float
            The distance in micrometres (0 for duplicate coordinates), or
            ``np.inf`` if there are fewer than two points.

        Raises
        ------
        KeyError
            If ``block`` is not a block of the vocabulary.
        """
        xy = self.xy if block is None else self.xy[self.point_block == self._block_index(block)]
        if len(xy) < 2:
            return np.inf
        dist, _ = cKDTree(xy).query(xy, k=2)
        return float(dist[:, 1].min())

    def to_dataframe(self) -> pd.DataFrame:
        """Export to a data frame with one row per point.

        Returns
        -------
        pd.DataFrame
            Columns ``x, y, block, mark``, plus ``weight`` and ``point_id``
            if present.
        """
        types = np.array(self.vocab, dtype=object).reshape(-1, 2)[self.mark]
        cols: dict[str, np.ndarray] = {
            "x": self.xy[:, 0],
            "y": self.xy[:, 1],
            "block": types[:, 0],
            "mark": types[:, 1],
        }
        if self.weight is not None:
            cols["weight"] = self.weight
        if self.point_id is not None:
            cols["point_id"] = self.point_id
        return pd.DataFrame(cols)

    def __repr__(self) -> str:
        head = "" if self.name is None else f"{self.name!r}: "
        return (
            f"PointPattern({head}{_plural(self.n, 'point')}, "
            f"{_plural(len(self.blocks), 'block')}, {_plural(self.n_types, 'type')})"
        )

    def _block_index(self, name: str) -> int:
        try:
            return self.blocks.index(name)
        except ValueError:
            raise KeyError(f"unknown block {name!r}; blocks are {list(self.blocks)}") from None


# ----------------------------------------------------------------------
# Vocabulary helpers


def _normalise_vocab(vocab: Sequence[tuple[str, str]]) -> Vocab:
    out = []
    for entry in vocab:
        if len(entry) != 2:
            raise ValueError(f"vocab entries must be (block, mark) pairs, got {entry!r}")
        out.append((str(entry[0]), str(entry[1])))
    return tuple(out)


def _check_vocab(vocab: Vocab) -> None:
    """Raise if ``vocab`` has duplicates or a non-contiguous block."""
    if len(set(vocab)) != len(vocab):
        raise ValueError("vocab entries must be unique")
    seen: set[str] = set()
    prev = None
    for b, _ in vocab:
        if b != prev:
            if b in seen:
                raise ValueError(f"block {b!r} is not contiguous in vocab")
            seen.add(b)
            prev = b


def _default_vocab(block_code: np.ndarray, types: list[tuple[str, str]]) -> Vocab:
    """Blocks by first appearance, marks sorted within each block.

    ``types`` are the distinct ``(block, mark)`` pairs that occur and
    ``block_code`` their block codes, numbered by first appearance.
    """
    by_block: dict[str, set[str]] = {}
    for i in np.argsort(block_code, kind="stable"):
        b, m = types[i]
        by_block.setdefault(b, set()).add(m)
    return tuple((b, m) for b, ms in by_block.items() for m in sorted(ms))


def _marks_by_block(vocab: Vocab) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for b, m in vocab:
        out.setdefault(b, []).append(m)
    return out


def _type_index(vocab: Vocab) -> pd.MultiIndex:
    if not vocab:
        return pd.MultiIndex.from_arrays([[], []], names=["block", "mark"])
    return pd.MultiIndex.from_tuples(vocab, names=["block", "mark"])


def _as_labels(
    values: Sequence[str] | np.ndarray | pd.Series | pd.Categorical, what: str
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Labels as int codes and their distinct `str` values; missing values raise.

    Returns ``(codes, uniques, shape)``: ``uniques[codes]`` are the labels as
    `str`, ``uniques`` holds only labels that occur, numbered by first
    appearance, and ``shape`` is the shape of the input. Labels that differ
    but have the same `str` (e.g. ``1`` and ``"1"``) are merged.
    """
    if isinstance(values, (pd.Series, pd.Index)) and isinstance(values.dtype, pd.CategoricalDtype):
        values = values.array
    if isinstance(values, pd.Categorical):
        codes = np.asarray(values.codes)
        if (codes < 0).any():
            raise ValueError(f"{what} contains missing values")
        # Renumber by first appearance; unused categories drop out.
        codes, used = pd.factorize(codes)
        uniques = np.asarray(values.categories, dtype=object)[used]
    else:
        if not isinstance(values, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
            values = np.asarray(values)
            if values.ndim != 1:
                raise ValueError(f"{what} must be 1-D, got shape {values.shape}")
        codes, uniques = pd.factorize(values, use_na_sentinel=True)
        if (codes < 0).any():
            raise ValueError(f"{what} contains missing values")
        uniques = np.asarray(uniques, dtype=object)
    names = np.array([str(u) for u in uniques], dtype=object)
    remap, merged = pd.factorize(names)
    if len(merged) < len(names):
        codes = remap[codes]
        names = np.asarray(merged, dtype=object)
    return codes.astype(np.int64, copy=False), names, (len(codes),)


def _preview(items: Sequence[object], k: int = 5) -> str:
    shown = ", ".join(map(repr, items[:k]))
    return shown + (", ..." if len(items) > k else "")


def _plural(k: int, word: str) -> str:
    return f"{k} {word}" if k == 1 else f"{k} {word}s"


# ----------------------------------------------------------------------
# Data-quality warnings (constructors only)


def _warn_quality(pattern: PointPattern, stacklevel: int) -> None:
    spacing = _check_units(pattern.xy)
    if spacing is not None:
        warnings.warn(
            f"typical point spacing ≈ {spacing:.3g} (from the bounding box); "
            "coordinates may not be in micrometres",
            UserWarning,
            stacklevel=stacklevel,
        )
    n_dup = _count_duplicates(pattern.xy, pattern.point_block)
    if n_dup:
        warnings.warn(
            f"{n_dup} points have exact duplicate coordinates within their block",
            UserWarning,
            stacklevel=stacklevel,
        )


def _check_units(xy: np.ndarray, lo: float = 0.1, hi: float = 1000.0) -> float | None:
    """Typical point spacing if outside ``[lo, hi]``, else None.

    The spacing is ``sqrt(bbox area / n)`` over the finite coordinates, an
    O(n) estimate. It is a coarse check for unit errors (a factor of ~1000,
    e.g. mm instead of µm): it overestimates the spacing when much of the box
    is empty, by about ``1 / sqrt(occupied fraction)``, which does not matter
    at that scale. Returns None for fewer than two points or a box of zero
    area (e.g. collinear points).
    """
    finite = np.isfinite(xy).all(axis=1)
    if not finite.all():
        xy = xy[finite]
    if len(xy) < 2:
        return None
    width, height = xy.max(axis=0) - xy.min(axis=0)
    area = float(width * height)
    if not area > 0:
        return None
    spacing = float(np.sqrt(area / len(xy)))
    return spacing if spacing < lo or spacing > hi else None


def _count_duplicates(xy: np.ndarray, point_block: np.ndarray) -> int:
    """Number of points repeating the coordinates of an earlier point of the same block."""
    df = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "block": point_block})
    return int(df.duplicated().sum())
