"""`from_anndata`: a `PointPattern` from one AnnData or one AnnData per block."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from smalti.data.pattern import PointPattern

if TYPE_CHECKING:
    import anndata


def _import_anndata():
    try:
        import anndata
    except ImportError as err:
        raise ImportError(
            "smalti.io.from_anndata needs anndata, an optional dependency of smalti; install "
            "the 'anndata' extra, e.g. `uv sync --extra anndata` or `pip install 'smalti[anndata]'`"
        ) from err
    return anndata


def _check_unit(um_per_unit: float) -> float:
    try:
        u = float(um_per_unit)
    except (TypeError, ValueError):
        u = math.nan
    if not (math.isfinite(u) and u > 0):
        raise ValueError(f"um_per_unit must be finite and > 0, got {um_per_unit!r}")
    return u


def _check_marks(marks: pd.Series, what: str) -> None:
    n = int(marks.isna().sum())
    if n:
        raise ValueError(
            f"{n:,} of {len(marks):,} {what} have no mark (NaN); filter them out first"
        )


def _column(frame: pd.DataFrame, col: str, what: str) -> pd.Series:
    if col not in frame.columns:
        raise ValueError(f"{what} has no column {col!r}; columns: {list(frame.columns)}")
    return frame[col]


def _pattern(
    xy: np.ndarray,
    frame: pd.DataFrame,
    point_id: np.ndarray,
    mark: str,
    *,
    block: str | None,
    default_block: str | None,
    weight: str | None,
    vocab,
    name: str | None,
    what: str,
) -> PointPattern:
    """`PointPattern.from_dataframe` on ``xy`` (µm) and the columns of ``frame``."""
    marks = _column(frame, mark, what)
    _check_marks(marks, what)
    cols = {"x": xy[:, 0], "y": xy[:, 1], "mark": marks.to_numpy(), "point_id": point_id}
    if block is not None:
        cols["block"] = _column(frame, block, what).to_numpy()
    if weight is not None:
        cols["weight"] = _column(frame, weight, what).to_numpy()
    df = pd.DataFrame(cols)
    if isinstance(marks.dtype, pd.CategoricalDtype):  # keep the categorical fast path
        df["mark"] = pd.Categorical(marks.to_numpy(), categories=marks.cat.categories)
    return PointPattern.from_dataframe(
        df,
        "x",
        "y",
        "mark",
        block=None if block is None else "block",
        weight=None if weight is None else "weight",
        point_id="point_id",
        name=name,
        vocab=vocab,
        default_block=default_block,
    )


def _obsm_xy(adata, spatial_key: str) -> np.ndarray:
    if spatial_key not in adata.obsm:
        raise ValueError(f"adata.obsm has no key {spatial_key!r}; keys: {list(adata.obsm.keys())}")
    xy = np.asarray(adata.obsm[spatial_key], dtype=np.float64)  # array or data frame
    if xy.ndim != 2 or xy.shape[1] < 2:
        raise ValueError(f"adata.obsm[{spatial_key!r}] must have shape (n, >= 2), got {xy.shape}")
    return xy[:, :2]


def from_anndata(
    adata: anndata.AnnData,
    mark: str,
    *,
    block: str | None = None,
    default_block: str | None = None,
    spatial_key: str = "spatial",
    um_per_unit: float = 1.0,
    weight: str | None = None,
    vocab: Sequence[tuple[str, str]] | None = None,
    name: str | None = None,
) -> PointPattern:
    """A `PointPattern` from the observations of an AnnData.

    Parameters
    ----------
    adata : AnnData or mapping of str to AnnData
        One AnnData, or one per block (key = block name); the blocks are
        joined with `PointPattern.__add__` in the order of the mapping.
    mark : str
        ``obs`` column with the mark of each observation; categorical columns
        are encoded through their codes.
    block : str, optional
        ``obs`` column with the block; only for a single AnnData.
    default_block : str, optional
        Block of every observation when ``block`` is omitted; only for a
        single AnnData.
    spatial_key : str
        Key in ``adata.obsm`` of the coordinates, (n, >= 2), an array or a
        data frame; the first two columns are x and y.
    um_per_unit : float
        Factor from the coordinate unit to µm, finite and > 0; 1 if the
        coordinates are in µm already.
    weight : str, optional
        ``obs`` column with the non-negative multiplicity of each observation.
    vocab : sequence of (str, str), optional
        Vocabulary to use exactly; see `PointPattern.from_arrays`.
    name : str, optional
        Section name.

    Returns
    -------
    PointPattern
        ``point_id`` is ``adata.obs_names``. With a mapping, if the
        ``obs_names`` are not unique across the blocks, every ``point_id`` is
        prefixed with its block, ``"<block>:<obs_name>"``.

    Raises
    ------
    ValueError
        If ``spatial_key`` is missing or has fewer than 2 columns, a column is
        missing, a mark is NaN, ``um_per_unit`` is not finite and > 0,
        ``block`` or ``default_block`` is given with a mapping, or as
        `PointPattern.from_dataframe`.
    ImportError
        If anndata is not installed.
    """
    _import_anndata()
    unit = _check_unit(um_per_unit)
    if isinstance(adata, Mapping):
        if block is not None or default_block is not None:
            raise ValueError(
                "with a mapping of AnnData, the keys are the blocks; drop block / default_block"
            )
        if not adata:
            raise ValueError("the mapping of AnnData is empty")
        ids = {b: np.asarray(a.obs_names).astype(str) for b, a in adata.items()}
        all_ids = np.concatenate(list(ids.values()))
        prefix = len(np.unique(all_ids)) < len(all_ids)
        parts = []
        for b, a in adata.items():
            pid = np.char.add(f"{b}:", ids[b]) if prefix else ids[b]
            parts.append(
                _pattern(
                    _obsm_xy(a, spatial_key) * unit,
                    a.obs,
                    pid.astype(object),
                    mark,
                    block=None,
                    default_block=str(b),
                    weight=weight,
                    vocab=None,
                    name=name,
                    what=f"adata[{b!r}].obs",
                )
            )
        out = parts[0]
        for p in parts[1:]:
            out = out + p
        return out if vocab is None else out.with_vocab(vocab)
    return _pattern(
        _obsm_xy(adata, spatial_key) * unit,
        adata.obs,
        np.asarray(adata.obs_names).astype(object),
        mark,
        block=block,
        default_block=default_block,
        weight=weight,
        vocab=vocab,
        name=name,
        what="adata.obs",
    )
