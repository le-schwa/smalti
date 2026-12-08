"""Encoder input from cell-level gene expression: `expression_field`.

The latent field of smalti's default model (the model of the ml4spatialbio
poster) reads type-corrected host gene expression,
smoothed onto the quadrature nodes with a kernel whose width depends on the
region of the node. `expression_field` builds these channels from a cell x
gene count matrix (AnnData) and the cells of the fit part.

**Give it the fit part only** (``split.fit``): the type means and the kernel
means are computed from the cells it is given, so held-out cells would enter
the model's input (see `smalti.pp.covariates`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model.quadrature import Quadrature
from smalti.pp.covariates import _SD_FLOOR, Covariates

if TYPE_CHECKING:
    import anndata

__all__ = ["ARTEFACT_PATTERNS", "expression_field"]

#: Generic artefact genes, as case-insensitive regular expressions on the gene
#: names (``exclude_artefacts=True``): mitochondrial genes, rRNA (including 5S),
#: snoRNAs and the pseudogene names of the mouse annotation (``Gm<n>``,
#: ``*-ps<n>``). Off by default.
ARTEFACT_PATTERNS: Mapping[str, str] = MappingProxyType(
    {
        "mitochondrial": r"^MT-",
        "rRNA": r"^RN\d+S",
        "rRNA 5S": r"^N-R5S",
        "snoRNA": r"^SNOR[AD]",
        "pseudogene Gm": r"^GM\d+$",
        "pseudogene -ps": r"-PS\d*$",
    }
)

_CHUNK = 1500  # nodes per block of the kernel sums


def _kernel_mean(
    at: np.ndarray, xy: np.ndarray, v: np.ndarray, sd: float
) -> tuple[np.ndarray, np.ndarray]:
    """``sum_i K(u - x_i) v_i`` and ``sum_i K(u - x_i)`` at the nodes ``at``.

    Gaussian kernel with ``K(0) = 1`` and no cut-off, over all cells, in blocks
    of `_CHUNK` nodes.
    """
    num = np.zeros((len(at), v.shape[1]))
    den = np.zeros(len(at))
    for a in range(0, len(at), _CHUNK):
        d2 = ((at[a : a + _CHUNK, None, :] - xy[None, :, :]) ** 2).sum(-1)
        k = np.exp(-0.5 * d2 / sd**2)
        num[a : a + _CHUNK] = k @ v
        den[a : a + _CHUNK] = k.sum(axis=1)
    return num, den


def _standardise(v: np.ndarray) -> np.ndarray:
    return (v - v.mean(axis=0)) / np.maximum(v.std(axis=0), _SD_FLOOR)


def _match_rows(cell_xy: np.ndarray, spatial: np.ndarray) -> np.ndarray:
    """The row of ``spatial`` at the exact coordinates of every cell, one to one."""
    table = pd.DataFrame(np.asarray(spatial, dtype=np.float64), columns=["x", "y"])
    table["row"] = np.arange(len(table))
    hits = (
        pd.DataFrame(cell_xy, columns=["x", "y"])
        .reset_index()
        .merge(table, on=["x", "y"], how="left")
    )
    per = hits.groupby("index").row.count()
    if len(per) != len(cell_xy) or not (per == 1).all() or not hits.row.is_unique:
        raise ValueError("the cells do not match the AnnData rows one to one by their coordinates")
    return hits.sort_values("index").row.to_numpy().astype(np.int64)


def _excluded(
    names: pd.Index,
    exclude_artefacts: bool,
    exclude_patterns: Mapping[str, str] | Iterable[str],
    exclude_genes: Iterable[str],
) -> dict[str, list[str]]:
    removed: dict[str, list[str]] = {}
    if exclude_artefacts:
        for reason, pat in ARTEFACT_PATTERNS.items():
            removed[reason] = list(names[names.str.contains(pat, regex=True, flags=re.IGNORECASE)])
    patterns = (
        dict(exclude_patterns)
        if isinstance(exclude_patterns, Mapping)
        else {p: p for p in exclude_patterns}
    )
    for reason, pat in patterns.items():
        removed[reason] = list(names[names.str.contains(pat, regex=True)])
    genes = [g for g in exclude_genes if g in names]
    if genes:
        removed["exclude_genes"] = genes
    return removed


def expression_field(
    adata: anndata.AnnData,
    quad: Quadrature,
    domain: Domain,
    cells: PointPattern,
    *,
    region_sd: Mapping[str, float],
    block: str = "cell",
    spatial_key: str = "spatial",
    exclude_artefacts: bool = False,
    exclude_patterns: Mapping[str, str] | Iterable[str] = (),
    exclude_genes: Iterable[str] = (),
    min_frac: float = 0.05,
    target_sum: float = 1e4,
    return_info: bool = False,
) -> Covariates | tuple[Covariates, dict[str, Any]]:
    """Type-corrected gene expression, kernel-smoothed onto the nodes per region.

    The cells are the points of block ``block`` in ``cells`` (the fit part);
    each is matched to the AnnData row with exactly its coordinates
    (``adata.obsm[spatial_key]``), and its type is its mark in ``cells``. The
    steps, in this order:

    1. **Gene filter.** Remove the generic artefact genes
       (`ARTEFACT_PATTERNS`, case-insensitive) if ``exclude_artefacts``, the
       genes matching ``exclude_patterns`` (regular expressions,
       case-sensitive) and the genes in ``exclude_genes``.
    2. **Library size.** ``total_i``, the sum of the counts of cell ``i``
       over the genes left after step 1.
    3. **Expressed genes.** Keep the genes with a count > 0 in at least
       ``min_frac`` of the cells, in the order of ``adata.var_names``.
       Step 2 comes before this step: ``total_i`` includes the genes this
       step drops.
    4. **Expression.** ``x_ig = log(1 + target_sum * count_ig / total_i)``.
    5. **Type residuals.** ``r_ig = x_ig - mean_{cells j of type c_i} x_jg``.
    6. **Kernel mean.** At every node ``u`` of region ``r``,
       ``X_g(u) = sum_i K_r(u - x_i) r_ig / sum_i K_r(u - x_i)`` over all
       cells, ``K_r`` Gaussian with sd ``region_sd[r]`` and no cut-off.
    7. **Standardisation.** Every gene separately per region: mean 0 and sd 1
       over the region's nodes (population sd, floored at 1e-8).

    Parameters
    ----------
    adata : anndata.AnnData
        Cells x genes, raw counts in ``X`` (dense or sparse).
    quad : Quadrature
        The nodes (e.g. ``Smalti``'s ``quad``, or
        ``smalti.model.quadrature(domain, split.fit, support)``).
    domain : Domain
        Gives the region of every node (``domain.label_at``).
    cells : PointPattern
        The fit part of the split.
    region_sd : mapping of str to float
        Kernel sd in µm per region name, e.g. ``{"tissue": 150.0, "lumen":
        800.0}``. Every node must lie in one of these regions.
    block : str
        The block of ``cells`` that holds the cells.
    spatial_key : str
        Key of the cell coordinates in ``adata.obsm`` (µm, the coordinates of
        ``cells``).
    exclude_artefacts : bool
        Remove the genes of `ARTEFACT_PATTERNS` (default False).
    exclude_patterns : mapping of str to str, or iterable of str
        Further regular expressions; a mapping names the reason of each.
    exclude_genes : iterable of str
        Further gene names to remove (names not in ``adata`` are ignored).
    min_frac : float
        Minimum share of cells with a count > 0 for a gene to be kept.
    target_sum : float
        Scale of the normalised counts before ``log1p``.
    return_info : bool
        Also return a dict: ``genes``, ``removed`` (genes per reason),
        ``n_cells``, ``n_nodes`` per region and ``min_weight`` (the smallest
        kernel weight sum per region).

    Returns
    -------
    Covariates
        One channel per kept gene, named ``g:<gene>``; with ``return_info``
        a tuple ``(covariates, info)``.

    Raises
    ------
    ValueError
        If the cells do not match the AnnData rows one to one, a node lies in
        none of the regions of ``region_sd``, no gene is kept, or a node gets
        zero kernel weight.
    """
    if not 0.0 <= min_frac <= 1.0:
        raise ValueError(f"min_frac must lie in [0, 1], got {min_frac}")
    if block not in cells.blocks:
        raise ValueError(f"cells has no block {block!r}; it has {list(cells.blocks)}")
    is_cell = cells.point_block == cells.blocks.index(block)
    cell_xy = np.asarray(cells.xy[is_cell], dtype=np.float64)
    types = np.array([cells.vocab[k][1] for k in cells.mark[is_cell]])
    rows = _match_rows(cell_xy, adata.obsm[spatial_key])

    names = pd.Index(adata.var_names)
    removed = _excluded(names, exclude_artefacts, exclude_patterns, exclude_genes)
    drop = set().union(*removed.values()) if removed else set()
    keep = np.array([g not in drop for g in names])
    sub = adata[rows][:, keep]
    x = sub.X
    counts = x.tocsc() if hasattr(x, "tocsc") else np.asarray(x)
    total = np.asarray(counts.sum(axis=1)).ravel()
    expressed = np.asarray((counts > 0).mean(axis=0)).ravel() >= min_frac
    genes = list(np.asarray(sub.var_names)[expressed])
    if not genes:
        raise ValueError("no gene is expressed in min_frac of the cells")
    c = counts[:, expressed]
    c = (c.toarray() if hasattr(c, "toarray") else np.asarray(c)).astype(np.float64)
    expr = np.log1p(target_sum * c / total[:, None])
    resid = expr - pd.DataFrame(expr).groupby(types).transform("mean").to_numpy()

    code = {v: k for k, v in domain.names.items()}
    missing = [r for r in region_sd if r not in code]
    if missing:
        raise ValueError(f"the domain has no region {missing}; it has {list(code)}")
    label = domain.label_at(quad.xy)
    values = np.zeros((len(quad.xy), len(genes)))
    covered = np.zeros(len(quad.xy), dtype=bool)
    min_weight, n_nodes = {}, {}
    for region, sd in region_sd.items():
        at = label == code[region]
        covered |= at
        n_nodes[region] = int(at.sum())
        if not at.any():
            continue
        num, den = _kernel_mean(quad.xy[at], cell_xy, resid, float(sd))
        if (den <= 0).any():
            raise ValueError(f"a node of region {region!r} has zero kernel weight (underflow)")
        values[at] = _standardise(num / den[:, None])
        min_weight[region] = float(den.min())
    if not covered.all():
        raise ValueError(
            f"{int((~covered).sum())} nodes lie in none of the regions {list(region_sd)}"
        )
    cov = Covariates(values, tuple(f"g:{g}" for g in genes), quad)
    if not return_info:
        return cov
    info = {
        "genes": genes,
        "removed": removed,
        "n_cells": int(is_cell.sum()),
        "n_nodes": n_nodes,
        "min_weight": min_weight,
    }
    return cov, info
