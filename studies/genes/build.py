"""Encoder input from gene expression directly (no PCA), tissue and lumen.

Section 1 of the gene study. Writes, for sigma in {100, 150} µm,
``out/covariates_genes_s<sigma>.npz`` (``values``, ``names``, ``xy`` of the
reference quadrature, as the earlier covariate files) and an auxiliary file
``out/aux_s<sigma>.npz`` for ``checks.py``.

Genes. From the cell-level host counts (st-analysis
``data/processed/GSM8516368_cell_host.h5ad``) the artefact genes are removed
first (`artefact_genes`): mitochondrial (``MT-``), rRNA (``RN<n>S``, e.g.
``RN5S``, ``RN7SK``, ``RN18S-RS5``), snoRNAs (``SNORD``, ``SNORA``), the
pseudogenes ``GM<n>`` and ``*-PS<n>``, and the genes that capture microbial
reads in the lumen (`LUMEN_CAPTURE`). Then 500 highly variable genes (scanpy,
``flavor="seurat"`` on ``normalize_total(1e4)`` + ``log1p``) on the fit cells
of the reference split only. This gene space is used in tissue and lumen.

Tissue, per fit cell: ``x_ig = log(1 + 1e4 count_ig / total_i)`` (``total_i``
over the genes left after the artefact filter), restricted to the 500 genes;
type-corrected ``r_ig = x_ig - mean_{fit cells of type c_i} x_g``. At every
tissue node the Nadaraya-Watson mean of ``r_i`` over the fit cells with a
Gaussian kernel of sd sigma (cut at 3 sigma); a node without a cell in reach
gets 0 (the type means).

Lumen: the bins of ``GSM8516368_adata_host.h5ad`` in the lumen mask
(``mask_lumen``) without a cell, the 500 genes. At every lumen node
``S_g(u) = sum_b K(u - x_b) n_bg`` (Gaussian, ``K(0) = 1``, cut at 3 sigma),
``p_g = S_g / sum_g' S_g'``, ``X_g = log(1 + 1e4 p_g)``. A node with fewer
than 50 collected reads (``sum_g S_g``) is set to the mean of the other lumen
nodes and gets ``low_counts = 1``. The total number of reads is not an input.
The kernel sums are computed on a 10 µm raster of the bin counts
(``scipy.ndimage.gaussian_filter``, truncated at 3 sd) and read at the node's
raster cell.

Assembly: tissue nodes get the tissue values, lumen nodes the lumen values;
every gene is standardised separately per region (mean 0, sd 1 over that
region's nodes). Extra channels ``is_lumen`` and ``low_counts`` (0/1, not
standardised). Channel names ``g:<gene>``.

    caffeinate -i uv run python studies/genes/build.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))

OUT = HERE / "out"
CELL_HOST = ROOT.parent / "st-analysis" / "data" / "processed" / "GSM8516368_cell_host.h5ad"
BIN_HOST = ROOT / "data" / "raw" / "GSE277197" / "GSM8516368_adata_host.h5ad"
BIN_UNMAP = ROOT / "data" / "raw" / "GSE277197" / "GSM8516368_adata_unmap.h5ad"
REFERENCE = ROOT / "examples" / "ntekas" / "out" / "covariates_ref_nodens.npz"
SIGMAS = (100.0, 150.0)
N_HVG = 500
MIN_READS = 50.0
RASTER_UM = 10.0
LUMEN_CAPTURE = ("CMSS1", "LARS2", "CDK8", "HID1", "CFAP77", "CAMK1D", "GPHN", "IL31RA", "PEAK1")
ARTEFACT_PATTERNS = {"mitochondrial": r"^MT-", "rRNA": r"^RN\d+S", "snoRNA": r"^SNOR[AD]",
                     "pseudogene GM": r"^GM\d+$", "pseudogene -PS": r"-PS\d*$"}  # fmt: skip


def artefact_genes(names: pd.Index) -> dict[str, list[str]]:
    """The removed genes per reason (gene names are upper case in these files)."""
    out = {k: list(names[names.str.contains(p, regex=True)]) for k, p in ARTEFACT_PATTERNS.items()}
    out["lumen capture"] = [g for g in LUMEN_CAPTURE if g in names]
    return out


def fit_cells():
    """The fit cells of the reference split, their types and their rows of the cell AnnData."""
    import anndata
    from evaluate import load_data

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, domain, split = load_data()
    fit = split.fit
    is_cell = fit.point_block == fit.blocks.index("cell")
    xy = fit.xy[is_cell]
    types = np.array([fit.vocab[k][1] for k in fit.mark[is_cell]])
    adata = anndata.read_h5ad(CELL_HOST)
    spatial = pd.DataFrame(np.asarray(adata.obsm["spatial"], dtype=np.float64), columns=["x", "y"])
    spatial["row"] = np.arange(len(spatial))
    hits = pd.DataFrame(xy, columns=["x", "y"]).reset_index().merge(spatial, on=["x", "y"],
                                                                    how="left")  # fmt: skip
    per = hits.groupby("index").row.count()
    if not (per == 1).all() or not hits.row.is_unique:
        raise ValueError("the fit cells do not match the AnnData rows one to one")
    rows = hits.sort_values("index").row.to_numpy().astype(np.int64)
    return adata, rows, xy, types, domain


def select_genes(adata, rows) -> tuple[list[str], dict, np.ndarray, np.ndarray]:
    import scanpy as sc

    names = pd.Index(adata.var_names)
    removed = artefact_genes(names)
    drop = set().union(*removed.values())
    keep = np.array([g not in drop for g in names])
    sub = adata[rows][:, keep].copy()
    total = np.asarray(sub.X.sum(axis=1)).ravel()
    norm = sub.copy()
    sc.pp.normalize_total(norm, target_sum=1e4)
    sc.pp.log1p(norm)
    sc.pp.highly_variable_genes(norm, flavor="seurat", n_top_genes=N_HVG)
    genes = list(norm.var_names[norm.var.highly_variable])
    counts = sub[:, genes].X
    counts = counts.toarray() if hasattr(counts, "toarray") else np.asarray(counts)
    return genes, removed, counts.astype(np.float64), total


def tissue_values(xy_nodes, cell_xy, x, sigma) -> tuple[np.ndarray, np.ndarray]:
    """Nadaraya-Watson mean of the rows of ``x`` at the nodes; and the weight sum."""
    d = cKDTree(xy_nodes).sparse_distance_matrix(cKDTree(cell_xy), 3 * sigma,
                                                 output_type="coo_matrix")  # fmt: skip
    w = d.copy()
    w.data = np.exp(-0.5 * (d.data / sigma) ** 2)
    w = w.tocsr()
    den = np.asarray(w.sum(axis=1)).ravel()
    num = w @ x
    return np.divide(num, den[:, None], out=np.zeros_like(num), where=den[:, None] > 0), den


class Raster:
    """A 10 µm raster over the bins: counts per cell, Gaussian sums with K(0) = 1."""

    def __init__(self, xy: np.ndarray) -> None:
        self.origin = np.floor(xy.min(axis=0) / RASTER_UM) * RASTER_UM
        ij = np.floor((xy - self.origin) / RASTER_UM).astype(np.int64)
        self.shape = (int(ij[:, 1].max()) + 1, int(ij[:, 0].max()) + 1)

    def cell_of(self, xy: np.ndarray) -> np.ndarray:
        ij = np.floor((xy - self.origin) / RASTER_UM).astype(np.int64)
        ij[:, 0] = ij[:, 0].clip(0, self.shape[1] - 1)
        ij[:, 1] = ij[:, 1].clip(0, self.shape[0] - 1)
        return ij[:, 1] * self.shape[1] + ij[:, 0]

    def aggregate(self, xy: np.ndarray, counts) -> sparse.csc_matrix:
        """(raster cells, G) sums of the rows of ``counts`` (sparse or 1-D) per raster cell."""
        cells = self.cell_of(xy)
        n = self.shape[0] * self.shape[1]
        onehot = sparse.csr_matrix((np.ones(len(cells)), (cells, np.arange(len(cells)))),
                                   shape=(n, len(cells)))  # fmt: skip
        c = sparse.csr_matrix(counts.reshape(-1, 1)) if np.ndim(counts) == 1 else counts
        return (onehot @ c).tocsc()

    def kernel_sum(self, grid: sparse.csc_matrix, sigma: float, at: np.ndarray) -> np.ndarray:
        """``sum_b K(u - x_b) n_b`` at the raster cells ``at`` from aggregated counts (cells, G)."""
        s = sigma / RASTER_UM
        scale = 2 * np.pi * s * s  # gaussian_filter normalises the kernel to sum 1
        out = np.empty((len(at), grid.shape[1]))
        for k in range(grid.shape[1]):
            g = grid[:, k].toarray().ravel().reshape(self.shape).astype(np.float32)
            sm = ndimage.gaussian_filter(g, s, mode="constant", truncate=3.0)
            out[:, k] = sm.ravel()[at] * scale
        return out


def read_columns(path: Path, cols: np.ndarray) -> sparse.csr_matrix:
    """Columns of the CSC matrix ``X`` of an h5ad file, read with h5py, as CSR (all rows)."""
    import h5py

    with h5py.File(path, "r") as f:
        x = f["X"]
        if x.attrs["encoding-type"] != "csc_matrix":
            raise ValueError("expected a CSC matrix")
        n_rows = int(x.attrs["shape"][0])
        indptr = x["indptr"][:]
        data, rows, col_of = [], [], []
        for k, c in enumerate(cols):
            a, b = int(indptr[c]), int(indptr[c + 1])
            data.append(x["data"][a:b])
            rows.append(x["indices"][a:b])
            col_of.append(np.full(b - a, k, dtype=np.int64))
    m = sparse.coo_matrix((np.concatenate(data).astype(np.float64),
                           (np.concatenate(rows), np.concatenate(col_of))),
                          shape=(n_rows, len(cols)))  # fmt: skip
    return m.tocsr()


def lumen_bins(genes: list[str]):
    """Lumen bins without a cell: coordinates and (n_bins, G) counts of ``genes``."""
    import anndata

    a = anndata.read_h5ad(BIN_HOST, backed="r")
    obs = a.obs
    sel = obs.mask_lumen.to_numpy(bool) & obs.cell.isna().to_numpy()
    sel &= obs.total_counts.to_numpy() > 0
    idx = np.flatnonzero(sel)
    names = pd.Index(a.var_names)
    cols = names.get_indexer(genes)
    if (cols < 0).any():
        raise ValueError("a gene is missing in the bin file")
    t0 = time.perf_counter()
    x = read_columns(BIN_HOST, cols)[idx]  # (lumen bins, G) CSR
    print(f"  read {len(genes)} genes of {len(idx):,} lumen bins in {time.perf_counter() - t0:.0f} s",
          flush=True)  # fmt: skip
    xy = np.asarray(a.obsm["spatial"], dtype=np.float64)[idx]
    return xy, x


def microbe_bins():
    """Lumen bins of the unmapped (microbial) reads: coordinates and read counts."""
    import anndata

    u = anndata.read_h5ad(BIN_UNMAP, backed="r")
    sel = u.obs.mask_lumen.to_numpy(bool) & (u.obs.total_counts.to_numpy() > 0)
    xy = np.asarray(u.obsm["spatial"], dtype=np.float64)[sel]
    return xy, u.obs.total_counts.to_numpy(np.float64)[sel]


def standardise(v: np.ndarray) -> np.ndarray:
    mu, sd = v.mean(axis=0), v.std(axis=0)
    return (v - mu) / np.maximum(sd, 1e-8)


def main() -> None:
    t_all = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(REFERENCE) as z:
        xy_nodes = z["xy"]
    adata, rows, cell_xy, types, domain = fit_cells()
    genes, removed, counts, total = select_genes(adata, rows)
    del adata
    print(f"{len(rows)} fit cells; removed: " + ", ".join(f"{k} {len(v)}" for k, v in removed.items())
          + f"; {len(genes)} HVG", flush=True)  # fmt: skip
    x = np.log1p(1e4 * counts / total[:, None])
    type_mean = pd.DataFrame(x).groupby(types).mean()
    r = x - type_mean.loc[types].to_numpy()

    code = {v: k for k, v in domain.names.items()}
    lab = domain.label_at(xy_nodes)
    tissue, lumen = lab == code["tissue"], lab == code["lumen"]
    print(f"nodes: {int(tissue.sum())} tissue, {int(lumen.sum())} lumen, "
          f"{int((~tissue & ~lumen).sum())} other", flush=True)  # fmt: skip

    bxy, bx = lumen_bins(genes)
    mxy, mreads = microbe_bins()
    raster = Raster(np.vstack([bxy, mxy, xy_nodes]))
    at = raster.cell_of(xy_nodes[lumen])
    bgrid = raster.aggregate(bxy, bx)
    mgrid = raster.aggregate(mxy, mreads)
    lumen_reads = float(bx.sum())
    del bx

    summary = {"genes": genes, "removed": {k: len(v) for k, v in removed.items()},
               "removed_genes": removed, "n_fit_cells": len(rows),
               "n_tissue_nodes": int(tissue.sum()), "n_lumen_nodes": int(lumen.sum()),
               "n_lumen_bins": len(bxy), "lumen_reads_500_genes": lumen_reads}  # fmt: skip
    for sigma in SIGMAS:
        t0 = time.perf_counter()
        r_nodes, w_cells = tissue_values(xy_nodes[tissue], cell_xy, r, sigma)
        x_nodes, _ = tissue_values(xy_nodes[tissue], cell_xy, x, sigma)  # no type correction
        s = raster.kernel_sum(bgrid, sigma, at)  # (n_lumen_nodes, G)
        reads = s.sum(axis=1)
        p = np.divide(s, reads[:, None], out=np.zeros_like(s), where=reads[:, None] > 0)
        xl = np.log1p(1e4 * p)
        low = reads < MIN_READS
        if (~low).any():
            xl[low] = xl[~low].mean(axis=0)
        microbes = raster.kernel_sum(mgrid, sigma, at)[:, 0]
        values = np.zeros((len(xy_nodes), len(genes) + 2))
        values[tissue, : len(genes)] = standardise(r_nodes)
        values[lumen, : len(genes)] = standardise(xl)
        values[lumen, -2] = 1.0
        values[np.flatnonzero(lumen)[low], -1] = 1.0
        names = [f"g:{g}" for g in genes] + ["is_lumen", "low_counts"]
        if not np.isfinite(values).all():
            raise ValueError("non-finite values")
        tag = f"s{int(sigma)}"
        path = OUT / f"covariates_genes_{tag}.npz"
        if path.exists():
            raise FileExistsError(f"{path} exists; not overwritten")
        np.savez(path, values=values, names=np.array(names), xy=xy_nodes)
        np.savez(OUT / f"aux_{tag}.npz", tissue=tissue, lumen=lumen, r_tissue=r_nodes,
                 x_tissue=x_nodes, cell_weight=w_cells, x_lumen=xl, reads_lumen=reads,
                 low_counts=low, microbe_reads=microbes, genes=np.array(genes))  # fmt: skip
        summary[tag] = {"tissue_nodes_without_cell": int((w_cells == 0).sum()),
                        "low_counts_share_of_lumen": float(low.mean()),
                        "low_counts_nodes": int(low.sum()),
                        "lumen_reads_per_node_median": float(np.median(reads)),
                        "n_channels": int(values.shape[1])}  # fmt: skip
        print(f"sigma {sigma:g}: {values.shape[1]} channels, low_counts {low.mean():.1%} of "
              f"lumen nodes, {int((w_cells == 0).sum())} tissue nodes without a cell, "
              f"{time.perf_counter() - t0:.0f} s", flush=True)  # fmt: skip
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"total {time.perf_counter() - t_all:.0f} s")


if __name__ == "__main__":
    main()
