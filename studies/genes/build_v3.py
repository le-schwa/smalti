"""Encoder input from host genes only, version 3: neighbourhood-corrected, soft lumen.

Outputs with the suffix ``_v3`` in ``out/`` (versions 1 and 2 stay as they are).

1. Genes: the filter of version 2 (``build_v2.py``: artefacts, the small RNAs
   version 1 missed, the 10 long genes), then all genes expressed in at least
   5 % of the fit cells (114); no selection by Moran's I.
2. Tissue: per fit cell the type-corrected log expression ``r_i`` (as version
   2), Nadaraya-Watson mean at the tissue nodes (Gaussian, sd sigma in {100,
   150} µm, cut at 3 sigma). Then neighbourhood correction: at the tissue
   nodes every channel is regressed (Ridge, alpha 1) on the type shares of the
   fit cells within 30, 60 and 90 µm of the node (plus an indicator per
   radius for "no cell"), and only the residuals are kept.
3. Lumen: the same corrected channels from the fit cells, without a cut-off.
   Every fit cell gets its corrected value ``r'_i = r_i - beta f_i`` (``beta``
   the Ridge coefficients of step 2, ``f_i`` the type shares around the cell
   in the same radii); at a lumen node ``L(u) = sum_i K(u - x_i) r'_i /
   (sum_i K(u - x_i) + c)`` with a Gaussian ``K`` of sd 300 µm (``K(0) = 1``,
   all cells). ``c`` = 5 % of the median kernel sum at the lumen nodes within
   20 µm of the tissue, so a channel goes smoothly to 0 deep in the lumen.
   ``tissue_weight = log(sum_i K + 1e-3)`` at the lumen nodes (0 in the
   tissue), now without a cut-off as well.
4. Assembly: every gene channel standardised per region (mean 0, sd 1),
   ``tissue_weight`` standardised over the lumen nodes; channels: 114 genes,
   ``tissue_weight``, ``is_lumen`` (0/1). Files
   ``out/covariates_genes_v3_s100.npz`` and ``..._s150.npz``; ``aux_v3_*``
   keeps the channels before and after the correction for ``checks_v3.py``.

    caffeinate -i uv run python studies/genes/build_v3.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B
import build_v2 as B2

OUT = B.OUT
SIGMAS = (100.0, 150.0)
SIGMA_LUMEN = 300.0
RADII = (30.0, 60.0, 90.0)
C_SHARE = 0.05
EPS = 1e-3
ALPHA = 1.0


def type_shares(at: np.ndarray, cell_xy: np.ndarray, onehot: np.ndarray) -> np.ndarray:
    """Type shares of the cells within each radius of `RADII`, plus a no-cell indicator each."""
    tree = cKDTree(cell_xy)
    cols = []
    for radius in RADII:
        d = cKDTree(at).sparse_distance_matrix(tree, radius, output_type="coo_matrix").tocsr()
        d.data[:] = 1.0
        n = np.asarray(d.sum(axis=1)).ravel()
        shares = np.divide(d @ onehot, n[:, None], out=np.zeros((len(at), onehot.shape[1])),
                           where=n[:, None] > 0)  # fmt: skip
        cols += [shares, (n == 0)[:, None].astype(float)]
    return np.hstack(cols)


def kernel_mean(at: np.ndarray, cell_xy: np.ndarray, v: np.ndarray, sigma: float,
                chunk: int = 1500) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """``sum_i K v_i`` and ``sum_i K`` over all cells (no cut-off), Gaussian with K(0) = 1."""
    num = np.zeros((len(at), v.shape[1]))
    den = np.zeros(len(at))
    for a in range(0, len(at), chunk):
        d2 = ((at[a : a + chunk, None, :] - cell_xy[None, :, :]) ** 2).sum(-1)
        k = np.exp(-0.5 * d2 / sigma**2)
        num[a : a + chunk] = k @ v
        den[a : a + chunk] = k.sum(axis=1)
    return num, den


def std(v: np.ndarray) -> np.ndarray:
    return (v - v.mean(axis=0)) / np.maximum(v.std(axis=0), 1e-8)


def main() -> None:
    from sklearn.linear_model import Ridge

    t_all = time.perf_counter()
    with np.load(B.REFERENCE) as z:
        xy_nodes = z["xy"]
    adata, rows, cell_xy, types, domain = B.fit_cells()
    names = pd.Index(adata.var_names)
    removed = B.artefact_genes(names)
    for k, pat in B2.EXTRA_ARTEFACTS.items():
        removed[k] = list(names[names.str.contains(pat, regex=True)])
    removed["long (lumen check v1)"] = [g for g in B2.LONG_GENES if g in names]
    drop = set().union(*removed.values())
    keep = np.array([g not in drop for g in names])
    sub = adata[rows][:, keep]
    counts = sub.X.tocsc()
    total = np.asarray(counts.sum(axis=1)).ravel()
    expressed = np.asarray((counts > 0).mean(axis=0)).ravel() >= B2.MIN_SHARE
    genes = list(np.asarray(sub.var_names)[expressed])
    c = counts[:, expressed].toarray().astype(np.float64)
    del adata, sub, counts
    x = np.log1p(1e4 * c / total[:, None])
    r = x - pd.DataFrame(x).groupby(types).transform("mean").to_numpy()
    print(f"{len(rows)} fit cells, {len(genes)} genes", flush=True)

    code = {v: k for k, v in domain.names.items()}
    lab = domain.label_at(xy_nodes)
    tissue, lumen = lab == code["tissue"], lab == code["lumen"]
    kinds = np.unique(types)
    onehot = (types[:, None] == kinds[None, :]).astype(float)
    f_nodes = type_shares(xy_nodes[tissue], cell_xy, onehot)
    f_cells = type_shares(cell_xy, cell_xy, onehot)
    num, den = kernel_mean(xy_nodes[lumen], cell_xy, np.ones((len(cell_xy), 1)), SIGMA_LUMEN)
    with np.load(B.ROOT / "examples" / "ntekas" / "out" / "covariates_geometry.npz") as z:
        gnames = [str(n) for n in z["names"]]
        d_tissue = -z["raw"][:, gnames.index("d_signed")][lumen]
    c_soft = C_SHARE * float(np.median(den[d_tissue <= 20.0]))
    tw = np.log(den + EPS)
    summary = {"genes": genes, "n_genes": len(genes), "removed": {k: len(v) for k, v in removed.items()},
               "c": c_soft, "kernel_sum_lumen_median_near_tissue": c_soft / C_SHARE,
               "n_tissue_nodes": int(tissue.sum()), "n_lumen_nodes": int(lumen.sum())}  # fmt: skip
    for sigma in SIGMAS:
        t0 = time.perf_counter()
        before, _ = B.tissue_values(xy_nodes[tissue], cell_xy, r, sigma)
        ridge = Ridge(alpha=ALPHA).fit(f_nodes, before)
        after = before - ridge.predict(f_nodes)
        r_clean = r - (f_cells @ ridge.coef_.T)  # per cell: the same coefficients, no intercept
        num, den_l = kernel_mean(xy_nodes[lumen], cell_xy, r_clean, SIGMA_LUMEN)
        lum = num / (den_l + c_soft)[:, None]
        values = np.zeros((len(xy_nodes), len(genes) + 2))
        values[tissue, : len(genes)] = std(after)
        values[lumen, : len(genes)] = std(lum)
        values[lumen, len(genes)] = std(tw)
        values[lumen, len(genes) + 1] = 1.0
        names_out = [f"g:{g}" for g in genes] + ["tissue_weight", "is_lumen"]
        if not np.isfinite(values).all():
            raise ValueError("non-finite values")
        tag = f"s{int(sigma)}"
        path = OUT / f"covariates_genes_v3_{tag}.npz"
        if path.exists():
            raise FileExistsError(f"{path} exists; not overwritten")
        np.savez(path, values=values, names=np.array(names_out), xy=xy_nodes)
        np.savez(OUT / f"aux_v3_{tag}.npz", tissue=tissue, lumen=lumen, before=before, after=after,
                 lumen_raw=lum, f_nodes=f_nodes, tissue_weight=tw, genes=np.array(genes))  # fmt: skip
        sd_ratio = after.std(axis=0) / np.maximum(before.std(axis=0), 1e-12)
        summary[tag] = {"n_channels": int(values.shape[1]),
                        "sd_after_over_before_median": float(np.median(sd_ratio)),
                        "sd_after_over_before_q10_q90": [float(np.quantile(sd_ratio, 0.1)),
                                                         float(np.quantile(sd_ratio, 0.9))],
                        "r2_in_sample_mean": float(1 - (after.var(axis=0) / before.var(axis=0)).mean())}  # fmt: skip
        print(f"sigma {sigma:g}: {values.shape[1]} channels; sd kept (median) "
              f"{np.median(sd_ratio):.2f}; {time.perf_counter() - t0:.0f} s", flush=True)  # fmt: skip
    (OUT / "build_summary_v3.json").write_text(json.dumps(summary, indent=1))
    print(f"c = {c_soft:.2f}; total {time.perf_counter() - t_all:.0f} s")


if __name__ == "__main__":
    main()
