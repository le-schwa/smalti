"""Checks of the final gene input before the fits (section A), outputs ``_final``.

A1. Coupling with the microbes in the tissue: at the tissue nodes, in bands of
    the distance to the lumen (0-20, 20-80, 80-200, > 200 µm; ``d_signed`` of
    ``studies/geometry``), Spearman of the first 5 principal axes of the input
    with the microbial reads of the tissue bins around the node (unmapped
    reads, bins in the tissue mask, the input's kernel: Gaussian sd 150 µm,
    ``K(0) = 1``); the genes with the largest loadings of every axis.
A2. For information, the same at the lumen nodes: bands of the distance to the
    tissue, lumen bins, sd 300 µm.
A3. For information, the cross-validated R^2 of the type shares within 90 µm
    on the first 3 principal axes of the tissue input (500 µm tiles, 5 folds,
    R^2 from the out-of-fold predictions), as version 2.
A4. Maps of REG3B, LYPD8 and FABP2 at the tissue and the lumen nodes.

    caffeinate -i uv run python studies/genes/checks_final.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B
import build_final as BF
import build_v3 as B3
import checks_v4 as C4
from checks import BANDS, GEOMETRY, folds

OUT = B.OUT
MAP_GENES = ("REG3B", "LYPD8", "FABP2")


def microbe_bins(mask: str):
    """Bins of the unmapped (microbial) reads in ``mask_tissue`` or ``mask_lumen``."""
    import anndata

    u = anndata.read_h5ad(B.BIN_UNMAP, backed="r")
    sel = u.obs[mask].to_numpy(bool) & (u.obs.total_counts.to_numpy() > 0)
    return np.asarray(u.obsm["spatial"], dtype=np.float64)[sel], u.obs.total_counts.to_numpy(
        np.float64
    )[sel]


def coupling(values, xy, on, dist, mask, sigma, region, genes) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.decomposition import PCA

    mxy, mreads = microbe_bins(mask)
    raster = B.Raster(np.vstack([mxy, xy]))
    mic = raster.kernel_sum(raster.aggregate(mxy, mreads), sigma, raster.cell_of(xy[on]))[:, 0]
    pca = PCA(5, random_state=0).fit(values[on])
    scores = pca.transform(values[on])
    rows, top = [], []
    for lo, hi in BANDS:
        band = (dist >= lo) & (dist < hi)
        for k in range(5):
            rows.append({"region": region, "band": f"{lo:g}-{hi:g}" if np.isfinite(hi) else f"> {lo:g}",
                         "axis": k + 1, "n_nodes": int(band.sum()),
                         "rho": stats.spearmanr(scores[band, k], mic[band]).statistic})  # fmt: skip
    for k in range(5):
        load = pca.components_[k]
        order = np.argsort(-np.abs(load))[:8]
        top.append({"region": region, "axis": k + 1, "explained": float(pca.explained_variance_ratio_[k]),
                    "top_genes": ", ".join(f"{genes[i]} ({load[i]:+.2f})" for i in order)})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(top)


def main() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)
    with np.load(OUT / "covariates_genes_final.npz") as z:
        values, xy = z["values"], z["xy"]
    with np.load(OUT / "aux_final.npz") as z:
        tissue, lumen, genes = z["tissue"], z["lumen"], [str(g) for g in z["genes"]]
    with np.load(GEOMETRY) as z:
        gnames = [str(n) for n in z["names"]]
        d_signed = z["raw"][:, gnames.index("d_signed")]
    rho_t, top_t = coupling(values, xy, tissue, d_signed[tissue], "mask_tissue", BF.SIGMA_TISSUE,
                            "tissue", genes)  # fmt: skip
    rho_l, top_l = coupling(values, xy, lumen, -d_signed[lumen], "mask_lumen", BF.SIGMA_LUMEN,
                            "lumen", genes)  # fmt: skip
    rho = pd.concat([rho_t, rho_l], ignore_index=True)
    top = pd.concat([top_t, top_l], ignore_index=True)
    rho.to_csv(OUT / "check_A_coupling_final.csv", index=False)
    top.to_csv(OUT / "check_A_axes_final.csv", index=False)
    print(rho.pivot_table(index=["region", "axis"], columns="band", values="rho", sort=False)
          .round(2).to_string())  # fmt: skip
    print(top.to_string(index=False))

    # A3: type shares within 90 µm on the tissue axes
    import warnings

    from evaluate import load_data

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, split = load_data()
    fit = split.fit
    cell = fit.point_block == fit.blocks.index("cell")
    marks = fit.mark[cell]
    onehot = (marks[:, None] == np.unique(marks)[None, :]).astype(float)
    disc = B3.type_shares(xy[tissue], fit.xy[cell], onehot)
    shares90 = disc[:, -(disc.shape[1] // 3) :]
    r2 = C4.r2_axes(values[tissue], shares90, folds(xy[tissue]))
    pd.DataFrame([{"r2_axis1": r2[0], "r2_axis2": r2[1], "r2_axis3": r2[2]}]).to_csv(
        OUT / "check_A3_types_final.csv", index=False)  # fmt: skip
    print("A3: cross-validated R^2 of the type shares (90 µm) on tissue axes 1-3:", np.round(r2, 3))

    # A4: maps
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), layout="constrained")
    for j, g in enumerate(MAP_GENES):
        i = genes.index(g)
        for k, (on, where) in enumerate(((tissue, "tissue"), (lumen, "lumen"))):
            ax = axes[k, j]
            v = values[on, i]
            lim = max(np.quantile(np.abs(v), 0.99), 1e-9)
            ax.scatter(xy[~on, 0], xy[~on, 1], c="0.88", s=0.5, marker="s", rasterized=True)
            sc = ax.scatter(xy[on, 0], xy[on, 1], c=v, s=0.5, marker="s", cmap="RdBu_r", vmin=-lim,
                            vmax=lim, rasterized=True)  # fmt: skip
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{g}, {where} nodes")
            fig.colorbar(sc, ax=ax, shrink=0.7, label="standardised per region")
    fig.suptitle("Final gene input: type-corrected expression, kernel means (150 µm tissue, "
                 "300 µm lumen)", fontsize=16)  # fmt: skip
    fig.savefig(OUT / "control_maps_final.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
