"""Checks of the version-3 gene input, outputs with ``_v3``.

4. Cross-validated neighbourhood correction: on the tissue nodes (500 µm
   tiles, 5 folds as ``studies/depth``) the correction of ``build_v3.py`` is
   fitted on 4 folds and applied to the fifth; on these out-of-fold residuals
   (standardised per gene) the first 3 principal axes, and the R^2 of the
   type shares within 90 µm on each axis (Ridge, the same folds, R^2 from the
   out-of-fold predictions of all folds). The same for the channels before
   the correction. The spatial sd of every channel before and after the
   correction. Control maps of REG3B, LYPD8 and FABP2 before and after the
   correction (sigma = 100 µm), and of the lumen channels and
   ``tissue_weight``.
2a (report only). At the lumen nodes, per band of the distance to the tissue,
   Spearman of the first 5 principal axes of the lumen channels and of
   ``tissue_weight`` with the microbial reads (Gaussian kernel, sd 300 µm).

Decision (``decision_v3.json``): fits go ahead if the cross-validated R^2 of
the 3 axes is below 0.2 for both sigmas, and the corrected channels keep
spatial structure (median sd after / before >= 0.3; the maps are checked by
eye as well).

    caffeinate -i uv run python studies/genes/checks_v3.py
"""

from __future__ import annotations

import json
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
import build_v3 as B3
from checks import BANDS, GEOMETRY, N_FOLDS, folds

OUT = B.OUT
R2_LIMIT = 0.2
SD_KEEP = 0.3
MAP_GENES = ("REG3B", "LYPD8", "FABP2")


def cv_axes(tag: str) -> pd.DataFrame:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge

    with np.load(OUT / f"aux_v3_{tag}.npz") as z:
        tissue, before, f = z["tissue"], z["before"], z["f_nodes"]
    with np.load(OUT / f"covariates_genes_v3_{tag}.npz") as z:
        xy = z["xy"][tissue]
    fold = folds(xy)
    shares90 = f[:, -(f.shape[1] // 3) :]  # the last radius block: shares within 90 µm + no-cell
    resid = np.empty_like(before)
    for k in range(N_FOLDS):
        test = fold == k
        resid[test] = before[test] - B3_ridge(f[~test], before[~test]).predict(f[test])
    rows = []
    for label, y in (("after correction (out of fold)", resid), ("before correction", before)):
        y = (y - y.mean(axis=0)) / np.maximum(y.std(axis=0), 1e-8)
        axes = PCA(3, random_state=0).fit_transform(y)
        pred = np.empty_like(axes)
        for k in range(N_FOLDS):
            test = fold == k
            pred[test] = Ridge(alpha=1.0).fit(shares90[~test], axes[~test]).predict(shares90[test])
        r2 = 1 - ((axes - pred) ** 2).sum(axis=0) / ((axes - axes.mean(axis=0)) ** 2).sum(axis=0)
        rows.append({"sigma": tag, "channels": label, "r2_axis1": r2[0], "r2_axis2": r2[1],
                     "r2_axis3": r2[2]})  # fmt: skip
    return pd.DataFrame(rows)


def B3_ridge(f, y):
    from sklearn.linear_model import Ridge

    return Ridge(alpha=B3.ALPHA).fit(f, y)


def sd_table(tag: str) -> pd.DataFrame:
    with np.load(OUT / f"aux_v3_{tag}.npz") as z:
        before, after, genes = z["before"], z["after"], [str(g) for g in z["genes"]]
    return pd.DataFrame({"sigma": tag, "gene": genes, "sd_before": before.std(axis=0),
                         "sd_after": after.std(axis=0),
                         "ratio": after.std(axis=0) / before.std(axis=0)})  # fmt: skip


def coupling(tag: str) -> pd.DataFrame:
    from sklearn.decomposition import PCA

    with np.load(OUT / f"covariates_genes_v3_{tag}.npz") as z:
        values, xy, names = z["values"], z["xy"], [str(n) for n in z["names"]]
    with np.load(OUT / f"aux_v3_{tag}.npz") as z:
        lumen = z["lumen"]
    with np.load(GEOMETRY) as z:
        gnames = [str(n) for n in z["names"]]
        dist = -z["raw"][:, gnames.index("d_signed")][lumen]
    mxy, mreads = B.microbe_bins()
    raster = B.Raster(np.vstack([mxy, xy]))
    mic = raster.kernel_sum(raster.aggregate(mxy, mreads), B3.SIGMA_LUMEN,
                            raster.cell_of(xy[lumen]))[:, 0]  # fmt: skip
    n_genes = names.index("tissue_weight")
    scores = PCA(5, random_state=0).fit_transform(values[lumen][:, :n_genes])
    feats = {f"axis {k + 1}": scores[:, k] for k in range(5)}
    feats["tissue_weight"] = values[lumen, n_genes]
    rows = []
    for lo, hi in BANDS:
        band = (dist >= lo) & (dist < hi)
        for f, v in feats.items():
            rows.append({"sigma": tag, "band": f"{lo:g}-{hi:g}" if np.isfinite(hi) else f"> {lo:g}",
                         "feature": f, "rho": stats.spearmanr(v[band], mic[band]).statistic})  # fmt: skip
    return pd.DataFrame(rows)


def maps(tag: str = "s100") -> None:
    with np.load(OUT / f"aux_v3_{tag}.npz") as z:
        tissue, lumen, before, after = z["tissue"], z["lumen"], z["before"], z["after"]
        genes = [str(g) for g in z["genes"]]
    with np.load(OUT / f"covariates_genes_v3_{tag}.npz") as z:
        values, xy, names = z["values"], z["xy"], [str(n) for n in z["names"]]
    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(3, 3, figsize=(18, 18), layout="constrained")

    def panel(ax, on, v, title):
        lim = max(np.quantile(np.abs(v - v.mean()), 0.99), 1e-9)
        ax.scatter(xy[~on, 0], xy[~on, 1], c="0.88", s=0.5, marker="s", rasterized=True)
        sc = ax.scatter(xy[on, 0], xy[on, 1], c=v - v.mean(), s=0.5, marker="s", cmap="RdBu_r",
                        vmin=-lim, vmax=lim, rasterized=True)  # fmt: skip
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
        fig.colorbar(sc, ax=ax, shrink=0.7)

    for j, g in enumerate(MAP_GENES):
        i = genes.index(g)
        panel(axes[0, j], tissue, before[:, i], f"{g}, tissue: before correction")
        panel(axes[1, j], tissue, after[:, i], f"{g}, tissue: after correction")
        if j < 2:
            panel(axes[2, j], lumen, values[lumen, names.index(f"g:{g}")], f"{g}, lumen channel")
    panel(axes[2, 2], lumen, values[lumen, names.index("tissue_weight")], "tissue_weight (lumen)")
    fig.suptitle(f"Gene input v3, sigma = {tag[1:]} µm: type-corrected, then neighbourhood-"
                 "corrected (centred values; same colour scale per map)", fontsize=15)  # fmt: skip
    fig.savefig(OUT / f"control_maps_v3_{tag}.png", dpi=100)
    plt.close(fig)


def main() -> None:
    pd.set_option("display.width", 250)
    r2 = pd.concat([cv_axes(t) for t in ("s100", "s150")], ignore_index=True)
    sd = pd.concat([sd_table(t) for t in ("s100", "s150")], ignore_index=True)
    rho = pd.concat([coupling(t) for t in ("s100", "s150")], ignore_index=True)
    r2.to_csv(OUT / "check_4_cv_axes_v3.csv", index=False)
    sd.to_csv(OUT / "check_4_sd_v3.csv", index=False)
    rho.to_csv(OUT / "check_2a_coupling_v3.csv", index=False)
    print(r2.round(3).to_string(index=False))
    print(sd.groupby("sigma").ratio.describe().round(3).to_string())
    print(sd[sd.gene.isin(MAP_GENES)].round(3).to_string(index=False))
    print(rho.pivot_table(index=["sigma", "feature"], columns="band", values="rho", sort=False)
          .round(2).to_string())  # fmt: skip
    maps("s100")
    after = r2[r2.channels.str.startswith("after")]
    ok_r2 = bool((after[["r2_axis1", "r2_axis2", "r2_axis3"]] < R2_LIMIT).all().all())
    ok_sd = bool((sd.groupby("sigma").ratio.median() >= SD_KEEP).all())
    decision = {"ok_r2": ok_r2, "ok_sd": ok_sd, "go": ok_r2 and ok_sd,
                "median_sd_ratio": sd.groupby("sigma").ratio.median().round(3).to_dict()}  # fmt: skip
    (OUT / "decision_v3.json").write_text(json.dumps(decision, indent=1))
    print(json.dumps(decision, indent=1))


if __name__ == "__main__":
    main()
