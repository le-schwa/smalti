"""Checks of the version-2 gene input (section 2), outputs with ``_v2``.

2a. Coupling with the microbes (control): at the lumen nodes, in bands of the
    distance to the tissue (0-20, 20-80, 80-200, > 200 µm), Spearman of the
    first 5 principal axes of the 100 lumen channels and of ``tissue_weight``
    with the microbial reads around the node (lumen bins of the unmapped
    reads, Gaussian kernel with the lumen channels' sd of 300 µm, ``K(0) = 1``).
2b. How much do neighbourhoods explain? At the tissue nodes, Ridge with
    spatial cross-validation (500 µm tiles, 5 folds, R^2 from the
    out-of-fold predictions of all folds) of every one of the 100 genes and
    of the first 3 principal axes of the 100 channels, on (A) the type shares
    of the fit cells within 90 µm and (B) the local cell density (number of
    fit cells within 90 µm); for the type-corrected input and for the same
    genes without type correction.
2c. Control maps (sigma = 100 µm): the 3 tissue genes with the largest
    Moran's I, 2 lumen channels of the same genes, ``tissue_weight``.

Decision rule (``decision_v2.json``): go on with the fits if in 2b
(type-corrected) R^2 of each of the 3 axes is below 0.2 for A and for B, and
in 2a no lumen axis has |rho| > 0.3 in two or more bands and
``tissue_weight`` has |rho| <= 0.3 in every band.

    caffeinate -i uv run python studies/genes/checks_v2.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B
import build_v2 as B2
from checks import BANDS, GEOMETRY, N_FOLDS, TYPE_RADIUS_UM, folds

OUT = B.OUT
N_AXES = 5
LIMIT = 0.3
R2_LIMIT = 0.2


def band_name(lo: float, hi: float) -> str:
    return f"{lo:g}-{hi:g}" if np.isfinite(hi) else f"> {lo:g}"


def coupling(tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.decomposition import PCA

    with np.load(OUT / f"covariates_genes_v2_{tag}.npz") as z:
        values, xy, names = z["values"], z["xy"], [str(n) for n in z["names"]]
    with np.load(OUT / f"aux_v2_{tag}.npz") as z:
        lumen, genes = z["lumen"], [str(g) for g in z["genes"]]
    with np.load(GEOMETRY) as z:
        gnames = [str(n) for n in z["names"]]
        dist = -z["raw"][:, gnames.index("d_signed")][lumen]
    mxy, mreads = B.microbe_bins()
    raster = B.Raster(np.vstack([mxy, xy]))
    mic = raster.kernel_sum(raster.aggregate(mxy, mreads), B2.SIGMA_LUMEN,
                            raster.cell_of(xy[lumen]))[:, 0]  # fmt: skip
    g = values[lumen][:, : len(genes)]
    pca = PCA(N_AXES, random_state=0).fit(g)
    scores = pca.transform(g)
    feats = {f"axis {k + 1}": scores[:, k] for k in range(N_AXES)}
    feats["tissue_weight"] = values[lumen, names.index("tissue_weight")]
    rows = []
    for lo, hi in BANDS:
        band = (dist >= lo) & (dist < hi)
        for f, v in feats.items():
            rows.append({"sigma": tag, "band": band_name(lo, hi), "feature": f,
                         "n_nodes": int(band.sum()),
                         "rho": stats.spearmanr(v[band], mic[band]).statistic})  # fmt: skip
    top = []
    for k in range(N_AXES):
        load = pca.components_[k]
        order = np.argsort(-np.abs(load))[:6]
        top.append({"sigma": tag, "axis": k + 1, "explained": float(pca.explained_variance_ratio_[k]),
                    "top_genes": ", ".join(f"{genes[i]} ({load[i]:+.2f})" for i in order)})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(top)


def neighbourhoods(tag: str) -> pd.DataFrame:
    from evaluate import load_data
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge

    with np.load(OUT / f"aux_v2_{tag}.npz") as z:
        tissue, r_t, x_t = z["tissue"], z["r_tissue"], z["x_tissue"]
    with np.load(OUT / f"covariates_genes_v2_{tag}.npz") as z:
        xy = z["xy"][tissue]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, split = load_data()
    fit = split.fit
    cell = fit.point_block == fit.blocks.index("cell")
    marks = fit.mark[cell]
    onehot = (marks[:, None] == np.unique(marks)[None, :]).astype(float)
    d = cKDTree(xy).sparse_distance_matrix(cKDTree(fit.xy[cell]), TYPE_RADIUS_UM,
                                           output_type="coo_matrix").tocsr()  # fmt: skip
    d.data[:] = 1.0
    n = np.asarray(d.sum(axis=1)).ravel()
    shares = np.divide(d @ onehot, n[:, None], out=np.zeros((len(xy), onehot.shape[1])),
                       where=n[:, None] > 0)  # fmt: skip
    predictors = {"A: type shares (90 um)": np.column_stack([shares, n == 0]),
                  "B: cell density (90 um)": n[:, None].astype(float)}  # fmt: skip
    fold = folds(xy)
    rows = []
    for label, y in (("type-corrected (input)", r_t), ("not type-corrected", x_t)):
        y = (y - y.mean(axis=0)) / np.maximum(y.std(axis=0), 1e-8)
        axes = PCA(3, random_state=0).fit_transform(y)
        target = np.column_stack([y, axes])
        for pname, feats in predictors.items():
            pred = np.empty_like(target)
            for k in range(N_FOLDS):
                test = fold == k
                pred[test] = Ridge(alpha=1.0).fit(feats[~test], target[~test]).predict(feats[test])
            resid = ((target - pred) ** 2).sum(axis=0)
            r2 = 1 - resid / ((target - target.mean(axis=0)) ** 2).sum(axis=0)
            g = r2[: y.shape[1]]
            rows.append({"sigma": tag, "input": label, "predictors": pname,
                         "mean_r2_genes": float(g.mean()), "max_r2_genes": float(g.max()),
                         "r2_axis1": float(r2[-3]), "r2_axis2": float(r2[-2]),
                         "r2_axis3": float(r2[-1])})  # fmt: skip
    return pd.DataFrame(rows)


def maps(tag: str = "s100") -> None:
    with np.load(OUT / f"covariates_genes_v2_{tag}.npz") as z:
        values, xy, names = z["values"], z["xy"], [str(n) for n in z["names"]]
    with np.load(OUT / f"aux_v2_{tag}.npz") as z:
        tissue, lumen = z["tissue"], z["lumen"]
    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), layout="constrained")
    panels = [(0, tissue, "tissue"), (1, tissue, "tissue"), (2, tissue, "tissue"),
              (0, lumen, "lumen"), (1, lumen, "lumen"),
              (names.index("tissue_weight"), lumen, "lumen")]  # fmt: skip
    for ax, (i, on, where) in zip(axes.ravel(), panels):
        v = values[on, i]
        lim = max(np.quantile(np.abs(v), 0.99), 1e-6)
        ax.scatter(xy[~on, 0], xy[~on, 1], c="0.88", s=0.6, marker="s", rasterized=True)
        sc = ax.scatter(xy[on, 0], xy[on, 1], c=v, s=0.6, marker="s", cmap="RdBu_r", vmin=-lim,
                        vmax=lim, rasterized=True)  # fmt: skip
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{names[i]} ({where} nodes)")
        fig.colorbar(sc, ax=ax, shrink=0.7, label="standardised per region")
    fig.suptitle(f"Gene input v2, sigma = {tag[1:]} µm (tissue), {B2.SIGMA_LUMEN:g} µm (lumen: "
                 "state of the nearby tissue)", fontsize=15)  # fmt: skip
    fig.savefig(OUT / f"control_maps_v2_{tag}.png", dpi=110)
    plt.close(fig)


def main() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)
    rho, top, r2 = [], [], []
    for tag in ("s100", "s150"):
        a, b = coupling(tag)
        rho.append(a)
        top.append(b)
        r2.append(neighbourhoods(tag))
    rho, top, r2 = (pd.concat(x, ignore_index=True) for x in (rho, top, r2))
    rho.to_csv(OUT / "check_2a_coupling_v2.csv", index=False)
    top.to_csv(OUT / "check_2a_axes_v2.csv", index=False)
    r2.to_csv(OUT / "check_2b_neighbourhoods_v2.csv", index=False)
    print(rho.pivot_table(index=["sigma", "feature"], columns="band", values="rho", sort=False)
          .round(2).to_string())  # fmt: skip
    print(top.to_string(index=False))
    print(r2.round(3).to_string(index=False))
    maps("s100")
    # the decision rule
    tc = r2[r2.input == "type-corrected (input)"]
    ok_2b = bool((tc[["r2_axis1", "r2_axis2", "r2_axis3"]] < R2_LIMIT).all().all())
    ax = rho[rho.feature.str.startswith("axis")]
    n_bands = (ax.rho.abs() > LIMIT).groupby([ax.sigma, ax.feature]).sum()
    tw = rho[rho.feature == "tissue_weight"]
    ok_2a = bool((n_bands < 2).all() and (tw.rho.abs() <= LIMIT).all())
    decision = {"ok_2b": ok_2b, "ok_2a": ok_2a, "go": ok_2a and ok_2b,
                "axes_over_limit_bands": {f"{s} {f}": int(v) for (s, f), v in n_bands.items()},
                "tissue_weight_max_abs_rho": float(tw.rho.abs().max())}  # fmt: skip
    (OUT / "decision_v2.json").write_text(json.dumps(decision, indent=1))
    print(json.dumps(decision, indent=1))


if __name__ == "__main__":
    main()
