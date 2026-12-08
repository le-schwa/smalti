"""Checks of the gene input before any fit (section 2 of the gene study).

2a. Coupling of the lumen input with the microbes. At the lumen nodes (not
    ``low_counts``), in bands of the distance to the tissue (0-20, 20-80,
    80-200, > 200 µm; from ``studies/geometry``'s ``d_signed``): the first 5
    principal axes of the lumen input (standardised genes, for this check
    only) against the number of microbial reads around the node (the lumen
    bins of the unmapped reads, the same kernel). Spearman per band and axis,
    and the genes with the largest loadings of every axis.
2b. How much of the input do the neighbouring types explain? At the tissue
    nodes, every input channel (gene) regressed on the type composition of
    the fit cells within 90 µm (share per type), Ridge, spatial
    cross-validation with 500 µm tiles in 5 folds (as ``studies/depth``);
    R^2 per gene from the out-of-fold predictions of all folds (a per-fold
    R^2 explodes for a gene that is almost constant within a fold), mean over
    the genes, for the type-corrected input and for the same without type
    correction; the in-sample R^2 for comparison.
2c. Control maps of 6 informative genes of the input (sigma = 100 µm): the 3
    with the largest spatial sd after type correction in the tissue, and the 3
    with the largest sd in the lumen.

    uv run python studies/genes/checks.py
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
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))

OUT = HERE / "out"
GEOMETRY = ROOT / "examples" / "ntekas" / "out" / "covariates_geometry.npz"
BANDS = ((0.0, 20.0), (20.0, 80.0), (80.0, 200.0), (200.0, np.inf))
N_AXES = 5
TYPE_RADIUS_UM = 90.0
TILE_UM = 500.0
N_FOLDS = 5


def folds(xy: np.ndarray) -> np.ndarray:
    """Fold 0-4 per location: 500 µm tiles assigned to folds at random (seed 0), as studies/depth."""
    tile = np.floor((xy - xy.min(axis=0)) / TILE_UM).astype(np.int64)
    _, tile_id = np.unique(tile, axis=0, return_inverse=True)
    assign = np.random.default_rng(0).permutation(np.arange(int(tile_id.max()) + 1) % N_FOLDS)
    return assign[tile_id.ravel()]


def coupling(tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.decomposition import PCA

    with np.load(OUT / f"aux_{tag}.npz") as z:
        lumen, x, low, mic, genes = (z["lumen"], z["x_lumen"], z["low_counts"],
                                     z["microbe_reads"], [str(g) for g in z["genes"]])  # fmt: skip
    with np.load(GEOMETRY) as z:
        names = [str(n) for n in z["names"]]
        dist = -z["raw"][:, names.index("d_signed")][lumen]  # > 0: distance to the tissue
    ok = ~low
    xs = x[ok]
    xs = (xs - xs.mean(axis=0)) / np.maximum(xs.std(axis=0), 1e-8)
    pca = PCA(N_AXES, random_state=0).fit(xs)
    scores = pca.transform(xs)
    rows = []
    for lo, hi in BANDS:
        band = (dist[ok] >= lo) & (dist[ok] < hi)
        for k in range(N_AXES):
            rho = stats.spearmanr(scores[band, k], mic[ok][band]).statistic
            rows.append({"sigma": tag, "band": f"{lo:g}-{hi:g}" if np.isfinite(hi) else f"> {lo:g}",
                         "axis": k + 1, "n_nodes": int(band.sum()), "rho": rho})  # fmt: skip
    top = []
    for k in range(N_AXES):
        load = pca.components_[k]
        order = np.argsort(-np.abs(load))[:8]
        top.append({"sigma": tag, "axis": k + 1,
                    "explained": float(pca.explained_variance_ratio_[k]),
                    "top_genes": ", ".join(f"{genes[i]} ({load[i]:+.2f})" for i in order)})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(top)


def type_explained(tag: str) -> pd.DataFrame:
    from evaluate import load_data
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    with np.load(OUT / f"aux_{tag}.npz") as z:
        tissue, r_t, x_t = z["tissue"], z["r_tissue"], z["x_tissue"]
    with np.load(OUT / f"covariates_genes_{tag}.npz") as z:
        xy = z["xy"][tissue]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, split = load_data()
    fit = split.fit
    cell = fit.point_block == fit.blocks.index("cell")
    marks = fit.mark[cell]
    kinds = np.unique(marks)
    onehot = (marks[:, None] == kinds[None, :]).astype(float)
    d = cKDTree(xy).sparse_distance_matrix(cKDTree(fit.xy[cell]), TYPE_RADIUS_UM,
                                           output_type="coo_matrix").tocsr()  # fmt: skip
    d.data[:] = 1.0
    n = np.asarray(d.sum(axis=1)).ravel()
    comp = np.divide(d @ onehot, n[:, None], out=np.zeros((len(xy), len(kinds))),
                     where=n[:, None] > 0)  # fmt: skip
    feats = np.column_stack([comp, n == 0])
    fold = folds(xy)
    rows = []
    for label, y in (("type-corrected (input)", r_t), ("not type-corrected", x_t)):
        y = (y - y.mean(axis=0)) / np.maximum(y.std(axis=0), 1e-8)
        # out-of-fold predictions of all folds, R^2 per gene against the overall mean (a
        # gene can be almost constant within one fold, where a per-fold R^2 explodes)
        pred = np.empty_like(y)
        for k in range(N_FOLDS):
            test = fold == k
            pred[test] = Ridge(alpha=1.0).fit(feats[~test], y[~test]).predict(feats[test])
        per_gene = 1 - ((y - pred) ** 2).sum(axis=0) / ((y - y.mean(axis=0)) ** 2).sum(axis=0)
        in_sample = r2_score(y, Ridge(alpha=1.0).fit(feats, y).predict(feats),
                             multioutput="raw_values")  # fmt: skip
        rows.append({"sigma": tag, "input": label, "mean_r2_over_genes": float(per_gene.mean()),
                     "median_r2": float(np.median(per_gene)),
                     "q90_r2": float(np.quantile(per_gene, 0.9)),
                     "max_r2": float(per_gene.max()),
                     "mean_r2_in_sample": float(in_sample.mean())})  # fmt: skip
    return pd.DataFrame(rows)


def maps(tag: str = "s100") -> list[str]:
    with np.load(OUT / f"aux_{tag}.npz") as z:
        tissue, lumen, r_t, x_l, low = (
            z["tissue"],
            z["lumen"],
            z["r_tissue"],
            z["x_lumen"],
            z["low_counts"],
        )
        genes = [str(g) for g in z["genes"]]
    with np.load(OUT / f"covariates_genes_{tag}.npz") as z:
        values, xy = z["values"], z["xy"]
    t_pick = list(np.argsort(-r_t.std(axis=0))[:3])
    l_pick = [i for i in np.argsort(-x_l[~low].std(axis=0)) if i not in t_pick][:3]
    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), layout="constrained")
    for ax, i, where in zip(axes.ravel(), t_pick + l_pick, ["tissue"] * 3 + ["lumen"] * 3):
        v = values[:, i]
        lim = np.quantile(np.abs(v), 0.99)
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=v, s=0.6, marker="s", cmap="RdBu_r", vmin=-lim,
                        vmax=lim, rasterized=True)  # fmt: skip
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{genes[i]} (chosen in the {where})")
        fig.colorbar(sc, ax=ax, shrink=0.7, label="standardised per region")
    fig.suptitle(f"Gene input, sigma = {tag[1:]} µm: tissue type-corrected, lumen composition",
                 fontsize=15)  # fmt: skip
    fig.savefig(OUT / f"control_maps_{tag}.png", dpi=110)
    plt.close(fig)
    del tissue, lumen
    return [genes[i] for i in t_pick + l_pick]


def main() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)
    rho_all, top_all, r2_all = [], [], []
    for tag in ("s100", "s150"):
        rho, top = coupling(tag)
        rho_all.append(rho)
        top_all.append(top)
        r2_all.append(type_explained(tag))
    rho = pd.concat(rho_all, ignore_index=True)
    top = pd.concat(top_all, ignore_index=True)
    r2 = pd.concat(r2_all, ignore_index=True)
    rho.to_csv(OUT / "check_2a_coupling.csv", index=False)
    top.to_csv(OUT / "check_2a_axes.csv", index=False)
    r2.to_csv(OUT / "check_2b_types.csv", index=False)
    print(rho.pivot_table(index=["sigma", "axis"], columns="band", values="rho", sort=False)
          .round(2).to_string())  # fmt: skip
    print(top.to_string(index=False))
    print(r2.round(3).to_string(index=False))
    picked = maps("s100")
    print("maps:", picked)
    (OUT / "checks_summary.json").write_text(json.dumps({"maps": picked}, indent=1))


if __name__ == "__main__":
    main()
