"""Checks of the version-4 gene input against version 3 (sigma = 150 µm), outputs ``_v4``.

Cross-validated as version 3 (500 µm tiles, 5 folds): the neighbourhood
correction of each version is fitted on 4 folds and applied to the fifth
(v3: Ridge on the type shares in 30/60/90 µm discs; v4: Ridge on the type
shares smoothed with the input's kernel, sd 150 µm); on the out-of-fold
residuals (standardised per gene) the first 3 principal axes, and the R^2 of
the type shares within 30, 60 and 90 µm (each radius on its own) on every
axis (Ridge, R^2 from the out-of-fold predictions of all folds). Also the
spatial sd of every channel before and after, and maps of REG3B, LYPD8 and
FABP2 before the correction and after v3 and v4.

Decision (``decision_v4.json``): fits go ahead if every v4 R^2 is below 0.2.

    caffeinate -i uv run python studies/genes/checks_v4.py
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B
import build_v3 as B3
from checks import N_FOLDS, folds

OUT = B.OUT
R2_LIMIT = 0.2
MAP_GENES = ("REG3B", "LYPD8", "FABP2")


def load(version: str) -> dict:
    with np.load(OUT / f"aux_{version}_s150.npz") as z:
        return {k: z[k] for k in z.files}


def cv_residuals(before: np.ndarray, f: np.ndarray, fold: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import Ridge

    out = np.empty_like(before)
    for k in range(N_FOLDS):
        test = fold == k
        out[test] = before[test] - Ridge(alpha=B3.ALPHA).fit(f[~test], before[~test]).predict(
            f[test]
        )
    return out


def r2_axes(y: np.ndarray, shares: np.ndarray, fold: np.ndarray) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge

    y = (y - y.mean(axis=0)) / np.maximum(y.std(axis=0), 1e-8)
    axes = PCA(3, random_state=0).fit_transform(y)
    pred = np.empty_like(axes)
    for k in range(N_FOLDS):
        test = fold == k
        pred[test] = Ridge(alpha=1.0).fit(shares[~test], axes[~test]).predict(shares[test])
    return 1 - ((axes - pred) ** 2).sum(axis=0) / ((axes - axes.mean(axis=0)) ** 2).sum(axis=0)


def main() -> None:
    pd.set_option("display.width", 250)
    v3, v4 = load("v3"), load("v4")
    if not np.allclose(v3["before"], v4["before"]):
        raise ValueError("v3 and v4 should share the channels before the correction")
    with np.load(OUT / "covariates_genes_v4_s150.npz") as z:
        xy_all = z["xy"]
    tissue = v4["tissue"]
    xy = xy_all[tissue]
    fold = folds(xy)
    disc = v4["f_disc"]
    width = disc.shape[1] // len(B3.RADII)
    radius_shares = {r: disc[:, i * width : (i + 1) * width] for i, r in enumerate(B3.RADII)}
    channels = {"before correction": v4["before"],
                "v3 (30/60/90 µm discs)": cv_residuals(v4["before"], v3["f_nodes"], fold),
                "v4 (smoothed shares, 150 µm)": cv_residuals(v4["before"], v4["f_nodes"], fold)}  # fmt: skip
    rows = []
    for label, y in channels.items():
        for r, sh in radius_shares.items():
            a = r2_axes(y, sh, fold)
            rows.append({"channels": label, "shares_radius_um": r, "r2_axis1": a[0],
                         "r2_axis2": a[1], "r2_axis3": a[2]})  # fmt: skip
    r2 = pd.DataFrame(rows)
    r2.to_csv(OUT / "check_cv_axes_v4.csv", index=False)
    print(r2.round(3).to_string(index=False))
    genes = [str(g) for g in v4["genes"]]
    sd = pd.DataFrame({"gene": genes, "sd_before": v4["before"].std(axis=0),
                       "sd_after_v3": v3["after"].std(axis=0), "sd_after_v4": v4["after"].std(axis=0)})  # fmt: skip
    sd["ratio_v3"] = sd.sd_after_v3 / sd.sd_before
    sd["ratio_v4"] = sd.sd_after_v4 / sd.sd_before
    sd.to_csv(OUT / "check_sd_v4.csv", index=False)
    print(sd[["ratio_v3", "ratio_v4"]].describe().round(3).to_string())
    print(sd[sd.gene.isin(MAP_GENES)].round(3).to_string(index=False))

    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(3, 3, figsize=(18, 18), layout="constrained")
    for j, g in enumerate(MAP_GENES):
        i = genes.index(g)
        for k, (label, v) in enumerate((("before correction", v4["before"][:, i]),
                                        ("after v3 (discs)", v3["after"][:, i]),
                                        ("after v4 (smoothed shares)", v4["after"][:, i]))):  # fmt: skip
            ax = axes[k, j]
            c = v - v.mean()
            lim = max(
                np.quantile(np.abs(v4["before"][:, i] - v4["before"][:, i].mean()), 0.99), 1e-9
            )
            ax.scatter(xy_all[~tissue, 0], xy_all[~tissue, 1], c="0.88", s=0.5, marker="s",
                       rasterized=True)  # fmt: skip
            sc = ax.scatter(xy[:, 0], xy[:, 1], c=c, s=0.5, marker="s", cmap="RdBu_r", vmin=-lim,
                            vmax=lim, rasterized=True)  # fmt: skip
            ax.set_aspect("equal")
            ax.invert_yaxis()
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{g}, {label}")
            fig.colorbar(sc, ax=ax, shrink=0.7)
    fig.suptitle("Tissue channels, sigma = 150 µm (centred; colour scale of the uncorrected map "
                 "per gene)", fontsize=15)  # fmt: skip
    fig.savefig(OUT / "control_maps_v4_s150.png", dpi=100)
    plt.close(fig)

    v4r = r2[r2.channels.str.startswith("v4")]
    go = bool((v4r[["r2_axis1", "r2_axis2", "r2_axis3"]] < R2_LIMIT).all().all())
    decision = {"go": go, "max_r2_v4": float(v4r[["r2_axis1", "r2_axis2", "r2_axis3"]].max().max()),
                "median_sd_ratio_v4": float(sd.ratio_v4.median())}  # fmt: skip
    (OUT / "decision_v4.json").write_text(json.dumps(decision, indent=1))
    print(json.dumps(decision, indent=1))


if __name__ == "__main__":
    main()
