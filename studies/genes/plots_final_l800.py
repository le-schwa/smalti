"""Main figures of the final gene-input model with the 800 µm lumen kernel (``Genes_final_l800``).

As ``plots_final_l800.py``, for the fits of ``run_final_l800.py``; outputs end in ``_final_l800``.


1. ``latent_clusters_final.png``: UMAP of the latent field at the nodes with 8
   k-means clusters (numbered along the latent PC1, as in the paper), and the
   same clusters on the section (`smalti.tl.latent_umap`,
   `smalti.tl.latent_clusters`, `smalti.pl.latent_umap`,
   `smalti.pl.clusters_on_section`).
2. ``trends_final.png``: the fitted trend ``lambda_c`` (log10) of six types
   (`smalti.pl.field`).
3. ``interaction_heatmap_final.png``: size-relative interaction strength
   ``I_rel`` over 1-2 contact diameters (the short window; R = 90 µm limits
   longer windows for large cells), mean over the 3 seeds, stars for
   reproducibility between the seeds (`smalti.compare.interaction_strength`,
   `smalti.pl.interaction_heatmap`).

    caffeinate -i uv run python studies/genes/plots_final_l800.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_final_l800 as RF

OUT = HERE / "out"
K = 8
TRENDS = ("cell:Mature Enterocytes 2", "cell:TA cells", "cell:Goblet cells",
          "cell:Mesothelial cells", "cell:B cells", "microbe")  # fmt: skip
WINDOW = (1.0, 2.0)


def main() -> None:
    from smalti import compare, pl, tl

    sms = [RF.load(150, s) for s in (0, 1, 2)]
    sm = sms[0]
    f = sm.fields()
    plt.rcParams.update({"font.size": 14})

    # 1. latent space
    emb = tl.latent_umap(f, seed=0)
    labels, table = tl.latent_clusters(f, k=K, embedding=emb)
    print(table.round(3).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), layout="constrained")
    pl.latent_umap(emb, labels, ax=axes[0])
    axes[0].set_title(
        f"Latent field (genes, final, lumen 800 µm), UMAP with {K} k-means clusters", loc="left"
    )
    pl.clusters_on_section(f, labels, domain=sm.domain, ax=axes[1])
    axes[1].set_title("The same clusters on the section", loc="left")
    fig.savefig(OUT / "latent_clusters_final_l800.png", dpi=200)
    plt.close(fig)

    # 2. trends
    cols = []
    for t in TRENDS:
        if t == "microbe":
            cols.append("total:microbe")
        else:
            cols.append("log_lambda:" + t)
    missing = [c for c in cols if c not in f.columns]
    if missing:
        raise ValueError(f"columns not in the fields: {missing}; e.g. {list(f.columns)[:20]}")
    fig, axes = plt.subplots(2, 3, figsize=(20, 12.5), layout="constrained")
    for ax, c, t in zip(axes.ravel(), cols, TRENDS):
        pl.field(f, c, domain=sm.domain, ax=ax)
        name = "all microbes (sum over taxa)" if t == "microbe" else t.split(":", 1)[1]
        ax.set_title(f"log10 lambda: {name}", loc="left")
    fig.suptitle("Fitted trend lambda_c (Latent, genes final, lumen 800 µm, seed 0)", fontsize=16)
    fig.savefig(OUT / "trends_final_l800.png", dpi=170)
    plt.close(fig)

    # 3. interaction heatmap over the seeds; cell radii as in the scale study
    import pandas as pd

    cells = (
        HERE.parents[2] / "st-analysis" / "results" / "baseline" / "GSM8516368" / "cells.parquet"
    )
    r = pd.read_parquet(cells).groupby("celltype", observed=True).r_gyr.median()
    sizes = {("cell", str(k)): float(v) for k, v in r.items()} | {"microbe": 2.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = compare.interaction_strength(sms, sizes=sizes, window=WINDOW, hard_core=sm.hard_core)
    tab.to_csv(OUT / "interaction_strength_short_final_l800.csv", index=False)
    ax = pl.interaction_heatmap(tab)
    ax.set_title("Interaction strength I_rel, 1-2 contact diameters (Latent, genes final, lumen 800 µm; "
                 "mean of 3 seeds)", loc="left", fontsize=12)  # fmt: skip
    ax.figure.savefig(OUT / "interaction_heatmap_final_l800.png", dpi=170, bbox_inches="tight")
    plt.close(ax.figure)
    print("stars:", tab.stars.value_counts().to_dict(), "pairs:", len(tab))
    print("strongest attraction:",
          tab.nlargest(5, "mean")[["mark_a", "mark_b", "mean", "stars"]].to_string(index=False))  # fmt: skip
    print("strongest repulsion:",
          tab.nsmallest(5, "mean")[["mark_a", "mark_b", "mean", "stars"]].to_string(index=False))  # fmt: skip


if __name__ == "__main__":
    main()
