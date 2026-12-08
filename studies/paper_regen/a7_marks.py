"""A7 (fig:marks, ``smalti_mark_prediction.png``): type prediction on the test part.

p(c | u, x) proportional to lambda*(u, c | x), renormalised within the block of
the point (`Smalti.mark_accuracy`, ``by="compartment"``), for the Region trend
(``studies/scales`` fits, R = 90 µm, as in tab:encoders) and the tanh main
model, seeds 0-2 (bar: mean, whisker: sd), against the base rate of the fit
part. Fifth panel: cell-vs-read placement inside the tissue
(`Smalti.block_accuracy`): balanced accuracy and the share of tissue-resident
reads recognised as reads.

    uv run python studies/paper_regen/a7_marks.py
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import common as C

GA = C.geometry()

SEEDS = (0, 1, 2)
ROWS = [("cell", "all"), ("cell", "tissue"), ("microbe", "all"), ("microbe", "tissue"),
        ("microbe", "lumen")]  # fmt: skip
METRICS = [("accuracy", "accuracy"), ("balanced_accuracy", "balanced accuracy"),
           ("top_5", "top-5 accuracy"), ("cross_entropy", "cross entropy (nats)")]  # fmt: skip
COLORS = {"Region": "#2a7de1", "main": "#5e35b1", "base rate": "#c8c8c8"}
LABELS = {"Region": "Region trend", "main": "latent trend (genes, main)",
          "base rate": "base rate (fit shares)"}  # fmt: skip


def scores(sm, model: str, seed: int):
    t = sm.mark_accuracy("test", by="compartment").reset_index()
    t["model"] = np.where(t.predictor == "base rate", "base rate", model)
    t["seed"] = seed
    b = sm.block_accuracy("test", by="compartment").reset_index()
    b["model"] = np.where(b.predictor == "base rate", "base rate", model)
    b["seed"] = seed
    return t, b


def main() -> None:
    C.quiet()
    tabs, blocks = [], []
    cached = (C.OUT / "mark_prediction.csv").exists() and (C.OUT / "block_prediction.csv").exists()
    for s in () if cached else SEEDS:
        for model, sm in (("Region", GA.G.load("Region", s)), ("main", C.ref_fits(seeds=(s,))[0])):
            t, b = scores(sm, model, s)
            if model == "Region":  # one base rate (same fit part for both models)
                t, b = t[t.model != "base rate"], b[b.model != "base rate"]
            tabs.append(t)
            blocks.append(b)
    if cached:
        tab = pd.read_csv(C.OUT / "mark_prediction.csv")
        blk = pd.read_csv(C.OUT / "block_prediction.csv")
    else:
        tab = pd.concat(tabs, ignore_index=True)
        blk = pd.concat(blocks, ignore_index=True)
        tab.to_csv(C.OUT / "mark_prediction.csv", index=False)
        blk.to_csv(C.OUT / "block_prediction.csv", index=False)
    tab, blk = tab.drop(columns="predictor"), blk.drop(columns="predictor")
    models = ["Region", "main", "base rate"]
    agg = tab.groupby(["model", "block", "compartment"]).agg(["mean", "std"])
    print(agg[[m for m, _ in METRICS]].round(3).to_string())
    bagg = blk.groupby(["model", "compartment"]).agg(["mean", "std"])
    print(bagg.drop(columns=["seed", "n"], level=0, errors="ignore").round(3).to_string())

    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.8), layout="constrained",
                             width_ratios=[1, 1, 1, 1, 0.55])  # fmt: skip
    x = np.arange(len(ROWS))
    w = 0.27
    for ax, (col, title) in zip(axes, METRICS):
        for k, m in enumerate(models):
            mean = [agg.loc[(m, b, c), (col, "mean")] if (m, b, c) in agg.index else np.nan for b, c in ROWS]
            sd = [agg.loc[(m, b, c), (col, "std")] if (m, b, c) in agg.index else np.nan for b, c in ROWS]
            ax.bar(x + (k - 1) * w, mean, w, yerr=sd, color=COLORS[m], capsize=2,
                   error_kw={"lw": 0.8})  # fmt: skip
        ax.set_xticks(x, [f"{b}\n{c}" for b, c in ROWS], fontsize=11)
        ax.set_title(title, loc="left", fontsize=13)
        ax.grid(axis="y", alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax = axes[4]
    cols = [("balanced_accuracy", "balanced\naccuracy"), ("recall_microbe", "reads\nrecognised")]
    xb = np.arange(len(cols))
    for k, m in enumerate(models):
        key = (m, "tissue")
        mean = [bagg.loc[key, (c, "mean")] if key in bagg.index else np.nan for c, _ in cols]
        sd = [bagg.loc[key, (c, "std")] if key in bagg.index else np.nan for c, _ in cols]
        ax.bar(xb + (k - 1) * w, mean, w, yerr=sd, color=COLORS[m], capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(xb, [n for _, n in cols], fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title("cell vs read, tissue", loc="left", fontsize=13)
    ax.grid(axis="y", alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.legend(handles=[Patch(color=COLORS[m], label=LABELS[m]) for m in models], loc="lower center",
               bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=12)  # fmt: skip
    fig.suptitle("GSM8516368: type prediction p(c | u, x) on the test part (seeds 0-2)", x=0.01,
                 ha="left", fontsize=14)  # fmt: skip
    print(C.save(fig, "smalti_mark_prediction.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
