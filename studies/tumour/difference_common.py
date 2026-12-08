"""Tumour E514 against the reference with one microbe vocabulary: abundance and interactions.

1. Abundance (no fit): the share of every genus of the vocabulary among the
   bacterial reads in the tissue and lumen masks, per section, and the log2
   ratio of the two sections (a pseudo-share of 1e-6 for genera without reads).
   ``out/abundance_common.png``.
2. Interactions: ``I_rel`` over 1-2 contact diameters of the fits of
   ``run_common.py`` (seeds 0-2 per section, each section with its own cell
   sizes, microbes 2 µm), `smalti.compare.difference` (Welch over the seeds,
   Benjamini-Hochberg) and the heatmap of the deltas. A pair is not compared
   (grey) if one of its two types has fewer than `MIN_FIT` fit points in one of
   the sections: its curve is not identified there. The stars say that a
   difference is larger than the spread between the refits, not that it is
   biological (one section per condition). The microbes were thinned per genus
   (``microbes.py``), with different keep probabilities in the two sections, so
   a difference involving a microbe also contains the difference in thinning.
   ``out/difference_common.csv``, ``out/difference_common_summary.csv``,
   ``out/difference_heatmap_common.png``.

    uv run python studies/tumour/difference_common.py
    uv run python studies/tumour/difference_common.py --sections GSM9247063 GSM9456848 --tag _g511 \
        --seeds 5
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _module(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RC = _module("tumour_run_common", HERE / "run_common.py")
OUT = RC.OUT
BASELINE = ROOT.parent / "st-analysis" / "results" / "baseline"
BASE_NAME = {"GSM8516368": "GSM8516368", "GSM9456848": "GSM9456848_E514",
             "GSM9247063": "GSM9247063_G511"}  # fmt: skip
NAME = {"GSM8516368": "reference", "GSM9456848": "E514", "GSM9247063": "G511"}
LONG = {"GSM8516368": "reference GSM8516368", "GSM9456848": "tumour E514",
        "GSM9247063": "healthy G511"}  # fmt: skip
WINDOW = (1.0, 2.0)
MIN_FIT = 50
REF, TUM = RC.SECTIONS
TAG = ""
SEEDS = RC.SEEDS
#: outputs of the tanh fits (TUMOUR_TANH=1) get their own names
SUFFIX = "_tanh" if RC.TANH else ""


def sizes(gsm: str) -> dict:
    r = (pd.read_parquet(BASELINE / BASE_NAME[gsm] / "cells.parquet")
         .groupby("celltype", observed=True).r_gyr.median())  # fmt: skip
    return {("cell", str(k)): float(v) for k, v in r.items()} | {"microbe": 2.0}


def abundance() -> None:
    tab = pd.read_csv(OUT / f"common_genera{TAG}.csv", index_col=0)
    tab = tab[tab.in_vocabulary]
    s_ref, s_tum = tab[f"share_{REF}"], tab[f"share_{TUM}"]
    lfc = np.log2((s_tum + 1e-6) / (s_ref + 1e-6)).sort_values()
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(1, 2, figsize=(17, 8), layout="constrained",
                             gridspec_kw={"width_ratios": [1.2, 1]})  # fmt: skip
    order = lfc.index
    y = np.arange(len(order))
    axes[0].barh(y - 0.2, s_ref[order] * 100, 0.4, color="#2a78d6", label=LONG[REF])
    axes[0].barh(y + 0.2, s_tum[order] * 100, 0.4, color="#c62828", label=LONG[TUM])
    axes[0].set_xscale("symlog", linthresh=0.01)
    axes[0].set_yticks(y, order)
    axes[0].set_xlabel("share of bacterial reads (%), tissue and lumen")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].set_title("Abundance per section", loc="left")
    axes[1].barh(y, lfc[order], color=np.where(lfc[order] > 0, "#c62828", "#2a78d6"))
    axes[1].axvline(0, color="0.3", lw=1)
    axes[1].set_yticks(y, [])
    axes[1].set_xlabel(f"log2 (share {NAME[TUM]} / share {NAME[REF]})")
    axes[1].set_title(f"{LONG[TUM]} against {LONG[REF]}", loc="left")
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Genera with >= 1 % of the bacterial reads in at least one section", fontsize=15)
    fig.savefig(OUT / f"abundance_common{TAG}.png", dpi=170)
    plt.close(fig)
    print(pd.DataFrame({f"share_{NAME[REF]}_%": s_ref * 100, f"share_{NAME[TUM]}_%": s_tum * 100, "log2_ratio": lfc})
          .loc[order[::-1]].round(3).to_string())  # fmt: skip


def fit_counts(sm) -> dict:
    fit = sm.split.fit
    return pd.Series([fit.vocab[k] for k in fit.mark]).value_counts().to_dict()


def interactions() -> None:
    from smalti import compare, pl

    fits = {g: [RC.load(g, s, TAG) for s in SEEDS] for g in (REF, TUM)}
    tables, counts = {}, {}
    for g, sms in fits.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tables[g] = compare.interaction_strength(sms, sizes=sizes(g), window=WINDOW,
                                                     hard_core=sms[0].hard_core)  # fmt: skip
        counts[g] = fit_counts(sms[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diff = compare.difference(tables[TUM], tables[REF], labels=(NAME[TUM], NAME[REF]))

    def enough(block, mark):
        return all(counts[g].get((block, mark), 0) >= MIN_FIT for g in (REF, TUM))

    ok = np.array([enough(ba, ma) and enough(bb, mb) for ba, ma, bb, mb in
                   zip(diff.block_a, diff.mark_a, diff.block_b, diff.mark_b)])  # fmt: skip
    diff["compared"] = ok
    diff.to_csv(OUT / f"difference_common{TAG}{SUFFIX}.csv", index=False)
    sub = diff[ok].reset_index(drop=True)
    sub.attrs = dict(diff.attrs)
    summ = compare.difference_summary(sub)
    summ.to_csv(OUT / f"difference_common{TAG}{SUFFIX}_summary.csv")
    few = sorted({m for (b, m), n in counts[REF].items() if n < MIN_FIT}
                 | {m for (b, m), n in counts[TUM].items() if n < MIN_FIT})  # fmt: skip
    pd.set_option("display.width", 220)
    print(f"types with < {MIN_FIT} fit points in a section: {few}")
    print(f"pairs compared: {int(ok.sum())} of {len(diff)}")
    print(summ.round(3).to_string())
    cols = ["mark_a", "mark_b", f"mean_{NAME[TUM]}", f"mean_{NAME[REF]}", "delta", "q", "stars"]
    d = diff[ok]
    print("largest increases:\n", d.nlargest(10, "delta")[cols].round(3).to_string(index=False))
    print("largest decreases:\n", d.nsmallest(10, "delta")[cols].round(3).to_string(index=False))
    print("significant (q < 0.05):\n", d[d.q < 0.05][cols].round(3).to_string(index=False))
    # only the compared pairs: a type with too few fit points in a section is left out
    # entirely (no grey rows), as are its pairs
    shown = sub.copy()
    shown.attrs = dict(sub.attrs)
    for c in ("mark_a", "mark_b"):  # display name of the pooled genera
        shown[c] = shown[c].replace({"andere": "other"})
    ax = pl.interaction_heatmap(shown, value="delta")
    style_blocks(ax)
    for loc in ("left", "center", "right"):  # no heading (interaction_heatmap writes one)
        ax.set_title("", loc=loc)
    ax.figure.savefig(OUT / f"difference_heatmap_common{TAG}{SUFFIX}.png", dpi=170, bbox_inches="tight")
    plt.close(ax.figure)


BLOCK_LABEL = {"cell": "Host cells", "microbe": "Microbes"}


def style_blocks(ax) -> None:
    """Thicker block separators, and the blocks named above the columns and left of the rows."""
    for line in ax.lines:  # the separators of `interaction_heatmap` (axhline / axvline)
        line.set_linewidth(2.8)
        line.set_color("black")
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width_px = max(t.get_window_extent(renderer).width for t in ax.get_yticklabels())
    offset_pt = width_px * 72 / fig.dpi + 22
    for text in list(ax.texts):
        name = text.get_text()
        if name in BLOCK_LABEL:  # the block names above the columns
            x, _ = text.get_position()
            text.set_text(BLOCK_LABEL[name])
            text.set_fontsize(15)
            text.set_fontweight("bold")
            text.set_color("black")
            ax.annotate(BLOCK_LABEL[name], xy=(0, x), xycoords=("axes fraction", "data"),
                        xytext=(-offset_pt, 0), textcoords="offset points", rotation=90,
                        ha="center", va="center", fontsize=15, fontweight="bold",
                        annotation_clip=False)  # fmt: skip


def main() -> None:
    import argparse

    global REF, TUM, TAG, SEEDS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sections", nargs=2, default=list(RC.SECTIONS), help="baseline, other")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seeds", type=int, default=len(RC.SEEDS))
    args = ap.parse_args()
    (REF, TUM), TAG, SEEDS = args.sections, args.tag, tuple(range(args.seeds))
    abundance()
    interactions()


if __name__ == "__main__":
    main()
