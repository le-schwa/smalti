"""Reference fit: observed against simulated, host cells and microbes in separate panels.

The same simulation as ``sim_compare_ref.py`` (seed-0 fit of the final
gene-input model with the 800 µm lumen kernel, `Smalti.simulate`, random
stream seed 0) against the fit part. Four panels in one row: host cells
observed and simulated, then microbes observed and simulated; cells as discs
of the median radius of gyration of their type, microbes as dots, the colours
of ``studies/tumour/sections_fig3a.py``, a 500 µm scale bar, no axes; the two
legends below. Output ``out/sim_split_ref.png`` and ``.pdf``.

    uv run python studies/genes/sim_split_ref.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import EllipseCollection
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run_final_l800 as RF
import sim_compare_ref as SC

OUT = HERE / "out"
F3 = SC.F3


def split(pattern):
    vocab = pattern.vocab
    block = np.array([vocab[k][0] for k in pattern.mark])
    mark = np.array([vocab[k][1] for k in pattern.mark])
    return pattern.xy, block, mark


def draw_cells(ax, xy, mark, radius) -> None:
    d = 2 * np.array([radius[t] for t in mark])
    discs = EllipseCollection(d, d, np.zeros(len(d)), units="xy", offsets=xy,
                              transOffset=ax.transData, edgecolors="none",
                              facecolors=[F3.CELL_PALETTE[t] for t in mark])  # fmt: skip
    discs.set_rasterized(True)
    ax.add_collection(discs)


def draw_microbes(ax, xy, mark) -> None:
    order = np.random.default_rng(0).permutation(len(xy))
    ax.scatter(xy[order, 0], xy[order, 1], s=0.8, linewidths=0, rasterized=True,
               c=[F3.MICROBE_PALETTE[g] for g in mark[order]])  # fmt: skip


def main() -> None:
    from smalti import set_threads

    set_threads()
    sm = RF.load(150, 0)
    fit = sm.split.fit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim, _ = sm.simulate(rng=np.random.default_rng(0))
    F3.palettes()
    r = (pd.read_parquet(ROOT.parent / "st-analysis" / "results" / "baseline" / "GSM8516368"
                         / "cells.parquet").groupby("celltype", observed=True).r_gyr.median())  # fmt: skip
    radius = {str(k): float(v) for k, v in r.items()}
    xy_all = np.vstack([fit.xy, sim.xy])
    lo, hi = xy_all.min(axis=0), xy_all.max(axis=0)
    pad = 0.02 * (hi - lo).max()
    plt.rcParams.update({"font.size": 16})
    fig, axes = plt.subplots(1, 4, figsize=(28, 8.5), layout="constrained")
    panels = ((fit, "cell"), (sim, "cell"), (fit, "microbe"), (sim, "microbe"))
    for ax, (p, kind), title in zip(axes, panels, ("observed", "simulated") * 2):
        xy, block, mark = split(p)
        on = block == kind
        if kind == "cell":
            draw_cells(ax, xy[on], mark[on], radius)
        else:
            draw_microbes(ax, xy[on], mark[on])
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(hi[1] + pad, lo[1] - pad)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=22)
    blocks = [fig.text(x, 1.04, name, ha="center", va="bottom", fontsize=24, fontweight="bold")
              for x, name in ((0.25, "Host cells"), (0.75, "Microbes"))]  # fmt: skip
    x0, y0 = lo[0], hi[1] + pad * 0.5
    axes[0].plot([x0, x0 + 500], [y0, y0], color="black", lw=4, solid_capstyle="butt")
    axes[0].text(x0 + 250, y0 - 0.015 * (hi - lo).max(), "500 µm", ha="center", va="bottom",
                 fontsize=16)  # fmt: skip
    vocab = fit.vocab
    types = pd.Series([vocab[k] for k in fit.mark]).value_counts().index
    cells = [t[1] for t in types if t[0] == "cell"]
    genera = [t[1] for t in types if t[0] == "microbe" and t[1] != F3.OTHER] + [F3.OTHER]

    def handles(names, palette, rename=None):
        rename = rename or {}
        return [Line2D([], [], marker="o", ls="", markersize=10, markerfacecolor=palette[n],
                       markeredgecolor="none", label=rename.get(n, n)) for n in names]  # fmt: skip

    leg1 = fig.legend(handles=handles(cells, F3.CELL_PALETTE), loc="upper center",
                      bbox_to_anchor=(0.25, 0.0), ncols=4, frameon=False, fontsize=13)  # fmt: skip
    leg2 = fig.legend(handles=handles(genera, F3.MICROBE_PALETTE, {F3.OTHER: "Other genera"}),
                      loc="upper center", bbox_to_anchor=(0.75, 0.0), ncols=4, frameon=False,
                      fontsize=13)  # fmt: skip
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"sim_split_ref.{ext}", dpi=250, bbox_inches="tight",
                    bbox_extra_artists=[leg1, leg2, *blocks])  # fmt: skip
    plt.close(fig)


if __name__ == "__main__":
    main()
