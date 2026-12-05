"""Reference fit: the fitted pattern against a birth-death simulation, and G envelopes.

The final gene-input model with the 800 µm lumen kernel, seed-0 fit
(``run_final_l800.py``). The simulation draws cells and microbes together
(`Smalti.simulate`: 600 sweeps, burn-in 400, random stream seed 0) and has the
intensity of the fit part, so the fit part is the original it is compared with.

1. ``sim_compare_ref.png``: original (fit part, left) and simulation (right),
   cells and microbes, in the style of ``studies/tumour/sections_fig3a.py``
   (cells as discs, microbes as small dots, the colours of that figure, a
   500 µm scale bar, no axes). Simulated cells have no measured size, so both
   sides draw a cell with the median radius of gyration of its type.
2. ``g_envelopes_ref.png``: the nearest-neighbour function G(r) of the fit part
   against 39 simulations (all cores), with the global rank envelope test, for
   the three block pairs and three type pairs.

    caffeinate -i uv run python studies/genes/sim_compare_ref.py
"""

from __future__ import annotations

import importlib.util
import sys
import time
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

OUT = HERE / "out"
N_SIM = 39
PAIRS = [("block:cell", "block:cell"), ("block:cell", "block:microbe"),
         ("block:microbe", "block:microbe"), ("B cells", "B cells"),
         ("Paneth cells", "Duncaniella"), ("Duncaniella", "Duncaniella")]  # fmt: skip


def _module(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


F3 = _module("sections_fig3a", ROOT / "studies" / "tumour" / "sections_fig3a.py")


def draw(ax, pattern, radius: dict, lims) -> None:
    vocab = pattern.vocab
    block = np.array([vocab[k][0] for k in pattern.mark])
    mark = np.array([vocab[k][1] for k in pattern.mark])
    mic = block == "microbe"
    order = np.random.default_rng(0).permutation(int(mic.sum()))
    xy_m, m = pattern.xy[mic][order], mark[mic][order]
    ax.scatter(xy_m[:, 0], xy_m[:, 1], s=0.6, c=[F3.MICROBE_PALETTE[g] for g in m], linewidths=0,
               rasterized=True, zorder=1)  # fmt: skip
    cell = ~mic
    d = 2 * np.array([radius[t] for t in mark[cell]])
    discs = EllipseCollection(d, d, np.zeros(len(d)), units="xy", offsets=pattern.xy[cell],
                              transOffset=ax.transData, edgecolors="none", zorder=2,
                              facecolors=[F3.CELL_PALETTE[t] for t in mark[cell]])  # fmt: skip
    discs.set_rasterized(True)
    ax.add_collection(discs)
    (x0, x1), (y0, y1) = lims
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect("equal")
    ax.axis("off")


def main() -> None:
    from smalti import set_threads

    set_threads()
    sm = RF.load(150, 0)
    fit = sm.split.fit
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim, _ = sm.simulate(rng=np.random.default_rng(0))
    print(f"simulation {time.perf_counter() - t0:.0f} s; points fit {fit.n}, simulated {sim.n}")
    F3.palettes()
    r = (pd.read_parquet(ROOT.parent / "st-analysis" / "results" / "baseline" / "GSM8516368"
                         / "cells.parquet").groupby("celltype", observed=True).r_gyr.median())  # fmt: skip
    radius = {str(k): float(v) for k, v in r.items()}
    xy = np.vstack([fit.xy, sim.xy])
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    pad = 0.02 * (hi - lo).max()
    lims = ((lo[0] - pad, hi[0] + pad), (lo[1] - pad, hi[1] + pad))
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(1, 2, figsize=(26, 12), layout="constrained")
    for ax, p, title in zip(axes, (fit, sim), ("Original (fit part)", "Simulated")):
        draw(ax, p, radius, lims)
        ax.set_title(title, fontsize=20)
    x0, y0 = lims[0][0] + pad, lims[1][1] - pad
    axes[0].plot([x0, x0 + 500], [y0, y0], color="black", lw=4, solid_capstyle="butt")
    axes[0].text(x0 + 250, y0 - 0.012 * (hi - lo).max(), "500 µm", ha="center", va="bottom",
                 fontsize=16)  # fmt: skip
    vocab = fit.vocab
    types = pd.Series([vocab[k] for k in fit.mark]).value_counts().index
    cells = [t[1] for t in types if t[0] == "cell"]
    genera = [t[1] for t in types if t[0] == "microbe" and t[1] != F3.OTHER] + [F3.OTHER]

    def handles(names, palette, rename=None):
        rename = rename or {}
        return [Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=palette[n],
                       markeredgecolor="none", label=rename.get(n, n)) for n in names]  # fmt: skip

    leg1 = fig.legend(handles=handles(cells, F3.CELL_PALETTE), loc="upper left",
                      bbox_to_anchor=(1.0, 0.98), frameon=False, fontsize=12, title="Host cells",
                      title_fontsize=14, alignment="left")  # fmt: skip
    leg2 = fig.legend(handles=handles(genera, F3.MICROBE_PALETTE, {F3.OTHER: "Other genera"}),
                      loc="lower left", bbox_to_anchor=(1.0, 0.02), frameon=False, fontsize=12,
                      title="Microbes", title_fontsize=14, alignment="left")  # fmt: skip
    fig.savefig(OUT / "sim_compare_ref.png", dpi=250, bbox_inches="tight",
                bbox_extra_artists=[leg1, leg2])  # fmt: skip
    plt.close(fig)

    # G envelopes against N_SIM simulations (all cores)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        curves, tests = sm.envelope("G", PAIRS, n_sim=N_SIM, seed=0)
    print(f"{N_SIM} simulations and G: {time.perf_counter() - t0:.0f} s")
    tests.to_csv(OUT / "g_envelopes_ref_tests.csv", index=False)
    curves.to_csv(OUT / "g_envelopes_ref_curves.csv", index=False)
    print(
        tests[["type_a", "type_b", "p", "p_liberal", "p_conservative", "n_sim"]].to_string(
            index=False
        )
    )
    from smalti import pl

    fig = pl.envelope(curves, tests, ncols=3)
    fig.set_size_inches(17, 9.5)
    fig.savefig(OUT / "g_envelopes_ref.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
