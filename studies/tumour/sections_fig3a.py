"""The reference section and the tumour section E514 in the style of Ntekas et al., Fig. 3a.

All points of the full exports (``data/ntekas/<gsm>_points_full.parquet``: no
thinning of the microbes, no support filter, one point per bin and genus), with
one change only: cells whose centre lies in the lumen of the section's domain
are left out. Cells are drawn as discs of their radius of gyration (st-analysis
baseline ``cells.parquet``, matched by position) coloured by type, on top of the
microbe points (small dots coloured by genus, each section with its own 12 most
frequent genera and ``other``). White background, no axes, a 500 µm scale bar,
the cell types and genera as two legends; no zoom-ins. The tumour section is
drawn with y up (mirrored), so that it has the orientation of Fig. 4a.

Output ``out/sections_fig3a_<gsm>.png`` (and ``.pdf``) per section.

    uv run python studies/tumour/sections_fig3a.py [--out FOLDER]
"""

from __future__ import annotations

import json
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
OUT = HERE / "out"
DATA = ROOT / "data" / "ntekas"
BASELINE = ROOT.parent / "st-analysis" / "results" / "baseline"
SECTIONS = {"GSM8516368": ("GSM8516368", "reference GSM8516368"),
            "GSM9456848": ("GSM9456848_E514", "tumour E514")}  # fmt: skip
FLIP_Y = {"GSM9456848"}  # drawn with y up, the orientation of Ntekas et al., Fig. 4a
CELL_COLORS = ["#7b2d8b", "#f28e2b", "#c9506b", "#d62728", "#9acd32", "#5fc6b4", "#d9d9d9",
               "#e6d22e", "#b0b5e4", "#1f3f99", "#4caf50", "#a5a52a", "#d8b08c", "#5a7d5a",
               "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f", "#ff9896", "#393b79"]  # fmt: skip
MICROBE_COLORS = ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#f7b6d2", "#c5b0d5", "#8c6d31",
                  "#bcbd22", "#9467bd", "#dbdb8d", "#c7c7c7", "#e377c2", "#2ca02c"]  # fmt: skip
OTHER = "andere"


def domain(gsm: str):
    from smalti import Domain

    with np.load(DATA / f"{gsm}_domain.npz") as z:
        return Domain.from_labels(z["labels"], px_um=float(z["px_um"]), origin=tuple(z["origin"]),
                                  names={int(k): v for k, v in json.loads(str(z["names"])).items()},
                                  name=gsm)  # fmt: skip


def plot(gsm: str) -> None:
    base, _ = SECTIONS[gsm]
    pts = pd.read_parquet(DATA / f"{gsm}_points_full.parquet")
    dom = domain(gsm)
    code = {v: k for k, v in dom.names.items()}
    cells = pts[pts.block == "cell"].copy()
    lab = dom.label_at(cells[["x_um", "y_um"]].to_numpy())
    n_all = len(cells)
    cells = cells[lab != code["lumen"]]
    gyr = pd.read_parquet(BASELINE / base / "cells.parquet")[["x_um", "y_um", "r_gyr"]]
    cells = cells.merge(gyr, on=["x_um", "y_um"], how="left")
    cells["r_gyr"] = cells.r_gyr.fillna(cells.r_gyr.median())
    mic = pts[pts.block == "microbe"]
    print(f"{gsm}: {len(cells)} of {n_all} cells (lumen cells left out), {len(mic)} microbe points")

    # one colour per type and genus across both sections (legend in order of frequency)
    cell_col = {t: CELL_PALETTE[t] for t in cells.mark.value_counts().index}
    genera = [g for g in mic.mark.value_counts().index if g != OTHER] + [OTHER]
    mic_col = {g: MICROBE_PALETTE[g] for g in genera}

    fig, ax = plt.subplots(figsize=(14, 12))
    order = np.random.default_rng(0).permutation(len(mic))  # no genus systematically on top
    m = mic.iloc[order]
    ax.scatter(m.x_um, m.y_um, s=0.15, c=m.mark.map(mic_col), linewidths=0, rasterized=True,
               zorder=1)  # fmt: skip
    d = 2 * cells.r_gyr.to_numpy()
    discs = EllipseCollection(d, d, np.zeros(len(cells)), units="xy",
                              offsets=cells[["x_um", "y_um"]].to_numpy(), transOffset=ax.transData,
                              facecolors=cells.mark.map(cell_col).to_numpy(), edgecolors="none",
                              zorder=2)  # fmt: skip
    discs.set_rasterized(True)
    ax.add_collection(discs)
    xy = pts[["x_um", "y_um"]].to_numpy()
    inside = dom.label_at(xy) > 0
    lo, hi = xy[inside].min(axis=0), xy[inside].max(axis=0)
    pad = 0.02 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    if gsm in FLIP_Y:
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
    else:
        ax.set_ylim(hi[1] + pad, lo[1] - pad)  # image orientation (y down), as the paper
    ax.set_aspect("equal")
    ax.axis("off")
    up = gsm in FLIP_Y
    x0, y0 = lo[0] + pad, lo[1] if up else hi[1]  # bottom left in both orientations
    ax.plot([x0, x0 + 500], [y0, y0], color="black", lw=4, solid_capstyle="butt")
    dy = 0.012 * (hi - lo).max()
    ax.text(x0 + 250, y0 + dy if up else y0 - dy, "500 µm", ha="center", va="bottom", fontsize=16)

    def handles(cols: dict, rename: dict | None = None):
        rename = rename or {}
        return [Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=c,
                       markeredgecolor="none", label=rename.get(k, k)) for k, c in cols.items()]  # fmt: skip

    leg1 = ax.legend(handles=handles(cell_col), loc="upper left", bbox_to_anchor=(1.0, 1.0),
                     frameon=False, fontsize=12, title="Host cells", title_fontsize=14,
                     alignment="left")  # fmt: skip
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=handles(mic_col, {OTHER: "Other genera"}), loc="lower left",
              bbox_to_anchor=(1.0, 0.0), frameon=False, fontsize=12, title="Microbes",
              title_fontsize=14, alignment="left")  # fmt: skip
    for ext in ("png", "pdf"):
        suffix = "_fig4a" if gsm in FLIP_Y else ""  # keep the earlier, unmirrored file
        fig.savefig(OUT / f"sections_fig3a_{gsm}{suffix}.{ext}", dpi=300, bbox_inches="tight",
                    bbox_extra_artists=[leg1, leg2])  # fmt: skip
    plt.close(fig)


CELL_PALETTE: dict = {}
MICROBE_PALETTE: dict = {}


def palettes() -> None:
    """Colours fixed over both sections: cell types and genera in alphabetical order."""
    types, genera = set(), set()
    for gsm in SECTIONS:
        pts = pd.read_parquet(DATA / f"{gsm}_points_full.parquet", columns=["block", "mark"])
        types |= set(pts.mark[pts.block == "cell"])
        genera |= set(pts.mark[pts.block == "microbe"]) - {OTHER}
    CELL_PALETTE.update(zip(sorted(types), CELL_COLORS + list(plt.get_cmap("tab20b").colors)))
    from matplotlib.colors import to_hex

    extra = [to_hex(c) for c in plt.get_cmap("tab20").colors]
    colors = MICROBE_COLORS + [c for c in extra if c not in MICROBE_COLORS]  # no colour twice
    MICROBE_PALETTE.update(zip(sorted(genera), colors))
    MICROBE_PALETTE[OTHER] = "#8a8a8a"


def main() -> None:
    import argparse

    global OUT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default out/)")
    ap.add_argument("--sections", nargs="+", default=list(SECTIONS))
    args = ap.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    palettes()
    for gsm in args.sections:
        plot(gsm)


if __name__ == "__main__":
    main()
