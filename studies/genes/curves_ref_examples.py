"""Three example interaction curves of the reference fit, one per block pair.

The final gene-input model with the 800 µm lumen kernel, seeds 0-4
(``run_final_l800.py --seeds 5``). phi against the distance in contact
diameters ``x = r / (rho_a + rho_b)`` (cell radii of the reference section,
microbes 2 µm), 0 to 5; line: mean over the 5 seeds, band: ± 1 sd. Cell x cell and
cell x microbe: pairs close to the median curve of their block; microbe x
microbe: a pair with a narrow band over the seeds that returns to 0 at large
r (most microbe pairs have wide bands or a tail away from 0)
(``curves_ref_blocks.py``), so typical rather than the strongest. The grey area
is below the hard core of the cells (8.4 µm), where phi is not identified.
Output ``out/curves_ref_examples.png`` and ``.pdf``.

    uv run python studies/genes/curves_ref_examples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run_final_l800 as RF

OUT = HERE / "out"
SEEDS = range(5)
PAIRS = ((("cell", "B cells"), ("cell", "Goblet cells")),
         (("cell", "Paneth cells"), ("microbe", "Duncaniella")),
         (("microbe", "Butyricimonas"), ("microbe", "Duncaniella")))  # fmt: skip
COLOR = "#2f5f98"
X_MAX = 5.0
MICROBE_UM = 2.0
HARD_CORE_UM = 8.4


def radius(t: tuple[str, str], cells: pd.Series) -> float:
    return MICROBE_UM if t[0] == "microbe" else float(cells[t[1]])


def main() -> None:
    cells = (pd.read_parquet(ROOT.parent / "st-analysis" / "results" / "baseline" / "GSM8516368"
                             / "cells.parquet").groupby("celltype", observed=True).r_gyr.median())  # fmt: skip
    sms = [RF.load(150, s) for s in SEEDS]
    vocab = list(sms[0].split.fit.vocab)
    x = np.linspace(0.0, X_MAX, 401)
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    for ax, (a, b) in zip(axes, PAIRS):
        size = radius(a, cells) + radius(b, cells)
        r = x * size
        i, j = vocab.index(a), vocab.index(b)
        phis = []
        for sm in sms:
            with torch.no_grad():
                phis.append(np.asarray(sm.model.interaction.profile(r))[:, i, j])
        phis = np.array(phis)
        m, sd = phis.mean(axis=0), phis.std(axis=0)
        if a[0] == "cell" and b[0] == "cell":
            ax.axvspan(0, HARD_CORE_UM / size, color="0.9", zorder=0)
            lo = r >= HARD_CORE_UM  # phi is not identified below the hard core
            m, sd, xs = m[lo], sd[lo], x[lo]
        else:
            xs = x
        ax.fill_between(xs, m - sd, m + sd, color=COLOR, alpha=0.22, lw=0)
        ax.plot(xs, m, color=COLOR, lw=2.4)
        ax.axhline(0, color="0.35", lw=0.9)
        ax.set_title(f"{a[1]} × {b[1]}", fontsize=15)
        ax.set_xlim(0, X_MAX)
        ax.set_xlabel(r"$r\,/\,(\rho_a + \rho_b)$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(r"$\varphi$")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"curves_ref_examples.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
