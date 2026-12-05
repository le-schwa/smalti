"""Host-host interaction curves of the final gene-input model with the 800 µm lumen kernel,
with the integration windows of ``I_rel``.

Six cell-cell pairs, one panel each: phi(r) (before saturation) of the three
seeds of ``Genes_final`` and, dashed, of Region (R = 90 µm, seed 0) for
comparison. Below the hard-core radius of the cells (8.4 µm) no pair is
observed and phi is not identified (shaded). Output
``out/host_curves_final_l800.png``. Shaded per pair: the short window of
``I_rel``, 1-2 contact diameters ``s = rho_a + rho_b`` (median radius of
gyration per type, st-analysis baseline), and the long window, 2-5 contact
diameters cut at R = 90 µm.

    uv run python studies/genes/curves_final_l800.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_final_l800 as RF

OUT = HERE / "out"
PAIRS = (("Mesothelial cells", "TA cells"), ("B cells", "B cells"),
         ("Paneth cells", "Paneth cells"), ("Goblet cells", "TA cells"),
         ("Macrophages", "B cells"), ("Mature Enterocytes 2", "Mature Enterocytes 2"))  # fmt: skip
HARD_CORE_UM = 8.4
SIZES: dict = {}
SEED_COLORS = ("#5e35b1", "#8e6fd1", "#b9a5e6")


def curves(sm, r: np.ndarray) -> tuple[np.ndarray, list]:
    with torch.no_grad():
        phi = np.asarray(sm.model.interaction.profile(r))
    return phi, list(sm.split.fit.vocab)


def main() -> None:
    sys.path.insert(0, str(HERE.parents[0] / "geometry"))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "geometry_run", HERE.parents[0] / "geometry" / "run.py"
    )
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    import pandas as pd

    global SIZES
    cells = (
        HERE.parents[2] / "st-analysis" / "results" / "baseline" / "GSM8516368" / "cells.parquet"
    )
    SIZES = {
        str(k): float(v)
        for k, v in pd.read_parquet(cells).groupby("celltype", observed=True).r_gyr.median().items()
    }
    r = np.linspace(0.0, RF.R_MAX, 361)
    genes = [curves(RF.load(150, s), r) for s in (0, 1, 2)]
    region, vocab_r = curves(G.load("Region", 0), r)
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), layout="constrained", sharex=True)
    for ax, (a, b) in zip(axes.ravel(), PAIRS):
        for k, (phi, vocab) in enumerate(genes):
            i, j = vocab.index(("cell", a)), vocab.index(("cell", b))
            ax.plot(r, phi[:, i, j], color=SEED_COLORS[k], lw=2.2,
                    label=f"Latent (genes, lumen 800 µm), seed {k}")  # fmt: skip
        i, j = vocab_r.index(("cell", a)), vocab_r.index(("cell", b))
        ax.plot(r, region[:, i, j], color="#eb6834", lw=2, ls="--", label="Region, seed 0")
        ax.axhline(0, color="0.4", lw=0.8)
        ax.axvspan(0, HARD_CORE_UM, color="0.88", zorder=0)
        size = SIZES[a] + SIZES[b]
        ax.axvspan(
            size,
            2 * size,
            color="#ffd54f",
            alpha=0.45,
            zorder=0,
            label="short window (1-2 contact diameters)",
        )
        ax.axvspan(
            2 * size,
            min(5 * size, RF.R_MAX),
            color="#a5d6a7",
            alpha=0.35,
            zorder=0,
            label="long window (2-5, cut at R)",
        )
        ax.text(
            0.98,
            0.04,
            f"contact diameter s = {size:.1f} µm",
            transform=ax.transAxes,
            ha="right",
            fontsize=12,
        )
        ax.set_title(f"{a} x {b}", loc="left")
        ax.set_xlim(0, RF.R_MAX)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("distance r (µm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("phi(r)")
    axes[0, 0].legend(frameon=False, fontsize=12)
    fig.suptitle("Host-host interaction curves, lumen kernel 800 µm (before saturation; grey: "
                 "below the hard core 8.4 µm; yellow / green: integration windows of I_rel)",
                 fontsize=15)  # fmt: skip
    fig.savefig(OUT / "host_curves_final_l800.png", dpi=170)
    plt.close(fig)
    relative(r, genes, region, vocab_r)


def integral(x: np.ndarray, y: np.ndarray, lo: float, hi: float) -> float:
    """``int_lo^hi y dx`` on a fine grid (linear interpolation of ``y``)."""
    g = np.linspace(lo, hi, 400)
    return float(np.trapezoid(np.interp(g, x, y), g))


def relative(r, genes, region, vocab_r) -> None:
    """The integrand of I_rel: phi(x s) against x = r / s, with the two windows filled."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), layout="constrained", sharex=True)
    for ax, (a, b) in zip(axes.ravel(), PAIRS):
        size = SIZES[a] + SIZES[b]
        x = r / size
        x_max = min(5.0, RF.R_MAX / size)
        seeds = []
        for k, (phi, vocab) in enumerate(genes):
            i, j = vocab.index(("cell", a)), vocab.index(("cell", b))
            seeds.append(phi[:, i, j])
            ax.plot(x, phi[:, i, j], color=SEED_COLORS[k], lw=1.4, alpha=0.8,
                    label=f"Latent (genes, lumen 800 µm), seed {k}")  # fmt: skip
        mean = np.mean(seeds, axis=0)
        i, j = vocab_r.index(("cell", a)), vocab_r.index(("cell", b))
        reg = region[:, i, j]
        ax.plot(x, reg, color="#eb6834", lw=2, ls="--", label="Region, seed 0")
        for lo, hi in ((1.0, 2.0), (2.0, x_max)):
            on = (x >= lo) & (x <= hi)
            ax.fill_between(x[on], 0, mean[on], where=mean[on] >= 0, color="#c62828", alpha=0.35,
                            lw=0)  # fmt: skip
            ax.fill_between(x[on], 0, mean[on], where=mean[on] < 0, color="#1565c0", alpha=0.35,
                            lw=0)  # fmt: skip
        ax.axvspan(0, HARD_CORE_UM / size, color="0.88", zorder=0)
        for v in (1.0, 2.0):
            ax.axvline(v, color="0.3", lw=1, ls=":")
        ax.axvline(x_max, color="0.3", lw=1, ls=":")
        ax.axhline(0, color="0.4", lw=0.8)
        short_g = [integral(x, y, 1.0, 2.0) for y in seeds]
        long_g = [integral(x, y, 2.0, x_max) for y in seeds]
        ax.text(0.98, 0.96,
                f"I_rel short (1-2): {np.mean(short_g):+.2f} (seeds {', '.join(f'{v:+.2f}' for v in short_g)})\n"
                f"I_rel long (2-{x_max:.1f}): {np.mean(long_g):+.2f} (seeds {', '.join(f'{v:+.2f}' for v in long_g)})\n"
                f"Region: short {integral(x, reg, 1.0, 2.0):+.2f}, long {integral(x, reg, 2.0, x_max):+.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=11,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.8"})  # fmt: skip
        ax.set_title(f"{a} x {b} (s = {size:.1f} µm)", loc="left")
        ax.set_xlim(0, 5.0)
        ax.set_ylim(-3, 3.5)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("x = r / s (contact diameters)")
    for ax in axes[:, 0]:
        ax.set_ylabel("phi(x s)")
    axes[1, 0].legend(frameon=False, fontsize=11, loc="lower right")
    fig.suptitle("What I_rel integrates: phi against contact diameters; filled: the seed mean "
                 "over the windows 1-2 and 2-5 (cut at R), red > 0, blue < 0; y cut at -3",
                 fontsize=15)  # fmt: skip
    fig.savefig(OUT / "host_curves_relative_final_l800.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
