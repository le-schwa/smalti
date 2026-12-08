"""Host-host interaction curves phi(r) of the final gene-input model.

Six cell-cell pairs, one panel each: phi(r) (before saturation) of the three
seeds of ``Genes_final`` and, dashed, of Region (R = 90 µm, seed 0) for
comparison. Below the hard-core radius of the cells (8.4 µm) no pair is
observed and phi is not identified (shaded). Output
``out/host_curves_final.png``.

    uv run python studies/genes/curves_final.py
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
import run_final as RF

OUT = HERE / "out"
PAIRS = (("Mesothelial cells", "TA cells"), ("B cells", "B cells"),
         ("Paneth cells", "Paneth cells"), ("Goblet cells", "TA cells"),
         ("Macrophages", "B cells"), ("Mature Enterocytes 2", "Mature Enterocytes 2"))  # fmt: skip
HARD_CORE_UM = 8.4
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
    r = np.linspace(0.0, RF.R_MAX, 361)
    genes = [curves(RF.load(150, s), r) for s in (0, 1, 2)]
    region, vocab_r = curves(G.load("Region", 0), r)
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), layout="constrained", sharex=True)
    for ax, (a, b) in zip(axes.ravel(), PAIRS):
        for k, (phi, vocab) in enumerate(genes):
            i, j = vocab.index(("cell", a)), vocab.index(("cell", b))
            ax.plot(r, phi[:, i, j], color=SEED_COLORS[k], lw=2.2,
                    label=f"Latent (genes, final), seed {k}")  # fmt: skip
        i, j = vocab_r.index(("cell", a)), vocab_r.index(("cell", b))
        ax.plot(r, region[:, i, j], color="#eb6834", lw=2, ls="--", label="Region, seed 0")
        ax.axhline(0, color="0.4", lw=0.8)
        ax.axvspan(0, HARD_CORE_UM, color="0.88", zorder=0)
        ax.set_title(f"{a} x {b}", loc="left")
        ax.set_xlim(0, RF.R_MAX)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("distance r (µm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("phi(r)")
    axes[0, 0].legend(frameon=False, fontsize=12)
    fig.suptitle("Host-host interaction curves (before saturation; grey: below the hard core "
                 "8.4 µm, not identified)", fontsize=15)  # fmt: skip
    fig.savefig(OUT / "host_curves_final.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
