"""Reference section, final gene-input model with the 800 µm lumen kernel (seed 0):
the section clustered by the latent field (8 k-means clusters on its UMAP), and
the fitted trend lambda_c of Mesothelial cells, TA cells, Duncaniella and
Barnesiella. Output ``out/ref_clusters_four_trends_final_l800.png``.

    uv run python studies/genes/plots_ref_four.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_final_l800 as RF

OUT = HERE / "out"
K = 8
TYPES = ("cell:Mesothelial cells", "cell:TA cells", "microbe:Duncaniella", "microbe:Barnesiella")


def main() -> None:
    from smalti import pl, tl

    sm = RF.load(150, 0)
    f = sm.fields()
    emb = tl.latent_umap(f, seed=0)
    labels, _ = tl.latent_clusters(f, k=K, embedding=emb)
    plt.rcParams.update({"font.size": 14})
    fig = plt.figure(figsize=(22, 12), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1])
    ax = fig.add_subplot(grid[:, 0])
    pl.clusters_on_section(f, labels, domain=sm.domain, ax=ax)
    ax.set_title(f"Section clustered by the latent field ({K} k-means clusters on its UMAP)",
                 loc="left")  # fmt: skip
    for k, t in enumerate(TYPES):
        ax = fig.add_subplot(grid[k // 2, 1 + k % 2])
        pl.field(f, f"log_lambda:{t}", domain=sm.domain, ax=ax)
        ax.set_title(f"log10 lambda: {t.split(':', 1)[1]}", loc="left")
    fig.suptitle("Reference GSM8516368, Latent (genes, final, lumen 800 µm), seed 0", fontsize=16)
    fig.savefig(OUT / "ref_clusters_four_trends_final_l800.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
