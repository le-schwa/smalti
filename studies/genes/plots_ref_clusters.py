"""Reference section clustered by the latent field, the map only.

The final gene-input model with the 800 µm lumen kernel (seed 0), 8 k-means
clusters on the UMAP of the latent field (as ``plots_final_l800.py``), drawn on
the section without legend and title, with the x and y axes in µm. Output
``out/ref_clusters_map_final_l800.png`` and ``.pdf``.

    uv run python studies/genes/plots_ref_clusters.py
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


def main() -> None:
    from smalti import pl, tl

    sm = RF.load(150, 0)
    f = sm.fields()
    emb = tl.latent_umap(f, seed=0)
    labels, _ = tl.latent_clusters(f, k=K, embedding=emb)
    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    pl.clusters_on_section(f, labels, domain=sm.domain, ax=ax)
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    for loc in ("left", "center", "right"):
        ax.set_title("", loc=loc)
    ax.set_xlabel("x (µm)", fontsize=14)
    ax.set_ylabel("y (µm)", fontsize=14)
    ax.tick_params(labelsize=12)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"ref_clusters_map_final_l800.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
