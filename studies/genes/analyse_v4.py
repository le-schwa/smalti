"""Gene-input fits of version 4 (sigma = 150 µm): the analysis of ``analyse.py``
with ``Genes_v4`` added and version 3 (sigma = 150 µm) as a further reference.

Models: Region, ``N_nodepth``, ``G_geo``, ``Genes_s150`` (version 3) and
``Genes_v4``; outputs with ``_v4`` (``per_fit_v4.csv``, ``summary_v4.csv``,
``spearman_v4.csv``, ``sim_counts_v4.csv``, ``envelope_v4.csv``,
``lumen_profile_v4.csv``, ``envelope_mesothel_ta_v4.png``) and the poster
``poster_genes_v4.{png,pdf}`` (Region, N_nodepth, G_geo, Genes_v4). Version
3 reads its saved simulations.

    caffeinate -i uv run python studies/genes/analyse_v4.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyse as A
import run_v4 as R4

OUT = A.OUT
A.MODELS = ("Region", "N_nodepth", "G_geo", "Genes_s150", "Genes_v4")
A.COLORS["Genes_v4"] = "#c2185b"
A.NAME["Genes_v4"] = "Latent\n(genes v4,\n150 µm)"
_load_v3, _sims_v3 = A.load, A.sims_path


def load(model: str, seed: int):
    return R4.load(150, seed) if model == "Genes_v4" else _load_v3(model, seed)


def sims_path(model: str) -> Path:
    return OUT / "sims_Genes_v4_seed0.npz" if model == "Genes_v4" else _sims_v3(model)


A.load, A.sims_path = load, sims_path


def main() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    per, rho = A.metrics()
    per.to_csv(OUT / "per_fit_v4.csv", index=False)
    rho.to_csv(OUT / "spearman_v4.csv", index=False)
    summary = per.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"])
    summary.to_csv(OUT / "summary_v4.csv")
    print(summary.round(4).to_string())
    print(
        rho.pivot_table(index="model", columns="window", values="rho", sort=False)
        .round(3)
        .to_string()
    )
    cnt, env, curves = A.simulations()
    cnt.to_csv(OUT / "sim_counts_v4.csv", index=False)
    env.to_csv(OUT / "envelope_v4.csv", index=False)
    print(cnt.round(3).to_string(index=False))
    print(env.to_string(index=False))
    from smalti import pl

    fig = pl.envelope(curves, None, ncols=1)
    fig.set_size_inches(10, 6.5)
    fig.savefig(OUT / "envelope_mesothel_ta_v4.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    prof = A.profile()
    prof.to_csv(OUT / "lumen_profile_v4.csv", index=False)
    print(prof.round(6).to_string(index=False))
    A.poster(per, rho, prof, "Genes_v4", name="poster_genes_v4")


if __name__ == "__main__":
    main()
