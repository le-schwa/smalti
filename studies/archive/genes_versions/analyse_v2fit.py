"""Gene-input fits ``Genes_v2fit`` (``run_v2fit.py``, sigma = 150 µm): the analysis of
``analyse.py`` with N_nodepth, version 3 and version 4 (sigma = 150 µm) as references.

Models: Region, ``N_nodepth``, ``G_geo``, ``Genes_s150`` (version 3),
``Genes_v4`` and ``Genes_v2fit``; outputs with ``_v2fit`` and the poster
``poster_genes_v2fit.{png,pdf}`` (Region, N_nodepth, G_geo, Genes_v2fit). The
references read their saved simulations.

    caffeinate -i uv run python studies/genes/analyse_v2fit.py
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
import run_v2fit as R2F
import run_v4 as R4

OUT = A.OUT
A.MODELS = ("Region", "N_nodepth", "G_geo", "Genes_s150", "Genes_v4", "Genes_v2fit")
A.COLORS["Genes_v4"] = "#c2185b"
A.NAME["Genes_v4"] = "Latent\n(genes v4,\n150 µm)"
A.COLORS["Genes_v2fit"] = "#6d4c41"
A.NAME["Genes_v2fit"] = "Latent\n(genes,\nno nbh. corr.)"
_load_v3, _sims_v3 = A.load, A.sims_path


def load(model: str, seed: int):
    if model == "Genes_v2fit":
        return R2F.load(150, seed)
    return R4.load(150, seed) if model == "Genes_v4" else _load_v3(model, seed)


def sims_path(model: str) -> Path:
    if model in ("Genes_v4", "Genes_v2fit"):
        return OUT / f"sims_{model}_seed0.npz"
    return _sims_v3(model)


A.load, A.sims_path = load, sims_path


def main() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    per, rho = A.metrics()
    per.to_csv(OUT / "per_fit_v2fit.csv", index=False)
    rho.to_csv(OUT / "spearman_v2fit.csv", index=False)
    summary = per.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"])
    summary.to_csv(OUT / "summary_v2fit.csv")
    print(summary.round(4).to_string())
    print(
        rho.pivot_table(index="model", columns="window", values="rho", sort=False)
        .round(3)
        .to_string()
    )
    cnt, env, curves = A.simulations()
    cnt.to_csv(OUT / "sim_counts_v2fit.csv", index=False)
    env.to_csv(OUT / "envelope_v2fit.csv", index=False)
    print(cnt.round(3).to_string(index=False))
    print(env.to_string(index=False))
    from smalti import pl

    fig = pl.envelope(curves, None, ncols=1)
    fig.set_size_inches(10, 6.5)
    fig.savefig(OUT / "envelope_mesothel_ta_v2fit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    prof = A.profile()
    prof.to_csv(OUT / "lumen_profile_v2fit.csv", index=False)
    print(prof.round(6).to_string(index=False))
    A.poster(per, rho, prof, "Genes_v2fit", name="poster_genes_v2fit")


if __name__ == "__main__":
    main()
