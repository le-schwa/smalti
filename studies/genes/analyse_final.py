"""Final gene-input model ``Genes_final`` against the references (sections C to E).

Models (all ``R = 90`` µm, seeds 0-2): Region, ``N_nodepth``, ``G_geo``,
``Genes_s150`` (version 3), ``Genes_v4`` and ``Genes_final`` (``run_final.py``);
the references are not refitted and read their saved simulations.

C. As ``analyse.py``: val and test PNLL, cell accuracy, seed-vs-seed Spearman
   of ``I_rel`` (short 1-2, long 2-5 contact diameters, cut at R),
   correlation length of the cell trend, G envelope of Mesothelial x TA cells
   (39 simulations of the seed-0 fit), simulated counts per block (microbes
   split into lumen and tissue), the lumen profile of the microbes.
D. Agreement of the interactions: Spearman of the seed means of ``I_rel``
   between all pairs of models, in the short and the long window, and in the
   short window separately for cell-cell, cell-microbe and microbe-microbe
   pairs. The same seeds mean the same split of the data, so the agreement is
   slightly optimistic.
E. Poster figures (font >= 14 pt, PNG at 300 dpi and PDF):
   ``poster_genes_final`` (as ``poster_genes_v4``), ``agreement_short_final``
   (heatmap of D, short window) and ``input_maps_final`` (3 gene channels).

    caffeinate -i uv run python studies/genes/analyse_final.py
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyse as A
import run_final as RF
import run_v4 as R4

OUT = A.OUT
MODELS = ("Region", "N_nodepth", "G_geo", "Genes_s150", "Genes_v4", "Genes_final")
LABEL = {"Region": "Region", "N_nodepth": "Latent (expression PCs)", "G_geo": "Latent (geometry)",
         "Genes_s150": "Latent (genes v3)", "Genes_v4": "Latent (genes v4)",
         "Genes_final": "Latent (genes, final)"}  # fmt: skip
MAP_GENES = ("REG3B", "LYPD8", "FABP2")
A.MODELS = MODELS
A.COLORS |= {"Genes_v4": "#c2185b", "Genes_final": "#5e35b1"}
A.NAME |= {"Genes_v4": "Latent\n(genes v4)", "Genes_final": "Latent\n(genes,\nfinal)"}
_load, _sims = A.load, A.sims_path


def load(model: str, seed: int):
    if model == "Genes_final":
        return RF.load(150, seed)
    if model == "Genes_v4":
        return R4.load(150, seed)
    return _load(model, seed)


def sims_path(model: str) -> Path:
    if model in ("Genes_v4", "Genes_final"):
        return OUT / f"sims_{model}_seed0.npz"
    return _sims(model)


A.load, A.sims_path = load, sims_path


def metrics() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sz = A.S.sizes()
    rows, strength = [], {}
    for m in MODELS:
        for s in A.SEEDS:
            sm = load(m, s)
            pn = sm.pnll(["val", "test"])
            acc = sm.mark_accuracy("test").loc[("cell", "all", "model"), "accuracy"]
            cur, _ = A.S.trend_correlogram(sm)
            rows.append({"model": m, "seed": s, "pnll_val": pn["val"], "pnll_test": pn["test"],
                         "cell_acc": float(acc), "length_cell_um": A.S.length(cur["cell"])})  # fmt: skip
            strength[(m, s)] = A.S.strengths(sm, sz, A.G.R_MAX)
        print(f"  {m}: metrics done", flush=True)
    rho = []
    for w in A.S.D_WINDOWS:
        for m in MODELS:
            r = []
            for i, j in combinations(A.SEEDS, 2):
                a, b = strength[(m, i)][w], strength[(m, j)][w]
                ok = a.notna() & b.notna()
                r.append(stats.spearmanr(a[ok], b[ok]).statistic)
            rho.append({"model": m, "window": w, "rho": float(np.mean(r))})
    return pd.DataFrame(rows), pd.DataFrame(rho), strength


def agreement(strength: dict) -> dict[str, pd.DataFrame]:
    """Spearman matrices of the seed means between the models."""
    first = strength[(MODELS[0], 0)]
    kind = np.array(["-".join(sorted((a[0], b[0]))) for a, b in zip(first.type_a, first.type_b)])
    out = {}
    for w in A.S.D_WINDOWS:
        means = {m: pd.concat([strength[(m, s)][w] for s in A.SEEDS], axis=1).mean(axis=1)
                 for m in MODELS}  # fmt: skip
        subsets = {"all": np.ones(len(kind), bool)}
        if w == "short":
            subsets |= {k: kind == k for k in ("cell-cell", "cell-microbe", "microbe-microbe")}
        for name, sel in subsets.items():
            mat = pd.DataFrame(np.eye(len(MODELS)), index=MODELS, columns=MODELS)
            for a, b in combinations(MODELS, 2):
                ok = sel & means[a].notna().to_numpy() & means[b].notna().to_numpy()
                mat.loc[a, b] = mat.loc[b, a] = stats.spearmanr(
                    means[a][ok], means[b][ok]
                ).statistic
            mat.attrs["n_pairs"] = int(sel.sum())
            out[f"{w}_{name}"] = mat
    return out


def heatmap(mat: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 15})
    fig, ax = plt.subplots(figsize=(10, 8.5), layout="constrained")
    im = ax.imshow(mat.to_numpy(), vmin=0, vmax=1, cmap="viridis")
    labels = [LABEL[m] for m in mat.index]
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right", fontsize=14)
    ax.set_yticks(range(len(labels)), labels, fontsize=14)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = mat.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=14,
                    color="white" if v < 0.6 else "black")  # fmt: skip
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman of seed means")
    ax.set_title(f"Agreement of short-range interactions\n(1-2 contact diameters, "
                 f"{mat.attrs['n_pairs']} type pairs)")  # fmt: skip
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"agreement_short_final.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def input_maps() -> None:
    with np.load(OUT / "covariates_genes_final.npz") as z:
        values, xy, names = z["values"], z["xy"], [str(n) for n in z["names"]]
    plt.rcParams.update({"font.size": 16})
    fig, axes = plt.subplots(1, 3, figsize=(20, 7), layout="constrained")
    for ax, g in zip(axes, MAP_GENES):
        v = values[:, names.index(f"g:{g}")]
        lim = np.quantile(np.abs(v), 0.99)
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=v, s=0.5, marker="s", cmap="RdBu_r", vmin=-lim,
                        vmax=lim, rasterized=True)  # fmt: skip
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{g} (type-corrected)")
        fig.colorbar(sc, ax=ax, shrink=0.75, label="standardised per region")
    fig.suptitle("Encoder input: type-corrected expression, kernel means (tissue 150 µm, "
                 "lumen 300 µm)", fontsize=17)  # fmt: skip
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"input_maps_final.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    per, rho, strength = metrics()
    per.to_csv(OUT / "per_fit_final.csv", index=False)
    rho.to_csv(OUT / "spearman_final.csv", index=False)
    summary = per.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"])
    summary.to_csv(OUT / "summary_final.csv")
    print(summary.round(4).to_string())
    print(
        rho.pivot_table(index="model", columns="window", values="rho", sort=False)
        .round(3)
        .to_string()
    )
    mats = agreement(strength)
    for k, mat in mats.items():
        mat.to_csv(OUT / f"agreement_{k}_final.csv")
        print(f"{k} ({mat.attrs['n_pairs']} pairs)\n{mat.round(2).to_string()}")
    heatmap(mats["short_all"])
    input_maps()
    cnt, env, curves = A.simulations()
    cnt.to_csv(OUT / "sim_counts_final.csv", index=False)
    env.to_csv(OUT / "envelope_final.csv", index=False)
    print(
        cnt.pivot_table(index="model", columns="count", values="ratio", sort=False)
        .round(3)
        .to_string()
    )
    print(env.to_string(index=False))
    from smalti import pl

    fig = pl.envelope(curves, None, ncols=1)
    fig.set_size_inches(10, 6.5)
    fig.savefig(OUT / "envelope_mesothel_ta_final.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    prof = A.profile()
    prof.to_csv(OUT / "lumen_profile_final.csv", index=False)
    print((prof.pivot_table(index="lo", columns="model", values="simulated", sort=False) * 1e4).round(1)
          .assign(observed=prof[prof.model == "Region"].set_index("lo").observed * 1e4).round(1)
          .to_string())  # fmt: skip
    A.poster(per, rho, prof, "Genes_final", name="poster_genes_final")


if __name__ == "__main__":
    main()
