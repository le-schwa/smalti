"""A6 (fig:covariate_ablation, ``poster_genes_final.png``) and the main row of tab:encoders.

Three models: Region and the latent trend on expression PCs (``N_nodepth``),
read from the saved tables of ``studies/genes/out/`` (``per_fit_final.csv``,
``spearman_final.csv``, ``lumen_profile_final.csv``), and the tanh main model
(genes, lumen kernel 800 µm), computed here with the functions of
``studies/archive/genes_versions/analyse.py`` on seeds 0-2: val/test PNLL,
cell accuracy, seed-to-seed Spearman of I_rel (1-2 and 2-5 contact diameters,
cut at R), the G envelope p of Mesothelial x TA cells and the lumen profile
(39 simulations of the seed-0 fit, shared with ``a4_simulation.py``).

    caffeinate -i uv run python studies/paper_regen/a6_encoders.py
"""

from __future__ import annotations

import sys
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats

import common as C

from itertools import pairwise  # noqa: E402

from scipy.spatial import cKDTree  # noqa: E402

GA = C.geometry()

MAIN = "Genes_l800_tanh"
MODELS = ("Region", "N_nodepth", MAIN)
COLORS = {"Region": "#eb6834", "N_nodepth": "#6a9fd4", MAIN: "#5e35b1"}
NAME = {"Region": "Region", "N_nodepth": "Latent\n(expression\nPCs)",
        MAIN: "Latent\n(genes,\nmain)"}  # fmt: skip
SEEDS = (0, 1, 2)
GOUT = C.GENES / "out"


def main_metrics():
    S, G = GA.S, GA.G
    sz = S.sizes()
    rows, strength = [], {}
    for s in SEEDS:
        sm = C.ref_fits(seeds=(s,))[0]
        pn = sm.pnll(["val", "test"])
        acc = sm.mark_accuracy("test").loc[("cell", "all", "model"), "accuracy"]
        rows.append({"model": MAIN, "seed": s, "pnll_val": pn["val"], "pnll_test": pn["test"],
                     "cell_acc": float(acc)})  # fmt: skip
        strength[s] = S.strengths(sm, sz, G.R_MAX)
    rho = []
    for w in S.D_WINDOWS:
        r = []
        for i, j in combinations(SEEDS, 2):
            a, b = strength[i][w], strength[j][w]
            ok = a.notna() & b.notna()
            r.append(stats.spearmanr(a[ok], b[ok]).statistic)
        rho.append({"model": MAIN, "window": w, "rho": float(np.mean(r))})
    return pd.DataFrame(rows), pd.DataFrame(rho)


def lumen_microbes(q, gm, tree, dist) -> np.ndarray:
    """Distance to the tissue (of the nearest node) of every lumen microbe of a pattern."""
    keep = q.point_block == q.blocks.index("microbe")
    keep &= gm.region_index(q.xy) == gm.regions.index("lumen")
    return dist[tree.query(q.xy[keep])[1]]


def profile(sm, sims) -> pd.DataFrame:
    """As ``profile()`` of ``studies/archive/genes_versions/analyse.py``."""
    with np.load(GA.G.FILE) as z:
        names = [str(n) for n in z["names"]]
        dist = -z["raw"][:, names.index("d_signed")]
    gm = sm.model.intensity
    lumen_node = gm.region_index(sm.quad.xy) == gm.regions.index("lumen")
    tree = cKDTree(sm.quad.xy)
    d_obs = lumen_microbes(sm.split.fit, gm, tree, dist)
    d_sim = [lumen_microbes(q, gm, tree, dist) for q in sims]
    w = float(sm.quad.weight)
    rows = []
    for lo, hi in pairwise(GA.BANDS):
        band = lumen_node & (dist >= lo) & (dist < hi)
        area = band.sum() * w
        rows.append({"model": MAIN, "lo": lo, "hi": hi, "x_um": float(dist[band].mean()),
                     "observed": ((d_obs >= lo) & (d_obs < hi)).sum() / area,
                     "simulated": np.mean([((d >= lo) & (d < hi)).sum() for d in d_sim]) / area})  # fmt: skip
    return pd.DataFrame(rows)


def main_sims():
    sm = C.ref_fits(seeds=(0,))[0]
    sims = C.ref_sims(sm)
    curves, tests = sm.envelope("G", [GA.S.PAIR], simulated=sims)
    p_env = float(tests.p.iloc[0])
    prof = profile(sm, sims)
    obs = GA.counts(sm.split.fit, sm)
    sim = pd.DataFrame([GA.counts(q, sm) for q in sims]).mean()
    cnt = pd.DataFrame([{"count": k, "observed": v, "simulated": float(sim[k])} for k, v in obs.items()])
    return p_env, prof, cnt


def figure(per, rho, prof):
    plt.rcParams.update({"font.size": 16, "axes.titlesize": 17, "axes.labelsize": 16,
                         "xtick.labelsize": 13, "ytick.labelsize": 14, "legend.fontsize": 13})  # fmt: skip
    models = list(MODELS)
    cols = [COLORS[m] for m in models]
    x = np.arange(len(models))
    fig = plt.figure(figsize=(22, 7.5), layout="constrained")
    sub = fig.subfigures(1, 2, width_ratios=[1.3, 1])
    a1, a2 = sub[0].subplots(1, 2, width_ratios=[1, 1.3])
    g = per.groupby("model").pnll_test.agg(["mean", "std"]).loc[models]
    for xi, m, c in zip(x, models, cols):
        a1.errorbar(xi, g.loc[m, "mean"], g.loc[m, "std"], fmt="o", ms=14, color=c, capsize=6,
                    elinewidth=2)  # fmt: skip
    a1.set_xlim(-0.6, len(models) - 0.4)
    a1.set_ylabel("test pseudo-NLL (nats/point)")
    r = rho.pivot_table(index="model", columns="window", values="rho").loc[models]
    a2.bar(x - 0.2, r["short"], 0.4, color=cols, alpha=0.5)
    a2.bar(x + 0.2, r["long"], 0.4, color=cols)
    handles = [Patch(color="0.45", alpha=0.5, label="1-2 contact diameters"),
               Patch(color="0.45", label="2-5 contact diameters")]  # fmt: skip
    a2.set_ylim(0, 1)
    a2.set_ylabel("seed-to-seed Spearman of $I_{\\mathrm{rel}}$")
    a2.legend(handles=handles, frameon=False, loc="upper right")
    for ax in (a1, a2):
        ax.set_xticks(x, [NAME[m] for m in models], fontsize=14)
        ax.grid(axis="y", alpha=0.3)
    ax = sub[1].subplots()
    obs = prof[prof.model == MAIN]
    ax.plot(obs.x_um, obs.observed * 1e4, "k-o", lw=2.5, ms=8, label="observed (fit part)")
    for m in models:
        p = prof[prof.model == m]
        ax.plot(p.x_um, p.simulated * 1e4, "-s", color=COLORS[m], lw=2.2, ms=7,
                label=f"simulated, {NAME[m].replace(chr(10), ' ')}")  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("distance to tissue in the lumen (µm, band mean)")
    ax.set_ylabel("microbial reads per 100 × 100 µm")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, fontsize=14)
    return fig


def main() -> None:
    C.quiet()
    per_old = pd.read_csv(GOUT / "per_fit_final.csv")
    rho_old = pd.read_csv(GOUT / "spearman_final.csv")
    prof_old = pd.read_csv(GOUT / "lumen_profile_final.csv")
    per_new, rho_new = main_metrics()
    p_env, prof_new, cnt = main_sims()
    prof_new["model"] = MAIN
    keep = ["Region", "N_nodepth"]
    per = pd.concat([per_old[per_old.model.isin(keep)], per_new], ignore_index=True)
    rho = pd.concat([rho_old[rho_old.model.isin(keep)], rho_new], ignore_index=True)
    prof = pd.concat([prof_old[prof_old.model.isin(keep)], prof_new], ignore_index=True)
    per.to_csv(C.OUT / "encoders_per_fit.csv", index=False)
    rho.to_csv(C.OUT / "encoders_spearman.csv", index=False)
    prof.to_csv(C.OUT / "encoders_lumen_profile.csv", index=False)
    cnt.to_csv(C.OUT / "encoders_sim_counts_main.csv", index=False)
    summ = per.drop(columns=[c for c in ("seed", "length_cell_um") if c in per]).groupby(
        "model", sort=False).agg(["mean", "std"])  # fmt: skip
    print(summ.round(4).to_string())
    print(rho.pivot_table(index="model", columns="window", values="rho", sort=False).round(3))
    print(f"main model: envelope p (Mesothelial x TA, 39 sims of seed 0) = {p_env:.3f}")
    print(cnt.to_string(index=False))
    pd.DataFrame([{"envelope_p_mesothelial_ta": p_env}]).to_csv(C.OUT / "encoders_envelope_main.csv",
                                                                index=False)  # fmt: skip
    fig = figure(per, rho, prof)
    print(C.save(fig, "poster_genes_final.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
