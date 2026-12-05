"""Gene-input fits (version 3) against Region, N_nodepth and G_geo: analysis.

Models, all ``R = 90`` µm, seeds 0-2: ``Genes_s100`` and ``Genes_s150``
(``run.py``) and the references (not refitted) Region
(``studies/scales/out/fits``), ``N_nodepth`` (``studies/depth``), ``G_geo``
(``studies/geometry``).

Per model: val and test PNLL and cell accuracy (mean ± sd over seeds);
seed-vs-seed Spearman of ``I_rel`` (595 pairs) in the short (1-2) and long
(2-5 contact diameters) window, cut at R; the correlation length of the cell
trend (A1 of the scale study, mean over seeds); the G envelope of
Mesothelial x TA cells (39 simulations of the seed-0 fit, all cores; the
references read their saved simulations); simulated counts per block, the
microbes split into lumen and tissue, against the fit part; the microbe
density in the lumen by distance to the tissue, observed against simulated
(bands as ``studies/geometry``). Then the poster figure for the better sigma
(lower mean test PNLL): test PNLL, seed stability (long and short window),
and the lumen profile on a logarithmic distance axis.

    caffeinate -i uv run python studies/genes/analyse.py
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from itertools import combinations, pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


GR = _load("genes_run", HERE / "run.py")
GA = _load("geometry_analyse", ROOT / "studies" / "geometry" / "analyse.py")  # loads S, G too
S, G = GA.S, GA.G

OUT = HERE / "out"
MODELS = ("Region", "N_nodepth", "G_geo", "Genes_s100", "Genes_s150")
SEEDS = (0, 1, 2)
COLORS = {"Region": "#eb6834", "N_nodepth": "#6a9fd4", "G_geo": "#1a9e5f",
          "Genes_s100": "#8e44ad", "Genes_s150": "#8e44ad"}  # fmt: skip
NAME = {"Region": "Region", "N_nodepth": "Latent\n(expression\nPCs)", "G_geo": "Latent\n(geometry)",
        "Genes_s100": "Latent\n(genes,\n100 µm)", "Genes_s150": "Latent\n(genes,\n150 µm)"}  # fmt: skip


def load(model: str, seed: int):
    if model.startswith("Genes_s"):
        return GR.load(int(model.removeprefix("Genes_s")), seed)
    return G.load(model, seed)


def sims_path(model: str) -> Path:
    if model.startswith("Genes_s"):
        return OUT / f"sims_{model}_seed0.npz"
    return GA.SIMS[model]


def metrics() -> tuple[pd.DataFrame, pd.DataFrame]:
    sz = S.sizes()
    rows, strength = [], {}
    for m in MODELS:
        for s in SEEDS:
            sm = load(m, s)
            pn = sm.pnll(["val", "test"])
            acc = sm.mark_accuracy("test").loc[("cell", "all", "model"), "accuracy"]
            cur, _ = S.trend_correlogram(sm)
            rows.append({"model": m, "seed": s, "pnll_val": pn["val"], "pnll_test": pn["test"],
                         "cell_acc": float(acc), "length_cell_um": S.length(cur["cell"])})  # fmt: skip
            strength[(m, s)] = S.strengths(sm, sz, G.R_MAX)
        print(f"  {m}: metrics done", flush=True)
    rho = []
    for w in S.D_WINDOWS:
        for m in MODELS:
            r = []
            for i, j in combinations(SEEDS, 2):
                a, b = strength[(m, i)][w], strength[(m, j)][w]
                ok = a.notna() & b.notna()
                r.append(stats.spearmanr(a[ok], b[ok]).statistic)
            rho.append({"model": m, "window": w, "rho": float(np.mean(r))})
    return pd.DataFrame(rows), pd.DataFrame(rho)


def simulations() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, env, curves = [], [], {}
    for m in MODELS:
        sm = load(m, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv, p, sims = S.d_envelope(sm, None, sims_path(m))
        curves[m] = cv
        env.append({"model": m, "envelope_p": p, "n_sim": len(sims)})
        obs = GA.counts(sm.split.fit, sm)
        sim = pd.DataFrame([GA.counts(q, sm) for q in sims]).mean()
        for k, v in obs.items():
            rows.append({"model": m, "count": k, "observed": v, "simulated": float(sim[k]),
                         "ratio": float(sim[k]) / v})  # fmt: skip
        print(f"  {m}: simulations done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(env), curves


def lumen_microbes(q, gm, tree, dist) -> np.ndarray:
    """Distance to the tissue (of the nearest node) of every lumen microbe of a pattern."""
    keep = q.point_block == q.blocks.index("microbe")
    keep &= gm.region_index(q.xy) == gm.regions.index("lumen")
    return dist[tree.query(q.xy[keep])[1]]


def profile() -> pd.DataFrame:
    with np.load(G.FILE) as z:
        names = [str(n) for n in z["names"]]
        dist = -z["raw"][:, names.index("d_signed")]
    rows = []
    for m in MODELS:
        sm = load(m, 0)
        gm = sm.model.intensity
        lumen_node = gm.region_index(sm.quad.xy) == gm.regions.index("lumen")
        tree = cKDTree(sm.quad.xy)
        fit = sm.split.fit

        d_obs = lumen_microbes(fit, gm, tree, dist)
        d_sim = [lumen_microbes(q, gm, tree, dist) for q in GA.load_sims(sims_path(m), fit.vocab)]
        w = float(sm.quad.weight)
        for lo, hi in pairwise(GA.BANDS):
            band = lumen_node & (dist >= lo) & (dist < hi)
            area = band.sum() * w
            rows.append({"model": m, "lo": lo, "hi": hi, "x_um": float(dist[band].mean()),
                         "observed": ((d_obs >= lo) & (d_obs < hi)).sum() / area,
                         "simulated": np.mean([((d >= lo) & (d < hi)).sum() for d in d_sim]) / area})  # fmt: skip
    return pd.DataFrame(rows)


def poster(per: pd.DataFrame, rho: pd.DataFrame, prof: pd.DataFrame, best: str,
           name: str = "poster_genes_v3") -> None:  # fmt: skip
    plt.rcParams.update({"font.size": 16, "axes.titlesize": 17, "axes.labelsize": 16,
                         "xtick.labelsize": 13, "ytick.labelsize": 14, "legend.fontsize": 13})  # fmt: skip
    models = ["Region", "N_nodepth", "G_geo", best]
    cols = [COLORS[m] for m in models]
    x = np.arange(len(models))
    fig = plt.figure(figsize=(24, 7.5), layout="constrained")
    sub = fig.subfigures(1, 2, width_ratios=[1.45, 1])
    a1, a2 = sub[0].subplots(1, 2, width_ratios=[1, 1.3])
    g = per.groupby("model").pnll_test.agg(["mean", "std"]).loc[models]
    for xi, m, c in zip(x, models, cols):
        a1.errorbar(xi, g.loc[m, "mean"], g.loc[m, "std"], fmt="o", ms=14, color=c, capsize=6,
                    elinewidth=2)  # fmt: skip
    a1.set_xlim(-0.6, len(models) - 0.4)
    a1.set_title("Test PNLL per point\n(lower is better)")
    r = rho.pivot_table(index="model", columns="window", values="rho").loc[models]
    a2.bar(x - 0.2, r["short"], 0.4, color=cols, alpha=0.5)
    a2.bar(x + 0.2, r["long"], 0.4, color=cols)
    from matplotlib.patches import Patch

    handles = [Patch(color="0.45", alpha=0.5, label="1-2 contact diameters"),
               Patch(color="0.45", label="2-5 contact diameters")]  # fmt: skip
    a2.set_ylim(0, 1)
    a2.set_title("Seed stability of $\\phi$ (Spearman)")
    a2.legend(handles=handles, frameon=False, loc="upper right")
    for ax in (a1, a2):
        ax.set_xticks(x, [NAME[m] for m in models], fontsize=14)
        ax.grid(axis="y", alpha=0.3)
    ax = sub[1].subplots()
    obs = prof[prof.model == models[0]]
    ax.plot(obs.x_um, obs.observed * 1e4, "k-o", lw=2.5, ms=8, label="observed (fit part)")
    for m in models:
        p = prof[prof.model == m]
        ax.plot(p.x_um, p.simulated * 1e4, "-s", color=COLORS[m], lw=2.2, ms=7,
                label=f"simulated, {NAME[m].replace(chr(10), ' ')}")  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("distance to tissue in the lumen (µm, band mean)")
    ax.set_ylabel("microbes per 100 x 100 µm")
    ax.set_title("Microbe density in the lumen")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, fontsize=14)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if "--poster" in sys.argv:  # redraw the poster from the saved tables
        per = pd.read_csv(OUT / "per_fit_v3.csv")
        means = per.groupby("model").pnll_test.mean()
        best = "Genes_s100" if means["Genes_s100"] <= means["Genes_s150"] else "Genes_s150"
        poster(per, pd.read_csv(OUT / "spearman_v3.csv"), pd.read_csv(OUT / "lumen_profile_v3.csv"),
               best)  # fmt: skip
        return
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    per, rho = metrics()
    per.to_csv(OUT / "per_fit_v3.csv", index=False)
    rho.to_csv(OUT / "spearman_v3.csv", index=False)
    summary = per.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"])
    summary.to_csv(OUT / "summary_v3.csv")
    print(summary.round(4).to_string())
    print(
        rho.pivot_table(index="model", columns="window", values="rho", sort=False)
        .round(3)
        .to_string()
    )
    cnt, env, curves = simulations()
    cnt.to_csv(OUT / "sim_counts_v3.csv", index=False)
    env.to_csv(OUT / "envelope_v3.csv", index=False)
    print(cnt.round(3).to_string(index=False))
    print(env.to_string(index=False))
    from smalti import pl

    fig = pl.envelope(curves, None, ncols=1)
    fig.set_size_inches(10, 6.5)
    fig.savefig(OUT / "envelope_mesothel_ta_v3.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    prof = profile()
    prof.to_csv(OUT / "lumen_profile_v3.csv", index=False)
    print(prof.round(6).to_string(index=False))
    means = per.groupby("model").pnll_test.mean()
    best = "Genes_s100" if means["Genes_s100"] <= means["Genes_s150"] else "Genes_s150"
    print("better sigma:", best)
    poster(per, rho, prof, best)


if __name__ == "__main__":
    main()
