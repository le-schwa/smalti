"""Latent field from geometry only: analysis.

Models (all ``R = 90`` µm, seeds 0-2; ``run.py``): Region, ``N_nodepth``
(expression PCs only), ``N_depth`` (expression + depth), ``G_geo`` (geometry
only).

3. Core comparison: val and test PNLL, cell accuracy (mean ± sd over seeds);
   seed-vs-seed Spearman of ``I_rel`` (595 pairs) in the short (1-2) and long
   (2-5 contact diameters) window, cut at R; Spearman of the seed means of
   G_geo against Region and against N_nodepth. The same seed means the same
   split of the data, so agreement between models is slightly optimistic.
4. Simulations: G envelope of Mesothelial x TA cells for G_geo (39
   simulations of the seed-0 fit, all cores); simulated counts per block, the
   microbes split into lumen and tissue, against the fit part; the same from
   the saved simulations of Region, N_nodepth and N_depth.
5. Microbe density in the lumen by distance to the tissue: observed (fit
   points per area) against the trend (sum of the microbes' ``lambda`` over
   the lumen nodes of a band over the band's area) for G_geo, N_nodepth and
   Region (seed 0 each; distance of a point = that of its nearest node). The
   trend leaves out the interaction (for Region, attraction among microbes
   makes up most of the lumen density), so the density of the 39 saved
   simulations (the full model) is given as well.
6. A poster figure: test PNLL and long-window seed stability, and the profile.

    caffeinate -i uv run python studies/geometry/analyse.py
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
SCALES = ROOT / "studies" / "scales"


def _load(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load("geometry_run", HERE / "run.py")
_load("run", SCALES / "run.py")  # the scale study's analyse imports it as ``run``
S = _load("scales_analyse", SCALES / "analyse.py")

OUT = G.OUT
SIMS = {"G_geo": OUT / "sims_G_geo_s0.npz",
        "Region": SCALES / "out" / "d_sims" / "R_R90_ellNone_s0.npz",
        "N_nodepth": ROOT / "studies" / "depth" / "out" / "sims_N_nodepth_s0.npz",
        "N_depth": SCALES / "out" / "d_sims" / "L_R90_ellNone_s0.npz"}  # fmt: skip
BANDS = (0.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, np.inf)
COLORS = {"Region": "#eb6834", "N_nodepth": "#6a9fd4", "N_depth": "#2a78d6", "G_geo": "#1a9e5f"}
NAME = {"Region": "Region", "N_nodepth": "Latent (expression)",
        "N_depth": "Latent (expression + depth)", "G_geo": "Latent (geometry)"}  # fmt: skip


def per_fit_and_strengths() -> tuple[pd.DataFrame, dict]:
    sz = S.sizes()
    rows, strength = [], {}
    for m in G.MODELS:
        for s in G.SEEDS:
            sm = G.load(m, s)
            pn = sm.pnll(["val", "test"])
            acc = sm.mark_accuracy("test").loc[("cell", "all", "model"), "accuracy"]
            rows.append({"model": m, "seed": s, "pnll_val": pn["val"], "pnll_test": pn["test"],
                         "cell_acc": float(acc)})  # fmt: skip
            strength[(m, s)] = S.strengths(sm, sz, G.R_MAX)
        print(f"  {m}: metrics done", flush=True)
    return pd.DataFrame(rows), strength


def spearman(strength: dict) -> pd.DataFrame:
    rows = []
    for w in S.D_WINDOWS:
        for m in G.MODELS:
            r = []
            for i, j in combinations(G.SEEDS, 2):
                a, b = strength[(m, i)][w], strength[(m, j)][w]
                ok = a.notna() & b.notna()
                r.append(stats.spearmanr(a[ok], b[ok]).statistic)
            rows.append({"window": w, "comparison": f"{m}: seed vs seed", "rho": float(np.mean(r))})
        means = {m: pd.concat([strength[(m, s)][w] for s in G.SEEDS], axis=1).mean(axis=1)
                 for m in G.MODELS}  # fmt: skip
        for other in ("Region", "N_nodepth"):
            ok = means["G_geo"].notna() & means[other].notna()
            rows.append({"window": w, "comparison": f"G_geo vs {other} (seed means)",
                         "rho": stats.spearmanr(means["G_geo"][ok], means[other][ok]).statistic})  # fmt: skip
    return pd.DataFrame(rows)


def load_sims(cache: Path, vocab):
    from smalti import PointPattern

    with np.load(cache) as z:
        cuts = np.cumsum(z["sizes"])[:-1]
        return [PointPattern(a, b, vocab)
                for a, b in zip(np.split(z["xy"], cuts), np.split(z["mark"], cuts))]  # fmt: skip


def counts(pattern, sm) -> dict:
    gm = sm.model.intensity
    region = gm.region_index(pattern.xy)
    out = {}
    for i, b in enumerate(pattern.blocks):
        on = pattern.point_block == i
        out[f"n_{b}"] = int(on.sum())
        if b == "microbe":
            for r, name in enumerate(gm.regions):
                out[f"n_microbe_{name}"] = int((on & (region == r)).sum())
    return out


def simulations() -> tuple[pd.DataFrame, pd.DataFrame | None]:
    rows, curves, p = [], {}, None
    for m in G.MODELS:
        sm = G.load(m, 0)
        if m == "G_geo":
            cv, p, sims = S.d_envelope(sm, None, SIMS[m])
            curves[m] = cv
        elif SIMS[m].exists():
            sims = load_sims(SIMS[m], sm.split.fit.vocab)
        else:
            continue
        obs = counts(sm.split.fit, sm)
        sim = pd.DataFrame([counts(q, sm) for q in sims]).mean()
        for k, v in obs.items():
            rows.append({"model": m, "count": k, "observed": v, "simulated": float(sim[k]),
                         "ratio": float(sim[k]) / v, "n_sim": len(sims)})  # fmt: skip
        print(f"  {m}: simulations done", flush=True)
    if curves:
        from smalti import pl

        fig = pl.envelope(curves, None, ncols=1)
        fig.set_size_inches(10, 6)
        fig.suptitle(f"G(r) {S.PAIR[0]} x {S.PAIR[1]}, G_geo: fit part against {S.N_SIM} "
                     "simulations of the seed-0 fit", x=0.01, ha="left")  # fmt: skip
        fig.savefig(OUT / "envelope_mesothel_ta_G_geo.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    env = pd.DataFrame([{"model": "G_geo", "envelope_p": p}]) if p is not None else None
    return pd.DataFrame(rows), env


def profile() -> pd.DataFrame:
    with np.load(G.FILE) as z:
        names = [str(n) for n in z["names"]]
        dist = -z["raw"][:, names.index("d_signed")]  # > 0 in the lumen: distance to tissue
        xy_file = z["xy"]
    rows = []
    for m in ("G_geo", "N_nodepth", "Region"):
        sm = G.load(m, 0)
        if not np.array_equal(sm.quad.xy, xy_file):
            raise ValueError("the covariates are not on the fit's quadrature")
        gm = sm.model.intensity
        lumen_node = gm.region_index(sm.quad.xy) == gm.regions.index("lumen")
        fit = sm.split.fit
        mic = [k for k, (b, _) in enumerate(fit.vocab) if b == "microbe"]
        lam = np.exp(gm.log_lambda(sm.quad.xy)[:, mic]).sum(axis=1)  # -inf -> 0
        on = fit.point_block == fit.blocks.index("microbe")
        on &= gm.region_index(fit.xy) == gm.regions.index("lumen")
        _, node = cKDTree(sm.quad.xy).query(fit.xy[on])
        d_pts = dist[node]
        # the full model (trend and interaction): the saved simulations of the seed-0 fit
        d_sim = []
        for q in load_sims(SIMS[m], fit.vocab):
            keep = q.point_block == q.blocks.index("microbe")
            keep &= gm.region_index(q.xy) == gm.regions.index("lumen")
            d_sim.append(dist[cKDTree(sm.quad.xy).query(q.xy[keep])[1]])
        w = float(sm.quad.weight)
        for lo, hi in pairwise(BANDS):
            band = lumen_node & (dist >= lo) & (dist < hi)
            area = band.sum() * w
            n_obs = int(((d_pts >= lo) & (d_pts < hi)).sum())
            n_sim = float(np.mean([((d >= lo) & (d < hi)).sum() for d in d_sim]))
            rows.append({"model": m, "lo": lo, "hi": hi, "n_nodes": int(band.sum()),
                         "area_um2": area, "observed": n_obs / area if area else np.nan,
                         "trend": float(lam[band].sum() * w / area) if area else np.nan,
                         "simulated": n_sim / area if area else np.nan})  # fmt: skip
    return pd.DataFrame(rows)


def band_label(lo, hi) -> str:
    return f"> {lo:g}" if not np.isfinite(hi) else f"{lo:g}-{hi:g}"


def plot_profile(ax, prof: pd.DataFrame) -> None:
    labels = [band_label(lo, hi) for lo, hi in pairwise(BANDS)]
    x = np.arange(len(labels))
    obs = prof[prof.model == "G_geo"].observed.to_numpy() * 1e4
    ax.plot(x, obs, "k-o", lw=2.5, ms=8, label="observed (fit part)")
    for m in ("Region", "N_nodepth", "G_geo"):
        p = prof[prof.model == m]
        ax.plot(x, p.simulated.to_numpy() * 1e4, "-s", color=COLORS[m], lw=2.5, ms=7,
                label=f"simulated, {NAME[m]}")  # fmt: skip
        ax.plot(x, p.trend.to_numpy() * 1e4, ":", color=COLORS[m], lw=2,
                label="trend only" if m == "G_geo" else None)  # fmt: skip
    ax.set_yscale("log")
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_xlabel("distance to tissue in the lumen (µm)")
    ax.set_ylabel("microbes per 100 x 100 µm")
    ax.set_title("Microbe density in the lumen")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)


def poster(summary: pd.DataFrame, rho: pd.DataFrame, prof: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 16, "axes.titlesize": 17, "axes.labelsize": 16,
                         "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13})  # fmt: skip
    models = ["Region", "N_nodepth", "G_geo"]
    fig = plt.figure(figsize=(19, 7), layout="constrained")
    sub = fig.subfigures(1, 2, width_ratios=[1.1, 1])
    a1, a2 = sub[0].subplots(1, 2)
    x = np.arange(len(models))
    cols = [COLORS[m] for m in models]
    pn = summary.loc[models]
    # points, not bars: the axis does not start at 0
    for xi, m, c in zip(x, models, cols):
        a1.errorbar(xi, pn.loc[m, ("pnll_test", "mean")], pn.loc[m, ("pnll_test", "std")],
                    fmt="o", ms=14, color=c, capsize=6, elinewidth=2)  # fmt: skip
    lo = float(pn[("pnll_test", "mean")].min())
    a1.set_ylim(lo - 0.01, float(pn[("pnll_test", "mean")].max()) + 0.01)
    a1.set_xlim(-0.6, len(models) - 0.4)
    a1.set_title("Test PNLL per point\n(lower is better)")
    long = rho[rho.window == "long"].set_index("comparison").rho
    a2.bar(x, [long[f"{m}: seed vs seed"] for m in models], color=cols)
    a2.set_ylim(0, 1)
    a2.set_title("Seed stability of $\\phi$\n(Spearman, 2-5 contact diameters)")
    for ax in (a1, a2):
        ax.set_xticks(x, ["Region", "Latent\n(expression)", "Latent\n(geometry)"])
        ax.grid(axis="y", alpha=0.3)
    plot_profile(sub[1].subplots(), prof)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"poster_geometry.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts", nargs="+", default=["3", "4", "5", "6"])
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    if "3" in args.parts:
        per, strength = per_fit_and_strengths()
        per.to_csv(OUT / "per_fit.csv", index=False)
        summary = per.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"])
        summary.to_csv(OUT / "summary.csv")
        rho = spearman(strength)
        rho.to_csv(OUT / "spearman.csv", index=False)
        print(summary.round(4).to_string())
        print(rho.round(3).to_string(index=False))
    if "4" in args.parts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cnt, env = simulations()
        cnt.to_csv(OUT / "sim_counts.csv", index=False)
        print(cnt.round(3).to_string(index=False))
        if env is not None:
            env.to_csv(OUT / "envelope_G_geo.csv", index=False)
            print(env.to_string(index=False))
    if "5" in args.parts:
        prof = profile()
        prof.to_csv(OUT / "lumen_profile.csv", index=False)
        print(prof.round(6).to_string(index=False))
        fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
        plot_profile(ax, prof)
        fig.savefig(OUT / "lumen_profile.png", dpi=200)
        plt.close(fig)
    if "6" in args.parts:
        summary = pd.read_csv(OUT / "summary.csv", header=[0, 1], index_col=0)
        poster(summary, pd.read_csv(OUT / "spearman.csv"), pd.read_csv(OUT / "lumen_profile.csv"))


if __name__ == "__main__":
    main()
