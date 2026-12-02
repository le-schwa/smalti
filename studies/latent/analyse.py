"""Analysis of the latent-field study (``run.py``): tables in ``out/``, figures in ``out/``.

Per configuration, mean ± sd over the seeds:

1. ``pnll.csv``: PNLL on val and test, the epoch of the val minimum and the rise
   of the val PNLL from that minimum to the last epoch (from the trace; for a
   latent fit over the epochs from the end of the ramp on). ``trace_val.png``.
2. ``marks.csv``: `mark_accuracy` on test (``within="block"``) for cells and
   microbes, with Region and the base rate.
3. ``shares.csv``: fitted against observed type shares per compartment (mean of
   ``p:<block>:<mark>`` over the nodes against the shares in the fit part), as
   L1 distance; ``shares_scatter.png`` for A1 and the best variant.
4. ``blocks.csv``: `block_accuracy` in the tissue.
5. ``strength.csv``: `interaction_strength` (sizes of ``examples/ntekas``,
   window (1, 5)) over the seeds; Spearman of the pair means against A1 and
   Region, and pairs with q < 0.05 in `compare.difference` against A1.
6. ``envelopes_<stat>.csv`` and ``envelopes_<stat>.png``: G and g as in
   ``examples/ntekas/evaluate.py`` for A1, the best variant and Region (seed
   0 each), 39 simulations (cached in ``out/sims_<config>.npz``).

The best variant: smallest mean val PNLL; among those within the seed sd of it,
the one with the best cell accuracy.

    uv run python studies/latent/analyse.py --jobs 6 [--no-envelopes]
"""

from __future__ import annotations

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run import FITS, OUT, RUNS, SEEDS, path
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))
from evaluate import BURN_IN, N_SWEEPS, PAIRS, SECTION

from smalti import Smalti, compare, pl
from smalti.pl import CATEGORICAL, TEXT

READY = 300  # end of the latent ramp: the first selectable epoch
CELLS = ROOT.parent / "st-analysis" / "results" / "baseline" / SECTION / "cells.parquet"
MICROBE_UM = 2.0
WINDOW = (1.0, 5.0)
N_SIM = 39
COLOR = {"R": "#888888"}


def sizes() -> dict:
    """Cell radii (median radius of gyration per type) as in examples/ntekas."""
    r = pd.read_parquet(CELLS).groupby("celltype", observed=True).r_gyr.median()
    return {("cell", str(k)): float(v) for k, v in r.items()} | {"microbe": MICROBE_UM}


def load(config: str, seed: int) -> Smalti:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti.load(path(config, seed))


def mean_sd(df: pd.DataFrame, cols: list[str], by: list[str]) -> pd.DataFrame:
    g = df.groupby(by, sort=False)[cols]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd"))
    return out[[f"{c}_{s}" for c in cols for s in ("mean", "sd")]]


# ----------------------------------------------------------------------
# per fit


def one_fit(config: str, seed: int, sz: dict) -> dict:
    """All per-fit numbers of points 1 to 5."""

    from smalti import set_threads

    set_threads(default=2)  # SMALTI_THREADS, if set
    sm = load(config, seed)
    tr = pd.read_csv(FITS / f"{config}_s{seed}_trace.csv")
    sel = tr[tr.epoch >= (READY if sm.intensity_kind == "latent" else 0)]
    i_min = sel.nll_val.idxmin()
    pn = sm.pnll(["val", "test"])
    pnll = {"config": config, "seed": seed, "pnll_val": pn["val"], "pnll_test": pn["test"],
            "epoch_min": int(sel.epoch[i_min]),
            "rise": float(tr.nll_val.iloc[-1] - sel.nll_val[i_min])}  # fmt: skip
    marks = sm.mark_accuracy("test").reset_index().assign(config=config, seed=seed)
    blocks = sm.block_accuracy("test", by="compartment").reset_index()
    blocks = blocks.assign(config=config, seed=seed)
    # fitted against observed shares per compartment
    f = sm.fields()
    fit = sm.split.fit
    comp = np.array([sm.domain.names.get(int(k), "none") for k in sm.domain.label_at(fit.xy)])
    shares = []
    for b, m in fit.vocab:
        col = f"p:{b}:{m}"
        in_block = fit.point_block == fit.blocks.index(b)
        for c in sorted(set(f.compartment)):
            nodes = (f.compartment == c).to_numpy() & np.isfinite(f[col].to_numpy())
            pts = in_block & (comp == c)
            if not nodes.any() or not pts.any():
                continue
            obs = float((fit.mark[pts] == fit.vocab.index((b, m))).mean())
            shares.append({"config": config, "seed": seed, "block": b, "mark": m,
                           "compartment": c, "fitted": float(f.loc[nodes, col].mean()),
                           "observed": obs})  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        strength = compare.interaction_strength(sm, sizes=sz, window=WINDOW, hard_core=sm.hard_core)
    curves = strength[["block_a", "mark_a", "block_b", "mark_b", "mean"]].assign(
        config=config, seed=seed
    )
    return {"pnll": pd.DataFrame([pnll]), "marks": marks, "blocks": blocks, "shares": pd.DataFrame(shares),
            "strength": curves}  # fmt: skip


def per_fit(configs: list[str], jobs: int) -> dict[str, pd.DataFrame]:
    cache = {k: OUT / f"perfit_{k}.csv" for k in ("pnll", "marks", "blocks", "shares", "strength")}
    have = None
    if all(p.exists() for p in cache.values()):
        have = {k: pd.read_csv(p) for k, p in cache.items()}
        done = set(zip(have["pnll"].config, have["pnll"].seed))
    else:
        done = set()
    todo = [(c, s) for c in configs for s in SEEDS if (c, s) not in done and path(c, s).exists()]
    if todo:
        sz = sizes()
        with ProcessPoolExecutor(max(1, min(jobs, len(todo)))) as ex:
            res = list(ex.map(one_fit, *zip(*todo), [sz] * len(todo)))
        new = {k: pd.concat([r[k] for r in res], ignore_index=True) for k in cache}
        out = {k: new[k] if have is None else pd.concat([have[k], new[k]], ignore_index=True)
               for k in cache}  # fmt: skip
        for k, p in cache.items():
            out[k].to_csv(p, index=False)
        have = out
    return have


# ----------------------------------------------------------------------
# summaries


def best_variant(pnll: pd.DataFrame, marks: pd.DataFrame, among: list[str]) -> str:
    """Smallest mean val PNLL; within its seed sd, the best cell accuracy."""
    p = pnll[pnll.config.isin(among)].groupby("config").pnll_val.agg(["mean", "std"])
    top = p["mean"].idxmin()
    close = p.index[p["mean"] <= p.loc[top, "mean"] + p.loc[top, "std"]]
    cells = marks[(marks.block == "cell") & (marks.compartment == "all")
                  & (marks.predictor == "model")]  # fmt: skip
    acc = cells.groupby("config").accuracy.mean()
    return str(acc.loc[list(close)].idxmax())


def summaries(t: dict, configs: list[str]) -> dict[str, pd.DataFrame]:
    order = {c: i for i, c in enumerate(configs)}
    pn = mean_sd(t["pnll"], ["pnll_val", "pnll_test", "epoch_min", "rise"], ["config"])
    pn = pn.sort_index(key=lambda i: i.map(order))
    m = t["marks"][t["marks"].compartment == "all"]
    model = m[m.predictor == "model"]
    cols = ["accuracy", "balanced_accuracy", "top_3", "cross_entropy", "n_predicted"]
    marks = mean_sd(model, cols, ["block", "config"])
    base = m[(m.predictor == "base rate") & (m.config == configs[0]) & (m.seed == SEEDS[0])]
    base = base.set_index("block")[cols].add_suffix("_mean").assign(config="base rate")
    marks = pd.concat([marks.reset_index(), base.reset_index()], ignore_index=True)
    b = t["blocks"][(t["blocks"].compartment == "tissue") & (t["blocks"].predictor == "model")]
    blocks = mean_sd(b, ["accuracy", "balanced_accuracy", "recall_cell", "recall_microbe",
                         "cross_entropy"], ["config"]).sort_index(key=lambda i: i.map(order))  # fmt: skip
    bb = t["blocks"][(t["blocks"].compartment == "tissue") & (t["blocks"].predictor == "base rate")]
    blocks.loc["base rate", [c + "_mean" for c in ["accuracy", "balanced_accuracy", "recall_cell",
                                                   "recall_microbe", "cross_entropy"]]] = (
        bb.iloc[0][["accuracy", "balanced_accuracy", "recall_cell", "recall_microbe",
                    "cross_entropy"]].to_numpy(float))  # fmt: skip
    s = t["shares"].assign(diff=lambda d: (d.fitted - d.observed).abs())
    l1 = s.groupby(["config", "seed", "block", "compartment"])["diff"].sum().reset_index(name="l1")
    shares = mean_sd(l1, ["l1"], ["block", "compartment", "config"]).reset_index()
    return {"pnll": pn, "marks": marks, "blocks": blocks, "shares": shares}


def strength_table(strength: pd.DataFrame, config: str) -> pd.DataFrame:
    """`interaction_strength`-like table over the seeds of one config."""
    g = strength[strength.config == config]
    keys = ["block_a", "mark_a", "block_b", "mark_b"]
    agg = g.groupby(keys, sort=False)["mean"].agg(["mean", "std", "count"]).reset_index()
    out = pd.DataFrame({**{k: agg[k] for k in keys}, "size_sum": 1.0, "r_lo": WINDOW[0],
                        "r_hi": WINDOW[1], "mean": agg["mean"], "sd": agg["std"],
                        "sem": agg["std"] / np.sqrt(agg["count"]), "n": agg["count"]})  # fmt: skip
    out.attrs = {"window": WINDOW, "relative": True}
    return out


def stability(strength: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    ref, region = strength_table(strength, "A1"), strength_table(strength, "R")
    rows = []
    for c in configs:
        t = strength_table(strength, c)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = compare.difference(t, ref, labels=(c, "A1")) if c != "A1" else None
            dr = compare.difference(t, region, labels=(c, "R")) if c != "R" else None
        rho_a1 = 1.0 if d is None else stats.spearmanr(d[f"mean_{c}"], d.mean_A1).statistic
        rho_r = 1.0 if dr is None else stats.spearmanr(dr[f"mean_{c}"], dr.mean_R).statistic
        rows.append({"config": c, "n_pairs": len(t), "spearman_vs_A1": rho_a1,
                     "spearman_vs_R": rho_r,
                     "n_q05_vs_A1": 0 if d is None else int((d.q < 0.05).sum()),
                     "median_abs_t_vs_A1": np.nan if d is None else float(
                         np.nanmedian(np.abs(d.t))),
                     "seed_sd_median": float(np.nanmedian(t.sd))})  # fmt: skip
    return pd.DataFrame(rows).set_index("config")


# ----------------------------------------------------------------------
# figures


def colours(configs: list[str]) -> dict[str, str]:
    lat = [c for c in configs if c != "R"]
    return dict(zip(lat, CATEGORICAL)) | COLOR


def plot_traces(configs: list[str]) -> None:
    col = colours(configs)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for c in configs:
        for s in SEEDS:
            p = FITS / f"{c}_s{s}_trace.csv"
            if not p.exists():
                continue
            tr = pd.read_csv(p)
            ax.plot(tr.epoch, tr.nll_val, color=col[c], lw=1.0, alpha=0.8,
                    label=c if s == SEEDS[0] else None)  # fmt: skip
    ax.axvline(150, color="0.6", lw=0.8, ls=":")
    ax.axvline(READY, color="0.6", lw=0.8, ls="--")
    vals = np.concatenate([pd.read_csv(p).query("epoch >= 150").nll_val.to_numpy()
                           for p in FITS.glob("*_trace.csv")])  # fmt: skip
    lo, hi = np.nanpercentile(vals, [0, 98])
    ax.set_ylim(lo - 0.02 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.set_xlabel("epoch")
    ax.set_ylabel("PNLL per point (val, posterior mean)")
    ax.set_title(f"{SECTION}: validation PNLL over epochs, 3 seeds per configuration "
                 "(dotted: end of warm-up, dashed: end of ramp)", loc="left", fontsize=10)  # fmt: skip
    ax.legend(frameon=False, fontsize=9, ncol=2)
    ax.grid(alpha=0.3)
    fig.savefig(OUT / "trace_val.png", dpi=140)
    plt.close(fig)


def plot_shares(shares: pd.DataFrame, show: list[str]) -> None:
    s = shares[shares.config.isin(show)]
    s = s.groupby(["config", "block", "mark", "compartment"]).mean(numeric_only=True).reset_index()
    groups = list(s.groupby(["block", "compartment"]).groups)
    fig, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4.3),
                             layout="constrained", squeeze=False)  # fmt: skip
    col = colours(show)
    for ax, (b, c) in zip(axes[0], groups):
        g = s[(s.block == b) & (s.compartment == c)]
        hi = max(g.observed.max(), g.fitted.max()) * 1.08
        ax.plot([0, hi], [0, hi], color="0.6", lw=0.8)
        n = len(g.mark.unique())
        ax.axhline(1 / n, color="0.75", lw=0.8, ls=":")  # the uniform share
        for k in show:
            gk = g[g.config == k]
            l1 = (gk.fitted - gk.observed).abs().sum()
            ax.scatter(gk.observed, gk.fitted, s=18, color=col[k], label=f"{k} (L1 {l1:.2f})",
                       alpha=0.85, linewidths=0)  # fmt: skip
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("observed share (fit part)")
        ax.set_ylabel("fitted share (mean over the nodes)")
        ax.set_title(f"{b}s in the {c} (dotted: uniform 1/{n})", loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{SECTION}: fitted against observed type shares, mean over seeds",
                 x=0.01, ha="left", color=TEXT)  # fmt: skip
    fig.savefig(OUT / "shares_scatter.png", dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------
# envelopes


def simulations(config: str, jobs: int) -> list:
    from smalti import PointPattern
    from smalti.evaluate import simulate_many

    sm = load(config, 0)
    cache = OUT / f"sims_{config}.npz"
    if cache.exists():
        with np.load(cache) as z:
            if int(z["n_sim"]) == N_SIM and int(z["n_sweeps"]) == N_SWEEPS:
                cuts = np.cumsum(z["sizes"])[:-1]
                return sm, [PointPattern(a, b, sm.split.fit.vocab, name=SECTION)
                            for a, b in zip(np.split(z["xy"], cuts), np.split(z["mark"], cuts))]  # fmt: skip
    sims = simulate_many(sm, N_SIM, seed=0, n_jobs=jobs, n_sweeps=N_SWEEPS, burn_in=BURN_IN)
    np.savez(cache, n_sim=N_SIM, n_sweeps=N_SWEEPS, sizes=[p.n for p in sims],
             xy=np.concatenate([p.xy for p in sims]), mark=np.concatenate([p.mark for p in sims]))  # fmt: skip
    return sm, sims


def envelopes(show: list[str], jobs: int, tag: str = "") -> None:
    sims = {c: simulations(c, jobs) for c in show}
    for stat in ("G", "pcf"):
        curves, tests = {}, {}
        for c, (sm, ss) in sims.items():
            curves[c], tests[c] = sm.envelope(stat, PAIRS, simulated=ss)
        pd.concat([t.assign(config=c) for c, t in tests.items()]).to_csv(
            OUT / f"envelopes_{stat}{tag}.csv", index=False
        )
        fig = pl.envelope(curves, None, ncols=3, r_min=1.0 if stat == "pcf" else None)
        name = "G(r)" if stat == "G" else "g(r)"
        fig.suptitle(f"{SECTION}: {name} of the fit part against {N_SIM} simulations per "
                     f"configuration (seed 0)", x=0.01, ha="left", fontsize=11)  # fmt: skip
        fig.savefig(OUT / f"envelopes_{stat}{tag}.png", dpi=140)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--no-envelopes", action="store_true")
    ap.add_argument("--envelopes", nargs="+", help="configs for the envelopes "
                    "(default: A1, the best variant, R)")  # fmt: skip
    args = ap.parse_args()
    runs = pd.read_csv(RUNS)
    configs = [c for c in ["A1", "A2", "A3", "A4", "A5", "B1", "B2", "B3", "R"]
               if c in set(runs.config)]  # fmt: skip
    t = per_fit(configs, args.jobs)
    s = summaries(t, configs)
    best_a = best_variant(t["pnll"], t["marks"], [c for c in configs if c.startswith("A")])
    best = best_variant(t["pnll"], t["marks"], [c for c in configs if c != "R"])
    print(f"best of stage A: {best_a}; best overall: {best}\n")
    s["stability"] = stability(t["strength"], configs)
    for k, v in s.items():
        v.to_csv(OUT / f"{k}.csv")
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(f"-- {k}\n{v.round(4).to_string()}\n")
    plot_traces(configs)
    plot_shares(t["shares"], ["A1", best] if best != "A1" else ["A1"])
    if not args.no_envelopes:
        if args.envelopes:
            envelopes(args.envelopes, args.jobs, tag="_" + "-".join(args.envelopes))
        else:
            envelopes(list(dict.fromkeys(["A1", best, "R"])), args.jobs)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
