"""Are trend and interaction identifiable? Summaries and figures.

Reads the fits of ``run.py`` (``out/fits/*.npz``, ``out/runs.csv``) and the
patterns of ``truth_zoned.py``; no fit is repeated. For every setting
(scenario x L) x configuration, over the 5 realisations:

1. Interaction by distance: ``I = int phi dr`` over the windows [6, 20],
   [20, 50] and [50, 120] µm per pair; bias and RMSE against the truth over the
   realisations, for signal and null pairs separately; for null pairs the
   share with q < 0.05 of `smalti.compare.interaction_strength` over the 5
   realisations (false findings).
2. Curves: the L2 distance of phi to the truth (`compare_curves` against a
   truth table, from the hard core on), per pair and averaged.
3. Trend: the correlation of the fitted ``log lambda_c`` with the truth at the
   nodes, per type (A, B, C in the zoned settings); the sd of ``log lambda_c``
   over the nodes (in S0/S2: the zonation a fit invents).
4. Model choice: val and test PNLL; the configuration the val PNLL would pick
   per realisation (among F1 to F6; F7 is the oracle) and the curve error of
   that pick against the best of F1 to F6.

Tables go to ``out/*.csv``, figures to ``out/*.png``.

    uv run python studies/identifiability/analyse.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R
import truth_zoned as Z

from smalti import compare
from smalti.pl import CATEGORICAL

T = Z.T
OUT = Z.OUT
WINDOWS = ((6.0, 20.0), (20.0, 50.0), (50.0, 120.0))
WNAMES = [f"{int(a)}-{int(b)} µm" for a, b in WINDOWS]
CONFIGS = R.CONFIGS + R.DIAGNOSTICS
PRACTICAL = R.CONFIGS[:-1]  # F7 is the oracle; F8/F9 are diagnostics
LABELS = {"F1": "F1 homogeneous", "F2": "F2 3 bands", "F3": "F3 latent (default)",
          "F4": "F4 latent, unbalanced", "F5": "F5 latent, coarse",
          "F6": "F6 depth covariate", "F7": "F7 oracle",
          "F8": "F8 latent on depth", "F9": "F9 latent on val densities"}  # fmt: skip
COLOR = dict(zip(CONFIGS, CATEGORICAL)) | {"F7": "#222222", "F9": "#8c564b"}
IDX = {m: i for i, m in enumerate(T.MARKS)}


# --------------------------------------------------------------------------
# loading


def table(phi: np.ndarray, r: np.ndarray = R.R_GRID) -> pd.DataFrame:
    """The long curve table of `smalti.compare.curves` from (r, 4, 4) phi."""
    rows = []
    for a, b in Z.PAIRS:
        rows.append(pd.DataFrame({"block_a": "cell", "mark_a": a, "block_b": "cell", "mark_b": b,
                                  "r": r, "phi": phi[:, IDX[a], IDX[b]]}))  # fmt: skip
    return pd.concat(rows, ignore_index=True)


def truth_phi(scenario: str) -> np.ndarray:
    return np.asarray(Z.make_truth(scenario).profile(R.R_GRID))


def integral(phi: np.ndarray, lo: float, hi: float, n: int = 400) -> np.ndarray:
    """(4, 4) ``int_lo^hi phi dr`` from (r, 4, 4) phi on `R_GRID` (linear interpolation)."""
    x = np.linspace(lo, hi, n)
    flat = phi.reshape(len(R.R_GRID), -1)
    vals = np.stack([np.interp(x, R.R_GRID, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return np.trapezoid(vals, x, axis=0).reshape(phi.shape[1:])


def load_fits() -> pd.DataFrame:
    runs = pd.read_csv(R.RUNS).drop_duplicates(["setting", "real", "config"], keep="last")
    runs["L"] = runs["L"].astype(float)
    have = [R.path(s, i, c).exists() for s, i, c in zip(runs.setting, runs.real, runs.config)]
    return runs[have].reset_index(drop=True)


def npz(setting: str, real: int, config: str) -> dict:
    with np.load(R.path(setting, real, config)) as z:
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------
# per fit


def per_fit(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Integrals per pair and window, curve distances per pair, trend metrics per type."""
    ints, dists, trends = [], [], []
    xy = T.quad.xy
    truths = {s: truth_phi(s) for s in Z.SCENARIOS}
    truth_tables = {s: table(p) for s, p in truths.items()}
    for row in runs.itertuples():
        f = npz(row.setting, row.real, row.config)
        key = {"setting": row.setting, "scenario": row.scenario, "L": row.L,
               "real": row.real, "config": row.config}  # fmt: skip
        for (lo, hi), w in zip(WINDOWS, WNAMES):
            fi, ti = integral(f["phi"], lo, hi), integral(truths[row.scenario], lo, hi)
            for a, b in Z.PAIRS:
                ints.append(key | {"window": w, "pair": f"{a}x{b}", "signal": (a, b) in
                                   Z.targets(row.scenario), "I": fi[IDX[a], IDX[b]],
                                   "I_true": ti[IDX[a], IDX[b]]})  # fmt: skip
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = compare.compare_curves({"truth": truth_tables[row.scenario], "fit": table(f["phi"])},
                                       ref="truth", hard_core=T.HARD_CORE)  # fmt: skip
        for r_ in d.itertuples():
            a, b = sorted((r_.mark_a, r_.mark_b), key=IDX.get)
            dists.append(key | {"pair": f"{a}x{b}", "signal": (a, b) in Z.targets(row.scenario),
                                "distance": r_.distance})  # fmt: skip
        L = None if np.isnan(row.L) else row.L
        true_ll = Z.true_log_lambda(row.scenario, L, xy)
        ll = f["log_lambda"]
        for m in T.MARKS:
            j = IDX[m]
            ok = np.ptp(true_ll[:, j]) > 0 and np.ptp(ll[:, j]) > 0
            corr = np.corrcoef(ll[:, j], true_ll[:, j])[0, 1] if ok else np.nan
            trends.append(key | {"type": m, "corr": corr, "sd_fit": float(ll[:, j].std()),
                                 "sd_true": float(true_ll[:, j].std())})  # fmt: skip
    return pd.DataFrame(ints), pd.DataFrame(dists), pd.DataFrame(trends)


def false_findings(runs: pd.DataFrame) -> pd.DataFrame:
    """Share of null pairs with q < 0.05 over the realisations, per setting x config x window."""
    rows = []
    for (setting, scenario, config), g in runs.groupby(["setting", "scenario", "config"],
                                                       sort=False):  # fmt: skip
        if len(g) < 2:
            continue
        tabs = [table(npz(setting, r, config)["phi"]) for r in g.real]
        null = [p for p in Z.PAIRS if p not in Z.targets(scenario)]
        for (lo, hi), w in zip(WINDOWS, WNAMES):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = compare.interaction_strength(tabs, window=(lo, hi), hard_core=T.HARD_CORE)
            s = s.set_index(["mark_a", "mark_b"])
            q = np.array([s.loc[p, "q"] for p in null])
            rows.append({"setting": setting, "scenario": scenario, "config": config, "window": w,
                         "n_null": len(null), "false_share": float(np.mean(q < 0.05)),
                         "n_real": len(g)})  # fmt: skip
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# summaries


def summarise_integrals(ints: pd.DataFrame) -> pd.DataFrame:
    g = ints.assign(err=ints.I - ints.I_true)
    keys = ["setting", "scenario", "L", "config", "window", "pair", "signal"]
    per_pair = g.groupby(keys, sort=False, dropna=False).agg(
        I_true=("I_true", "first"), I_mean=("I", "mean"), I_sd=("I", "std"),
        bias=("err", "mean"), rmse=("err", lambda e: float(np.sqrt(np.mean(e**2)))),
    ).reset_index()  # fmt: skip
    return per_pair


def by_group(per_pair: pd.DataFrame) -> pd.DataFrame:
    """Mean |bias| and RMSE over the signal and the null pairs."""
    return (per_pair.assign(abs_bias=per_pair.bias.abs())
            .groupby(["setting", "scenario", "L", "config", "window", "signal"], sort=False,
                     dropna=False)[["abs_bias", "rmse"]].mean().reset_index())  # fmt: skip


def model_choice(runs: pd.DataFrame, dists: pd.DataFrame) -> pd.DataFrame:
    err = dists.groupby(["setting", "real", "config"]).distance.mean().rename("curve_err")
    r = runs.set_index(["setting", "real", "config"]).join(err).reset_index()
    rows = []
    for (setting, real), g in r.groupby(["setting", "real"], sort=False):
        p = g[g.config.isin(PRACTICAL)]
        pick = p.loc[p.pnll_val.idxmin()]
        best = p.loc[p.curve_err.idxmin()]
        rows.append({"setting": setting, "real": real, "pick": pick.config,
                     "pick_err": pick.curve_err, "best": best.config,
                     "best_err": best.curve_err, "excess": pick.curve_err - best.curve_err,
                     "oracle_err": float(g.loc[g.config == "F7", "curve_err"].mean())})  # fmt: skip
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# figures


def order_settings(settings) -> list[str]:
    every = [Z.tag(s, L) for s, L in Z.settings()]
    return [s for s in every if s in set(settings)]


def heat(ax, mat: pd.DataFrame, title: str, fmt: str, vmax: float | None = None, cmap="viridis"):
    im = ax.imshow(mat.to_numpy(float), aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(mat.shape[0]), mat.index, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=6.5,
                        color="white" if v < 0.6 * (vmax or np.nanmax(mat.to_numpy())) else "black")  # fmt: skip
    ax.set_title(title, loc="left", fontsize=9)
    return im


def plot_grid(groups: pd.DataFrame, ff: pd.DataFrame) -> None:
    sig = groups[groups.signal]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), layout="constrained")
    for k, w in enumerate(WNAMES):
        m = sig[sig.window == w].pivot(index="config", columns="setting", values="rmse")
        m = m[order_settings(m.columns)]
        im = heat(axes[0, k], m, f"RMSE of I, signal pairs, {w}", ".2f",
                  vmax=float(np.nanpercentile(sig.rmse, 95)))  # fmt: skip
        f = ff[ff.window == w].pivot(index="config", columns="setting", values="false_share")
        f = f[order_settings(f.columns)]
        im2 = heat(axes[1, k], f, f"share of null pairs with q < 0.05, {w}", ".2f", vmax=1.0,
                   cmap="magma")  # fmt: skip
    fig.colorbar(im, ax=axes[0, :], shrink=0.8, label="RMSE (µm)")
    fig.colorbar(im2, ax=axes[1, :], shrink=0.8, label="false findings")
    fig.suptitle("Interaction recovery by distance window: configuration x setting "
                 "(5 realisations each)", x=0.01, ha="left")  # fmt: skip
    fig.savefig(OUT / "grid_rmse_false.png", dpi=140)
    plt.close(fig)


def plot_s1_null(per_pair: pd.DataFrame) -> None:
    s1 = per_pair[per_pair.scenario == "S1"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained", sharey=True)
    for ax, w in zip(axes, WNAMES):
        g = s1[s1.window == w].groupby(["config", "L"]).I_mean.mean().reset_index()
        for c in CONFIGS:
            gc = g[g.config == c].sort_values("L")
            if gc.empty:
                continue
            ax.plot(gc.L, gc.I_mean, "o-", color=COLOR[c], label=LABELS[c], lw=1.4, ms=4)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axvline(T.basis.r_max, color="0.6", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xticks(Z.SCALES, [str(int(v)) for v in Z.SCALES])
        ax.set_xlabel("zonation scale L (µm)")
        ax.set_title(f"S1 (no interaction): mean fitted I over all 10 pairs, {w}", loc="left",
                     fontsize=9)  # fmt: skip
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean fitted I (µm); truth 0")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "s1_null_vs_L.png", dpi=140)
    plt.close(fig)


def plot_s2_trend(trends: pd.DataFrame) -> None:
    t = trends[trends.scenario.isin(["S0", "S2"])]
    g = t.groupby(["scenario", "config", "type"]).sd_fit.mean().unstack("type")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained", sharey=True)
    for ax, s in zip(axes, ["S0", "S2"]):
        m = g.loc[s].reindex(CONFIGS)
        x = np.arange(len(CONFIGS))
        for k, typ in enumerate(T.MARKS):
            ax.bar(x + (k - 1.5) * 0.2, m[typ], 0.2, color=CATEGORICAL[k], label=typ)
        ax.set_xticks(x, [LABELS[c] for c in CONFIGS], rotation=30, ha="right", fontsize=8)
        ax.set_title(f"{s} (homogeneous truth): sd of fitted log lambda over the nodes",
                     loc="left", fontsize=9)  # fmt: skip
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("sd of log lambda_c (truth 0)")
    axes[1].legend(frameon=False, title="type")
    fig.savefig(OUT / "s2_invented_trend.png", dpi=140)
    plt.close(fig)


def plot_bands(runs: pd.DataFrame, configs=("F1", "F3", "F5", "F6", "F7", "F8", "F9")) -> None:
    pairs = [("A", "A"), ("A", "B"), ("A", "C"), ("B", "C")]
    settings = [s for s in ("S3_L150", "S3_L40") if s in set(runs.setting)]
    if not settings:
        return
    truth = truth_phi("S3")
    fig, axes = plt.subplots(len(pairs), len(settings), figsize=(6.2 * len(settings), 11),
                             layout="constrained", squeeze=False, sharex=True)  # fmt: skip
    keep = R.R_GRID >= T.R0
    r = R.R_GRID[keep]
    for j, s in enumerate(settings):
        for i, (a, b) in enumerate(pairs):
            ax = axes[i, j]
            for c in configs:
                g = runs[(runs.setting == s) & (runs.config == c)]
                if g.empty:
                    continue
                ph = np.stack([npz(s, k, c)["phi"][keep, IDX[a], IDX[b]] for k in g.real])
                mu, sd = ph.mean(0), ph.std(0, ddof=1) if len(ph) > 1 else 0 * ph[0]
                ax.plot(r, mu, color=COLOR[c], lw=1.3, label=LABELS[c])
                ax.fill_between(r, mu - sd, mu + sd, color=COLOR[c], alpha=0.15, lw=0)
            ax.plot(r, truth[keep, IDX[a], IDX[b]], color="k", lw=2, ls="--", label="truth")
            ax.axhline(0, color="0.6", lw=0.7)
            kind = "null pair" if (a, b) not in Z.TARGETS_ALL else "signal"
            ax.set_title(f"{s}: {a} x {b} ({kind}), mean ± sd over realisations", loc="left",
                         fontsize=9)  # fmt: skip
            ax.grid(alpha=0.3)
            if i == len(pairs) - 1:
                ax.set_xlabel("distance r (µm)")
            if j == 0:
                ax.set_ylabel("phi(r)")
    axes[0, -1].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "bands_S3.png", dpi=140)
    plt.close(fig)


def plot_simulation_check() -> None:
    """Counts per type against depth (folded by the period) and g(r) of the signal pairs."""
    from smalti.evaluate import pair_correlation

    zoned = [(s, L) for s, L in Z.settings() if L is not None]
    fig, axes = plt.subplots(2, len(Z.SCALES), figsize=(4 * len(Z.SCALES), 6.5),
                             layout="constrained", squeeze=False)  # fmt: skip
    for row, scen in enumerate(["S1", "S3"]):
        for col, L in enumerate(Z.SCALES):
            if (scen, L) not in zoned or not Z.pattern_path(scen, L, 0).exists():
                continue
            ax = axes[row, col]
            P = Z.PERIOD_FACTOR * L
            edges = np.linspace(0, P, 25)
            mid = (edges[:-1] + edges[1:]) / 2
            lam = np.exp(Z.trend_shape(np.c_[mid, np.zeros_like(mid)], L))
            for k, m in enumerate(T.MARKS):
                hs = []
                for i in range(Z.N_REAL):
                    if not Z.pattern_path(scen, L, i).exists():
                        continue
                    pp = Z.pattern(scen, L, i)[0]
                    ph = np.mod(pp.xy[pp.mark == k, 0], P)
                    hs.append(np.histogram(ph, edges)[0] / max((pp.mark == k).sum(), 1))
                h = np.mean(hs, axis=0)
                ax.plot(mid, h, "o", ms=3, color=CATEGORICAL[k], label=m)
                # expected share per bin of the Poisson part, accounting for partial periods
                x = np.linspace(0, T.SIZE_UM, 30001)
                w = np.exp(Z.trend_shape(np.c_[x, np.zeros_like(x)], L))[:, k]
                hist = np.histogram(np.mod(x, P), edges, weights=w)[0]
                ax.plot(mid, hist / hist.sum(), "-", color=CATEGORICAL[k], lw=1)
            del lam
            ax.set_title(f"{scen}, L = {int(L)} µm: share per depth bin (mod P = {int(P)})",
                         loc="left", fontsize=8)  # fmt: skip
            ax.set_xlabel("depth mod period (µm)")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(frameon=False, fontsize=8, title="points: simulated\nlines: Poisson trend")
    fig.savefig(OUT / "sim_check_depth.png", dpi=140)
    plt.close(fig)

    pairs = [("A", "A"), ("A", "B"), ("A", "C"), ("C", "C"), ("B", "D")]
    shows = [s for s in ("S0", "S2", "S1_L150", "S3_L150", "S1_L40", "S3_L40")]
    fig, axes = plt.subplots(1, len(pairs), figsize=(4 * len(pairs), 3.8), layout="constrained")
    r = np.linspace(2, 120, 60)
    by_tag = {Z.tag(s, L): (s, L) for s, L in Z.settings()}
    for k, s in enumerate(shows):
        sc, L = by_tag[s]
        gs = []
        for i in range(Z.N_REAL):
            if not Z.pattern_path(sc, L, i).exists():
                continue
            pp = Z.pattern(sc, L, i)[0]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g = pair_correlation(pp, T.domain, T.SUPPORT, pairs, r=r)
            gs.append(g)
        if not gs:
            continue
        g = pd.concat(gs).groupby(["type_a", "type_b", "r"]).value.mean().reset_index()
        for ax, (a, b) in zip(axes, pairs):
            gg = g[(g.type_a == a) & (g.type_b == b)]
            ax.plot(gg.r, gg.value, color=CATEGORICAL[k], lw=1.2, label=s)
    for ax, (a, b) in zip(axes, pairs):
        ax.axhline(1, color="0.6", lw=0.8)
        ax.set_title(f"g(r) {a} x {b}, mean of 5 realisations", loc="left", fontsize=9)
        ax.set_xlabel("r (µm)")
        ax.grid(alpha=0.3)
    axes[-1].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "sim_check_pcf.png", dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------
# main


def main() -> None:
    runs = load_fits()
    print(f"{len(runs)} fits", flush=True)
    ints, dists, trends = per_fit(runs)
    per_pair = summarise_integrals(ints)
    groups = by_group(per_pair)
    ff = false_findings(runs)
    choice = model_choice(runs, dists)
    pn = runs.groupby(["setting", "config"], sort=False)[["pnll_val", "pnll_test", "fit_s"]].mean()
    curve = dists.groupby(["setting", "config", "signal"], sort=False).distance.mean().unstack()
    tr = trends.groupby(["setting", "config", "type"], sort=False)[["corr", "sd_fit", "sd_true"]]
    tr = tr.mean().reset_index()
    for name, df in {"integrals_per_pair": per_pair, "integrals_groups": groups,
                     "false_findings": ff, "curve_distance": curve, "trend": tr,
                     "model_choice": choice, "pnll": pn}.items():  # fmt: skip
        df.to_csv(OUT / f"{name}.csv", index=name in ("curve_distance", "pnll"))
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(groups[groups.signal].pivot_table(index=["setting", "config"], columns="window",
                                                values="rmse", sort=False).round(3))  # fmt: skip
        print(ff.pivot_table(index=["setting", "config"], columns="window",
                             values="false_share", sort=False).round(2))  # fmt: skip
        print(curve.round(3))
        print(choice.groupby("setting", sort=False).agg(
            picks=("pick", lambda s: " ".join(s)), excess=("excess", "mean")))  # fmt: skip
    plot_grid(groups, ff)
    plot_s1_null(per_pair)
    plot_s2_trend(trends)
    plot_bands(runs)
    plot_simulation_check()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
