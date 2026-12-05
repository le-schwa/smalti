"""Scale separation of the latent trend and the interaction: analysis.

A1. The spatial scale of a fitted trend. ``log lambda_c(u)`` at the nodes (a
latent field at its posterior mean), minus its mean over the nodes where type
``c`` is allowed (its block's support). The correlogram over the distance

    rho_c(h) = sum_{|u - v| in bin h} a_c(u) a_c(v) / (N_h var_c),

with ``a_c`` the centred values, ``var_c`` their variance and ``N_h`` the
number of node pairs in the bin, both nodes in the support (bins of 10 µm
centred on 0, 10, ..., 400 µm). It is computed with FFTs on the node grid
(the autocorrelation of ``a_c M`` over that of the mask ``M``) and averaged
radially. Types are averaged with weights = their number of fit points; a
type whose trend does not vary over its support (a Region cell type: one
level in the tissue) has no correlogram and is left out. The correlation
length is the first ``h`` where ``rho`` falls below ``1/e`` (linear
interpolation between bins). On the 20 µm node grid some bins hold no pair
(10 and 50 µm: the nearest lags are 0, 20, 28, 40, 45, 57, 60 µm); they are
left out. Besides the mean over all types, the mean per block is reported:
for the microbes the jump between lumen and tissue dominates, and a Region
fit has no trend at all for the cells (one level in the tissue).

A2. The interaction range: PNLL (val, test) and cell accuracy of the fits of
``run.py`` per ``R`` and model, mean ± sd over 3 seeds, and ``R*``, the
smallest ``R`` whose mean test PNLL is at most twice the seed sd (of ``R =
120``) worse than at ``R = 120``.

    uv run python studies/scales/analyse.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parents[1] / "studies" / "identifiability"))  # after HERE: run.py is ours
import run as R

OUT = R.OUT
H = np.arange(0.0, 401.0, 10.0)
COLOR = {"L": "#2a78d6", "R": "#eb6834"}
NAME = {"L": "Latent (no density)", "R": "Region"}


# --------------------------------------------------------------------------
# A1: correlograms


def grid_index(xy: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Row and column of every node on its regular grid, and the grid shape."""
    lo = xy.min(axis=0)
    ij = np.rint((xy - lo) / spacing).astype(int)
    assert np.allclose(lo + ij * spacing, xy, atol=1e-6 * spacing), "nodes are not on a grid"
    return ij[:, 1], ij[:, 0], (int(ij[:, 1].max()) + 1, int(ij[:, 0].max()) + 1)


def correlogram(values: np.ndarray, xy: np.ndarray, spacing: float, h: np.ndarray = H):
    """``rho(h)`` of one field on the nodes where it is finite (its support).

    Returns ``(rho, n_pairs)`` per bin, or None if the field is constant.
    """
    ok = np.isfinite(values)
    a = np.where(ok, values, 0.0)
    a = np.where(ok, a - a[ok].mean(), 0.0)
    var = float((a[ok] ** 2).mean())
    if not var > 1e-20:
        return None
    row, col, shape = grid_index(xy, spacing)
    big = (2 * shape[0], 2 * shape[1])  # zero padding: no wrap-around
    field, mask = np.zeros(big), np.zeros(big)
    field[row, col] = a
    mask[row, col] = ok
    f, m = np.fft.rfft2(field), np.fft.rfft2(mask)
    num = np.fft.irfft2(f * np.conj(f), big)  # sum over pairs at every lag
    den = np.fft.irfft2(m * np.conj(m), big)  # number of pairs at every lag
    dy = np.fft.fftfreq(big[0], 1.0 / big[0]) * spacing
    dx = np.fft.fftfreq(big[1], 1.0 / big[1]) * spacing
    dist = np.hypot(dy[:, None], dx[None, :])
    which = np.rint(dist / (h[1] - h[0])).astype(int)
    keep = (which < len(h)) & (den > 0.5)
    s = np.bincount(which[keep], weights=num[keep], minlength=len(h))[: len(h)]
    n = np.bincount(which[keep], weights=np.rint(den[keep]), minlength=len(h))[: len(h)]
    rho = np.full(len(h), np.nan)
    rho[n > 0] = s[n > 0] / (n[n > 0] * var)  # empty bins stay NaN
    return rho, n


def length(rho: np.ndarray, h: np.ndarray = H, level: float = 1 / np.e) -> float:
    """First distance where ``rho`` falls below ``level`` (linear interpolation)."""
    ok = np.isfinite(rho)
    h, rho = h[ok], rho[ok]
    below = np.flatnonzero(rho < level)
    if not len(below):
        return np.inf
    k = below[0]
    if k == 0:
        return 0.0
    return float(h[k - 1] + (rho[k - 1] - level) / (rho[k - 1] - rho[k]) * (h[k] - h[k - 1]))


def trend_correlogram(sm) -> tuple[dict, pd.DataFrame]:
    """Weighted mean correlograms of a fit (``"all"`` and per block), one row per type."""
    xy = sm.quad.xy
    ll = sm.model.intensity.log_lambda(xy)
    fit = sm.split.fit
    counts = np.bincount(fit.mark, minlength=len(fit.vocab))
    rows = []
    acc = {k: np.zeros(len(H)) for k in ("all", *fit.blocks)}
    wsum = {k: 0.0 for k in acc}
    for c, (b, m) in enumerate(fit.vocab):
        res = correlogram(ll[:, c], xy, sm.quad.spacing_um)
        if res is None:
            rows.append({"block": b, "type": m, "n_fit": counts[c], "length": np.nan})
            continue
        rho, _ = res
        rows.append({"block": b, "type": m, "n_fit": counts[c], "length": length(rho)})
        for k in ("all", b):
            acc[k] = acc[k] + counts[c] * rho  # NaN bins stay NaN (the same for every type)
            wsum[k] += counts[c]
    curves = {k: acc[k] / wsum[k] if wsum[k] else np.full(len(H), np.nan) for k in acc}
    return curves, pd.DataFrame(rows)


def a1() -> pd.DataFrame:
    rows, curves = [], {}
    for kind in R.KINDS:
        for s in R.SEEDS:
            sm = R.load(kind, 120.0, s)
            cur, per_type = trend_correlogram(sm)
            curves[(kind, s)] = cur
            per_type.assign(kind=kind, seed=s).to_csv(
                OUT / f"a1_types_{kind}_s{s}.csv", index=False
            )
            varying = per_type.length.notna()
            rows.append({"kind": kind, "seed": s} | {f"length_{k}_um": length(v)
                         for k, v in cur.items()}
                        | {"types_with_trend": int(varying.sum()), "types": len(per_type),
                           "median_type_length_um": float(per_type.length[varying].median())})  # fmt: skip
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "a1_correlation_length.csv", index=False)
    pd.DataFrame({"h_um": H} | {f"{k}_s{s}_{b}": v for (k, s), cur in curves.items()
                                for b, v in cur.items()}).to_csv(OUT / "a1_correlograms.csv",
                                                                 index=False)  # fmt: skip
    panels = list(next(iter(curves.values())))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6),
                             layout="constrained", sharey=True)  # fmt: skip
    for ax, b in zip(axes, panels):
        for (kind, s), cur in curves.items():
            ok = np.isfinite(cur[b])
            if not ok.any():
                continue
            ax.plot(H[ok], cur[b][ok], color=COLOR[kind], lw=1.4, alpha=0.85,
                    label=NAME[kind] if s == 0 else None)  # fmt: skip
        ax.axhline(1 / np.e, color="0.5", lw=0.8, ls=":")
        ax.axhline(0, color="0.7", lw=0.8)
        ax.axvline(120, color="0.3", lw=1.0, ls="--")
        ax.text(123, 0.03, "R = 120 µm", fontsize=8)
        ax.text(398, 1 / np.e + 0.02, "1/e", fontsize=8, ha="right")
        what = "all types" if b == "all" else f"{b} types"
        ax.set_title(f"{what} (weighted by fit points)", loc="left", fontsize=9)
        ax.set_xlabel("distance h (µm)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("correlation of log λ_c over the support")
    axes[0].legend(frameon=False)
    fig.suptitle("GSM8516368: spatial correlation of the fitted trend, 3 seeds per model "
                 "(Region has no cell trend: one level in the tissue)", x=0.01, ha="left",
                 fontsize=10)  # fmt: skip
    fig.savefig(OUT / "a1_correlogram.png", dpi=140)
    plt.close(fig)
    return table


# --------------------------------------------------------------------------
# A2: interaction range


def a2() -> tuple[pd.DataFrame, dict]:
    rows = []
    for kind in R.KINDS:
        for r_max in R.RANGES:
            for s in R.SEEDS:
                if not R.path(kind, r_max, s).exists():
                    continue
                sm = R.load(kind, r_max, s)
                pn = sm.pnll(["val", "test"])
                acc = sm.mark_accuracy("test").loc[("cell", "all", "model"), "accuracy"]
                rows.append({"kind": kind, "R": r_max, "seed": s, "pnll_val": pn["val"],
                             "pnll_test": pn["test"], "cell_acc": float(acc)})  # fmt: skip
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "a2_per_fit.csv", index=False)
    g = per.groupby(["kind", "R"])[["pnll_val", "pnll_test", "cell_acc"]].agg(["mean", "std"])
    g.to_csv(OUT / "a2_summary.csv")
    r_star = {}
    for kind in R.KINDS:
        if (kind, 120.0) not in g.index:
            continue
        ref = g.loc[(kind, 120.0)]
        bound = ref[("pnll_test", "mean")] + 2 * ref[("pnll_test", "std")]
        ok = [
            r
            for r in R.RANGES
            if (kind, r) in g.index and g.loc[(kind, r), ("pnll_test", "mean")] <= bound
        ]
        r_star[kind] = min(ok) if ok else 120.0
    return g, r_star


# --------------------------------------------------------------------------
# C: synthetic truth

SIGN_TOL = 0.25  # µm: |I_true| above it is a signal; a null with |I| above 2x it is a sign error


def c_errors() -> pd.DataFrame:
    """Per fit: MSE of phi and sign errors of I over short (r < R/3) and long (r >= R/3) ranges."""
    import synthetic as C
    import truth_zoned as Z

    runs = pd.read_csv(OUT / "c_runs.csv").drop_duplicates(["setting", "real", "config"],
                                                          keep="last")  # fmt: skip
    truth = {s: np.asarray(Z.make_truth(s).profile(C.R_GRID)) for s in ("S2", "S3")}
    idx = {m: i for i, m in enumerate(Z.MARKS)}
    rows = []
    for row in runs.itertuples():
        f = np.load(C.fit_path(row.setting, row.real, row.config))
        r, phi = f["r"], f["phi"]
        tphi = truth[row.setting[:2]][: len(r)]
        for part, sel in (("short", (r >= Z.T.R0) & (r < row.R / 3)),
                          ("long", r >= row.R / 3)):  # fmt: skip
            mse, wrong, n_sign = [], 0, 0
            for a, b in Z.PAIRS:
                d = phi[sel, idx[a], idx[b]] - tphi[sel, idx[a], idx[b]]
                mse.append(float(np.mean(d * d)))
                i_fit = np.trapezoid(phi[sel, idx[a], idx[b]], r[sel])
                i_true = np.trapezoid(tphi[sel, idx[a], idx[b]], r[sel])
                if abs(i_true) > SIGN_TOL:
                    n_sign += 1
                    wrong += int(np.sign(i_fit) != np.sign(i_true))
                else:
                    n_sign += 1
                    wrong += int(abs(i_fit) > 2 * SIGN_TOL)
            rows.append({"setting": row.setting, "real": row.real, "config": row.config,
                         "kind": row.kind, "ell": row.ell, "R": row.R, "range": part,
                         "mse": float(np.mean(mse)), "wrong_sign": wrong / n_sign,
                         "pnll_val": row.pnll_val, "pnll_test": row.pnll_test})  # fmt: skip
    return pd.DataFrame(rows)


def c_lengths() -> pd.DataFrame:
    """Correlation length of the fitted trend (all types, weighted) of every Part C fit."""
    import synthetic as C
    import truth_zoned as Z

    runs = pd.read_csv(OUT / "c_runs.csv").drop_duplicates(["setting", "real", "config"],
                                                          keep="last")  # fmt: skip
    quad = Z.T.quad
    rows = []
    for row in runs[runs.kind == "latent"].itertuples():
        ll = np.load(C.fit_path(row.setting, row.real, row.config))["log_lambda"]
        acc, n = np.zeros(len(H)), 0
        for c in range(3):  # A, B, C (D has no zonation)
            res = correlogram(ll[:, c], quad.xy, quad.spacing_um)
            if res is not None:
                acc, n = acc + res[0], n + 1
        rows.append({"setting": row.setting, "real": row.real, "config": row.config,
                     "ell": row.ell, "R": row.R, "length_um": length(acc / max(n, 1))})  # fmt: skip
    return pd.DataFrame(rows)


def c_label(kind: str, ell) -> str:
    if kind != "latent":
        return {"region": "Region (homogeneous)", "oracle": "oracle trend"}[kind]
    return "latent, no smoothing" if not np.isfinite(ell) else f"latent, ell = {int(ell)}"


def part_c() -> None:
    import synthetic as C

    err = c_errors()
    err.to_csv(OUT / "c_errors_per_fit.csv", index=False)
    err["label"] = [c_label(k, e) for k, e in zip(err.kind, err.ell)]
    summ = (err.groupby(["R", "range", "label", "setting"], sort=False)[["mse", "wrong_sign"]]
            .mean().reset_index())  # fmt: skip
    summ.to_csv(OUT / "c_errors.csv", index=False)
    lengths = c_lengths()
    lengths.to_csv(OUT / "c_lengths_per_fit.csv", index=False)
    order_cols = [C.tag(s, L) for s, L in C.SETTINGS]
    col_names = ["none" if s == "S2" else f"L = {int(L)}" for s, L in C.SETTINGS]
    order_rows = [c_label("latent", np.nan)] + [c_label("latent", e) for e in C.ELLS[1:]] + [
        c_label("region", 0), c_label("oracle", 0)]  # fmt: skip
    with pd.option_context("display.width", 220):
        for rng in ("short", "long"):
            for what in ("mse", "wrong_sign"):
                t = summ[summ.range == rng].pivot_table(index=["R", "label"], columns="setting",
                                                        values=what, sort=False)  # fmt: skip
                t = t[order_cols].reindex(order_rows, level=1)
                t.columns = col_names
                print(f"\n{what} ({rng}: r {'<' if rng == 'short' else '>='} R/3)")
                print(t.round(4).to_string())
        lt = lengths.groupby(["R", "ell", "setting"], dropna=False).length_um.mean().unstack()
        print("\ncorrelation length of the fitted latent trend (µm, mean of 5)")
        print(lt[order_cols].round(0).to_string())
    fig, axes = plt.subplots(1, len(C.RANGES), figsize=(6.6 * len(C.RANGES), 4.8),
                             layout="constrained")  # fmt: skip
    long = summ[summ.range == "long"]
    vmax = float(np.nanpercentile(long.mse, 95))
    for ax, r_max in zip(axes, C.RANGES):
        t = long[long.R == r_max].pivot_table(index="label", columns="setting", values="mse")
        t = t.reindex(order_rows)[order_cols]
        im = ax.imshow(t.to_numpy(), cmap="viridis", vmin=0, vmax=vmax, aspect="auto")
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                v = t.iat[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if v < 0.6 * vmax else "black")  # fmt: skip
        ax.set_xticks(range(len(col_names)), [c.replace("L = ", "L = ") for c in col_names])
        ax.set_yticks(range(len(order_rows)), order_rows, fontsize=8)
        ax.set_xlabel("zonation scale of the truth (µm)")
        ax.set_title(f"R = {int(r_max)} µm: MSE of phi at r >= R/3 (mean of 5 realisations)",
                     loc="left", fontsize=9)  # fmt: skip
    fig.colorbar(im, ax=axes, shrink=0.85, label="mean squared error of phi")
    fig.suptitle("Synthetic truth (identifiability S3 / S2): long-range interaction error by "
                 "trend scale ell and zonation scale", x=0.01, ha="left", fontsize=10)  # fmt: skip
    fig.savefig(OUT / "c_heatmap_long.png", dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------
# D: Ntekas with a smoothed trend

D_WINDOWS = {"short": (1.0, 2.0), "long": (2.0, 5.0)}  # contact diameters
N_SIM = 39
PAIR = ("Mesothelial cells", "TA cells")


def sizes() -> dict:
    """Cell radii (median radius of gyration per type, st-analysis baseline) and 2 µm per
    microbe, as ``studies/latent/analyse.py`` (whose import of ``run`` clashes with ours)."""
    cells = (HERE.parents[2] / "st-analysis" / "results" / "baseline" / "GSM8516368"
             / "cells.parquet")  # fmt: skip
    r = pd.read_parquet(cells).groupby("celltype", observed=True).r_gyr.median()
    return {("cell", str(k)): float(v) for k, v in r.items()} | {"microbe": 2.0}


def strengths(sm, sizes: dict, r_max: float) -> pd.DataFrame:
    """``I_rel`` per pair in the windows of `D_WINDOWS`, each cut at ``r_max``.

    ``I_rel = (1 / s) int_{lo s}^{min(hi s, r_max)} phi dr`` with ``s`` the sum of
    the two radii (as `smalti.compare.interaction_strength` with ``sizes``,
    which does not allow a window beyond ``r_max``); NaN if the cut window is
    empty.
    """
    vocab = list(sm.split.fit.vocab)
    rho = np.array([sizes.get(t, sizes.get(t[0], np.nan)) for t in vocab])
    r = np.linspace(0.0, r_max, int(r_max * 8) + 1)
    with torch_no_grad():
        phi = np.asarray(sm.model.interaction.profile(r))
    ia, ib = np.triu_indices(len(vocab))
    rows = []
    for a, b in zip(ia, ib):
        s = rho[a] + rho[b]
        row = {"type_a": vocab[a], "type_b": vocab[b]}
        for name, (lo, hi) in D_WINDOWS.items():
            lo_um, hi_um = lo * s, min(hi * s, r_max)
            if hi_um <= lo_um:
                row[name] = np.nan
                continue
            x = np.linspace(lo_um, hi_um, 200)
            row[name] = float(np.trapezoid(np.interp(x, r, phi[:, a, b]), x) / s)
        rows.append(row)
    return pd.DataFrame(rows)


def torch_no_grad():
    import torch

    return torch.no_grad()


def d_envelope(sm, jobs: int, cache: Path):
    from smalti import PointPattern
    from smalti.evaluate import simulate_many

    if cache.exists():
        with np.load(cache) as z:
            cuts = np.cumsum(z["sizes"])[:-1]
            sims = [PointPattern(a, b, sm.split.fit.vocab)
                    for a, b in zip(np.split(z["xy"], cuts), np.split(z["mark"], cuts))]  # fmt: skip
    else:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sims = simulate_many(sm, N_SIM, seed=0, n_jobs=jobs)  # 600 sweeps, burn-in 400
        np.savez(cache, sizes=[p.n for p in sims], xy=np.concatenate([p.xy for p in sims]),
                 mark=np.concatenate([p.mark for p in sims]))  # fmt: skip
    curves, tests = sm.envelope("G", [PAIR], simulated=sims)
    return curves, float(tests.p.iloc[0]), sims


def part_d(jobs: int, envelopes: bool) -> None:
    from itertools import combinations

    from scipy import stats

    sz = sizes()
    rows, rho_rows, curves = [], [], {}
    sims_dir = OUT / "d_sims"
    sims_dir.mkdir(parents=True, exist_ok=True)
    for kind, r_max, ell in R.d_configs():
        if not all(R.path(kind, r_max, s, ell).exists() for s in R.SEEDS):
            print(f"  missing fits: {kind} R={r_max} ell={ell}")
            continue
        label = ("Region" if kind == "R" else
                 f"latent, ell = {'none' if ell is None else int(ell)}")  # fmt: skip
        per_seed = {}
        for s in R.SEEDS:
            sm = R.load(kind, r_max, s, ell)
            pn = sm.pnll(["val", "test"])
            acc = sm.mark_accuracy("test").loc[("cell", "all", "model"), "accuracy"]
            cur, _ = trend_correlogram(sm)
            per_seed[s] = strengths(sm, sz, r_max)
            row = {"label": label, "kind": kind, "R": r_max, "ell": ell, "seed": s,
                   "pnll_val": pn["val"], "pnll_test": pn["test"], "cell_acc": float(acc),
                   "length_cell_um": length(cur["cell"]), "length_all_um": length(cur["all"])}  # fmt: skip
            if envelopes and s == 0:
                cache = sims_dir / f"{kind}_R{int(r_max)}_ell{ell}_s0.npz"
                cv, p, sims = d_envelope(sm, jobs, cache)
                curves[f"{label}, R = {int(r_max)}"] = cv
                row["envelope_p"] = p
                fit = sm.split.fit
                for i, b in enumerate(fit.blocks):
                    row[f"sim_n_{b}"] = float(np.mean([(q.point_block == i).sum() for q in sims]))
            rows.append(row)
        for w in D_WINDOWS:
            rhos = []
            for i, j in combinations(R.SEEDS, 2):
                a, b = per_seed[i][w], per_seed[j][w]
                ok = a.notna() & b.notna()
                rhos.append(stats.spearmanr(a[ok], b[ok]).statistic)
            rho_rows.append({"label": label, "kind": kind, "R": r_max, "ell": ell, "window": w,
                             "spearman_seed": float(np.mean(rhos)),
                             "n_pairs": int(ok.sum())})  # fmt: skip
        print(f"  {label}, R = {int(r_max)} done", flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "d_per_fit.csv", index=False)
    rho = pd.DataFrame(rho_rows)
    rho.to_csv(OUT / "d_spearman.csv", index=False)
    cols = ["pnll_val", "pnll_test", "cell_acc", "length_cell_um", "length_all_um"]
    summ = per.groupby(["R", "label"], sort=False)[cols].agg(["mean", "std"])
    first = per[per.seed == 0].set_index(["R", "label"])
    extra = [c for c in ("envelope_p", "sim_n_cell", "sim_n_microbe") if c in first]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summ.round(4).to_string())
        print(rho.pivot_table(index=["R", "label"], columns="window", values="spearman_seed",
                              sort=False).round(3).to_string())  # fmt: skip
        if extra:
            print(first[extra].round(3).to_string())
    summ.to_csv(OUT / "d_summary.csv")
    d_figures(per, rho, curves)


def d_figures(per: pd.DataFrame, rho: pd.DataFrame, curves: dict) -> None:
    ells = [e for e in R.D_ELLS if e is not None]

    def x_of(e) -> float:  # "none" at 0
        return 0.0 if e is None or pd.isna(e) else float(e)

    colors = {90.0: "#2a78d6", 120.0: "#eb6834"}
    lat = per[per.kind == "L"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    ax = axes[0]
    for r_max in R.D_RANGES:
        for w, ls in (("long", "-"), ("short", ":")):
            t = rho[(rho.kind == "L") & (rho.R == r_max) & (rho.window == w)]
            ax.plot([x_of(e) for e in t.ell], t.spearman_seed, ls, marker="o", color=colors[r_max],
                    label=f"latent, R = {int(r_max)}, {w}")  # fmt: skip
            reg = rho[(rho.kind == "R") & (rho.R == r_max) & (rho.window == w)].spearman_seed
            if len(reg):
                ax.axhline(float(reg.iloc[0]), color=colors[r_max], ls=ls, lw=0.8, alpha=0.6)
    ax.set_title("seed against seed Spearman of I_rel (595 pairs; lines: Region)", loc="left",
                 fontsize=9)  # fmt: skip
    ax.set_ylabel("mean Spearman over 3 seed pairs")
    ax = axes[1]
    for r_max in R.D_RANGES:
        g = lat[lat.R == r_max].groupby("ell", dropna=False).pnll_test.agg(["mean", "std"])
        g = g.set_axis([x_of(e) for e in g.index]).sort_index()  # "none" (NaN) first
        xs = g.index.to_numpy()
        ax.errorbar(xs, g["mean"], g["std"], marker="o", color=colors[r_max], capsize=3,
                    label=f"latent, R = {int(r_max)}")  # fmt: skip
        reg = per[(per.kind == "R") & (per.R == r_max)].pnll_test.mean()
        ax.axhline(reg, color=colors[r_max], lw=0.8, ls="--", label=f"Region, R = {int(r_max)}")
    ax.set_title("test PNLL per point (mean ± sd of 3 seeds)", loc="left", fontsize=9)
    ax = axes[2]
    for r_max in R.D_RANGES:
        g = lat[lat.R == r_max].groupby("ell", dropna=False).length_cell_um.mean()
        g = g.set_axis([x_of(e) for e in g.index]).sort_index()  # "none" (NaN) first
        xs = g.index.to_numpy()
        ax.plot(xs, g.to_numpy(), "o-", color=colors[r_max], label=f"latent, R = {int(r_max)}")
    ax.plot([0, 260], [0, 260], color="0.5", lw=0.8, ls=":", label="length = ell")
    ax.plot([0, 260], [0, 520], color="0.7", lw=0.8, ls="--", label="length = 2 ell")
    ax.set_title("correlation length of the cell trend (1/e)", loc="left", fontsize=9)
    ax.set_ylabel("µm")
    for ax in axes:
        ax.set_xticks([0, *ells], ["none", *[str(int(e)) for e in ells]])
        ax.set_xlabel("trend scale ell (µm)")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("GSM8516368: latent trend smoothed at ell, interaction range R", x=0.01,
                 ha="left", fontsize=10)  # fmt: skip
    fig.savefig(OUT / "d_overview.png", dpi=140)
    plt.close(fig)
    if curves:
        from smalti import pl

        for r_max in R.D_RANGES:  # pl.envelope takes at most 8 models
            tag = f", R = {int(r_max)}"
            sub = {k.removesuffix(tag): v for k, v in curves.items() if k.endswith(tag)}
            fig = pl.envelope(sub, None, ncols=1)
            fig.set_size_inches(10, 6.5)
            fig.suptitle(f"G(r) {PAIR[0]} x {PAIR[1]}, R = {int(r_max)} µm: fit part against "
                         f"{N_SIM} simulations of the seed-0 fit", x=0.01, ha="left",
                         fontsize=10)  # fmt: skip
            fig.savefig(OUT / f"d_envelope_mesothel_ta_R{int(r_max)}.png", dpi=130,
                        bbox_inches="tight")  # fmt: skip
            plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", nargs="+", default=["A1", "A2"])  # also C, D
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--no-envelopes", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with pd.option_context("display.width", 200):
        if "A1" in args.part:
            print(a1().round(1).to_string(index=False))
        if "A2" in args.part:
            g, r_star = a2()
            print(g.round(4).to_string())
            print("R* (smallest R with test PNLL within 2 seed sd of R = 120):", r_star)
        if "C" in args.part:
            part_c()
        if "D" in args.part:
            part_d(args.jobs, not args.no_envelopes)


if __name__ == "__main__":
    main()
