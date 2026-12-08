"""Summary and figures of the regularisation study (after ``run.py``).

Two views of the fits in ``out/fits.csv``:

1. Strength chosen on val: for the penalised variants (d to i) per pattern and
   interaction the strength with the smallest val PNLL. ``out/summary.csv``
   (mean and sd over the patterns per variant and interaction),
   ``out/selected.csv`` (the selected fits), ``out/error_tradeoff.png``.
2. Fixed strength: ``out/fixed_gamma.csv`` has the means at every strength;
   ``out/best_fixed.csv`` per penalty the strength with the smallest sum of the
   signal error and the null norm (chosen knowing the truth: what a penalty
   could do, not what val selects), with the per-pair errors.

Where in r the errors lie: the best fixed setting of every penalty (and c, no
penalty) is refitted on every pattern and ``|phi_hat - phi|`` averaged over
patterns and pairs, signal and null pairs apart (``out/error_profiles.npz``,
cached; ``out/error_vs_r.png``). ``out/error_vs_gamma.png`` and
``out/curves_best_<kind>.png`` (pattern 101: truth, default, best fixed ridge,
ridge_curve and group_curve).

    uv run python studies/regularisation/analyse.py --jobs 8
"""

from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run import (
    GRID_K,
    KINDS,
    OUT,
    PENALTY_VARIANT,
    R_ALL,
    SEED0,
    STRENGTHS,
    T,
    pattern,
    read_fits,
)

from smalti import Smalti, pl
from smalti.pl import CATEGORICAL

LABELS = {
    "a": "a  early stopping (default)",
    "b": "b  early stopping from 50, lr 0.003",
    "c": "c  last epoch, no penalty",
    "d": "d  ridge",
    "e": "e  group",
    "f": "f  smooth",
    "g": "g  ridge + smooth",
    "h": "h  ridge_curve",
    "i": "i  group_curve",
    "j": "j  mask, last epoch",
    "k": "k  mask + group (fixed)",
    "l": "l  mask, early stopping",
    "m": "m  mask half_width, last epoch",
    "n": "n  mask + group",
}
# variant -> its single strength
PENALTY = {v: name for name, v in PENALTY_VARIANT.items()} | {"k": "group", "n": "group"}
PENALISED = ["d", "e", "f", "g", "h", "i", "k", "n"]
SINGLE_FITS = ["a", "b", "c", "j", "l", "m"]  # one fit per pattern, no strength
ES = {"a": {}, "b": {"lr": 0.003, "select_from": 50}, "l": {}}  # early stopping options
METRICS = ["err_signal", "err_null", "I_rel_signal", "null_max_near", "null_max_all",
           "pnll_val", "pnll_test", "epoch"]  # fmt: skip
PAIR_ERR = [f"err_{a}{b}" for a, b in T.SIGNAL]
# 14 variants: the 8 colours of smalti.pl and 6 more
COLORS = dict(zip(LABELS, CATEGORICAL + ["#191919", "#8c564b", "#17becf", "#bcbd22",
                                        "#7f7f7f", "#9e0142"]))  # fmt: skip


def strengths_of(row) -> dict:
    """The Smalti keywords of a fit row: strengths > 0 and the mask."""
    out = {k: float(row[k]) for k in STRENGTHS if row[k] > 0}
    if row["mask"] != "none":
        out["mask_hard_core"] = row["mask"]
    return out


def fmt_strengths(s: dict) -> str:
    parts = [f"mask {v}" if k == "mask_hard_core" else f"{k} {v:g}" for k, v in s.items()]
    return ", ".join(parts) or "none"


# --------------------------------------------------------------------------
# 1. strength chosen on val


def select(fits: pd.DataFrame) -> pd.DataFrame:
    """One row per pattern, interaction and variant: the strength chosen on val."""
    idx = fits.groupby(["pattern", "kind", "variant"]).pnll_val.idxmin()
    return fits.loc[idx].sort_values(["kind", "variant", "pattern"]).reset_index(drop=True)


def summary(sel: pd.DataFrame) -> pd.DataFrame:
    cols = METRICS + PAIR_ERR
    g = sel.groupby(["kind", "variant"])[cols]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd"))
    out = out[[f"{m}_{s}" for m in cols for s in ("mean", "sd")]]
    out["n_patterns"] = sel.groupby(["kind", "variant"]).size()
    return out.reset_index()


def gamma_choice(sel: pd.DataFrame, grids: dict) -> pd.DataFrame:
    """How often each strength was chosen, and whether at the edge of the grid."""
    rows = []
    for (kind, v), d in sel[sel.variant.isin(PENALISED)].groupby(["kind", "variant"]):
        if v == "g":
            vals = [f"{r:g}/{s:g}" for r, s in zip(d.ridge, d.smooth)]
            edge = np.nan
        else:
            name = PENALTY[v]
            vals = [f"{x:g}" for x in d[name]]
            edge = float(np.isin(d[name], [min(grids[v]), max(grids[v])]).mean())
            if v == "k":
                edge = np.nan  # k is three fixed strengths, not a grid to choose from
        counts = pd.Series(vals).value_counts()
        rows.append({"kind": kind, "variant": v, "at the edge": edge,
                     "chosen (count)": ", ".join(f"{k} ({n})" for k, n in counts.items())})  # fmt: skip
    return pd.DataFrame(rows)


def plot_tradeoff(sel: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained", sharey=True)
    for ax, kind in zip(axes, KINDS):
        d = sel[sel.kind == kind]
        for v, label in LABELS.items():
            dv = d[d.variant == v]
            ax.scatter(dv.err_signal, dv.err_null, s=14, color=COLORS[v], alpha=0.45, lw=0)
            ax.scatter(dv.err_signal.mean(), dv.err_null.mean(), s=90, color=COLORS[v],
                       edgecolor="white", lw=1.2, label=label, zorder=3)  # fmt: skip
        ax.set_title(kind, loc="left", fontsize=10)
        ax.set_xlabel("signal pairs: mean L² distance to the truth")
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel("null pairs: mean L² norm of the false curve")
    axes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Strength chosen on val: error on the signals vs size of the false signals "
                 "(one dot per pattern, large: mean)", fontsize=10)  # fmt: skip
    fig.savefig(OUT / "error_tradeoff.png", dpi=150)
    plt.close(fig)


def plot_gamma(fits: pd.DataFrame) -> None:
    single = ["d", "e", "f", "h", "i", "n"]
    colors = dict(zip(KINDS, CATEGORICAL))
    fig, axes = plt.subplots(2, len(single), figsize=(3.6 * len(single), 6),
                             layout="constrained", sharex="col")  # fmt: skip
    for j, v in enumerate(single):
        name = PENALTY[v]
        d = fits[fits.variant == v]
        for kind in KINDS:
            g = d[d.kind == kind].groupby(name)
            for i, m in enumerate(["err_signal", "err_null"]):
                mean, sd = g[m].mean(), g[m].std()
                ax = axes[i, j]
                ax.plot(mean.index, mean, "o-", color=colors[kind], label=kind, lw=1.5, ms=4)
                ax.fill_between(mean.index, mean - sd, mean + sd, color=colors[kind], alpha=0.15,
                                lw=0)  # fmt: skip
        for i, m in enumerate(["err_signal", "err_null"]):
            for kind in KINDS:  # the unpenalised fit (c) as a reference line
                c = fits[(fits.variant == "c") & (fits.kind == kind)]
                axes[i, j].axhline(c[m].mean(), color=colors[kind], ls=":", lw=1)
            axes[i, j].set_xscale("log")
            axes[i, j].grid(alpha=0.3, lw=0.5)
        axes[0, j].set_title(f"{v}  {name}", loc="left", fontsize=10)
        axes[1, j].set_xlabel(f"strength ({name})")
    axes[0, 0].set_ylabel("signal pairs: L² distance")
    axes[1, 0].set_ylabel("null pairs: L² norm")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Error against the strength (mean ± sd over the patterns; dotted: no penalty, "
                 "last epoch)", fontsize=10)  # fmt: skip
    fig.savefig(OUT / "error_vs_gamma.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 2. fixed strength


def fixed_gamma(fits: pd.DataFrame) -> pd.DataFrame:
    """Means over the patterns at every fixed strength (no selection on val)."""
    keys = ["kind", "variant", *STRENGTHS, "mask"]
    out = fits.groupby(keys)[METRICS + PAIR_ERR].mean().reset_index()
    out["score"] = out.err_signal + out.err_null
    return out


def best_fixed(fixed: pd.DataFrame) -> pd.DataFrame:
    """Per variant the strength with the smallest score (mean over both interactions)."""
    keys = ["variant", *STRENGTHS, "mask"]
    pen = fixed[fixed.variant.isin(PENALISED)]
    score = pen.groupby(keys).score.mean().reset_index()
    best = score.loc[score.groupby("variant").score.idxmin()]
    out = best[keys].merge(fixed, on=keys)
    ref = fixed[fixed.variant.isin(SINGLE_FITS)]
    return pd.concat([ref, out], ignore_index=True).sort_values(["kind", "variant"])


# --------------------------------------------------------------------------
# where in r


def _profile(seed: int, kind: str, strengths: dict, opts: dict) -> np.ndarray:
    """(2, r) mean |phi_hat - phi| over the signal and the null pairs of one fit."""

    from smalti import set_threads

    set_threads(default=1)  # SMALTI_THREADS, if set
    sim, _, _ = pattern(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti(sim, T.domain, support=T.SUPPORT, hard_core={"cell": T.R0},
                    interaction=kind, basis=T.basis,  # the basis of the truth
                    **strengths)  # fmt: skip
    sm.fit(**opts)
    err = np.abs(sm.model.interaction.profile(R_ALL) - T.make_truth().profile(R_ALL))
    idx = {m: i for i, m in enumerate(T.MARKS)}
    sig = np.mean([err[:, idx[a], idx[b]] for a, b in T.SIGNAL], axis=0)
    null = np.mean([err[:, idx[a], idx[b]] for a, b in T.NULL], axis=0)
    return np.stack([sig, null])


def error_profiles(best: pd.DataFrame, seeds: list[int], jobs: int) -> dict:
    """``{(variant, kind): (2, r)}`` mean over the patterns; cached by the settings."""
    settings = {}
    for _, row in best.iterrows():
        if row.variant in ES:  # profiles of the fits without early stopping only
            continue
        opts = {"early_stopping": False}
        settings[(row.variant, row.kind)] = (strengths_of(row), opts)
    key = repr(sorted((k, sorted(v[0].items())) for k, v in settings.items())) + repr(seeds)
    path = OUT / "error_profiles.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"]) == key:
                return {tuple(str(n).split("__")): z[str(n)] for n in z["names"]}
    tasks = [(s, kind, st, opts) for (v, kind), (st, opts) in settings.items() for s in seeds]
    with ProcessPoolExecutor(max(jobs, 1)) as ex:
        res = list(ex.map(_profile, *zip(*tasks)))
    out, k = {}, 0
    for v, kind in settings:
        out[(v, kind)] = np.mean(res[k : k + len(seeds)], axis=0)
        k += len(seeds)
    arrays = {f"{v}__{kind}": a for (v, kind), a in out.items()}
    np.savez(path, key=key, names=list(arrays), **arrays)
    return out


def plot_error_vs_r(profiles: dict, best: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4), layout="constrained", sharex=True)
    for j, kind in enumerate(KINDS):
        for (v, k), prof in profiles.items():
            if k != kind or v == "n":  # n: as k, with the strength chosen per pattern
                continue
            row = best[(best.variant == v) & (best.kind == kind)].iloc[0]
            label = f"{LABELS[v].split('  ')[1]} ({fmt_strengths(strengths_of(row))})"
            ls = ":" if v == "c" else ("--" if v in ("j", "k", "m") else "-")
            for i in range(2):
                axes[i, j].plot(R_ALL, prof[i], color=COLORS[v], lw=1.6, ls=ls, label=label)
        axes[0, j].set_title(f"{kind}: signal pairs", loc="left", fontsize=10)
        axes[1, j].set_title(f"{kind}: null pairs", loc="left", fontsize=10)
        axes[1, j].set_xlabel("distance r (µm)")
        for i in range(2):
            axes[i, j].grid(alpha=0.3, lw=0.5)
            axes[i, j].axvspan(T.R0, 15.0, color="0.93", lw=0)
    for i in range(2):
        axes[i, 0].set_ylabel("mean |φ̂(r) − φ(r)|")
    axes[0, 1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.0))
    fig.suptitle("Where the errors lie: best fixed strength of every penalty (dashed: with the "
                 "hard-core mask), mean over 10 patterns and the pairs (grey: r0 to 15 µm)",
                 fontsize=10)  # fmt: skip
    fig.savefig(OUT / "error_vs_r.png", dpi=150)
    plt.close(fig)


def plot_curves(best: pd.DataFrame, kind: str, variants: list[str], name: str, title: str):
    """Pattern SEED0: the truth and the given variants at their best fixed strength."""
    sim, _, _ = pattern(SEED0)
    models = {"truth": T.make_truth()}
    for v in variants:
        row = best[(best.variant == v) & (best.kind == kind)].iloc[0]
        st = strengths_of(row)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sm = Smalti(sim, T.domain, support=T.SUPPORT, hard_core={"cell": T.R0},
                        interaction=kind, basis=T.basis,  # the basis of the truth
                        **st)  # fmt: skip
        sm.fit(**ES.get(v, {"early_stopping": False}))
        models[LABELS[v].split("  ")[1] + (f" ({fmt_strengths(st)})" if st else "")] = sm
    fig = pl.compare_interaction(models, T.PAIRS, ncols=5, hard_core=T.HARD_CORE)
    fig.legends[0].set_title(f"pattern {SEED0}, {kind}: {title}", prop={"size": 10})
    fig.savefig(OUT / f"{name}_{kind}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    from run import GRIDS

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    fits = read_fits()
    seeds = sorted(fits.pattern.unique())
    grids = {v: GRIDS[name] for v, name in PENALTY.items()} | {"k": GRID_K}

    sel = select(fits)
    sel.to_csv(OUT / "selected.csv", index=False)
    summ = summary(sel)
    summ.to_csv(OUT / "summary.csv", index=False)
    show = ["kind", "variant"] + [f"{m}_mean" for m in METRICS] + ["n_patterns"]
    with pd.option_context("display.width", 220):
        print("1. strength chosen on val\n")
        print(summ[show].round(3).to_string(index=False))
        print()
        print(gamma_choice(sel, grids).to_string(index=False))
    plot_tradeoff(sel)
    plot_gamma(fits)

    fixed = fixed_gamma(fits)
    fixed.to_csv(OUT / "fixed_gamma.csv", index=False)
    best = best_fixed(fixed)
    best.to_csv(OUT / "best_fixed.csv", index=False)
    cols = ["kind", "variant", *STRENGTHS, "mask", "score", "err_signal", "err_null", "I_rel_signal",
            "null_max_near", "null_max_all", *PAIR_ERR, "pnll_val", "pnll_test"]  # fmt: skip
    with pd.option_context("display.width", 250):
        print("\n2. best fixed strength per penalty (a and c for reference)\n")
        print(best[cols].round(3).to_string(index=False))

    profiles = error_profiles(best, seeds, args.jobs)
    plot_error_vs_r(profiles, best)
    bands = {"r0-15": R_ALL <= 15, "15-40": (R_ALL > 15) & (R_ALL <= 40),
             "40-90": (R_ALL > 40) & (R_ALL <= 90), "90-120": R_ALL > 90}  # fmt: skip
    rows = []
    for (v, kind), prof in profiles.items():
        for i, part in enumerate(["signal", "null"]):
            rows.append({"variant": v, "kind": kind, "pairs": part}
                        | {b: float(prof[i][m].mean()) for b, m in bands.items()})  # fmt: skip
    where = pd.DataFrame(rows).sort_values(["pairs", "kind", "variant"])
    where.to_csv(OUT / "error_by_r.csv", index=False)
    with pd.option_context("display.width", 200):
        print("\nmean |phi_hat - phi| in bands of r (best fixed strengths)\n")
        print(where.round(4).to_string(index=False))
    for kind in KINDS:
        plot_curves(best, kind, ["a", "d", "h", "i"], "curves_best",
                    "the default and the best fixed strength of three penalties")  # fmt: skip
        plot_curves(best, kind, ["c", "j", "k"], "curves_mask",
                    "no penalty without and with the hard-core mask, and mask + group")  # fmt: skip
    print(f"\nfigures in {OUT}")


if __name__ == "__main__":
    main()
