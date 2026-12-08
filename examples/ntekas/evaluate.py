"""Checking the saved Ntekas models with `smalti.evaluate`.

The models of ``fit_latent.py`` (``out/model_region_emb.pt``, Region with the
embedding interaction, and ``out/model_latent_rec_emb.pt``, Latent-rec with
the embedding interaction) on the reference split, loaded into `Smalti` as in
``fit_smalti.py`` (no refit). Three checks:

1. Run times of the statistics on all 48k points of the section.
2. Mark accuracy on the test part, per block and per compartment, against the
   base rate and against nb68 of st-analysis (seed 0: CE cell 2.354, accuracy
   0.362; CE genus 1.795, accuracy 0.439).
   Then the block prediction (cell or microbe) where both are allowed
   (`block_accuracy`, by compartment: the tissue) and the type accuracy over
   all allowed types (``within="all"``) next to the block-wise one.
3. G and g of all cells, all microbes and the four pairs of
   ``fit_latent.py``'s interaction_check, the fit part against ``N_SIM``
   simulations of each model (joint chains of ``N_SWEEPS`` sweeps, burn-in
   ``BURN_IN``), with global rank envelopes. The simulations are cached in
   ``out/evaluate_sims_<model>.npz``.

Writes ``out/plots/evaluate_G.png``, ``out/plots/evaluate_pcf.png``,
``out/plots/evaluate_marks.png`` and the tables ``out/evaluate_*.csv``:

    uv run python examples/ntekas/evaluate.py [--n-sim 19] [--jobs 8] [--marks-only]
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import latent_covariates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from smalti import LATENT_NB68, Domain, PointPattern, Smalti, pl
from smalti.evaluate import (
    k_function,
    l_function,
    nearest_neighbour_G,
    pair_correlation,
    simulate_many,
)
from smalti.model import RadialBasis
from smalti.pl import CATEGORICAL, TEXT, TEXT_2
from smalti.pp import Split

SECTION = "GSM8516368"
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
PLOTS = OUT / "plots"
FRACS = {"fit": 0.5, "val": 0.2, "test": 0.3}
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
N_SWEEPS, BURN_IN = 300, 150
PAIRS = [
    ("block:cell", "block:cell"),
    ("block:microbe", "block:microbe"),
    ("Mesothelial cells", "TA cells"),
    ("Immature Enterocytes 1", "Duncaniella"),
    ("Barnesiella", "Barnesiella"),
    ("Duncaniella", "Duncaniella"),
]
NB68 = {"cell": {"cross_entropy": 2.354, "accuracy": 0.362},
        "microbe": {"cross_entropy": 1.795, "accuracy": 0.439}}  # fmt: skip


def load_data():
    df = pd.read_parquet(DATA / f"{SECTION}_points_ref.parquet")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # duplicate coordinates are expected
        pp = PointPattern.from_dataframe(df, "x_um", "y_um", "mark", block="block", name=SECTION)
    with np.load(DATA / f"{SECTION}_domain.npz") as z:
        domain = Domain.from_labels(
            z["labels"],
            px_um=float(z["px_um"]),
            origin=tuple(z["origin"]),
            names={int(k): v for k, v in json.loads(str(z["names"])).items()},
            name=SECTION,
        )
    split = Split(pp, df.part_ref.map({s: k for k, s in enumerate(FRACS)}).to_numpy(),
                  tuple(FRACS), FRACS, seed=None)  # fmt: skip
    return pp, domain, split


def covariates(quad, split):
    # the 11 nb68 channels, density included: the saved reference fits were fitted
    # on them (reproduction only; the default is without, see latent_covariates.py)
    return latent_covariates.covariates(quad, split, with_density=True)


def load_models(pp, domain, split) -> dict[str, Smalti]:
    # the basis of smalti 0.1, with which the saved models were fitted
    common = {"hard_core": {"cell": 8.4}, "split": split, "basis": RadialBasis.quadratic(120.0, 8)}
    setups = {
        "Region (embedding)": ({}, "model_region_emb.pt"),
        "Latent-rec (embedding)": (
            {"intensity": "latent", "covariates": covariates,
             "latent_kw": LATENT_NB68 | {"private_dims": {"microbe": 16}, "private_hidden": (32,)}},
            "model_latent_rec_emb.pt",
        ),
    }  # fmt: skip
    models = {}
    for label, (kw, saved) in setups.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sm = Smalti(pp, domain, SUPPORT, **common, **kw)
        sm.model.load_state_dict(torch.load(OUT / saved))
        sm.model.eval()
        models[label] = sm
    return models


def slug(label: str) -> str:
    return label.split(" ")[0].lower().replace("-", "_")


# -- 1. run times ------------------------------------------------------------------ #
def timings(pp, domain) -> pd.DataFrame:
    rows = []
    funcs = {"G (border)": (nearest_neighbour_G, {}),
             "K (translation)": (k_function, {}), "L (translation)": (l_function, {}),
             "g (translation)": (pair_correlation, {}), "K (border)": (k_function, {"correction": "border"})}  # fmt: skip
    for name, (f, kw) in funcs.items():
        for pair in PAIRS:
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = f(pp, domain, SUPPORT, [pair], **kw)
            rows.append({"statistic": name, "pair": f"{pair[0]} × {pair[1]}",
                         "n_a": int(out.n_a.iloc[0]), "n_b": int(out.n_b.iloc[0]),
                         "r_max": float(out.r.max()), "seconds": time.perf_counter() - t0})  # fmt: skip
    return pd.DataFrame(rows)


# -- 2. mark accuracy ------------------------------------------------------------- #
def marks(models, within: str = "block") -> pd.DataFrame:
    frames = []
    for label, sm in models.items():
        acc = sm.mark_accuracy("test", by="compartment", within=within)
        frames.append(acc.assign(model=label).reset_index())
    tab = pd.concat(frames, ignore_index=True)
    # the base rate is the same for both models; keep it once
    base = tab[tab.predictor == "base rate"].drop_duplicates(["block", "compartment"])
    base = base.assign(model="base rate (fit shares)")
    return pd.concat([tab[tab.predictor == "model"], base], ignore_index=True).drop(
        columns="predictor"
    )


def blocks(models) -> pd.DataFrame:
    """Block prediction (cell or microbe) where both are allowed (the tissue)."""
    frames = []
    for label, sm in models.items():
        acc = sm.block_accuracy("test", by="compartment").reset_index()
        frames.append(acc.assign(model=label))
    tab = pd.concat(frames, ignore_index=True)
    base = tab[tab.predictor == "base rate"].drop_duplicates(["compartment"])
    base = base.assign(model="base rate (fit shares)")
    return pd.concat([tab[tab.predictor == "model"], base], ignore_index=True).drop(
        columns="predictor"
    )


def plot_marks(tab: pd.DataFrame) -> None:
    order = ["Region (embedding)", "Latent-rec (embedding)", "base rate (fit shares)"]
    groups = [(b, c) for b in ("cell", "microbe") for c in ("all", "tissue", "lumen")
              if ((tab.block == b) & (tab.compartment == c)).any()]  # fmt: skip
    metrics = [("accuracy", "accuracy"), ("balanced_accuracy", "balanced accuracy"),
               ("top_5", "top-5 accuracy"), ("cross_entropy", "cross entropy (nats)")]  # fmt: skip
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 3.8), layout="constrained")
    x = np.arange(len(groups))
    w = 0.26
    for ax, (col, name) in zip(axes, metrics):
        for k, m in enumerate(order):
            vals = [float(tab[(tab.model == m) & (tab.block == b) & (tab.compartment == c)][col]
                          .iloc[0]) for b, c in groups]  # fmt: skip
            color = CATEGORICAL[k] if k < 2 else "#c8c8c8"
            ax.bar(x + (k - 1) * w, vals, w, color=color, label=m)
        if col in ("accuracy", "cross_entropy"):
            for j, (b, c) in enumerate(groups):
                if c == "all":
                    ax.plot([j - 1.5 * w, j + 1.5 * w], [NB68[b][col]] * 2, color=TEXT, lw=1.2,
                            ls="--", label="nb68 (seed 0)" if j == 0 else None)  # fmt: skip
        ax.set_xticks(x, [f"{b}\n{c}" for b, c in groups], fontsize=8)
        ax.set_title(name, loc="left", fontsize=10, color=TEXT)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=TEXT_2)
        ax.grid(axis="y", color="#ececec")
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"{SECTION}: type prediction p(c | u) on the test part", x=0.01, ha="left",
                 fontsize=11)  # fmt: skip
    fig.savefig(PLOTS / "evaluate_marks.png", dpi=150)
    plt.close(fig)


# -- 3. envelopes ------------------------------------------------------------------ #
def simulations(sm: Smalti, label: str, n_sim: int, jobs: int) -> list[PointPattern]:
    cache = OUT / f"evaluate_sims_{slug(label)}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if int(z["n_sim"]) == n_sim and int(z["n_sweeps"]) == N_SWEEPS:
                sizes = z["sizes"]
                xy = np.split(z["xy"], np.cumsum(sizes)[:-1])
                mark = np.split(z["mark"], np.cumsum(sizes)[:-1])
                vocab = sm.split.fit.vocab
                return [PointPattern(a, b, vocab, name=SECTION) for a, b in zip(xy, mark)]
    t0 = time.perf_counter()
    sims, traces = simulate_many(sm, n_sim, seed=0, n_jobs=jobs, return_traces=True,
                                 n_sweeps=N_SWEEPS, burn_in=BURN_IN)  # fmt: skip
    print(f"  {label}: {n_sim} chains in {time.perf_counter() - t0:.0f} s; points "
          f"{np.mean([p.n for p in sims]):,.0f} ± {np.std([p.n for p in sims]):,.0f} "
          f"(fit part {sm.split.fit.n:,})", flush=True)  # fmt: skip
    pd.concat([t.assign(chain=k) for k, t in enumerate(traces)]).to_csv(
        OUT / f"evaluate_traces_{slug(label)}.csv", index=False
    )
    np.savez(cache, n_sim=n_sim, n_sweeps=N_SWEEPS, sizes=[p.n for p in sims],
             xy=np.concatenate([p.xy for p in sims]), mark=np.concatenate([p.mark for p in sims]))  # fmt: skip
    return sims


def plot_envelopes(stat_name: str, curves: dict, tests: dict, n_obs: int, n_sim: int) -> None:
    if stat_name == "pcf":  # g is noisy for sparse types: from 1 µm on
        fig = pl.envelope(curves, tests, ncols=3, r_min=1.0)
    else:
        fig = pl.envelope(curves, tests, ncols=3)
    fig.suptitle(f"{SECTION}: {'G(r)' if stat_name == 'G' else 'g(r)'} of the fit part "
                 f"({n_obs:,} points) against {n_sim} simulations per model",
                 x=0.01, ha="left", fontsize=11)  # fmt: skip
    fig.savefig(PLOTS / f"evaluate_{stat_name}.png", dpi=150)
    plt.close(fig)


def replot(n_sim: int) -> None:
    """Redraw the figures from the saved tables."""
    plot_marks(pd.read_csv(OUT / "evaluate_marks.csv"))
    for stat_name in ("G", "pcf"):
        c = pd.read_csv(OUT / f"evaluate_curves_{stat_name}.csv")
        t = pd.read_csv(OUT / f"evaluate_tests_{stat_name}.csv")
        labels = list(dict.fromkeys(t.model))
        curves = {m: c[c.model == m] for m in labels}
        tests = {m: t[t.model == m] for m in labels}
        plot_envelopes(stat_name, curves, tests, load_data()[2].fit.n, n_sim)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-sim", type=int, default=19)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--replot", action="store_true", help="redraw the envelopes from the tables")
    ap.add_argument("--marks-only", action="store_true", help="sections 1 and 2 only")
    args = ap.parse_args()
    PLOTS.mkdir(parents=True, exist_ok=True)
    if args.replot:
        replot(args.n_sim)
        return
    pp, domain, split = load_data()
    models = load_models(pp, domain, split)

    if not args.marks_only:
        print(f"1. statistics on all {pp.n:,} points (default r, 0.5-µm steps)")
        tt = timings(pp, domain)
        tt.to_csv(OUT / "evaluate_timings.csv", index=False)
        print(tt.pivot_table(index="pair", columns="statistic", values="seconds", sort=False)
              .round(2).to_string())  # fmt: skip

    print("\n2. mark accuracy on the test part")
    tab = marks(models)
    tab.to_csv(OUT / "evaluate_marks.csv", index=False)
    cols = ["model", "block", "compartment", "n", "accuracy", "balanced_accuracy", "top_1",
            "top_3", "top_5", "cross_entropy", "n_types", "n_predicted"]  # fmt: skip
    with pd.option_context("display.width", 200):
        print(tab[cols].round(4).to_string(index=False))
    print("nb68 seed 0: " + "; ".join(f"{b}: CE {v['cross_entropy']}, accuracy {v['accuracy']}"
                                      for b, v in NB68.items()))  # fmt: skip
    plot_marks(tab)

    print("\n   block prediction (cell or microbe) on the test part, where both are allowed")
    bt = blocks(models)
    bt.to_csv(OUT / "evaluate_blocks.csv", index=False)
    bcols = ["model", "compartment", "n", "share_ambiguous", "accuracy", "balanced_accuracy",
             "recall_cell", "recall_microbe", "cross_entropy"]  # fmt: skip
    with pd.option_context("display.width", 200):
        print(bt[bcols].round(4).to_string(index=False))

    print("\n   type prediction over all allowed types (within='all') against within='block'")
    ta = marks(models, within="all")
    ta.to_csv(OUT / "evaluate_marks_all.csv", index=False)
    both = tab.merge(ta, on=["model", "block", "compartment"], suffixes=("_block", "_all"))
    show = ["model", "block", "compartment", "n_block", "accuracy_block", "accuracy_all",
            "balanced_accuracy_block", "balanced_accuracy_all", "cross_entropy_block",
            "cross_entropy_all"]  # fmt: skip
    with pd.option_context("display.width", 250):
        print(both[show].round(4).to_string(index=False))
    if args.marks_only:
        return

    print(f"\n3. envelopes: {args.n_sim} simulations per model, {N_SWEEPS} sweeps, "
          f"burn-in {BURN_IN}, {args.jobs} processes")  # fmt: skip
    if args.estimate_only:
        for label, sm in models.items():
            t0 = time.perf_counter()
            simulate_many(sm, 1, seed=99, n_sweeps=N_SWEEPS, burn_in=BURN_IN)
            s = time.perf_counter() - t0
            print(f"  {label}: one chain {s:.0f} s -> {args.n_sim} chains on {args.jobs} "
                  f"processes about {s * np.ceil(args.n_sim / args.jobs) / 60:.0f} min")  # fmt: skip
        return
    sims = {label: simulations(sm, label, args.n_sim, args.jobs) for label, sm in models.items()}
    obs = split.fit
    for stat_name, func in (("G", nearest_neighbour_G), ("pcf", pair_correlation)):
        curves, tests = {}, {}
        for label, sm in models.items():
            t0 = time.perf_counter()
            c, t = sm.envelope(stat_name, PAIRS, simulated=sims[label])
            curves[label], tests[label] = c, t
            print(f"  {stat_name}, {label}: {time.perf_counter() - t0:.0f} s")
        both = pd.concat([t.assign(model=m) for m, t in tests.items()], ignore_index=True)
        both.to_csv(OUT / f"evaluate_tests_{stat_name}.csv", index=False)
        pd.concat([c.assign(model=m) for m, c in curves.items()]).to_csv(
            OUT / f"evaluate_curves_{stat_name}.csv", index=False
        )
        with pd.option_context("display.width", 200):
            print(both[["model", "type_a", "type_b", "p", "p_liberal", "p_conservative", "p_bh",
                        "significant"]].to_string(index=False))  # fmt: skip
        plot_envelopes(stat_name, curves, tests, obs.n, args.n_sim)
    print(f"\nwrote {PLOTS}/evaluate_*.png and {OUT}/evaluate_*.csv")


if __name__ == "__main__":
    main()
