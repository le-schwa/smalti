"""Latent-rec with and without the density channels, against Region.

After the identifiability study (``studies/identifiability``) the two log
density channels (``mic:logdens``, ``cell:logdens``, smoothed counts of the
fit points) were removed from smalti's defaults. How much does that change
the Ntekas fit? Three configurations on the reference split, seeds 0, 1, 2,
otherwise as ``run.py`` (embedding interaction, hard core 8.4 µm, 500 epochs,
early stopping), with the current defaults (``LATENT_DEFAULTS``: mark
cross-entropy 5, not class-balanced; the interaction seed is ``seed + 2``):

    D  Latent-rec on the 11 nb68 channels (density included)
    N  Latent-rec on the 9 channels without density
    R  Region

Reports (``out/nodens/``): val and test PNLL; cell accuracy and the L1 gap of
fitted and observed type shares (as ``analyse.py``); `interaction_strength`
(sizes as in ``examples/ntekas``) in contact diameters (1, 5), (1, 2) and
(2, 5), and the Spearman correlation over the 595 pairs of the seed means (D
against N, N against R, and seed against seed within a configuration as the
noise floor); the G envelope of Mesothelial x TA cells (39 simulations of the
seed-0 fit) for D, N and R.

    uv run python studies/latent/nodens.py --jobs 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))
sys.path.insert(0, str(HERE))

OUT = HERE / "out" / "nodens"
FITS = OUT / "fits"
SEEDS = (0, 1, 2)
CONFIGS = ("D", "N", "R")
LATENT_KW = {"mark_siren_w0": 5.0,  # SIREN mark net, the default before 0.2.0
             "private_dims": {"microbe": 16}, "private_hidden": (32,),
             "recon_channels": None}  # reconstruction weight 1, as in smalti 0.1  # fmt: skip
WINDOWS = {"1-5": (1.0, 5.0), "1-2": (1.0, 2.0), "2-5": (2.0, 5.0)}
PAIR = ("Mesothelial cells", "TA cells")
N_SIM = 39


def build(config: str, seed: int):
    import latent_covariates
    from evaluate import SUPPORT, load_data

    from smalti import Smalti

    pp, domain, split = load_data()
    from smalti.model import RadialBasis

    # the basis of smalti 0.1 (R = 120 µm), with which the results were made
    kw = {"hard_core": {"cell": 8.4}, "split": split, "seed": seed,
          "basis": RadialBasis.quadratic(120.0, 8)}  # fmt: skip
    if config in ("D", "N"):
        cov = partial(latent_covariates.covariates, with_density=config == "D")
        kw |= {"intensity": "latent", "covariates": cov, "latent_kw": LATENT_KW}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti(pp, domain, SUPPORT, **kw)


def path(config: str, seed: int) -> Path:
    return FITS / f"{config}_s{seed}.pt"


def fit_one(config: str, seed: int) -> tuple[str, int, float]:

    from smalti import set_threads

    set_threads(default=2)  # SMALTI_THREADS, if set
    t0 = time.perf_counter()
    sm = build(config, seed)
    sm.fit()
    FITS.mkdir(parents=True, exist_ok=True)
    sm.save(path(config, seed))
    return config, seed, time.perf_counter() - t0


def load(config: str, seed: int):
    from smalti import Smalti

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti.load(path(config, seed))


def one(config: str, seed: int, sz: dict) -> dict:
    """Every per-fit number: PNLL, cell accuracy, shares, strengths in the windows."""

    from smalti import compare, set_threads

    set_threads(default=2)  # SMALTI_THREADS, if set
    sm = load(config, seed)
    pn = sm.pnll(["val", "test"])
    acc = sm.mark_accuracy("test").reset_index()
    cell = acc[(acc.block == "cell") & (acc.compartment == "all")].set_index("predictor")
    row = {"config": config, "seed": seed, "pnll_val": pn["val"], "pnll_test": pn["test"],
           "best_epoch": int(sm.trace_.epoch[sm.trace_.best].iloc[0]),
           "cell_acc": cell.loc["model", "accuracy"],
           "cell_bal_acc": cell.loc["model", "balanced_accuracy"],
           "cell_acc_base": cell.loc["base rate", "accuracy"]}  # fmt: skip
    # fitted against observed type shares per block and compartment (L1), as analyse.py
    f = sm.fields()
    fit = sm.split.fit
    comp = np.array([sm.domain.names.get(int(k), "none") for k in sm.domain.label_at(fit.xy)])
    for b in fit.blocks:
        in_block = fit.point_block == fit.blocks.index(b)
        for c in sorted(set(f.compartment)):
            pts = in_block & (comp == c)
            nodes = (f.compartment == c).to_numpy()
            cols = [f"p:{bb}:{m}" for bb, m in fit.vocab if bb == b]
            if not pts.any() or not nodes.any() or not np.isfinite(f.loc[nodes, cols[0]]).all():
                continue
            l1 = 0.0
            for k, (bb, m) in enumerate(fit.vocab):
                if bb != b:
                    continue
                obs = float((fit.mark[pts] == k).mean())
                l1 += abs(float(f.loc[nodes, f"p:{b}:{m}"].mean()) - obs)
            row[f"L1_{b}_{c}"] = l1
    strengths = []
    for w, win in WINDOWS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = compare.interaction_strength(sm, sizes=sz, window=win, hard_core=sm.hard_core)
        strengths.append(s[["block_a", "mark_a", "block_b", "mark_b", "mean"]]
                         .assign(config=config, seed=seed, window=w))  # fmt: skip
    return {"row": row, "strength": pd.concat(strengths, ignore_index=True)}


def spearman(strength: pd.DataFrame) -> pd.DataFrame:
    keys = ["block_a", "mark_a", "block_b", "mark_b"]
    rows = []
    for w in WINDOWS:
        s = strength[strength.window == w]
        means = s.groupby(["config", *keys])["mean"].mean().unstack("config")
        for a, b in (("D", "N"), ("N", "R"), ("D", "R")):
            rows.append({"window": w, "comparison": f"{a} vs {b} (seed means)",
                         "rho": stats.spearmanr(means[a], means[b]).statistic,
                         "n_pairs": len(means)})  # fmt: skip
        per = s.pivot_table(index=keys, columns=["config", "seed"], values="mean")
        for c in ("D", "N"):  # R: the interaction seed differs, so do its fits
            rhos = [stats.spearmanr(per[(c, i)], per[(c, j)]).statistic
                    for i, j in combinations(SEEDS, 2)]  # fmt: skip
            rows.append({"window": w, "comparison": f"{c} seed vs seed (mean of 3)",
                         "rho": float(np.mean(rhos)), "n_pairs": len(per)})  # fmt: skip
        rhos = [stats.spearmanr(per[("R", i)], per[("R", j)]).statistic
                for i, j in combinations(SEEDS, 2)]  # fmt: skip
        rows.append({"window": w, "comparison": "R seed vs seed (mean of 3)",
                     "rho": float(np.mean(rhos)), "n_pairs": len(per)})  # fmt: skip
    return pd.DataFrame(rows)


def envelopes(jobs: int) -> pd.DataFrame:
    from evaluate import BURN_IN, N_SWEEPS

    from smalti import PointPattern, pl
    from smalti.evaluate import simulate_many

    curves, tests = {}, []
    for c in CONFIGS:
        sm = load(c, 0)
        cache = OUT / f"sims_{c}.npz"
        if cache.exists():
            with np.load(cache) as z:
                cuts = np.cumsum(z["sizes"])[:-1]
                sims = [PointPattern(a, b, sm.split.fit.vocab)
                        for a, b in zip(np.split(z["xy"], cuts), np.split(z["mark"], cuts))]  # fmt: skip
        else:
            t0 = time.perf_counter()
            sims = simulate_many(sm, N_SIM, seed=0, n_jobs=jobs, n_sweeps=N_SWEEPS,
                                 burn_in=BURN_IN)  # fmt: skip
            np.savez(cache, sizes=[p.n for p in sims], xy=np.concatenate([p.xy for p in sims]),
                     mark=np.concatenate([p.mark for p in sims]))  # fmt: skip
            print(f"  {c}: {N_SIM} simulations in {time.perf_counter() - t0:.0f} s", flush=True)
        cv, ts = sm.envelope("G", [PAIR], simulated=sims)
        curves[c] = cv
        tests.append(ts.assign(config=c))
    fig = pl.envelope(curves, None, ncols=1)
    fig.set_size_inches(8.5, 5.5)
    fig.suptitle(f"G(r) {PAIR[0]} x {PAIR[1]}: fit part against {N_SIM} simulations "
                 "(seed-0 fit); D with, N without density channels, R Region",
                 x=0.01, ha="left", fontsize=10)  # fmt: skip
    fig.savefig(OUT / "envelope_G_mesothel_ta.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return pd.concat(tests, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--no-envelopes", action="store_true")
    args = ap.parse_args()
    # parallel fits share the cores (3 latent Ntekas fits x 4 threads were the
    # fastest on 12 cores and 17 GB; benchmarks/threads.py); SMALTI_THREADS wins
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(args.jobs)))
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(c, s) for c in CONFIGS for s in SEEDS if not path(c, s).exists()]
    print(f"{len(tasks)} fits to do", flush=True)
    with ProcessPoolExecutor(max(1, min(args.jobs, len(tasks) or 1))) as ex:
        for f in as_completed([ex.submit(fit_one, *t) for t in tasks]):
            c, s, sec = f.result()
            print(f"  {c} seed {s}: {sec:.0f} s", flush=True)

    from analyse import sizes

    sz = sizes()
    with ProcessPoolExecutor(max(1, args.jobs)) as ex:
        res = list(ex.map(one, *zip(*[(c, s, sz) for c in CONFIGS for s in SEEDS])))
    rows = pd.DataFrame([r["row"] for r in res])
    strength = pd.concat([r["strength"] for r in res], ignore_index=True)
    rows.to_csv(OUT / "per_fit.csv", index=False)
    strength.to_csv(OUT / "strength.csv", index=False)
    summary = rows.drop(columns="seed").groupby("config", sort=False).agg(["mean", "std"])
    summary.to_csv(OUT / "summary.csv")
    rho = spearman(strength)
    rho.to_csv(OUT / "spearman.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summary.round(4).T.to_string())
        print(rho.round(3).to_string(index=False))
    if not args.no_envelopes:
        tests = envelopes(args.jobs)
        tests.to_csv(OUT / "envelope_G_mesothel_ta.csv", index=False)
        print(tests[["config", "p", "p_liberal", "p_conservative", "n_sim"]].to_string(index=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
