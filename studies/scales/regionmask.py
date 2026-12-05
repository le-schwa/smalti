"""Part D again with the trend smoothed within the regions (``_regionmask``).

`TrendSmoother` used to smooth ``log lambda_c`` over a type's whole support;
the microbes' support spans lumen and tissue, so their density jump at the
lumen boundary was smeared into the tissue. It now smooths within every
region of the domain (the boundaries stay sharp). This script refits Latent
(no density channels, current defaults, ``R = 90`` µm) with the corrected
smoothing, as Part D (``run.py``, ``analyse.py``); nothing in ``out/`` of the
earlier runs is overwritten: fits go to ``out/fits_regionmask/``, results to
``out/*_regionmask.*``.

``--check``: one fit, ell = 150 µm, seed 0: val and test PNLL, cell accuracy,
correlation length of the cell trend (as A1), 5 simulations (default sweeps,
all cores) with the mean count per block against the fit part.

``--grid``: ell in {150, 250} µm x seeds 0, 1, 2 (3 processes), then per
configuration as Part D: PNLL, cell accuracy, seed-vs-seed Spearman of I_rel
in the short and long windows (capped at R), correlation length, G envelope
of Mesothelial x TA cells (39 simulations of the seed-0 fit), mean simulated
count per block; Latent without smoothing and Region at R = 90 from Part D
(``out/d_per_fit.csv``, ``out/d_spearman.csv``) for comparison.

    caffeinate -i uv run python studies/scales/regionmask.py --check
    caffeinate -i uv run python studies/scales/regionmask.py --grid
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyse as A
import run as R

OUT = R.OUT
FITS = OUT / "fits_regionmask"
R_MAX = 90.0
ELLS = (150.0, 250.0)
N_CHECK_SIM = 5


def path(ell: float, seed: int) -> Path:
    return FITS / f"L_R{int(R_MAX)}_ell{int(ell)}_s{seed}.pt"


def fit_one(ell: float, seed: int) -> tuple[float, int, float]:
    from smalti import set_threads

    set_threads()  # SMALTI_THREADS, if set; else torch's default
    t0 = time.perf_counter()
    sm = R.build("L", R_MAX, seed, ell)
    sm.fit()
    FITS.mkdir(parents=True, exist_ok=True)
    sm.save(path(ell, seed))
    return ell, seed, time.perf_counter() - t0


def load(ell: float, seed: int):
    from smalti import Smalti

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti.load(path(ell, seed))


def observed_counts(sm) -> dict:
    fit = sm.split.fit
    return {b: int((fit.point_block == i).sum()) for i, b in enumerate(fit.blocks)}


def sim_counts(sims, sm) -> dict:
    fit = sm.split.fit
    return {b: float(np.mean([(q.point_block == i).sum() for q in sims]))
            for i, b in enumerate(fit.blocks)}  # fmt: skip


def metrics(sm) -> dict:
    pn = sm.pnll(["val", "test"])
    acc = sm.mark_accuracy("test").loc[("cell", "all", "model"), "accuracy"]
    cur, _ = A.trend_correlogram(sm)
    return {"pnll_val": pn["val"], "pnll_test": pn["test"], "cell_acc": float(acc),
            "length_cell_um": A.length(cur["cell"])}  # fmt: skip


def check() -> None:
    from smalti.evaluate import simulate_many

    ell, seed = 150.0, 0
    if not path(ell, seed).exists():
        *_, sec = fit_one(ell, seed)
        print(f"fit: {sec:.0f} s", flush=True)
    sm = load(ell, seed)
    row = {"ell": ell, "seed": seed} | metrics(sm)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sims = simulate_many(sm, N_CHECK_SIM, seed=0)  # all cores, default sweeps
    obs, sim = observed_counts(sm), sim_counts(sims, sm)
    for b in obs:
        row[f"obs_n_{b}"] = obs[b]
        row[f"sim_n_{b}"] = sim[b]
        row[f"sim_ratio_{b}"] = sim[b] / obs[b]
    row["sim_seconds"] = time.perf_counter() - t0
    out = pd.DataFrame([row])
    out.to_csv(OUT / "check_regionmask.csv", index=False)
    print(out.T.to_string(header=False))
    ok = row["pnll_test"] <= 10.027 + 0.05 and abs(row["sim_ratio_microbe"] - 1) <= 0.2
    print("decision:", "PASS (continue with --grid)" if ok else "STOP")


def grid(jobs: int) -> None:
    from scipy import stats

    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(jobs)))
    tasks = [(e, s) for e in ELLS for s in R.SEEDS if not path(e, s).exists()]
    print(f"{len(tasks)} fits to do, {jobs} processes", flush=True)
    with ProcessPoolExecutor(max(1, min(jobs, len(tasks) or 1))) as ex:
        for f in as_completed([ex.submit(fit_one, *t) for t in tasks]):
            e, s, sec = f.result()
            print(f"  ell={e:g} seed {s}: {sec:.0f} s", flush=True)
    os.environ.pop("SMALTI_THREADS", None)  # envelopes: 1 thread per worker, all cores

    sz = A.sizes()
    rows, rho_rows, curves = [], [], {}
    sims_dir = OUT / "d_sims_regionmask"
    sims_dir.mkdir(parents=True, exist_ok=True)
    for ell in ELLS:
        label = f"latent, ell = {int(ell)} (region mask)"
        per_seed = {}
        for s in R.SEEDS:
            sm = load(ell, s)
            per_seed[s] = A.strengths(sm, sz, R_MAX)
            row = {"label": label, "kind": "L", "R": R_MAX, "ell": ell, "seed": s} | metrics(sm)
            if s == 0:
                cache = sims_dir / f"L_R{int(R_MAX)}_ell{ell}_s0.npz"
                cv, p, sims = A.d_envelope(sm, None, cache)
                curves[label] = cv
                row["envelope_p"] = p
                for b, v in sim_counts(sims, sm).items():
                    row[f"sim_n_{b}"] = v
            rows.append(row)
        for w in A.D_WINDOWS:
            rhos = []
            for i, j in combinations(R.SEEDS, 2):
                a, b = per_seed[i][w], per_seed[j][w]
                ok = a.notna() & b.notna()
                rhos.append(stats.spearmanr(a[ok], b[ok]).statistic)
            rho_rows.append({"label": label, "kind": "L", "R": R_MAX, "ell": ell, "window": w,
                             "spearman_seed": float(np.mean(rhos)), "n_pairs": int(ok.sum())})  # fmt: skip
        print(f"  {label} done", flush=True)
    per = pd.DataFrame(rows)
    rho = pd.DataFrame(rho_rows)
    # Part D at R = 90 for comparison: latent without smoothing, the old ell = 150 and
    # 250, and Region (not refitted)
    old_per = pd.read_csv(OUT / "d_per_fit.csv")
    old_rho = pd.read_csv(OUT / "d_spearman.csv")
    keep = ["latent, ell = none", "latent, ell = 150", "latent, ell = 250", "Region"]
    old_per = old_per[(old_per.R == R_MAX) & old_per.label.isin(keep)]
    old_rho = old_rho[(old_rho.R == R_MAX) & old_rho.label.isin(keep)]
    per_all = pd.concat([old_per, per], ignore_index=True)
    rho_all = pd.concat([old_rho, rho], ignore_index=True)
    per_all.to_csv(OUT / "d_per_fit_regionmask.csv", index=False)
    rho_all.to_csv(OUT / "d_spearman_regionmask.csv", index=False)
    cols = ["pnll_val", "pnll_test", "cell_acc", "length_cell_um"]
    summ = per_all.groupby("label", sort=False)[cols].agg(["mean", "std"])
    sp = rho_all.pivot_table(index="label", columns="window", values="spearman_seed", sort=False)
    first = per_all[per_all.seed == 0].set_index("label")
    extra = first[[c for c in ("envelope_p", "sim_n_cell", "sim_n_microbe") if c in first]]
    table = summ.copy()
    table.columns = [f"{a}_{b}" for a, b in table.columns]
    table = table.join(sp.add_prefix("spearman_")).join(extra)
    table.to_csv(OUT / "d_summary_regionmask.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(4).to_string())
    if curves:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from smalti import pl

        fig = pl.envelope(curves, None, ncols=1)
        fig.set_size_inches(10, 6)
        fig.suptitle(f"G(r) {A.PAIR[0]} x {A.PAIR[1]}, R = {int(R_MAX)} µm, trend smoothed "
                     f"within regions: fit part against {A.N_SIM} simulations of the seed-0 fit",
                     x=0.01, ha="left", fontsize=10)  # fmt: skip
        fig.savefig(OUT / "d_envelope_mesothel_ta_regionmask.png", dpi=130, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    if args.check:
        check()
    if args.grid:
        grid(args.jobs)


if __name__ == "__main__":
    main()
