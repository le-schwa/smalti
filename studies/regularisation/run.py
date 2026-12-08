"""Which regularisation recovers known curves best? Simulations and fits.

The truth of ``examples/synthetic/truth.py`` (4 types, 1.5 mm window, 3 signal
pairs, 7 null pairs) is simulated ``--patterns`` times (seeds 101, 102, ...;
each pattern once, cached in ``out/patterns/``) and every pattern is fitted
with ``Smalti`` (Region, linear and embedding interaction) in the variants

    a  default: early stopping on "val"
    b  early stopping from epoch 50 on, lr 0.003
    c  no penalty, no early stopping (last epoch)
    d  ridge          \\
    e  group           |
    f  smooth          |  no early stopping, 500 epochs; the strength from a
    g  ridge + smooth  |  log grid, chosen per pattern on "val" (smallest val
    h  ridge_curve     |  PNLL of the last epoch); g on a 3 x 3 grid
    i  group_curve    /

and with the coefficients of the bumps inside the hard core fixed at 0
(``mask_hard_core``; the bumps at 0 and 2.4 µm of the cell x cell pairs, r0 =
6 µm):

    j  mask "centre", no penalty, last epoch               (compare c)
    k  mask "centre", group 1, 3.16, 10 (fixed), last epoch (compare e)
    l  mask "centre", early stopping (the default)         (compare a)
    m  mask "half_width", no penalty, last epoch
    n  mask "centre", group on the grid of e, chosen on val

(``ridge``/``group`` measure a curve by its coefficients, ``ridge_curve``/
``group_curve`` by ``int phi^2 dr``; see `BasisInteraction.penalty`.)

Every fit (every grid point too) is one row of ``out/fits.csv``; a run resumes
where it stopped. ``analyse.py`` summarises and plots.

    uv run python studies/regularisation/run.py --pilot ridge_curve group_curve
    uv run python studies/regularisation/run.py --jobs 4     # the study
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "synthetic"))
import truth as T

OUT = Path(__file__).resolve().parent / "out"
PATTERNS = OUT / "patterns"
FITS = OUT / "fits.csv"

SEED0 = 101
KINDS = ("linear", "embedding")

#: Log grids of the strengths, from the pilot run (``--pilot``, pattern 101,
#: strengths 1e-2 to 1e7; ``out/pilot.csv``): the smallest value leaves the
#: signals almost unchanged (mean I / I_true within 0.01 of the unpenalised
#: fit), the largest shrinks them clearly (ridge 1e3: 0.41, group 1e2: 0.35,
#: smooth 1e7: 0.56); group 1e3 and more remove every curve. Strengths are on
#: the scale of the summed pseudolikelihood (loss = pnll per point + penalty /
#: n_fit), so they do not depend on the number of points.
GRIDS = {
    "ridge": [0.1, 1.0, 10.0, 100.0, 1000.0],
    "group": [round(10.0**e, 3) for e in (-1.0, -0.25, 0.5, 1.25, 2.0)],
    "smooth": [round(10.0**e, 1) for e in (2.0, 3.25, 4.5, 5.75, 7.0)],
    # second pilot run (pattern 101, strengths 1e-3 to 1e7, out/pilot.csv):
    # ridge_curve 1e-3 and group_curve 1e-2 leave the signals unchanged (I / I_true
    # within 0.002 of the unpenalised fit), 10 shrinks them to 0.48 and 0.46;
    # group_curve 100 and more removes every curve
    "ridge_curve": [0.001, 0.01, 0.1, 1.0, 10.0],
    "group_curve": [round(10.0**e, 3) for e in (-2.0, -1.25, -0.5, 0.25, 1.0)],
}
#: the strengths of a fit, columns of fits.csv; 0 where a column is missing
STRENGTHS = ("ridge", "group", "smooth", "ridge_curve", "group_curve")
#: fixed group strengths of variant k (with the mask); 3.162 is the best fixed e
GRID_K = [1.0, 3.162, 10.0]
#: the variant of each single penalty
PENALTY_VARIANT = {"ridge": "d", "group": "e", "smooth": "f", "ridge_curve": "h",
                   "group_curve": "i"}  # fmt: skip
#: ridge x smooth of variant g: the middle three values of each grid
GRID_G = [(r, s) for r in GRIDS["ridge"][1:4] for s in GRIDS["smooth"][1:4]]

R_NEAR = 15.0  # "near the hard core": r0 to 15 µm
R_ALL = np.linspace(T.R0, T.basis.r_max, 571)


# --------------------------------------------------------------------------
# patterns


def pattern(seed: int):
    """The simulated pattern of one seed, from the cache or simulated once."""
    from smalti import PointPattern

    path = PATTERNS / f"pattern_{seed}.npz"
    if not path.exists():
        PATTERNS.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        sim, counts = T.run_chain(T.make_truth(), seed)
        np.savez(
            path,
            xy=sim.xy,
            mark=sim.mark,
            counts=counts[list(T.MARKS)].to_numpy(),
            seconds=time.perf_counter() - t0,
        )
    with np.load(path) as z:
        return PointPattern(z["xy"], z["mark"], T.VOCAB), z["counts"], float(z["seconds"])


def stationarity(counts: np.ndarray) -> dict:
    """Mean count per type in sweeps 200-299 and 300-399, and their largest relative gap."""
    a = counts[T.BURN_IN : T.BURN_IN + 100].mean(axis=0)
    b = counts[T.BURN_IN + 100 :].mean(axis=0)
    gap = np.abs(a - b) / ((a + b) / 2)
    return {"max_rel_gap_halves": float(gap.max()), "mean_count": float(b.mean())} | {
        f"n_{m}": float(v) for m, v in zip(T.MARKS, b)
    }


# --------------------------------------------------------------------------
# one fit


def variants() -> list[tuple[str, dict, dict]]:
    """``(variant, strengths, fit options)`` of every fit of one pattern and interaction."""
    out = [
        ("a", {}, {}),
        ("b", {}, {"lr": 0.003, "select_from": 50}),
        ("c", {}, {"early_stopping": False}),
    ]
    for v, name in (("d", "ridge"), ("e", "group"), ("f", "smooth")):
        out += [(v, {name: g}, {"early_stopping": False}) for g in GRIDS[name]]
    out += [("g", {"ridge": r, "smooth": s}, {"early_stopping": False}) for r, s in GRID_G]
    for v, name in (("h", "ridge_curve"), ("i", "group_curve")):
        out += [(v, {name: g}, {"early_stopping": False}) for g in GRIDS[name]]
    centre, last = {"mask_hard_core": "centre"}, {"early_stopping": False}
    out += [
        ("j", centre, last),
        *[("k", centre | {"group": g}, last) for g in GRID_K],
        ("l", centre, {}),
        ("m", {"mask_hard_core": "half_width"}, last),
        *[("n", centre | {"group": g}, last) for g in GRIDS["group"]],
    ]
    return out


def truth_strength() -> pd.Series:
    from smalti import compare

    t = compare.interaction_strength(T.make_truth(), window=T.WINDOW, hard_core=T.HARD_CORE)
    return t.set_index(["mark_a", "mark_b"])["mean"]


def fit_one(seed: int, kind: str, variant: str, strengths: dict, opts: dict) -> dict:
    """Fit one pattern in one variant; the metrics of the result."""

    from smalti import Smalti, compare, set_threads

    set_threads(default=1)  # SMALTI_THREADS, if set
    sim, _, _ = pattern(seed)
    truth = T.make_truth()
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # quality warnings of the small pattern
        sm = Smalti(sim, T.domain, support=T.SUPPORT, hard_core={"cell": T.R0},
                    interaction=kind, basis=T.basis,  # the basis of the truth
                    **strengths)  # fmt: skip
    trace = sm.fit(**opts)
    seconds = time.perf_counter() - t0

    dist = compare.compare_curves({"truth": truth, "fit": sm}, ref="truth", hard_core=T.HARD_CORE)
    dist = dist.set_index(["mark_a", "mark_b"]).distance
    strength = compare.interaction_strength(sm, window=T.WINDOW, hard_core=T.HARD_CORE)
    strength = strength.set_index(["mark_a", "mark_b"])["mean"]
    true_i = truth_strength()
    phi = sm.model.interaction.profile(R_ALL)  # (r, T, T)
    idx = {m: i for i, m in enumerate(T.MARKS)}
    near = R_ALL <= R_NEAR
    null_near = max(np.abs(phi[near, idx[a], idx[b]]).max() for a, b in T.NULL)
    null_all = max(np.abs(phi[:, idx[a], idx[b]]).max() for a, b in T.NULL)
    pn = sm.pnll()
    best = trace.epoch[trace.best]
    row = {
        "pattern": seed,
        "kind": kind,
        "variant": variant,
        **{name: float(strengths.get(name, 0.0)) for name in STRENGTHS},
        "mask": strengths.get("mask_hard_core", "none"),
        "epoch": int(best.iloc[0]) if len(best) else -1,
        "pnll_fit": pn["fit"],
        "pnll_val": pn["val"],
        "pnll_test": pn["test"],
        "err_signal": float(np.mean([dist[p] for p in T.SIGNAL])),
        "err_null": float(np.mean([dist[p] for p in T.NULL])),
        "null_max_near": float(null_near),
        "null_max_all": float(null_all),
        "seconds": seconds,
    }
    for a, b in T.SIGNAL:
        row[f"I_rel_{a}{b}"] = float(strength[(a, b)] / true_i[(a, b)])
        row[f"err_{a}{b}"] = float(dist[(a, b)])
    row["I_rel_signal"] = float(np.mean([row[f"I_rel_{a}{b}"] for a, b in T.SIGNAL]))
    for a, b in T.NULL:
        row[f"I_{a}{b}"] = float(strength[(a, b)])
    return row


def _key(row) -> tuple:
    return (int(row["pattern"]), row["kind"], row["variant"],
            *(float(row.get(name, 0.0)) for name in STRENGTHS), row.get("mask", "none"))  # fmt: skip


def read_fits(path: Path = FITS) -> pd.DataFrame:
    """``fits.csv`` with every strength column (0 where an older run had none)."""
    df = pd.read_csv(path)
    for name in STRENGTHS:
        if name not in df:
            df[name] = 0.0
    df["mask"] = df["mask"].fillna("none") if "mask" in df else "none"
    return df


# --------------------------------------------------------------------------
# main


def pilot(jobs: int, names: list[str]) -> None:
    """Strengths over a wide log range on one pattern: where do they start to act?

    The rows are added to ``out/pilot.csv`` (rows of the same penalties replaced).
    """
    wide = [10.0**k for k in range(-3, 8)]
    tasks = [(SEED0, kind, name, {name: g}, {"early_stopping": False})
             for kind in KINDS for name in names for g in wide]  # fmt: skip
    tasks += [(SEED0, kind, "c", {}, {"early_stopping": False}) for kind in KINDS]
    pattern(SEED0)
    rows = _run(tasks, jobs)
    df = pd.DataFrame(rows)
    df["gamma"] = df[list(STRENGTHS)].max(axis=1)
    path = OUT / "pilot.csv"
    if path.exists():
        old = read_fits(path)
        old = old[~old.variant.isin(names + ["c"])]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)
    df = df[df.variant.isin(names + ["c"])]
    cols = ["kind", "variant", "gamma", "I_rel_signal", "err_signal", "err_null",
            "null_max_all", "pnll_val"]  # fmt: skip
    with pd.option_context("display.width", 160):
        print(df.sort_values(["kind", "variant", "gamma"])[cols].round(4).to_string(index=False))


def _run(tasks, jobs: int) -> list[dict]:
    rows = []
    t0 = time.perf_counter()
    if jobs <= 1:
        for k, t in enumerate(tasks):
            rows.append(fit_one(*t))
            print(f"{k + 1}/{len(tasks)} {t[:4]}  {time.perf_counter() - t0:.0f} s", flush=True)
        return rows
    with ProcessPoolExecutor(jobs) as ex:
        futures = [ex.submit(fit_one, *t) for t in tasks]
        for k, f in enumerate(as_completed(futures)):
            rows.append(f.result())
            print(f"{k + 1}/{len(tasks)}  {time.perf_counter() - t0:.0f} s", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--patterns", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--pilot", nargs="+", metavar="PENALTY", choices=STRENGTHS,
                    help="pilot run of these penalties on pattern 101")  # fmt: skip
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.pilot:
        pilot(args.jobs, args.pilot)
        return
    if any(GRIDS[name] is None for name in STRENGTHS):
        raise SystemExit("a grid is not set yet: run --pilot first and fill GRIDS")

    seeds = [SEED0 + i for i in range(args.patterns)]
    # simulate the missing patterns first, in parallel
    missing = [s for s in seeds if not (PATTERNS / f"pattern_{s}.npz").exists()]
    if missing:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max(1, min(args.jobs, len(missing)))) as ex:
            list(ex.map(pattern, missing))
        print(f"simulated {len(missing)} patterns in {time.perf_counter() - t0:.0f} s")
    stat = pd.DataFrame([{"pattern": s} | stationarity(pattern(s)[1]) for s in seeds])
    stat["sim_seconds"] = [pattern(s)[2] for s in seeds]
    stat.to_csv(OUT / "patterns.csv", index=False)
    print(stat.round(3).to_string(index=False))

    done = set()
    if FITS.exists():
        done = {_key(r) for _, r in read_fits().iterrows()}
    tasks = []
    for s in seeds:
        for kind in KINDS:
            for variant, strengths, opts in variants():
                row = {"pattern": s, "kind": kind, "variant": variant} | strengths
                row["mask"] = strengths.get("mask_hard_core", "none")
                if _key(row) not in done:
                    tasks.append((s, kind, variant, strengths, opts))
    print(f"{len(tasks)} fits to do ({len(done)} done)")
    t0 = time.perf_counter()
    if args.jobs <= 1:
        for k, t in enumerate(tasks):
            _append(fit_one(*t))
            print(f"{k + 1}/{len(tasks)} {t[:3]}  {time.perf_counter() - t0:.0f} s", flush=True)
    else:
        with ProcessPoolExecutor(args.jobs) as ex:
            futures = [ex.submit(fit_one, *t) for t in tasks]
            for k, f in enumerate(as_completed(futures)):
                _append(f.result())
                if (k + 1) % 20 == 0 or k + 1 == len(tasks):
                    print(f"{k + 1}/{len(tasks)}  {time.perf_counter() - t0:.0f} s", flush=True)


def _append(row: dict) -> None:
    df = pd.DataFrame([row])
    if FITS.exists():
        header = pd.read_csv(FITS, nrows=0).columns
        if set(header) == set(df.columns):
            df = df[list(header)]
        else:
            # new columns (a later run): rewrite the file with all of them
            df = pd.concat([read_fits(), df], ignore_index=True)
            df.to_csv(FITS, index=False)
            return
    df.to_csv(FITS, mode="a", header=not FITS.exists(), index=False)


if __name__ == "__main__":
    main()
