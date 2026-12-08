"""Does the latent field get better with another mark cross-entropy or weight decay? Fits.

Ntekas GSM8516368 on the reference split, the Latent-rec (embedding)
configuration of ``examples/ntekas/evaluate.py`` (``load_models``): embedding
interaction, saturation, hard core 8.4 µm, basis, 500 epochs and early stopping
as there. Every configuration with seeds 0, 1, 2 (``Smalti(seed=)``: initial
weights and fit; the split is the reference one):

    stage A (weight_decay_latent = 0)
    A1  mark_ce_weight 20, class_balanced True    (the default, reference)
    A2  mark_ce_weight 20, class_balanced False
    A3  mark_ce_weight 5,  class_balanced True
    A4  mark_ce_weight 0
    A5  mark_ce_weight 5,  class_balanced False   (added after the first round)
    R   Region (embedding), for comparison

    stage B: the best variant of A (``--best``) with weight_decay_latent
    B1  1e-5,  B2  1e-4,  B3  1e-3

The covariates are the 11 nb68 channels (``evaluate.covariates``), with the two
log densities of the fit points; those channels have since been removed from
smalti's defaults (``studies/identifiability``: they give the trend a
self-signal); ``nodens.py`` compares the fit without them.

Every fit is saved as ``out/fits/<config>_s<seed>.pt`` (``Smalti.save``) with
its trace ``out/fits/<config>_s<seed>_trace.csv``; one row per fit in
``out/runs.csv`` (run time, PNLL, selected epoch). A run resumes: saved fits
are skipped. ``analyse.py`` reads the saved fits.

    uv run python studies/latent/run.py --time-one             # one fit, timed
    uv run python studies/latent/run.py --stage A --jobs 4
    uv run python studies/latent/run.py --stage B --best A3 --jobs 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))

OUT = Path(__file__).resolve().parent / "out"
FITS = OUT / "fits"
RUNS = OUT / "runs.csv"
SEEDS = (0, 1, 2)
#: the previous Smalti latent defaults (the study ran before the defaults changed
#: to its own variant A5); explicit so that the configurations stay as they were
LATENT_KW = {"mark_siren_w0": 5.0, "mark_ce_weight": 20.0, "class_balanced": True,
             "private_dims": {"microbe": 16}, "private_hidden": (32,),
             "recon_channels": None}  # reconstruction weight 1, as in smalti 0.1  # fmt: skip

#: config -> (intensity, extra latent_kw, weight_decay_latent)
STAGE_A = {
    "A1": ("latent", {"mark_ce_weight": 20.0, "class_balanced": True}, 0.0),
    "A2": ("latent", {"mark_ce_weight": 20.0, "class_balanced": False}, 0.0),
    "A3": ("latent", {"mark_ce_weight": 5.0, "class_balanced": True}, 0.0),
    "A4": ("latent", {"mark_ce_weight": 0.0}, 0.0),
    "A5": ("latent", {"mark_ce_weight": 5.0, "class_balanced": False}, 0.0),
    "R": ("region", {}, 0.0),
}
DECAYS = {"B1": 1e-5, "B2": 1e-4, "B3": 1e-3}


def stage_b(best: str) -> dict:
    kind, kw, _ = STAGE_A[best]
    if kind != "latent":
        raise ValueError("the best variant of stage A must be a latent one")
    return {name: (kind, kw, wd) for name, wd in DECAYS.items()}


def configs(best: str | None = None) -> dict:
    out = dict(STAGE_A)
    if best is not None:
        out |= stage_b(best)
    return out


def build(intensity: str, latent_kw: dict, seed: int):
    """A `Smalti` of the Ntekas reference split, as ``evaluate.load_models``."""
    from evaluate import SUPPORT, covariates, load_data

    from smalti import Smalti

    pp, domain, split = load_data()
    from smalti.model import RadialBasis

    # the basis of smalti 0.1 (R = 120 µm), with which the results were made
    kw = {"hard_core": {"cell": 8.4}, "split": split, "seed": seed,
          "basis": RadialBasis.quadratic(120.0, 8)}  # fmt: skip
    if intensity == "latent":
        kw |= {"intensity": "latent", "covariates": covariates,
               "latent_kw": LATENT_KW | latent_kw}  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti(pp, domain, SUPPORT, **kw)


def path(config: str, seed: int) -> Path:
    return FITS / f"{config}_s{seed}.pt"


def fit_one(config: str, intensity: str, latent_kw: dict, wd: float, seed: int) -> dict:

    from smalti import set_threads

    set_threads(default=2)  # SMALTI_THREADS, if set
    t0 = time.perf_counter()
    sm = build(intensity, latent_kw, seed)
    t1 = time.perf_counter()
    trace = sm.fit(weight_decay_latent=wd)
    t2 = time.perf_counter()
    FITS.mkdir(parents=True, exist_ok=True)
    sm.save(path(config, seed))
    trace.to_csv(FITS / f"{config}_s{seed}_trace.csv", index=False)
    pn = sm.pnll()
    return {"config": config, "seed": seed, "intensity": intensity, **{f"latent_{k}": v
            for k, v in latent_kw.items()}, "weight_decay_latent": wd,
            "best_epoch": int(trace.epoch[trace.best].iloc[0]), "build_s": t1 - t0,
            "fit_s": t2 - t1, **{f"pnll_{k}": v for k, v in pn.items()}}  # fmt: skip


def _append(row: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(RUNS) if RUNS.exists() else pd.DataFrame()
    new = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    new = new.drop_duplicates(["config", "seed"], keep="last")
    new.to_csv(RUNS, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["A", "B"], default="A")
    ap.add_argument("--best", help="the best variant of stage A, for stage B")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--time-one", action="store_true", help="fit A1 seed 0 and report the time")
    args = ap.parse_args()
    # parallel fits share the cores (3 latent Ntekas fits x 4 threads were the
    # fastest on 12 cores and 17 GB; benchmarks/threads.py); SMALTI_THREADS wins
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(args.jobs)))
    if args.time_one:
        row = fit_one("A1", *STAGE_A["A1"], seed=0)
        _append(row)
        print(f"A1 seed 0: build {row['build_s']:.0f} s, fit {row['fit_s']:.0f} s, "
              f"best epoch {row['best_epoch']}, PNLL val {row['pnll_val']:.4f}")  # fmt: skip
        return
    todo = STAGE_A if args.stage == "A" else stage_b(args.best)
    tasks = [(c, *spec, s) for c, spec in todo.items() for s in SEEDS if not path(c, s).exists()]
    print(f"{len(tasks)} fits to do, {args.jobs} processes", flush=True)
    with ProcessPoolExecutor(max(1, min(args.jobs, len(tasks) or 1))) as ex:
        futures = {ex.submit(fit_one, *t): t for t in tasks}
        for f in as_completed(futures):
            row = f.result()
            _append(row)
            print(f"  {row['config']} seed {row['seed']}: fit {row['fit_s']:.0f} s, best epoch "
                  f"{row['best_epoch']}, val {row['pnll_val']:.4f}, test {row['pnll_test']:.4f}",
                  flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
