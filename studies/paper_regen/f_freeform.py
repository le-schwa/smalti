"""Free-form interaction ablation (A8, fig:freeform_curves) on top of the tanh main model.

Arms (reference section, reference split, gene input, latent defaults with the
tanh mark net, default fit schedule, hard core "auto" = 8.4 µm for cells,
saturation 3 soft; only the interaction differs), seeds 0-2:

- ``basis``: the main model, ``RadialBasis.quadratic(90, 8)`` with the
  `EmbeddingInteraction` (the saved fits of ``run_final_l800_tanh.py``);
- ``bins24``: 24 equal bins on [0, 90] µm with the same `EmbeddingInteraction`
  (a step-function phi);
- ``ff_matched``: `FreeFormInteraction`, 2 µm bins (45), hidden (30,), capacity
  matched to the main model;
- ``ff_wide``: `FreeFormInteraction`, 2 µm bins, hidden (64, 64);
- ``ff_init``: ``ff_matched`` with embedding init std 1.0 and another torch seed.

Check: ``ff_matched_1um`` (90 bins of 1 µm), seed 0 only.

Fits are not saved (disk). Per fit: PNLL on fit/val/test, n_free, best epoch,
divergence flag, and phi on r = 0, 0.25, ..., 90 µm for all type pairs
(``out/freeform/<arm>_seed<k>.npz``). ``--analyse`` writes the table, the curve
figure and the PNLL/shoulder figure.

    caffeinate -i uv run python studies/paper_regen/f_freeform.py --jobs 2
    uv run python studies/paper_regen/f_freeform.py --analyse
"""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import common as C

SEEDS = (0, 1, 2)
R_GRID = np.arange(0.0, 90.0 + 1e-9, 0.25)
FF = C.OUT / "freeform"
ARMS = ("bins24", "ff_matched", "ff_wide", "ff_init")
LABEL = {"basis": "radial basis (main)", "bins24": "24 bins", "ff_matched": "free-form, matched",
         "ff_wide": "free-form, wide", "ff_init": "free-form, other init",
         "ff_matched_1um": "free-form, matched, 1 µm bins"}  # fmt: skip


def path(arm: str, seed: int):
    return FF / f"{arm}_seed{seed}.npz"


def interaction(arm: str, vocab, seed: int):
    from smalti.model import EmbeddingInteraction, FreeFormInteraction, RadialBasis, Saturation
    from smalti._smalti import interaction_seed

    sat, s = Saturation(3.0, "soft"), interaction_seed(seed)
    if arm == "bins24":
        return EmbeddingInteraction(vocab, RadialBasis.bins(90.0, 24), saturation=sat, seed=s)
    bins = RadialBasis.bins(90.0, 90 if arm == "ff_matched_1um" else 45)
    kw = {"ff_matched": {}, "ff_matched_1um": {}, "ff_wide": {"hidden": (64, 64)},
          "ff_init": {"embed_std": 1.0, "seed": s + 1000}}[arm]  # fmt: skip
    return FreeFormInteraction(vocab, bins, saturation=sat, **({"seed": s} | kw))


def fit_one(arm: str, seed: int) -> dict:
    from evaluate import SUPPORT, load_data
    from run_final_l800_tanh import GeneCovariates

    from smalti import Smalti, set_threads

    set_threads()
    t0 = time.perf_counter()
    pp, domain, split = load_data()
    inter = interaction(arm, list(split.fit.vocab), seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti(pp, domain, SUPPORT, covariates=GeneCovariates(), split=split, seed=seed,
                    interaction=inter)  # fmt: skip
        sm.fit()
    p = sm.pnll(["fit", "val", "test"])
    phi = sm.model.interaction.profile(R_GRID).astype(np.float32)
    finite = bool(np.isfinite(phi).all() and all(np.isfinite(v) for v in p.values()))
    FF.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path(arm, seed), r=R_GRID, phi=phi, vocab=np.array(["|".join(t) for t in sm.split.fit.vocab]),
                        **{f"pnll_{k}": v for k, v in p.items()})  # fmt: skip
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    return {"arm": arm, "seed": seed, "n_free": inter.n_free, "seconds": time.perf_counter() - t0,
            "peak_rss_gb": peak, "best_epoch": int(sm.trace_.epoch[sm.trace_.best].iloc[0]),
            "finite": finite} | {f"pnll_{k}": v for k, v in p.items()}  # fmt: skip


def basis_arm() -> None:
    """The main model: curves and PNLL of the saved tanh fits, in the same format."""
    FF.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in SEEDS:
        if path("basis", s).exists():
            continue
        sm = C.ref_fits(seeds=(s,))[0]
        p = sm.pnll(["fit", "val", "test"])
        phi = sm.model.interaction.profile(R_GRID).astype(np.float32)
        np.savez_compressed(path("basis", s), r=R_GRID, phi=phi,
                            vocab=np.array(["|".join(t) for t in sm.split.fit.vocab]),
                            **{f"pnll_{k}": v for k, v in p.items()})  # fmt: skip
        rows.append({"arm": "basis", "seed": s, "n_free": sm.model.interaction.n_free, "finite": True,
                     "best_epoch": int(sm.trace_.epoch[sm.trace_.best].iloc[0])} |
                    {f"pnll_{k}": v for k, v in p.items()})  # fmt: skip
    if rows:
        log(rows)


def log(rows) -> None:
    out = C.OUT / "freeform_runs.csv"
    old = pd.read_csv(out) if out.exists() else None
    pd.concat([old, pd.DataFrame(rows)]).drop_duplicates(["arm", "seed"], keep="last").to_csv(out, index=False)


def run(jobs: int) -> None:
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(jobs)))
    C.quiet()
    basis_arm()
    tasks = [(a, s) for a in ARMS for s in SEEDS] + [("ff_matched_1um", 0)]
    tasks = [t for t in tasks if not path(*t).exists()]
    print(f"{len(tasks)} fits, {jobs} processes, SMALTI_THREADS={os.environ['SMALTI_THREADS']}", flush=True)
    with ProcessPoolExecutor(max(1, min(jobs, len(tasks) or 1))) as ex:
        futs = {ex.submit(fit_one, *t): t for t in tasks}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # report, do not tune away
                r = {"arm": futs[f][0], "seed": futs[f][1], "error": repr(e)}
            print(r, flush=True)
            log([r])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()
    if args.analyse:
        import f_freeform_analyse

        f_freeform_analyse.main()
        sys.exit()
    run(args.jobs)
