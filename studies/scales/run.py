"""Scale separation of the latent trend and the interaction: fits.

Part A2 (this file so far): Ntekas fits with the interaction range ``R`` in
{40, 60, 90, 120} µm (basis ``RadialBasis.quadratic(R, 8)``, hard core 8.4 µm
for cells, below every ``R``), seeds 0, 1, 2, for

    L  Latent-rec without the density channels, the current defaults
       (``LATENT_DEFAULTS``: mark cross-entropy 5, not class-balanced), the 9
       covariate channels of ``examples/ntekas/latent_covariates.py``
    R  Region

on the reference split, early stopping on val, 500 epochs (``Smalti.fit``
defaults), as ``studies/latent/nodens.py`` (configurations N and R). The fits
at R = 120 µm are those of ``nodens.py`` (``studies/latent/out/nodens/fits``,
same settings), not refitted.

Part C (``--part C``): the synthetic study of ``synthetic.py``.

Part D (``--part D``): Latent with ``trend_scale_um`` (ell) in 50, 100, 150,
250 µm x R in 90, 120 µm, 3 seeds, otherwise as A2; ell = None and Region are
the fits of A2 (and of ``nodens.py`` at R = 120).

Every fit is saved as ``out/fits/<L|R>_R<R>[_ell<ell>]_s<seed>.pt``; a run
skips saved fits. ``analyse.py`` reads them.

    uv run python studies/scales/run.py --jobs 5
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))

OUT = HERE / "out"
FITS = OUT / "fits"
NODENS = ROOT / "studies" / "latent" / "out" / "nodens" / "fits"
SEEDS = (0, 1, 2)
RANGES = (40.0, 60.0, 90.0, 120.0)
KINDS = ("L", "R")
LATENT_KW = {"mark_siren_w0": 5.0,  # SIREN mark net, the default before 0.2.0
             "private_dims": {"microbe": 16}, "private_hidden": (32,),
             "recon_channels": None}  # reconstruction weight 1, as in smalti 0.1  # fmt: skip
HARD_CORE = {"cell": 8.4}


def path(kind: str, r_max: float, seed: int, ell: float | None = None) -> Path:
    if ell is not None:  # Part D: the trend smoothed at ell
        return FITS / f"{kind}_R{int(r_max)}_ell{int(ell)}_s{seed}.pt"
    if r_max == 120.0:  # the fits of studies/latent/nodens.py (N, R)
        return NODENS / f"{'N' if kind == 'L' else 'R'}_s{seed}.pt"
    return FITS / f"{kind}_R{int(r_max)}_s{seed}.pt"


def build(kind: str, r_max: float, seed: int, ell: float | None = None):
    import latent_covariates
    from evaluate import SUPPORT, load_data

    from smalti import Smalti
    from smalti.model import RadialBasis

    if not all(r0 < r_max for r0 in HARD_CORE.values()):
        raise ValueError(f"a hard-core radius is not below R = {r_max}")
    pp, domain, split = load_data()
    kw = {"hard_core": HARD_CORE, "split": split, "seed": seed,
          "basis": RadialBasis.quadratic(r_max, 8), "trend_scale_um": ell}  # fmt: skip
    if kind == "L":
        kw |= {"intensity": "latent", "latent_kw": LATENT_KW,
               "covariates": partial(latent_covariates.covariates, with_density=False)}  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti(pp, domain, SUPPORT, **kw)


def fit_one(kind: str, r_max: float, seed: int, ell: float | None = None):

    from smalti import set_threads

    set_threads(default=2)  # SMALTI_THREADS, if set
    t0 = time.perf_counter()
    sm = build(kind, r_max, seed, ell)
    sm.fit()
    p = path(kind, r_max, seed, ell)
    p.parent.mkdir(parents=True, exist_ok=True)
    sm.save(p)
    return kind, r_max, seed, time.perf_counter() - t0, ell


def load(kind: str, r_max: float, seed: int, ell: float | None = None):
    from smalti import Smalti

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti.load(path(kind, r_max, seed, ell))


#: Part D: trend scales (None: the fits of Part A2 / nodens.py) and ranges
D_ELLS = (None, 50.0, 100.0, 150.0, 250.0)
D_RANGES = (90.0, 120.0)


def d_configs() -> list[tuple[str, float, float | None]]:
    """``(kind, R, ell)`` of Part D: latent at every ell, Region without smoothing."""
    return [("L", r, e) for r in D_RANGES for e in D_ELLS] + [("R", r, None) for r in D_RANGES]


def part_d(jobs: int) -> None:
    tasks = [(k, r, s, e) for k, r, e in d_configs() for s in SEEDS
             if not path(k, r, s, e).exists()]  # fmt: skip
    print(f"{len(tasks)} fits to do, {jobs} processes", flush=True)
    with ProcessPoolExecutor(max(1, min(jobs, len(tasks) or 1))) as ex:
        for f in as_completed([ex.submit(fit_one, *t) for t in tasks]):
            k, r, s, sec, e = f.result()
            print(f"  {k} R={r:g} ell={e} seed {s}: {sec:.0f} s", flush=True)


def part_c(jobs: int, reals: int) -> None:
    """The synthetic study of Part C (``synthetic.py``): patterns, then every fit."""
    import pandas as pd
    import synthetic as C

    sims = [(s, L, i) for s, L in C.SETTINGS for i in range(reals)]
    with ProcessPoolExecutor(jobs) as ex:
        list(ex.map(C.pattern, *zip(*sims)))
    print(f"{len(sims)} patterns ready", flush=True)
    runs = OUT / "c_runs.csv"
    tasks = [(s, L, i, *cfg) for s, L, i in sims for cfg in C.configs()
             if not C.fit_path(C.tag(s, L), i, C.config_name(*cfg)).exists()]  # fmt: skip
    tasks.sort(key=lambda t: t[3] != "latent")
    print(f"{len(tasks)} fits to do, {jobs} processes", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(jobs) as ex:
        for k, f in enumerate(as_completed([ex.submit(C.fit_one, *t) for t in tasks])):
            row = f.result()
            pd.DataFrame([row]).to_csv(runs, mode="a", header=not runs.exists(), index=False)
            if (k + 1) % 25 == 0 or k + 1 == len(tasks):
                print(f"  {k + 1}/{len(tasks)}  {time.perf_counter() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--part", default="A2", choices=["A2", "C", "D"])
    ap.add_argument("--reals", type=int, default=5, help="realisations of Part C")
    args = ap.parse_args()
    # parallel fits share the cores (3 latent Ntekas fits x 4 threads were the
    # fastest on 12 cores and 17 GB; benchmarks/threads.py); SMALTI_THREADS wins
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(args.jobs)))
    if args.part == "C":
        sys.path.insert(0, str(HERE))
        part_c(args.jobs, args.reals)
        return
    if args.part == "D":
        part_d(args.jobs)
        return
    tasks = [(k, r, s) for k in KINDS for r in RANGES for s in SEEDS
             if not path(k, r, s).exists()]  # fmt: skip
    # latent fits first: they take ~15 min each, Region ~1 min
    tasks.sort(key=lambda t: t[0] != "L")
    print(f"{len(tasks)} fits to do, {args.jobs} processes", flush=True)
    with ProcessPoolExecutor(max(1, min(args.jobs, len(tasks) or 1))) as ex:
        for f in as_completed([ex.submit(fit_one, *t) for t in tasks]):
            k, r, s, sec, _ = f.result()
            print(f"  {k} R={r:g} seed {s}: {sec:.0f} s", flush=True)


if __name__ == "__main__":
    main()
