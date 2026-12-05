"""Fits on the final gene input with the 800 µm lumen kernel (``build_final_l800.py``): ``Genes_final_l800``.

Latent with the 114 gene channels of ``build_final.py`` (114 genes, ``tissue_weight``, ``is_lumen``) as the
only encoder input; otherwise as the latent fits of Part D of the scale study
(no density channels, current defaults, ``R = 90`` µm, ``trend_scale_um=None``,
hard core 8.4 µm for cells, reference split, 500 epochs with early stopping).
The reconstruction term sums over the channels, so its weight is ``9 / F``
(``F`` channels; 9 before), set through ``latent_kw["weights"]`` only.
Seeds 0, 1, 2 (the argument ``sigma`` is only a tag, 150); 3 processes with
``SMALTI_THREADS = cores // 3``. Run time and peak memory (max RSS) per fit go
to ``out/fit_times_final_l800.csv``.

    caffeinate -i uv run python studies/genes/run_final_l800.py --jobs 3
"""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))

OUT = HERE / "out"
FITS = OUT / "fits_final_l800"
SIGMAS = (150,)
SEEDS = (0, 1, 2)
R_MAX = 90.0
HARD_CORE = {"cell": 8.4}
BASE_CHANNELS = 9


def file(sigma: int) -> Path:
    return OUT / "covariates_genes_final_l800.npz"


def n_channels(sigma: int) -> int:
    with np.load(file(sigma)) as z:
        return len(z["names"])


def latent_kw(sigma: int) -> dict:
    return {"private_dims": {"microbe": 16}, "private_hidden": (32,),
            "weights": {"recon": BASE_CHANNELS / n_channels(sigma)}}  # fmt: skip


class GeneCovariates:
    """``covariates(quad, split)`` reading the final file (picklable for the process pool)."""

    def __init__(self, sigma: int) -> None:
        self.sigma = sigma

    def __call__(self, quad, split=None):
        from smalti.pp import Covariates

        with np.load(file(self.sigma)) as z:
            if not np.array_equal(z["xy"], quad.xy):
                raise ValueError(f"{file(self.sigma).name} is not on this quadrature")
            return Covariates(z["values"], tuple(str(n) for n in z["names"]), quad)


def path(sigma: int, seed: int) -> Path:
    return FITS / f"Genes_final_l800_seed{seed}.pt"


def build(sigma: int, seed: int):
    from evaluate import SUPPORT, load_data

    from smalti import Smalti
    from smalti.model import RadialBasis

    pp, domain, split = load_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti(pp, domain, SUPPORT, intensity="latent", covariates=GeneCovariates(sigma),
                      latent_kw=latent_kw(sigma), hard_core=HARD_CORE, split=split, seed=seed,
                      basis=RadialBasis.quadratic(R_MAX, 8), trend_scale_um=None)  # fmt: skip


def fit_one(sigma: int, seed: int) -> dict:
    from smalti import set_threads

    set_threads()  # SMALTI_THREADS
    t0 = time.perf_counter()
    sm = build(sigma, seed)
    sm.fit()
    FITS.mkdir(parents=True, exist_ok=True)
    sm.save(path(sigma, seed))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    return {"sigma": sigma, "seed": seed, "seconds": time.perf_counter() - t0,
            "peak_rss_gb": peak / 1e9 if sys.platform == "darwin" else peak / 1e6,
            "best_epoch": int(sm.trace_.epoch[sm.trace_.best].iloc[0])}  # fmt: skip


def load(sigma: int, seed: int):
    from smalti import Smalti

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti.load(path(sigma, seed))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=len(SEEDS), help="seeds 0 .. n-1")
    args = ap.parse_args()
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(args.jobs)))
    seeds = range(args.seeds)
    tasks = [(g, s) for g in SIGMAS for s in seeds if not path(g, s).exists()]
    print(f"{len(tasks)} fits to do, {args.jobs} processes, SMALTI_THREADS="
          f"{os.environ['SMALTI_THREADS']}", flush=True)  # fmt: skip
    rows = []
    with ProcessPoolExecutor(max(1, min(args.jobs, len(tasks) or 1))) as ex:
        for f in as_completed([ex.submit(fit_one, *t) for t in tasks]):
            r = f.result()
            rows.append(r)
            print(f"  sigma {r['sigma']} seed {r['seed']}: {r['seconds']:.0f} s, peak "
                  f"{r['peak_rss_gb']:.1f} GB, best epoch {r['best_epoch']}", flush=True)  # fmt: skip
    if rows:
        out = OUT / "fit_times_final_l800.csv"
        old = pd.read_csv(out) if out.exists() else None
        pd.concat([old, pd.DataFrame(rows)]).to_csv(out, index=False)


if __name__ == "__main__":
    main()
