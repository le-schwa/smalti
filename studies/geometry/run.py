"""Latent field from geometry only: fits ``G_geo``.

The encoder reads only the 8 geometric channels of ``covariates.py``
(``examples/ntekas/out/covariates_geometry.npz``); everything else as the
latent fits of Part D of the scale study (``studies/scales/run.py``): no
density channels, current defaults, ``R = 90`` µm, ``trend_scale_um=None``,
hard core 8.4 µm for cells, reference split, 500 epochs with early stopping.
Seeds 0, 1, 2.

References (not refitted): ``N_depth`` (expression + depth,
``studies/scales/out/fits/L_R90_s<seed>.pt``), ``N_nodepth`` (expression
only, ``studies/depth/out/fits``), Region (``studies/scales/out/fits/R_R90_s<seed>.pt``).

    caffeinate -i uv run python studies/geometry/run.py --jobs 3
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))

OUT = HERE / "out"
FITS = OUT / "fits"
FILE = ROOT / "examples" / "ntekas" / "out" / "covariates_geometry.npz"
SCALES_FITS = ROOT / "studies" / "scales" / "out" / "fits"
DEPTH_FITS = ROOT / "studies" / "depth" / "out" / "fits"
SEEDS = (0, 1, 2)
R_MAX = 90.0
LATENT_KW = {"mark_siren_w0": 5.0,  # SIREN mark net, the default before 0.2.0
             "private_dims": {"microbe": 16}, "private_hidden": (32,),
             "recon_channels": None}  # reconstruction weight 1, as in smalti 0.1  # fmt: skip
HARD_CORE = {"cell": 8.4}
MODELS = ("Region", "N_nodepth", "N_depth", "G_geo")


def geometry(quad, split=None):
    """The 8 standardised geometric channels on ``quad`` (the reference quadrature)."""
    from smalti.pp import Covariates

    with np.load(FILE) as z:
        if not np.array_equal(z["xy"], quad.xy):
            raise ValueError(f"{FILE.name} is not on this quadrature")
        return Covariates(z["values"], tuple(str(n) for n in z["names"]), quad)


def path(model: str, seed: int) -> Path:
    return {"G_geo": FITS / f"G_geo_s{seed}.pt",
            "N_nodepth": DEPTH_FITS / f"N_nodepth_s{seed}.pt",
            "N_depth": SCALES_FITS / f"L_R{int(R_MAX)}_s{seed}.pt",
            "Region": SCALES_FITS / f"R_R{int(R_MAX)}_s{seed}.pt"}[model]  # fmt: skip


def build(seed: int):
    from evaluate import SUPPORT, load_data

    from smalti import Smalti
    from smalti.model import RadialBasis

    pp, domain, split = load_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti(pp, domain, SUPPORT, intensity="latent", covariates=geometry,
                      latent_kw=LATENT_KW, hard_core=HARD_CORE, split=split, seed=seed,
                      basis=RadialBasis.quadratic(R_MAX, 8), trend_scale_um=None)  # fmt: skip


def fit_one(seed: int) -> tuple[int, float]:
    from smalti import set_threads

    set_threads()  # SMALTI_THREADS
    t0 = time.perf_counter()
    sm = build(seed)
    assert len(sm.covariates.names) == 8 and "d_signed" in sm.covariates.names
    sm.fit()
    FITS.mkdir(parents=True, exist_ok=True)
    sm.save(path("G_geo", seed))
    return seed, time.perf_counter() - t0


def load(model: str, seed: int):
    from smalti import Smalti

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti.load(path(model, seed))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(args.jobs)))
    tasks = [s for s in SEEDS if not path("G_geo", s).exists()]
    print(f"{len(tasks)} fits to do, {args.jobs} processes", flush=True)
    with ProcessPoolExecutor(max(1, min(args.jobs, len(tasks) or 1))) as ex:
        for f in as_completed([ex.submit(fit_one, s) for s in tasks]):
            s, sec = f.result()
            print(f"  G_geo seed {s}: {sec:.0f} s", flush=True)


if __name__ == "__main__":
    main()
