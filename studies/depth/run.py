"""Does the latent field order by lumen depth without seeing it? Fits.

Reviewer question: the signed lumen depth is an input of the encoder, so a
latent field ordered by depth is no surprise. Here the encoder gets only the
8 smoothed expression PCs (``N_nodepth``); everything else is as the latent
fits of Part D of the scale study (``studies/scales/run.py``: no density
channels, current defaults, ``R = 90`` µm, ``trend_scale_um=None``, hard core
8.4 µm for cells, reference split, 500 epochs with early stopping).

The covariates are ``examples/ntekas/out/covariates_ref_nodens.npz`` without
the column ``depth_t``. Every channel was standardised on its own (mean 0, sd
1 over the nodes), so dropping a column leaves the other 8 exactly as they
were (``check_columns``).

The reference ``N_depth`` are the fits of ``studies/scales/out/fits``
(``L_R90_s<seed>.pt``, all 9 channels); they are not refitted.

    caffeinate -i uv run python studies/depth/run.py --jobs 3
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
SCALES_FITS = ROOT / "studies" / "scales" / "out" / "fits"
SEEDS = (0, 1, 2)
R_MAX = 90.0
DEPTH = "depth_t"
LATENT_KW = {"mark_siren_w0": 5.0,  # SIREN mark net, the default before 0.2.0
             "private_dims": {"microbe": 16}, "private_hidden": (32,),
             "recon_channels": None}  # reconstruction weight 1, as in smalti 0.1  # fmt: skip
HARD_CORE = {"cell": 8.4}


def nodepth(quad, split=None):
    """The 9 standardised channels of the nodens file without ``depth_t``."""
    import latent_covariates

    from smalti.pp import Covariates

    full = latent_covariates.covariates(quad, split)
    keep = [i for i, n in enumerate(full.names) if n != DEPTH]
    return Covariates(full.values[:, keep], tuple(full.names[i] for i in keep), quad)


def check_columns() -> dict:
    """The 8 kept channels equal the file's columns bit for bit; each is standardised."""
    import latent_covariates

    with np.load(latent_covariates.NODENS) as z:
        values, names = z["values"], [str(n) for n in z["names"]]
    keep = [i for i, n in enumerate(names) if n != DEPTH]
    kept = values[:, keep]
    return {"names_kept": [names[i] for i in keep], "dropped": DEPTH,
            "max_abs_mean": float(np.abs(kept.mean(axis=0)).max()),
            "max_abs_sd_minus_1": float(np.abs(kept.std(axis=0) - 1).max())}  # fmt: skip


def path(seed: int, depth: bool = False) -> Path:
    if depth:  # N_depth: the Part A2 fits of the scale study
        return SCALES_FITS / f"L_R{int(R_MAX)}_s{seed}.pt"
    return FITS / f"N_nodepth_s{seed}.pt"


def build(seed: int):
    from evaluate import SUPPORT, load_data

    from smalti import Smalti
    from smalti.model import RadialBasis

    pp, domain, split = load_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti(pp, domain, SUPPORT, intensity="latent", covariates=nodepth,
                      latent_kw=LATENT_KW, hard_core=HARD_CORE, split=split, seed=seed,
                      basis=RadialBasis.quadratic(R_MAX, 8), trend_scale_um=None)  # fmt: skip


def fit_one(seed: int) -> tuple[int, float]:
    from smalti import set_threads

    set_threads()  # SMALTI_THREADS
    t0 = time.perf_counter()
    sm = build(seed)
    assert DEPTH not in sm.covariates.names and len(sm.covariates.names) == 8
    sm.fit()
    FITS.mkdir(parents=True, exist_ok=True)
    sm.save(path(seed))
    return seed, time.perf_counter() - t0


def load(seed: int, depth: bool = False):
    from smalti import Smalti

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti.load(path(seed, depth))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(args.jobs)))
    print(check_columns(), flush=True)
    tasks = [s for s in SEEDS if not path(s).exists()]
    print(f"{len(tasks)} fits to do, {args.jobs} processes", flush=True)
    with ProcessPoolExecutor(max(1, min(args.jobs, len(tasks) or 1))) as ex:
        for f in as_completed([ex.submit(fit_one, s) for s in tasks]):
            s, sec = f.result()
            print(f"  N_nodepth seed {s}: {sec:.0f} s", flush=True)


if __name__ == "__main__":
    main()
