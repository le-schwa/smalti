"""Fits of the final model with a tanh mark net: ``Genes_final_l800_tanh``.

As ``run_final_l800.py`` (the poster), but with smalti's default tanh mark net
instead of the SIREN (``mark_siren_w0=5``). Fits go to ``out/fits_final_l800_tanh/``.


The latent field reads only the gene input of ``build_final_l800.py``, now
built by `smalti.pp.expression_field` with the Ntekas settings of
``examples/ntekas/genes.py`` (114 genes; kernel sd 150 µm in the tissue and
800 µm in the lumen; every gene standardised per region; no other channels).
The model is smalti's default (v0.2.0): latent intensity (covariates given),
``RadialBasis.quadratic(90, 8)``, 16 private microbe dimensions, reconstruction
weight ``9 / F``, ``trend_scale_um=None``, hard core 8.4 µm for cells
(``hard_core="auto"``), with the reference split and the default fit (500
epochs, early stopping).
``tests/test_release_equivalence.py`` checks that this gives the fits of the
poster, which were made with the same settings written out
(``latent_kw={"mark_siren_w0": 5.0, "private_dims": {"microbe": 16}, "private_hidden": (32,),
"weights": {"recon": 9 / F}}``) on the stored file
``out/covariates_genes_final_l800.npz``.

Seeds 0, 1, 2 by default; the poster uses seeds 0-4 (``--seeds 5``). The
argument ``sigma`` is only a tag (150). 3 processes with
``SMALTI_THREADS = cores // 3``. Run time and peak memory (max RSS) per fit go
to ``out/fit_times_final_l800_tanh.csv``.

    caffeinate -i uv run python studies/genes/run_final_l800_tanh.py --jobs 3 --seeds 5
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

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))

OUT = HERE / "out"
FITS = OUT / "fits_final_l800_tanh"
SIGMAS = (150,)
SEEDS = (0, 1, 2)
R_MAX = 90.0
CELL_HOST = ROOT.parent / "st-analysis" / "data" / "processed" / "GSM8516368_cell_host.h5ad"


class GeneCovariates:
    """``covariates(quad, split)``: the gene input of the fit part (picklable for the process pool)."""

    def __call__(self, quad, split):
        import anndata
        from evaluate import load_data
        from genes import gene_input

        _, domain, _ = load_data()
        return gene_input(anndata.read_h5ad(CELL_HOST), quad, domain, split.fit)


def path(sigma: int, seed: int) -> Path:
    return FITS / f"Genes_final_l800_tanh_seed{seed}.pt"


def build(sigma: int, seed: int):
    from evaluate import SUPPORT, load_data

    from smalti import Smalti

    pp, domain, split = load_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti(pp, domain, SUPPORT, covariates=GeneCovariates(), split=split, seed=seed)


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
        out = OUT / "fit_times_final_l800_tanh.csv"
        old = pd.read_csv(out) if out.exists() else None
        pd.concat([old, pd.DataFrame(rows)]).to_csv(out, index=False)


if __name__ == "__main__":
    main()
