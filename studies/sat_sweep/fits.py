"""Step 1: fits with the soft saturation bound sat in {1, 2, 5} (sat = 3: the existing fits).

Exactly the settings of the main fits otherwise (tanh mark net, LATENT_DEFAULTS,
RadialBasis.quadratic(90, 8), EmbeddingInteraction E = 8, recon 9 / F, default
fit schedule and early stopping), seeds 0-4:

- E514, G511: ``studies/tumour/run_common.py --tanh --tag _g511`` (common
  vocabulary, hard core 7.6 µm);
- reference GSM8516368: ``studies/genes/run_final_l800_tanh.py`` (hard core
  8.4 µm, reference split).

Per fit: PNLL on fit/val/test, type accuracy on the test part (cells, microbes)
and the curves (`smalti.compare.curves`) to ``out/fits/``; the ``.pt`` file of
seed 0 (for the simulations) to ``out/fits/<section>_sat<k>_seed0.pt``.

    caffeinate -i uv run python studies/sat_sweep/fits.py --jobs 3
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "studies" / "paper_regen", ROOT / "studies" / "genes", ROOT / "studies" / "tumour",
          ROOT / "examples" / "ntekas"):  # fmt: skip
    sys.path.insert(0, str(p))
os.environ["TUMOUR_TANH"] = "1"
FITS = HERE / "out" / "fits"
SATS = (1.0, 2.0, 5.0)
SECTIONS = ("E514", "G511", "ref")
GSM = {"E514": "GSM9456848", "G511": "GSM9247063", "ref": "GSM8516368"}
SEEDS = range(5)


def tag(sec: str, sat: float, seed: int) -> str:
    return f"{sec}_sat{sat:g}_seed{seed}"


def build(sec: str, sat: float, seed: int):
    from functools import partial

    from smalti import Smalti
    from smalti.model import Saturation

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if sec == "ref":
            from evaluate import SUPPORT, load_data
            from run_final_l800_tanh import GeneCovariates

            pp, domain, split = load_data()
            return Smalti(pp, domain, SUPPORT, covariates=GeneCovariates(), split=split, seed=seed,
                          saturation=Saturation(sat, "soft"))  # fmt: skip
        import run_common as RC

        assert RC.TANH and not RC.LUMEN_SD
        g = GSM[sec]
        pp, dom, split = RC.load_data(g, "_g511")
        return Smalti(pp, dom, RC.SUPPORT, covariates=partial(RC.covariates, gsm=g, tag="_g511"),
                      hard_core=RC.HARD_CORE[g], split=split, seed=seed, latent_kw=RC.LATENT_KW,
                      saturation=Saturation(sat, "soft"))  # fmt: skip


def metrics(sm) -> dict:
    p = sm.pnll(["fit", "val", "test"])
    acc = sm.mark_accuracy("test")
    out = {f"pnll_{k}": v for k, v in p.items()}
    for block in ("cell", "microbe"):
        out[f"acc_{block}"] = float(acc.loc[(block, "all", "model"), "accuracy"])
        out[f"bacc_{block}"] = float(acc.loc[(block, "all", "model"), "balanced_accuracy"])
    return out


def fit_one(sec: str, sat: float, seed: int) -> dict:
    import shutil

    from smalti import compare, set_threads

    set_threads()
    if shutil.disk_usage(ROOT).free / 1e9 < 1.0:
        raise RuntimeError("less than 1 GB free; stopped")
    t0 = time.perf_counter()
    sm = build(sec, sat, seed)
    sm.fit()
    FITS.mkdir(parents=True, exist_ok=True)
    compare.curves(sm).to_parquet(FITS / f"{tag(sec, sat, seed)}_curves.parquet")
    if seed == 0:
        sm.save(FITS / f"{tag(sec, sat, seed)}.pt")
    return {"section": sec, "sat": sat, "seed": seed, "seconds": time.perf_counter() - t0,
            "best_epoch": int(sm.trace_.epoch[sm.trace_.best].iloc[0])} | metrics(sm)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(args.jobs)))
    tasks = [(s, sat, k) for s in SECTIONS for sat in SATS for k in SEEDS
             if not (FITS / f"{tag(s, sat, k)}_curves.parquet").exists()]  # fmt: skip
    print(f"{len(tasks)} fits, {args.jobs} processes", flush=True)
    log = HERE / "out" / "fits.csv"
    with ProcessPoolExecutor(args.jobs) as ex:
        futs = {ex.submit(fit_one, *t): t for t in tasks}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:
                r = {"section": futs[f][0], "sat": futs[f][1], "seed": futs[f][2], "error": repr(e)}
            print(r, flush=True)
            old = pd.read_csv(log) if log.exists() else None
            pd.concat([old, pd.DataFrame([r])]).to_csv(log, index=False)


if __name__ == "__main__":
    main()
