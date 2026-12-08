"""Lumen-kernel control fits of the case study (G511, E514), tanh model.

As ``studies/tumour/run_common.py --tanh --tag _g511`` (common 13-genus
vocabulary, thinning <= 3,000 per genus, hard core 7.6 µm, R = 90 µm, tanh
mark net), only the lumen kernel of the gene input changes
(``TUMOUR_LUMEN_SD``; tissue stays 150 µm). Seeds 0-4 per section.

Per fit: the PNLL of val and test by block and region (``pnll_parts`` of
``studies/genes/compare_lumen_kernel.py``) and the curves
(`smalti.compare.curves`, phi on 241 distances per pair, hard core applied)
to ``out/lumen_control/L<sd>/``. The ``.pt`` file is kept for seed 0 only
(``studies/tumour/out/fits_common_tanh_L<sd>/``), for the simulation.
``--lumen 800`` writes the same tables for the existing main fits (no refit).

    caffeinate -i uv run python studies/paper_regen/g_lumen_fits.py --lumen 300 --jobs 3
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

import common as C

SECTIONS = ("GSM9247063", "GSM9456848")
NAME = {"GSM9247063": "G511", "GSM9456848": "E514"}
SEEDS = range(5)
TAG = "_g511"
MIN_FREE_GB = 1.0


def outdir(lumen: int):
    return C.OUT / "lumen_control" / f"L{lumen}"


def _module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def tables(sm, gsm: str, seed: int, lumen: int) -> None:
    from smalti import compare

    CLK = _module("compare_lumen_kernel", C.GENES / "compare_lumen_kernel.py")
    out = outdir(lumen)
    out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts = pd.concat([CLK.pnll_parts(sm, p) for p in ("val", "test")])
    parts.assign(section=NAME[gsm], seed=seed, lumen=lumen).to_csv(
        out / f"{NAME[gsm]}_seed{seed}_pnll.csv", index=False)  # fmt: skip
    compare.curves(sm).to_parquet(out / f"{NAME[gsm]}_seed{seed}_curves.parquet")


def fit_one(gsm: str, seed: int, lumen: int) -> dict:
    import run_common as RC

    from smalti import set_threads

    set_threads()
    free = shutil.disk_usage(C.ROOT).free / 1e9
    if free < MIN_FREE_GB:
        raise RuntimeError(f"only {free:.2f} GB free; stopped")
    t0 = time.perf_counter()
    sm = RC.build(gsm, seed, tag=TAG)
    sm.fit()
    tables(sm, gsm, seed, lumen)
    if seed == 0:
        RC.FITS.mkdir(parents=True, exist_ok=True)
        sm.save(RC.path(gsm, seed, TAG))
    p = sm.pnll(["fit", "val", "test"])
    return {"section": NAME[gsm], "seed": seed, "lumen": lumen, "seconds": time.perf_counter() - t0,
            "best_epoch": int(sm.trace_.epoch[sm.trace_.best].iloc[0])} | {f"pnll_{k}": v for k, v in p.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lumen", type=int, required=True)
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    if args.lumen < 150:
        raise SystemExit("the lumen kernel must stay >= 150 µm (separation of scales from R = 90 µm)")
    if args.lumen != 800 and os.environ.get("TUMOUR_LUMEN_SD") != str(args.lumen):
        os.environ["TUMOUR_LUMEN_SD"] = str(args.lumen)  # also for the worker processes
        os.execv(sys.executable, [sys.executable, *sys.argv])
    import run_common as RC

    C.quiet()
    if args.lumen == 800:  # the existing main fits: tables only
        for gsm in SECTIONS:
            for s in SEEDS:
                if not (outdir(800) / f"{NAME[gsm]}_seed{s}_curves.parquet").exists():
                    tables(RC.load(gsm, s, TAG), gsm, s, 800)
        print("main fits: tables written", flush=True)
        return
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(args.jobs)))
    for gsm in SECTIONS:  # build and cache the gene input once per section
        RC.build(gsm, 0, tag=TAG)
    tasks = [(g, s) for g in SECTIONS for s in SEEDS
             if not (outdir(args.lumen) / f"{NAME[g]}_seed{s}_curves.parquet").exists()]  # fmt: skip
    print(f"lumen {args.lumen} µm: {len(tasks)} fits, FITS={RC.FITS}", flush=True)
    rows = []
    with ProcessPoolExecutor(max(1, min(args.jobs, len(tasks) or 1))) as ex:
        futs = {ex.submit(fit_one, g, s, args.lumen): (g, s) for g, s in tasks}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:
                r = {"section": NAME[futs[f][0]], "seed": futs[f][1], "lumen": args.lumen, "error": repr(e)}
            print(r, flush=True)
            rows.append(r)
    log = C.OUT / "lumen_control" / "fits.csv"
    old = pd.read_csv(log) if log.exists() else None
    pd.concat([old, pd.DataFrame(rows)]).to_csv(log, index=False)


if __name__ == "__main__":
    main()
