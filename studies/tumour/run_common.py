"""Both sections with one microbe vocabulary (``microbes.py``); fits.

The reference GSM8516368 and the tumour section E514 (GSM9456848), each with
the points of ``out/points_common_<gsm>.parquet`` (cells of the export, microbes
with the common vocabulary and stratified thinning), and the final model:
the gene input of `smalti.pp.expression_field` with the Ntekas settings of
``examples/ntekas/genes.py`` (genes of the section's own fit cells, kernel sd
150 µm in the tissue and 800 µm in the lumen) and
smalti's default model (Latent, R = 90 µm, no trend smoothing, reconstruction
weight ``9 / F``). Hard core for cells: 8.4 µm in the reference (as before),
7.6 µm in E514 (two cells lie 7.66 µm apart; ``hard_core="auto"`` gives the
same) and 7.6 µm in G511, set explicitly so that the workshop pair has one rule
(``"auto"`` would give 8.3 µm there, two G511 cells lie 8.38 µm apart). Seeds 0, 1, 2
per section; 3 processes with ``SMALTI_THREADS = cores // 3``. The gene input is
cached per section in ``out/covariates_common<tag>_<gsm>.npz``.

    caffeinate -i uv run python studies/tumour/run_common.py --jobs 3
    caffeinate -i uv run python studies/tumour/run_common.py --jobs 3 --sections GSM9247063 GSM9456848 \
        --tag _g511 --seeds 5

``TUMOUR_LUMEN_SD=<µm>`` sets the lumen kernel of the gene input (default 800 µm)
for control fits; fits and the cached gene input then get the suffix ``_L<µm>``.

With ``--tanh`` (or ``TUMOUR_TANH=1`` in the environment, which the plot scripts
set before importing this module) the mark net is smalti's default tanh instead
of the SIREN (``mark_siren_w0=5``) of the poster fits, and the fits go to
``out/fits_common_tanh/``:

    caffeinate -i uv run python studies/tumour/run_common.py --jobs 3 --sections GSM9247063 GSM9456848 \
        --tag _g511 --seeds 5 --tanh
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))

OUT = HERE / "out"
#: tanh mark net (smalti's default) instead of the SIREN of the poster fits
TANH = os.environ.get("TUMOUR_TANH") == "1"
#: lumen kernel sd of the gene input in µm (control fits); unset: the 800 µm of genes.REGION_SD
LUMEN_SD = os.environ.get("TUMOUR_LUMEN_SD")
_LSUFFIX = f"_L{int(float(LUMEN_SD))}" if LUMEN_SD else ""
FITS = OUT / (("fits_common_tanh" if TANH else "fits_common") + _LSUFFIX)
LATENT_KW = {} if TANH else {"mark_siren_w0": 5.0}  # SIREN, as the poster fits
DATA = ROOT / "data" / "ntekas"
PROCESSED = ROOT.parent / "st-analysis" / "data" / "processed"
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
FRACS = {"fit": 0.5, "val": 0.2, "test": 0.3}
SECTIONS = ("GSM8516368", "GSM9456848")
LABEL = {"GSM8516368": "reference", "GSM9456848": "E514"}
#: G511: 7.6 µm as E514 (two G511 cells lie 8.38 µm apart), so the workshop pair has one rule
HARD_CORE = {"GSM8516368": {"cell": 8.4}, "GSM9456848": {"cell": 7.6}, "GSM9247063": {"cell": 7.6}}
SEEDS = (0, 1, 2)


def load_data(gsm: str, tag: str = ""):
    from smalti import Domain, PointPattern
    from smalti.pp import Split

    df = pd.read_parquet(OUT / f"points_common{tag}_{gsm}.parquet")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = PointPattern.from_dataframe(df, "x_um", "y_um", "mark", block="block", name=gsm)
    with np.load(DATA / f"{gsm}_domain.npz") as z:
        domain = Domain.from_labels(z["labels"], px_um=float(z["px_um"]), origin=tuple(z["origin"]),
                                    names={int(k): v for k, v in json.loads(str(z["names"])).items()},
                                    name=gsm)  # fmt: skip
    split = Split(pp, df.part_ref.map({s: k for k, s in enumerate(FRACS)}).to_numpy(),
                  tuple(FRACS), FRACS, seed=None)  # fmt: skip
    return pp, domain, split


def covariates(quad, split, gsm: str, tag: str = ""):
    """The gene input of section ``gsm`` (`smalti.pp.expression_field`), cached per quadrature."""
    import anndata
    import genes
    from genes import gene_input

    from smalti.pp import Covariates

    if LUMEN_SD:
        genes.REGION_SD = dict(genes.REGION_SD) | {"lumen": float(LUMEN_SD)}
    cache = OUT / f"covariates_common{tag}{_LSUFFIX}_{gsm}.npz"
    if cache.exists():
        with np.load(cache) as z:
            if np.array_equal(z["xy"], quad.xy):
                return Covariates(z["values"], tuple(str(n) for n in z["names"]), quad)
    _, dom, _ = load_data(gsm, tag)
    cov = gene_input(anndata.read_h5ad(PROCESSED / f"{gsm}_cell_host.h5ad"), quad, dom, split.fit)
    np.savez(cache, values=cov.values, names=np.array(cov.names), xy=quad.xy)
    return cov


def path(gsm: str, seed: int, tag: str = "") -> Path:
    return FITS / f"{gsm}_common{tag}_seed{seed}.pt"


def build(gsm: str, seed: int, n_channels: int | None = None, tag: str = ""):
    """The model of section ``gsm``; ``n_channels`` is not needed any more (`Latent`
    resolves the reconstruction weight ``9 / F``) and only kept for the callers."""
    from smalti import Smalti

    pp, dom, split = load_data(gsm, tag)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti(pp, dom, SUPPORT, covariates=partial(covariates, gsm=gsm, tag=tag),
                      hard_core=HARD_CORE[gsm], split=split, seed=seed,
                      latent_kw=LATENT_KW)  # fmt: skip


def fit_one(gsm: str, seed: int, n_channels: int, tag: str = "") -> dict:
    from smalti import set_threads

    set_threads()
    t0 = time.perf_counter()
    sm = build(gsm, seed, n_channels, tag)
    sm.fit()
    FITS.mkdir(parents=True, exist_ok=True)
    sm.save(path(gsm, seed, tag))
    return {"section": gsm, "seed": seed, "seconds": time.perf_counter() - t0,
            "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
            "best_epoch": int(sm.trace_.epoch[sm.trace_.best].iloc[0])}  # fmt: skip


def load(gsm: str, seed: int, tag: str = ""):
    from smalti import Smalti

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti.load(path(gsm, seed, tag))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--sections", nargs=2, default=list(SECTIONS))
    ap.add_argument("--tag", default="")
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--tanh", action="store_true", help="tanh mark net, out/fits_common_tanh/")
    args = ap.parse_args()
    if args.tanh and not TANH:  # re-import with the setting (also for the worker processes)
        os.environ["TUMOUR_TANH"] = "1"
        os.execv(sys.executable, [sys.executable, *sys.argv])
    sections, tag, seeds = tuple(args.sections), args.tag, tuple(range(args.seeds))
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(args.jobs)))
    channels = {}
    for gsm in sections:  # build and cache the gene input once per section
        sm = build(gsm, 0, tag=tag)
        channels[gsm] = len(sm.covariates.names)
        fit = sm.split.fit
        counts = pd.Series(fit.mark).map(lambda k, v=fit.vocab: v[k][1]).value_counts()
        print(f"{gsm}: {fit.n} fit points, {channels[gsm]} gene channels; fit points of the "
              f"rarest types: {counts.tail(5).to_dict()}", flush=True)  # fmt: skip
        del sm
    tasks = [(g, s) for g in sections for s in seeds if not path(g, s, tag).exists()]
    rows = []
    with ProcessPoolExecutor(max(1, min(args.jobs, len(tasks) or 1))) as ex:
        for f in as_completed([ex.submit(fit_one, g, s, channels[g], tag) for g, s in tasks]):
            r = f.result()
            rows.append(r)
            print(f"  {r['section']} seed {r['seed']}: {r['seconds']:.0f} s, peak "
                  f"{r['peak_rss_gb']:.1f} GB, best epoch {r['best_epoch']}", flush=True)  # fmt: skip
    if rows:
        pd.DataFrame(rows).to_csv(OUT / f"fit_times_common{tag}{'_tanh' if TANH else ''}.csv",
                                 index=False)


if __name__ == "__main__":
    main()
