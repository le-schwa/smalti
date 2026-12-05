"""Both sections with one microbe vocabulary (``microbes.py``); fits.

The reference GSM8516368 and the tumour section E514 (GSM9456848), each with
the points of ``out/points_common_<gsm>.parquet`` (cells of the export, microbes
with the common vocabulary and stratified thinning), and the final gene-input
model of ``run.py`` (genes of the section's own fit cells, kernel means 150 µm
in the tissue and 800 µm in the lumen, Latent, R = 90 µm, no trend smoothing,
reconstruction weight ``9 / F``). Hard core for cells: 8.4 µm in the reference
(as before), 7.6 µm in E514 (two cells lie 7.66 µm apart). Seeds 0, 1, 2 per
section; 3 processes with ``SMALTI_THREADS = cores // 3``. The gene input is
cached per section in ``out/covariates_common_<gsm>.npz``.

    caffeinate -i uv run python studies/tumour/run_common.py --jobs 3
    caffeinate -i uv run python studies/tumour/run_common.py --jobs 3 --sections GSM9247063 GSM9456848 \
        --tag _g511 --seeds 5
"""

from __future__ import annotations

import argparse
import importlib.util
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
sys.path.insert(0, str(ROOT / "studies" / "genes"))


def _module(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


T = _module("tumour_run", HERE / "run.py")  # studies/genes has a run.py as well

OUT = T.OUT
FITS = OUT / "fits_common"
SECTIONS = ("GSM8516368", "GSM9456848")
LABEL = {"GSM8516368": "reference", "GSM9456848": "E514"}
#: G511: 7.6 µm as E514 (two G511 cells lie 8.38 µm apart), so the workshop pair has one rule
HARD_CORE = {"GSM8516368": {"cell": 8.4}, "GSM9456848": {"cell": 7.6}, "GSM9247063": {"cell": 7.6}}
SEEDS = (0, 1, 2)


def load_data(gsm: str, tag: str = ""):
    import json

    from smalti import Domain, PointPattern
    from smalti.pp import Split

    df = pd.read_parquet(OUT / f"points_common{tag}_{gsm}.parquet")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = PointPattern.from_dataframe(df, "x_um", "y_um", "mark", block="block", name=gsm)
    with np.load(T.DATA / f"{gsm}_domain.npz") as z:
        domain = Domain.from_labels(z["labels"], px_um=float(z["px_um"]), origin=tuple(z["origin"]),
                                    names={int(k): v for k, v in json.loads(str(z["names"])).items()},
                                    name=gsm)  # fmt: skip
    split = Split(pp, df.part_ref.map({s: k for k, s in enumerate(T.FRACS)}).to_numpy(),
                  tuple(T.FRACS), T.FRACS, seed=None)  # fmt: skip
    return pp, domain, split


def covariates(quad, split, gsm: str, tag: str = ""):
    """The final gene input of ``run.py`` for section ``gsm``, cached per quadrature."""
    import build_v3 as B3

    from smalti.pp import Covariates

    cache = OUT / f"covariates_common{tag}_{gsm}.npz"
    if cache.exists():
        with np.load(cache) as z:
            if np.array_equal(z["xy"], quad.xy):
                return Covariates(z["values"], tuple(str(n) for n in z["names"]), quad)
    genes, r, cell_xy = T.build_input(quad, split, gsm)
    _, dom, _ = load_data(gsm, tag)
    code = {v: k for k, v in dom.names.items()}
    lab = dom.label_at(quad.xy)
    tissue, lumen = lab == code["tissue"], lab == code["lumen"]
    num_t, den_t = B3.kernel_mean(quad.xy[tissue], cell_xy, r, T.SIGMA_TISSUE)
    num_l, den_l = B3.kernel_mean(quad.xy[lumen], cell_xy, r, T.SIGMA_LUMEN)
    values = np.zeros((len(quad.xy), len(genes)))
    values[tissue] = B3.std(num_t / den_t[:, None])
    values[lumen] = B3.std(num_l / den_l[:, None])
    names = [f"g:{g}" for g in genes]
    np.savez(cache, values=values, names=np.array(names), xy=quad.xy)
    return Covariates(values, tuple(names), quad)


def path(gsm: str, seed: int, tag: str = "") -> Path:
    return FITS / f"{gsm}_common{tag}_seed{seed}.pt"


def build(gsm: str, seed: int, n_channels: int | None = None, tag: str = ""):
    from smalti import Smalti
    from smalti.model import RadialBasis

    pp, dom, split = load_data(gsm, tag)
    kw = {"private_dims": {"microbe": 16}, "private_hidden": (32,)}
    if n_channels is not None:
        kw["weights"] = {"recon": T.BASE_CHANNELS / n_channels}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti(pp, dom, T.SUPPORT, intensity="latent", covariates=partial(covariates, gsm=gsm, tag=tag),
                      latent_kw=kw, hard_core=HARD_CORE[gsm], split=split, seed=seed,
                      basis=RadialBasis.quadratic(T.R_MAX, 8), trend_scale_um=None)  # fmt: skip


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
    args = ap.parse_args()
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
        pd.DataFrame(rows).to_csv(OUT / f"fit_times_common{tag}.csv", index=False)


if __name__ == "__main__":
    main()
