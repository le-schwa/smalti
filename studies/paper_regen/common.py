"""Shared helpers for regenerating the camera-ready figures with the tanh fits.

The final model of the ml4spatialbio paper with a tanh mark net
(``studies/genes/run_final_l800_tanh.py``, ``studies/tumour/run_common.py --tanh``).
Every figure is written to the paper's ``figures/`` under its old name; the
old file is copied to ``figures/_submitted_backup/`` first (once).
"""

from __future__ import annotations

import os
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GENES = ROOT / "studies" / "genes"
TUMOUR = ROOT / "studies" / "tumour"
NTEKAS = ROOT / "examples" / "ntekas"
for p in (GENES, TUMOUR, NTEKAS):
    sys.path.insert(0, str(p))
os.environ["TUMOUR_TANH"] = "1"  # run_common: tanh fits in out/fits_common_tanh

PAPER = (ROOT.parents[1] / "A Generative Latent Neural Spatial Point Process Model for "
         "Host–Microbe Spatial Transcriptomics Data" / "Workshop Version Paris")  # fmt: skip
FIG = PAPER / "figures"
BACKUP = FIG / "_submitted_backup"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

SEEDS = range(5)
MIN_FIT = 50
MICROBE_UM = 2.0
HARD_CORE_UM = 8.4
X_MAX = 5.0
BLUE, RED, GREY = "#2f5f98", "#c0392b", "0.85"
CELLS_PARQUET = ROOT.parent / "st-analysis" / "results" / "baseline" / "GSM8516368" / "cells.parquet"


def save(fig, name: str, dpi: int = 300) -> Path:
    """Write ``figures/<name>``; back up the old file once."""
    target = FIG / name
    BACKUP.mkdir(exist_ok=True)
    if target.exists() and not (BACKUP / name).exists():
        shutil.copy2(target, BACKUP / name)
    fig.savefig(target, dpi=dpi, bbox_inches="tight")
    return target


def ref_fits(seeds=SEEDS):
    """The tanh fits of the reference section."""
    import run_final_l800_tanh as RT

    return [RT.load(150, s) for s in seeds]


def case_fits(gsm: str, seeds=SEEDS):
    import run_common as RC

    assert RC.TANH, "run_common must be imported with TUMOUR_TANH=1"
    return [RC.load(gsm, s, "_g511") for s in seeds]


def cell_radii(path: Path = CELLS_PARQUET) -> pd.Series:
    return pd.read_parquet(path).groupby("celltype", observed=True).r_gyr.median()


def radius(t, cells: pd.Series) -> float:
    return MICROBE_UM if t[0] == "microbe" else float(cells[t[1]])


def sizes_of(types, cells: pd.Series) -> dict:
    return {t: radius(t, cells) for t in types}


def frequent_types(sm, min_fit: int = MIN_FIT, drop_pooled: bool = True) -> list:
    fit = sm.split.fit
    vocab = list(fit.vocab)
    cnt = pd.Series([vocab[k] for k in fit.mark]).value_counts()
    return [t for t in vocab if cnt.get(t, 0) >= min_fit and not (drop_pooled and t[1] == "andere")]


def profiles(sms, r: np.ndarray) -> np.ndarray:
    """(n_fits, len(r), K, K) phi of every fit on ``r``."""
    import torch

    with torch.no_grad():
        return np.array([np.asarray(sm.model.interaction.profile(r)) for sm in sms])


def shoulder(r: np.ndarray, phi: np.ndarray, r0: float = 0.0, window: float = 40.0):
    """First upward zero crossing beyond the repulsive core (and ``r0``) and the
    maximum within ``window`` µm after it: ``(r_cross, r_star, phi_star)`` or None."""
    ok = r >= r0
    r, phi = r[ok], phi[ok]
    neg = np.nonzero(phi < 0)[0]
    if not len(neg):
        return None
    start = neg[0]
    up = np.nonzero((phi[start:-1] < 0) & (phi[start + 1:] >= 0))[0]
    if not len(up):
        return None
    k = start + up[0] + 1
    rc = r[k]
    w = (r >= rc) & (r <= rc + window)
    j = np.argmax(np.where(w, phi, -np.inf))
    if phi[j] <= 0:
        return None
    return rc, r[j], phi[j]


def quiet():
    warnings.simplefilter("ignore")


SIMS_REF = OUT / "sims_ref_tanh_seed0.npz"


def ref_sims(sm, n: int = 39, cache: Path = SIMS_REF):
    """``n`` joint simulations of a fit (``simulate_many``, root seed 0), cached
    in the format of ``studies/scales/analyse.py`` (``sizes``, ``xy``, ``mark``)."""
    import time

    from smalti import PointPattern
    from smalti.evaluate import simulate_many

    if cache.exists():
        with np.load(cache) as z:
            cuts = np.cumsum(z["sizes"])[:-1]
            return [PointPattern(a, b, sm.split.fit.vocab)
                    for a, b in zip(np.split(z["xy"], cuts), np.split(z["mark"], cuts))]  # fmt: skip
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sims = simulate_many(sm, n, seed=0)
    print(f"{n} simulations: {time.perf_counter() - t0:.0f} s", flush=True)
    np.savez(cache, sizes=[p.n for p in sims], xy=np.concatenate([p.xy for p in sims]),
             mark=np.concatenate([p.mark for p in sims]))  # fmt: skip
    return sims


ABBREV = {"Erythroid-like and erythroid precursor cells": "Erythroid",
          "Erythroid-like and erythroid precursor": "Erythroid",
          "Glandular epithelial cells": "Gland. epithelial", "Enteroendocrine cells": "Enteroendocr.",
          "andere": "other"}  # fmt: skip


def short(name: str) -> str:
    """Short type names for dense panel titles (as in the submitted figures)."""
    if name in ABBREV:
        return ABBREV[name]
    for long, s in (("Immature Enterocytes", "ImmEnt"), ("Mature Enterocytes", "MatEnt")):
        if name.startswith(long):
            return name.replace(long, s)
    return name.replace(" cells", "")


def geometry():
    """``studies/geometry/analyse.py`` (with its ``S`` = scales analysis and ``G`` = geometry run)."""
    import importlib.util

    if "geometry_analyse" in sys.modules:
        return sys.modules["geometry_analyse"]
    file = ROOT / "studies" / "geometry" / "analyse.py"
    spec = importlib.util.spec_from_file_location("geometry_analyse", file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["geometry_analyse"] = mod
    spec.loader.exec_module(mod)
    return mod
