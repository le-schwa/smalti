"""Tumour section E514 (GSM9456848) with the final gene-input model; fits.

The model is that of ``studies/genes`` (``build_final_l800.py``,
``run_final_l800.py``), built on the section's own data:

- points and domain: ``data/ntekas/GSM9456848_points_ref.parquet`` and
  ``GSM9456848_domain.npz`` (st-analysis ``export_points.py`` /
  ``export_domain.py``, reference settings), split by ``part_ref``;
- encoder input: the artefact filter of ``studies/genes`` (version 3 onwards),
  the genes expressed in at least 5 % of the section's fit cells, the
  type-corrected log expression per fit cell, at every node the Gaussian kernel
  mean over all fit cells without a cut-off (sd 150 µm at the tissue nodes,
  800 µm at the lumen nodes), every gene standardised per region; no other
  channels;
- Latent, R = 90 µm, ``trend_scale_um=None``, hard core 7.6 µm for cells (two cells of E514 lie 7.66 µm apart, below the
  8.4 µm of the reference section),
  current defaults, reconstruction weight ``9 / F``; seeds 0, 1, 2; 3
  processes with ``SMALTI_THREADS = cores // 3``.

The input is built once per quadrature and cached in
``out/covariates_<gsm>.npz`` (with the gene list in ``out/genes_<gsm>.txt``).

    caffeinate -i uv run python studies/tumour/run.py --jobs 3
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
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "studies" / "genes"))

OUT = HERE / "out"
FITS = OUT / "fits"
DATA = ROOT / "data" / "ntekas"
PROCESSED = ROOT.parent / "st-analysis" / "data" / "processed"
GSM = "GSM9456848"
SEEDS = (0, 1, 2)
R_MAX = 90.0
#: below the smallest distance of two cells in E514 (7.66 µm); the reference uses 8.4 µm
HARD_CORE = {"cell": 7.6}
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
FRACS = {"fit": 0.5, "val": 0.2, "test": 0.3}
SIGMA_TISSUE, SIGMA_LUMEN = 150.0, 800.0
BASE_CHANNELS = 9


def load_data(gsm: str = GSM):
    from smalti import Domain, PointPattern
    from smalti.pp import Split

    df = pd.read_parquet(DATA / f"{gsm}_points_ref.parquet")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # duplicate coordinates are expected
        pp = PointPattern.from_dataframe(df, "x_um", "y_um", "mark", block="block", name=gsm)
    with np.load(DATA / f"{gsm}_domain.npz") as z:
        domain = Domain.from_labels(z["labels"], px_um=float(z["px_um"]), origin=tuple(z["origin"]),
                                    names={int(k): v for k, v in json.loads(str(z["names"])).items()},
                                    name=gsm)  # fmt: skip
    split = Split(pp, df.part_ref.map({s: k for k, s in enumerate(FRACS)}).to_numpy(),
                  tuple(FRACS), FRACS, seed=None)  # fmt: skip
    return pp, domain, split


def build_input(quad, split, gsm: str = GSM):
    """Genes, type-corrected log expression (fit cells x genes) and the fit cells' positions."""
    import anndata
    import build as B
    import build_v2 as B2

    fit = split.fit
    cell = fit.point_block == fit.blocks.index("cell")
    xy = fit.xy[cell]
    types = np.array([fit.vocab[k][1] for k in fit.mark[cell]])
    adata = anndata.read_h5ad(PROCESSED / f"{gsm}_cell_host.h5ad")
    spatial = pd.DataFrame(np.asarray(adata.obsm["spatial"], dtype=np.float64), columns=["x", "y"])
    spatial["row"] = np.arange(len(spatial))
    hits = (
        pd.DataFrame(xy, columns=["x", "y"]).reset_index().merge(spatial, on=["x", "y"], how="left")
    )
    if hits.row.isna().any() or not hits.row.is_unique or len(hits) != len(xy):
        raise ValueError("the fit cells do not match the cell AnnData one to one")
    rows = hits.sort_values("index").row.to_numpy().astype(np.int64)
    names = pd.Index(adata.var_names)
    removed = B.artefact_genes(names)
    for k, pat in B2.EXTRA_ARTEFACTS.items():
        removed[k] = list(names[names.str.contains(pat, regex=True)])
    removed["long (lumen check v1)"] = [g for g in B2.LONG_GENES if g in names]
    drop = set().union(*removed.values())
    keep = np.array([g not in drop for g in names])
    sub = adata[rows][:, keep]
    counts = sub.X.tocsc()
    total = np.asarray(counts.sum(axis=1)).ravel()
    expressed = np.asarray((counts > 0).mean(axis=0)).ravel() >= B2.MIN_SHARE
    genes = list(np.asarray(sub.var_names)[expressed])
    c = counts[:, expressed].toarray().astype(np.float64)
    x = np.log1p(1e4 * c / total[:, None])
    r = x - pd.DataFrame(x).groupby(types).transform("mean").to_numpy()
    return genes, r, xy


def covariates(quad, split, gsm: str = GSM):
    """``covariates(quad, split)`` for `Smalti`: built once per quadrature, then cached."""
    import build_v3 as B3

    from smalti.pp import Covariates

    cache = OUT / f"covariates_{gsm}.npz"
    if cache.exists():
        with np.load(cache) as z:
            if np.array_equal(z["xy"], quad.xy):
                return Covariates(z["values"], tuple(str(n) for n in z["names"]), quad)
    genes, r, cell_xy = build_input(quad, split, gsm)
    _, domain, _ = load_data(gsm)
    code = {v: k for k, v in domain.names.items()}
    lab = domain.label_at(quad.xy)
    tissue, lumen = lab == code["tissue"], lab == code["lumen"]
    if (~(tissue | lumen)).any():
        raise ValueError("nodes outside tissue and lumen")
    num_t, den_t = B3.kernel_mean(quad.xy[tissue], cell_xy, r, SIGMA_TISSUE)
    num_l, den_l = B3.kernel_mean(quad.xy[lumen], cell_xy, r, SIGMA_LUMEN)
    values = np.zeros((len(quad.xy), len(genes)))
    values[tissue] = B3.std(num_t / den_t[:, None])
    values[lumen] = B3.std(num_l / den_l[:, None])
    names = [f"g:{g}" for g in genes]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, values=values, names=np.array(names), xy=quad.xy)
    (OUT / f"genes_{gsm}.txt").write_text("\n".join(genes) + "\n")
    return Covariates(values, tuple(names), quad)


def path(seed: int, gsm: str = GSM) -> Path:
    return FITS / f"{gsm}_genes_final_l800_seed{seed}.pt"


def build(seed: int, gsm: str = GSM, n_channels: int | None = None):
    from smalti import Smalti
    from smalti.model import RadialBasis

    pp, domain, split = load_data(gsm)
    kw = {"private_dims": {"microbe": 16}, "private_hidden": (32,)}
    if n_channels is not None:
        kw["weights"] = {"recon": BASE_CHANNELS / n_channels}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti(pp, domain, SUPPORT, intensity="latent", covariates=covariates,
                      latent_kw=kw, hard_core=HARD_CORE, split=split, seed=seed,
                      basis=RadialBasis.quadratic(R_MAX, 8), trend_scale_um=None)  # fmt: skip


def fit_one(seed: int, n_channels: int) -> dict:
    from smalti import set_threads

    set_threads()
    t0 = time.perf_counter()
    sm = build(seed, n_channels=n_channels)
    if len(sm.covariates.names) != n_channels:
        raise ValueError("the number of channels changed")
    sm.fit()
    FITS.mkdir(parents=True, exist_ok=True)
    sm.save(path(seed))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"seed": seed, "seconds": time.perf_counter() - t0, "peak_rss_gb": peak / 1e9,
            "best_epoch": int(sm.trace_.epoch[sm.trace_.best].iloc[0])}  # fmt: skip


def load(seed: int, gsm: str = GSM):
    from smalti import Smalti

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti.load(path(seed, gsm))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(args.jobs)))
    # build the input once in this process (the quadrature of a first build), so the
    # workers read the cache and the reconstruction weight knows the number of channels
    sm = build(0)
    n_channels = len(sm.covariates.names)
    pp = sm.split.fit
    print(f"{GSM}: {pp.n} fit points; {n_channels} gene channels; {len(sm.quad.xy)} nodes",
          flush=True)  # fmt: skip
    del sm
    tasks = [s for s in SEEDS if not path(s).exists()]
    rows = []
    with ProcessPoolExecutor(max(1, min(args.jobs, len(tasks) or 1))) as ex:
        for f in as_completed([ex.submit(fit_one, s, n_channels) for s in tasks]):
            r = f.result()
            rows.append(r)
            print(f"  seed {r['seed']}: {r['seconds']:.0f} s, peak {r['peak_rss_gb']:.1f} GB, "
                  f"best epoch {r['best_epoch']}", flush=True)  # fmt: skip
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "fit_times.csv", index=False)


if __name__ == "__main__":
    main()
