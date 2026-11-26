"""Export the encoder input of the reference SI-VAE fit, for `compare_covariates.py`.

Runs in the st-analysis environment and imports st-analysis, not smalti. Run
it from the st-analysis directory, because st-analysis finds its data relative
to the working directory:

    cd ../st-analysis && uv run python ../smalti/examples/ntekas/export_reference_covariates.py

Rebuilds the encoder input exactly as
``st-analysis/scripts/run_healthy_vs_tumor.py::load_fit`` does for
``results/sivae_recommended_sat3.0/GSM8516368`` (same points, window,
quadrature, split and ``sivae.encoder_input`` call; the params come from that
script's own ``build_params``), checks that the channel names equal
``meta.json`` ``channels.plain`` and saves values and node xy to
``out/covariates_ref_st_analysis.npz``. Nothing in st-analysis is modified.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "st-analysis"
FIT_DIR = ROOT / "results" / "sivae_recommended_sat3.0" / "GSM8516368"
OUT = HERE / "out"
sys.path.insert(0, str(ROOT / "scripts"))

import run_healthy_vs_tumor as rh
from st_analysis import sivae as sv
from st_analysis.baseline import run_baseline
from st_analysis.datasets import load_manifest
from st_analysis.joint_eval import combine_patterns
from st_analysis.neural_cox import assign_parts, full_window, quadrature
from st_analysis.neural_gibbs import recommended_hardcore_r0

t_all = time.perf_counter()
# -- load_fit, up to the encoder input ------------------------------------------ #
meta = json.loads((FIT_DIR / "meta.json").read_text())
# This directory predates the fields `init_seed` (`49`) and `mic_max` (`55`),
# which `load_fit` reads with `meta[...]`. The values are the ones
# `run_baseline_sivae.py` documents for every directory written before them
# (`--init-seed` default 0, `mic_max` 40000); the point, mark and node counts
# asserted below check that they rebuild the fitted design.
meta.setdefault("init_seed", 0)
meta.setdefault("mic_max", 40_000)
summary = pd.read_csv(FIT_DIR / "summary.csv", index_col=0)
section_name = meta["section"]
r0 = float(meta.get("hardcore_r0_um") or recommended_hardcore_r0(section_name))
note = str(summary.loc[rh.CONFIG, "note"])
sat = float(note.split("sat=")[1].split()[0])
cell_max = meta.get("cell_max")
meta = {**meta, "sat": sat, "r0": r0}
P = rh.build_params(meta, r0)
section = load_manifest().get(section_name)
t = time.perf_counter()
run = run_baseline(section, P.baseline, verbose=False)
print(f"run_baseline: {time.perf_counter() - t:.1f} s")
geom = run.geom

cells_all = run.cells
finite = np.isfinite(cells_all.x_um) & np.isfinite(cells_all.y_um)
cell_all = cells_all[finite].copy()
cell_all["celltype"] = cell_all.celltype.astype(str)
cell_all = rh.thin_cells(cell_all, cell_max, seed=int(meta.get("cell_thin_seed", 0)))
mic_all = rh.microbe_points(
    run.micro,
    top_k=rh.TOP_GENERA,
    taxon_level="genus",
    n_max=int(meta["mic_max"]),
    seed=int(meta.get("mic_seed", 0)),
    drop_unresolved=True,
)
cell_pts, _ = sv.filter_to_support(cell_all.assign(kind="cell"), geom)
mic_pts, _ = sv.filter_to_support(mic_all.assign(kind="microbe"), geom)
pts, types, is_cell = combine_patterns(cell_pts, mic_pts)
assert len(types) == meta["n_marks"], "mark space differs from the fit"
assert len(pts) == meta["n_points"], "point set differs from the fit"

win = full_window(geom, P, pts[["x_um", "y_um"]].to_numpy())
quad = quadrature(win)
assert len(quad.xy) == meta["n_quad"], "quadrature differs from the fit"
parts = assign_parts(len(pts), P)
n_cell = len(cell_pts)
is_fit = parts == "fit"
cell_fit = cell_pts.iloc[np.flatnonzero(is_fit[:n_cell])]
mic_fit = mic_pts.iloc[np.flatnonzero(is_fit[n_cell:])]

t = time.perf_counter()
x, names = sv.encoder_input(
    quad,
    P,
    cell_fit,
    mic_fit,
    cell_host=run.cell_host,
    cell_types=sorted(cell_pts.celltype.unique()),
    taxa_types=sorted(mic_pts.celltype.astype(str).unique()),
    geom=geom,
)
print(f"encoder_input: {time.perf_counter() - t:.1f} s")
assert names == meta["channels"]["plain"], "encoder channels differ from the fit"

OUT.mkdir(exist_ok=True)
path = OUT / "covariates_ref_st_analysis.npz"
np.savez(
    path,
    values=np.asarray(x, dtype=np.float64),
    names=np.array(names),
    xy=np.asarray(quad.xy, dtype=np.float64),
    cell_fit_xy=cell_fit[["x_um", "y_um"]].to_numpy(dtype=np.float64),
    mic_fit_xy=mic_fit[["x_um", "y_um"]].to_numpy(dtype=np.float64),
)
print(
    f"{len(quad.xy):,} nodes x {len(names)} channels, {len(cell_fit):,} fit cells, "
    f"{len(mic_fit):,} fit microbes; window {quad.shape}, px {quad.weight**0.5:g} µm"
)
print(f"saved {path} ({time.perf_counter() - t_all:.1f} s)")
