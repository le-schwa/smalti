"""One-off check: smalti.model.quadrature against the st-analysis reference.

Reference: geometry from ``run_baseline`` (as in ``scripts/run_calib_realization.py``),
``full_window`` over the points of the reference export with ``win_px_um = 20``,
``quadrature(win)`` and ``support_masks(geom, quad, is_cell, "tissue", "body")``.
smalti: the domain from ``export_domain.py`` and
``quadrature(domain, pp, SUPPORT, 20.0)``, over the whole domain. The reference
grid covers only ``full_window``'s rectangle around the points, so smalti's
nodes are restricted to that rectangle for the node-by-node match. Needs
st-analysis' environment and the raw data:

    uv run --project ../st-analysis python examples/ntekas/verify_quadrature.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from st_analysis import sivae as sv
from st_analysis.baseline import BaselineParams, run_baseline
from st_analysis.datasets import load_manifest
from st_analysis.neural_cox import full_window
from st_analysis.neural_cox import quadrature as ref_quadrature

from smalti import Domain, PointPattern
from smalti.model import quadrature

SECTION = "GSM8516368"
PX = 20.0
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
DATA = ROOT / "data" / "ntekas"

df = pd.read_parquet(DATA / f"{SECTION}_points_ref.parquet")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # duplicate coordinates are expected
    pp = PointPattern.from_dataframe(
        df, x="x_um", y="y_um", mark="mark", block="block", name=SECTION
    )
with np.load(DATA / f"{SECTION}_domain.npz") as z:
    domain = Domain.from_labels(
        z["labels"],
        px_um=float(z["px_um"]),
        origin=tuple(z["origin"]),
        names={int(k): v for k, v in json.loads(str(z["names"])).items()},
        name=SECTION,
    )
print(pp)
print(domain)

# -- reference --------------------------------------------------------------- #
os.chdir(ROOT.parent / "st-analysis")  # st-analysis finds data/samples.yaml from the cwd
t = time.perf_counter()
P = sv.SivaeParams(win_px_um=PX, baseline=BaselineParams(px_um=2.0, radius_um=50.0, k_nn=8))
geom = run_baseline(load_manifest().get(SECTION), P.baseline, verbose=False).geom
t_geom = time.perf_counter() - t
t = time.perf_counter()
win = full_window(geom, P, df[["x_um", "y_um"]].to_numpy(dtype=float))
quad = ref_quadrature(win)
is_cell = np.array([True, False])  # one column per block is enough: cell, microbe
sup = sv.support_masks(geom, quad, is_cell, "tissue", "body")
t_ref = time.perf_counter() - t
ref_keep = sup.any(axis=1)
ref_xy, ref_sup = quad.xy[ref_keep], sup[ref_keep]
print(
    f"\nreference: window {win.mask.shape[1]} x {win.mask.shape[0]} cells at {PX:g} µm, "
    f"{len(quad.xy):,} nodes, {ref_keep.sum():,} in a support"
)

# -- smalti ------------------------------------------------------------------ #
t = time.perf_counter()
q = quadrature(domain, pp, SUPPORT, PX)
t_smalti = time.perf_counter() - t
print(f"smalti:    {q}")

# full_window covers [floor(min / PX) * PX, ceil(max / PX) * PX + PX) per axis
# (one cell more than needed), on the same (k + 0.5) * PX centres as smalti.
xy_pts = df[["x_um", "y_um"]].to_numpy(dtype=float)
lo = np.floor(xy_pts.min(axis=0) / PX) * PX
hi = np.ceil(xy_pts.max(axis=0) / PX) * PX + PX
in_win = ((q.xy >= lo) & (q.xy < hi)).all(axis=1)
our_xy, our_sup = q.xy[in_win], q.in_support[in_win]


# -- comparison -------------------------------------------------------------- #
# match nodes by grid index; both grids sit on (k + 0.5) * PX
def key(xy: np.ndarray) -> np.ndarray:
    k = np.round(xy / PX - 0.5).astype(np.int64)
    return k[:, 0] * 1_000_000 + k[:, 1]


ref_key, our_key = key(ref_xy), key(our_xy)
same_set = np.array_equal(np.sort(ref_key), np.sort(our_key))
common, i_ref, i_our = np.intersect1d(ref_key, our_key, return_indices=True)
cols = [q.blocks.index("cell"), q.blocks.index("microbe")]
print(
    "\nsame node set inside the reference window:",
    same_set,
    f"(only reference {len(ref_key) - len(common):,}, only smalti {len(our_key) - len(common):,})",
)
print(f"max |xy diff| on common nodes: {np.abs(ref_xy[i_ref] - our_xy[i_our]).max():.3g} µm")
print(f"same node order: {np.array_equal(ref_key, our_key)}")
mism = (ref_sup[i_ref] != our_sup[i_our][:, cols]).any(axis=1)
print(f"nodes with differing support: {mism.sum():,}")
for b, j in zip(("cell", "microbe"), range(2)):
    n_ref, n_our = ref_sup[:, j].sum(), our_sup[:, cols[j]].sum()
    print(
        f"  {b:8s} nodes: reference {n_ref:,}, smalti {n_our:,}; "
        f"area reference {n_ref * PX**2 / 1e6:.3f} mm², smalti {n_our * PX**2 / 1e6:.3f} mm²"
    )
print(
    f"domain areas for comparison: tissue {domain.area('tissue') / 1e6:.3f} mm², "
    f"tissue+lumen {domain.area(['tissue', 'lumen']) / 1e6:.3f} mm²"
)

# -- what the reference window leaves out ------------------------------------- #
out_sup = q.in_support[~in_win]
print(
    f"\nsmalti nodes outside the reference window: {(~in_win).sum():,}; "
    + ", ".join(
        f"{b} {out_sup[:, q.blocks.index(b)].sum() * PX**2 / 1e6:+.3f} mm²" for b in q.blocks
    )
)

print(
    f"\nruntime: geometry (run_baseline) {t_geom:.1f} s, reference window+quadrature+support "
    f"{t_ref:.2f} s, smalti {t_smalti:.2f} s"
)
