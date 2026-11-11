"""One-off check: smalti.model.neighbour_sums against the st-analysis reference.

Conditioning: the ``part_ref == "fit"`` points of the reference export;
locations: all reference points. smalti uses ``exclude_zero=True``, the
reference ``exclude_self=True`` with the default ``GibbsParams`` (r_max 120 µm,
8 Gaussian bumps). Needs st-analysis' environment:

    uv run --project ../st-analysis python examples/ntekas/verify_basis.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from st_analysis import neural_gibbs as ng
from st_analysis.joint_eval import CELL_PREFIX, MIC_PREFIX

from smalti import PointPattern
from smalti.model import RadialBasis, neighbour_sums

SECTION = "GSM8516368"
PREFIX = {"cell": CELL_PREFIX, "microbe": MIC_PREFIX}

df = pd.read_parquet(ROOT / "data" / "ntekas" / f"{SECTION}_points_ref.parquet")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # duplicate coordinates are expected
    pp = PointPattern.from_dataframe(
        df, x="x_um", y="y_um", mark="mark", block="block", name=SECTION
    )
fit = pp.subset((df["part_ref"] == "fit").to_numpy())
where = pp.xy
print(pp, "| conditioning:", fit)

# -- reference --------------------------------------------------------------- #
params = ng.GibbsParams()
print(
    f"reference: r_max {params.r_max_um} µm, {params.n_basis} bumps, basis_kind "
    f"{params.basis_kind!r}, centres {params.basis_centres_um}, min_width {params.min_width_um}"
)
names = [PREFIX[b] + m for b, m in pp.vocab]  # smalti order, reference names
ref_types = sorted(n for n in names if n.startswith(CELL_PREFIX)) + sorted(
    n for n in names if n.startswith(MIC_PREFIX)
)  # combine_patterns order
cond_marks = np.array(names)[fit.mark]
t = time.perf_counter()
ref = ng.neighbour_sums(where, fit.xy, cond_marks, ref_types, params, exclude_self=True)
t_ref = time.perf_counter() - t
ref_dense = np.zeros((ref.n_locations, ref.n_basis, len(ref_types)), dtype=np.float32)
ref_dense[ref.active] = ref.n.numpy()
ref_dense = ref_dense[:, :, [ref_types.index(n) for n in names]]  # to smalti order

# -- smalti ------------------------------------------------------------------ #
basis = RadialBasis.quadratic(params.r_max_um, params.n_basis)
ref_c = ng.basis_centres(params)
print(f"basis centres max |diff| vs reference: {np.abs(basis.centres - ref_c).max():.2e}")
r = np.linspace(0, 130, 2601)
print(
    f"basis values  max |diff| vs reference: "
    f"{np.abs(basis(r) - ng.radial_basis(r, params)).max():.2e}"
)
t = time.perf_counter()
nb = neighbour_sums(where, fit, basis, exclude_zero=True)
t_smalti = time.perf_counter() - t
print(nb)

# -- comparison -------------------------------------------------------------- #
ours = nb.dense()
diff = np.abs(ours - ref_dense)
i = np.unravel_index(diff.argmax(), diff.shape)
print(
    f"\nmax |diff| dense arrays: {diff.max():.3e} at {i} (value {ref_dense[i]:.4g}); "
    f"max |value| {np.abs(ref_dense).max():.4g}"
)
print(f"max rel diff (values > 1): {(diff[ref_dense > 1] / ref_dense[ref_dense > 1]).max():.3e}")
print(
    f"active rows: smalti {nb.n_active:,}, reference {len(ref.active):,}, "
    f"same set {np.array_equal(nb.active, np.sort(ref.active))}"
)
print(f"runtime: smalti {t_smalti:.2f} s, reference {t_ref:.2f} s")
