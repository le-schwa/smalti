"""Encoder covariate channels of the reference SI-VAE, built with smalti.

The 11 channels of st-analysis's ``recommended-sat`` configuration
(``sivae.encoder_input`` with ``encoder_input="expression"``,
``use_depth=True``), in the reference order of ``meta.json`` ``channels.plain``:
8 smoothed expression PCs, the microbe and cell log densities and the signed
lumen depth, standardised over the nodes. Every channel is built from the FIT
split only.

Two files (see ``latent_covariates.py``): ``out/covariates_ref_nodens.npz``,
the default, without the two log density channels (smoothed counts of the
fitted points give the trend a self-signal and bias the interaction,
``studies/identifiability``), and ``out/covariates_ref_nb68.npz`` with all 11
channels, only to reproduce st-analysis nb68 / the workshop paper and to load
the saved reference fits of ``fit_latent.py``. Standardisation is per channel,
so the 9 channels are the same in both files.

Same data, split, quadrature (20 µm) and support as the other examples. The
expression comes from the cell AnnData of the reference
(``st-analysis/data/processed/<gsm>_cell_host.h5ad``, read directly). The
``ref`` export carries no cell id, so cells are linked to its rows by exact
coordinates (``obsm["spatial"]``); every fit cell must match exactly one row.
Writes the two files (values, names, node xy). Needs the ``expression`` extra:

    uv run --extra expression python examples/ntekas/covariates.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import anndata
import numpy as np
import pandas as pd

from smalti import Domain, PointPattern
from smalti.model import quadrature
from smalti.pp import Covariates, expression_pcs, log_density, signed_distance

SECTION = "GSM8516368"
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
EXPR_COMPONENTS, EXPR_BANDWIDTH_UM, N_TOP_GENES, SEED = 8, 50.0, 2000, 0
DENSITY_BANDWIDTH_UM = 30.0
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
ST_ANALYSIS = HERE.parents[2] / "st-analysis"
CELL_HOST = ST_ANALYSIS / "data" / "processed" / f"{SECTION}_cell_host.h5ad"
REFERENCE_NAMES = json.loads(
    (ST_ANALYSIS / "results" / "sivae_recommended_sat3.0" / SECTION / "meta.json").read_text()
)["channels"]["plain"]

# -- data ---------------------------------------------------------------------- #
t_all = time.perf_counter()
df = pd.read_parquet(DATA / f"{SECTION}_points_ref.parquet")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # duplicate coordinates are expected
    full = PointPattern.from_dataframe(
        df, x="x_um", y="y_um", mark="mark", block="block", name=SECTION
    )
fit_pp = full.subset((df.part_ref == "fit").to_numpy())
with np.load(DATA / f"{SECTION}_domain.npz") as z:
    domain = Domain.from_labels(
        z["labels"],
        px_um=float(z["px_um"]),
        origin=tuple(z["origin"]),
        names={int(k): v for k, v in json.loads(str(z["names"])).items()},
        name=SECTION,
    )
quad = quadrature(domain, fit_pp, SUPPORT, spacing_um=20.0)
is_cell = fit_pp.point_block == fit_pp.blocks.index("cell")
print(
    f"fit split: {fit_pp.n:,} points ({int(is_cell.sum()):,} cells, "
    f"{int((~is_cell).sum()):,} microbes); {len(quad.xy):,} nodes"
)

# -- link the fit cells to the AnnData rows by exact coordinates ------------------ #
t = time.perf_counter()
adata = anndata.read_h5ad(CELL_HOST)
spatial = pd.DataFrame(np.asarray(adata.obsm["spatial"], dtype=np.float64), columns=["x", "y"])
spatial["obs_name"] = np.asarray(adata.obs_names)
cells_xy = pd.DataFrame(fit_pp.xy[is_cell], columns=["x", "y"])
hits = cells_xy.reset_index().merge(spatial, on=["x", "y"], how="left")
per_cell = hits.groupby("index").obs_name.count()
assert (per_cell == 1).all(), (
    f"{int((per_cell == 0).sum())} fit cells match no row, "
    f"{int((per_cell > 1).sum())} match several"
)
assert hits.obs_name.is_unique, "two fit cells match the same AnnData row"
ids = hits.sort_values("index").obs_name.to_numpy()
sub = fit_pp.subset(is_cell)
cells = PointPattern(sub.xy, sub.mark, sub.vocab, point_id=ids, name=SECTION)
print(
    f"cell AnnData: {adata.n_obs:,} cells x {adata.n_vars:,} genes; "
    f"all {len(ids):,} fit cells matched exactly one row ({time.perf_counter() - t:.1f} s)"
)

# -- channels ------------------------------------------------------------------------ #
timings = {}
t = time.perf_counter()
expr = expression_pcs(
    adata,
    cells,
    quad,
    n_components=EXPR_COMPONENTS,
    bandwidth_um=EXPR_BANDWIDTH_UM,
    n_top_genes=N_TOP_GENES,
    seed=SEED,
)
timings["expression PCs"] = time.perf_counter() - t
t = time.perf_counter()
# the nb68 density channels, only for the reproduction file (warn=False: on purpose)
dens_m = log_density(fit_pp, quad, block="microbe", bandwidth_um=DENSITY_BANDWIDTH_UM,
                     name="mic:logdens", warn=False)  # fmt: skip
dens_c = log_density(fit_pp, quad, block="cell", bandwidth_um=DENSITY_BANDWIDTH_UM, warn=False)
timings["log densities"] = time.perf_counter() - t
t = time.perf_counter()
depth = signed_distance(domain, quad, "lumen")
timings["signed distance"] = time.perf_counter() - t

raw = Covariates.concat(expr, dens_m, dens_c, depth)
assert list(raw.names) == REFERENCE_NAMES, (raw.names, REFERENCE_NAMES)
cov = raw.standardise()
for what, s in timings.items():
    print(f"  {what}: {s:.1f} s")

print("\nraw channels (before standardisation) over the nodes")
summary = pd.DataFrame(
    {
        "min": raw.values.min(axis=0),
        "mean": raw.values.mean(axis=0),
        "max": raw.values.max(axis=0),
        "sd": raw.values.std(axis=0),
    },
    index=raw.names,
)
print(summary.to_string(float_format=lambda v: f"{v:.4f}"))
t_nodes = depth.values[:, 0]
region = domain.label_at(quad.xy)
lumen = {v: k for k, v in domain.names.items()}["lumen"]
print(
    f"depth: {t_nodes.min():.1f} to {t_nodes.max():.1f} µm; lumen nodes > 0: "
    f"{bool((t_nodes[region == lumen] > 0).all())}, other nodes < 0: "
    f"{bool((t_nodes[region != lumen] < 0).all())}"
)

OUT.mkdir(exist_ok=True)
keep = [i for i, n in enumerate(cov.names) if n not in ("mic:logdens", "cell:logdens")]
for path, values, names in (
    (OUT / "covariates_ref_nb68.npz", cov.values, list(cov.names)),
    (OUT / "covariates_ref_nodens.npz", cov.values[:, keep], [cov.names[i] for i in keep]),
):
    np.savez(path, values=values, names=np.array(names), xy=quad.xy)
    print(f"\nsaved {path} ({values.shape[0]:,} nodes x {values.shape[1]} channels)")
print(f"total {time.perf_counter() - t_all:.1f} s")
