"""Read the cell block of GSM8516368 from AnnData, then round-trip it through SpatialData.

Inputs (read only): ``st-analysis/data/processed/GSM8516368_cell_host.h5ad`` (19,610
cells x 56,953 host genes; ``obs.celltype``, 21 categories, and ``obs.n_bins``;
``obsm["spatial"]`` (n, 2), the cell centres in µm, identical to ``x_um`` / ``y_um``
of the parquet export) and ``GSM8516368_cell_unmap.h5ad`` (the same 19,610 cells x
6,810 Kraken2 taxa, read counts per cell; no ``obs`` columns, no ``obsm``). The
microbe block of ``data/ntekas/GSM8516368_points_full.parquet`` (5,537,194 points, one
per bin and genus, with ``n_reads``) is built by st-analysis's ``export_points.py``
from the per-bin Kraken2 reads, not from these files: ``cell_unmap`` has the taxa
per cell, no microbe positions. So only the cell block is read here.

1. `from_anndata` on ``cell_host`` (mark ``celltype``, block ``cell``), compared with
   the cell rows of the parquet export (counts per type, coordinates by exact
   matching, largest deviation).
2. A SpatialData object from that pattern and ``GSM8516368_domain.npz``: circles at
   the cells (in µm) with a table on them, and the domain raster as Labels in pixel
   units with ``Scale(px_um)`` + ``Translation(origin)`` to ``global``; written to
   ``out/GSM8516368.zarr``, read back, and rebuilt with `points_from_spatialdata` and
   `domain_from_spatialdata`, compared with the originals.

    uv run python examples/ntekas/from_scverse.py
"""

from __future__ import annotations

import json
import shutil
import time
import warnings
from pathlib import Path

import anndata
import geopandas as gpd
import numpy as np
import pandas as pd
import spatialdata as sd
from shapely import points as shapely_points
from spatialdata.models import Labels2DModel, ShapesModel, TableModel
from spatialdata.transformations import Identity, Scale, Sequence, Translation

from smalti import Domain, PointPattern
from smalti.io import domain_from_spatialdata, from_anndata, points_from_spatialdata

SECTION = "GSM8516368"
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
ST_ANALYSIS = HERE.parents[2] / "st-analysis"
CELL_HOST = ST_ANALYSIS / "data" / "processed" / f"{SECTION}_cell_host.h5ad"
CELL_UNMAP = ST_ANALYSIS / "data" / "processed" / f"{SECTION}_cell_unmap.h5ad"
ZARR = OUT / f"{SECTION}.zarr"
EMPTY = 3  # Labels value for the observed-but-empty pixels (label 0 in smalti), see below
CIRCLE_RADIUS_UM = 5.0  # display only; smalti uses the centres

# -- what the files hold -------------------------------------------------------- #
for path in (CELL_HOST, CELL_UNMAP):
    a = anndata.read_h5ad(path, backed="r")
    print(f"{path.name}: {a.n_obs:,} obs x {a.n_vars:,} vars")
    print(f"  obs columns {dict(a.obs.dtypes.astype(str))}, obsm {list(a.obsm.keys())}")
    print(f"  var columns {list(a.var.columns)}")
    a.file.close()

# -- 1. AnnData -> PointPattern ---------------------------------------------------- #
t = time.perf_counter()
host = anndata.read_h5ad(CELL_HOST)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # duplicate coordinates are expected
    cells = from_anndata(host, "celltype", default_block="cell", name=SECTION)
print(f"\nfrom_anndata: {cells.n:,} points, {cells.n_types} types, {time.perf_counter() - t:.1f} s")

ref = pd.read_parquet(
    DATA / f"{SECTION}_points_full.parquet", columns=["x_um", "y_um", "block", "mark"]
)
ref = ref[ref.block == "cell"].reset_index(drop=True)
got = pd.DataFrame(
    {
        "x": cells.xy[:, 0],
        "y": cells.xy[:, 1],
        "mark": [cells.vocab[i][1] for i in cells.mark],
        "id": cells.point_id,
    }
)
counts = (
    pd.concat({"from_anndata": got.mark.value_counts(), "parquet": ref.mark.value_counts()}, axis=1)
    .fillna(0)
    .astype(int)
)
counts["diff"] = counts.from_anndata - counts.parquet
print("\npoints per cell type")
print(counts.sort_values("parquet", ascending=False).to_string())

# exact matching on (x, y, mark); rows with the same key are paired in order
key = ["x", "y", "mark"]
ref_k = ref.rename(columns={"x_um": "x", "y_um": "y"})[key]
for df in (got, ref_k):
    df["k"] = df.groupby(key).cumcount()
pair = got.merge(ref_k.reset_index(), on=[*key, "k"], how="outer", indicator=True)
print(f"\nexact (x, y, mark) matching: {pair._merge.value_counts().to_dict()}")
print(
    "largest deviation in row order: "
    f"{np.abs(cells.xy - ref[['x_um', 'y_um']].to_numpy()).max():.3g} µm; "
    f"marks equal in row order: {bool((got.mark.to_numpy() == ref.mark.to_numpy()).all())}"
)

# -- 2. SpatialData round trip ------------------------------------------------------ #
with np.load(DATA / f"{SECTION}_domain.npz") as z:
    domain = Domain.from_labels(
        z["labels"],
        px_um=float(z["px_um"]),
        origin=tuple(z["origin"]),
        names={int(k): v for k, v in json.loads(str(z["names"])).items()},
        name=SECTION,
    )
# A Labels raster has one background value (0), smalti has two: -1 (not observed) and
# 0 (observed, empty). -1 is written as 0 (read back with background="unobserved"),
# 0 as the extra value EMPTY, which is mapped back to 0 after reading.
if EMPTY in domain.names:
    raise SystemExit(f"label {EMPTY} is a compartment of the domain; pick another EMPTY")
raster = np.asarray(domain.labels, dtype=np.int16)
raster = np.where(raster == 0, EMPTY, np.where(raster < 0, 0, raster))
to_um = Sequence(
    [Scale([domain.px_um] * 2, axes=("x", "y")), Translation(list(domain.origin), axes=("x", "y"))]
)
shapes = ShapesModel.parse(
    gpd.GeoDataFrame(
        {"radius": np.full(cells.n, CIRCLE_RADIUS_UM)},
        geometry=shapely_points(cells.xy),
        index=pd.RangeIndex(cells.n),
    ),
    transformations={"global": Identity()},
)
# anndata 0.12 cannot write the Arrow-backed strings pandas 3 infers, so the table is
# built with plain object strings (the option is deprecated, hence the filter)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with pd.option_context("future.infer_string", False):
        obs = pd.DataFrame(
            {
                "region": pd.Categorical(["cells"] * cells.n),
                "cell_id": np.arange(cells.n),
                "celltype": host.obs.celltype.to_numpy(),
            },
            index=np.asarray(cells.point_id).astype(str),
        )
        table = TableModel.parse(
            anndata.AnnData(obs=obs), region="cells", region_key="region", instance_key="cell_id"
        )
sdata = sd.SpatialData(
    labels={
        "domain": Labels2DModel.parse(raster, dims=("y", "x"), transformations={"global": to_um})
    },
    shapes={"cells": shapes},
    tables={"cell_table": table},
)
if ZARR.exists():
    shutil.rmtree(ZARR)
t = time.perf_counter()
sdata.write(ZARR)
back = sd.read_zarr(ZARR)
print(f"\nwrote and read {ZARR.relative_to(HERE)} in {time.perf_counter() - t:.1f} s")

t = time.perf_counter()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cells2 = points_from_spatialdata(
        back, table="cell_table", mark="celltype", default_block="cell", name=SECTION
    )
names = {**domain.names, EMPTY: "empty"}
dom2 = domain_from_spatialdata(back, "domain", names=names, name=SECTION)
dom2 = Domain(
    np.where(dom2.labels == EMPTY, 0, dom2.labels),
    px_um=dom2.px_um,
    origin=dom2.origin,
    names=dict(domain.names),
    name=SECTION,
)
print(f"points_from_spatialdata + domain_from_spatialdata: {time.perf_counter() - t:.1f} s")


def same(a: PointPattern, b: PointPattern) -> bool:
    return (
        a.vocab == b.vocab
        and np.array_equal(a.mark, b.mark)
        and np.array_equal(np.asarray(a.point_id).astype(str), np.asarray(b.point_id).astype(str))
        and np.array_equal(a.xy, b.xy)
    )


print(
    f"\npattern after the round trip: identical {same(cells, cells2)}, "
    f"max |dxy| = {np.abs(cells.xy - cells2.xy).max():.3g} µm"
)
print(
    f"domain after the round trip: labels identical {np.array_equal(domain.labels, dom2.labels)}, "
    f"px_um {dom2.px_um:g} (was {domain.px_um:g}), origin {dom2.origin} (was {domain.origin}), "
    f"names {dict(dom2.names)}"
)
lab_a, lab_b = domain.label_at(cells.xy), dom2.label_at(cells2.xy)
print(
    f"label of every cell equal: {bool(np.array_equal(lab_a, lab_b))}; "
    f"cells per label {dict(zip(*(v.tolist() for v in np.unique(lab_b, return_counts=True))))}"
)
