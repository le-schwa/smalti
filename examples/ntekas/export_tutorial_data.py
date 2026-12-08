"""Export the data of the host-microbe tutorial: three 2.5 mm crops, independent of st-analysis.

For the reference section GSM8516368, the healthy section G511 (GSM9247063) and the
tumour section E514 (GSM9456848), the window used by
``docs/tutorials/host_microbe.ipynb``:

- ``<GSM>_points.parquet``: the points in the window (cells and microbe reads) that lie
  in the support of their block, columns ``x_um, y_um, block, mark, part_ref``
  (from ``data/ntekas/<GSM>_points_ref.parquet``);
- ``<GSM>_domain.npz``: the label raster of the window (``labels``, ``px_um``,
  ``origin``, ``names``; from ``data/ntekas/<GSM>_domain.npz``);
- ``<GSM>_cells.h5ad``: host counts of the cells in the window (all genes, sparse),
  ``obs`` with ``x_um, y_um, cell_type``, coordinates in ``obsm["spatial"]``
  (from st-analysis ``data/processed/<GSM>_cell_host.h5ad``);
- ``<GSM>_cell_sizes.csv``: the median radius of gyration per cell type over the whole
  section, µm (from st-analysis ``results/baseline/<section>/cells.parquet``);

plus ``README.md`` (source, licence, processing) and a zip archive of the folder for
the GitHub release. Writes into ``data/tutorial/`` (not in git); existing files are
not overwritten.

    uv run python examples/ntekas/export_tutorial_data.py
"""

from __future__ import annotations

import json
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data" / "ntekas"
ST = ROOT.parent / "st-analysis"
NAME = "smalti_tutorial_data_v0.2.0"
OUT = ROOT / "data" / "tutorial" / NAME
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
CROP_UM = 2500.0
#: GSM -> (label, results folder of st-analysis, GEO series, window origin x0, y0 in µm)
SECTIONS = {
    "GSM8516368": ("reference", "GSM8516368", "GSE277197", 5732.0, 2117.0),
    "GSM9247063": ("G511", "GSM9247063_G511", "GSE308507", 6109.0, 5731.0),
    "GSM9456848": ("E514", "GSM9456848_E514", "GSE316608", 5870.0, 7574.0),
}


def crop(gsm: str, x0: float, y0: float, size: float = CROP_UM):
    """Points (data frame), label raster and its metadata of the window."""
    from smalti import Domain, PointPattern
    from smalti.pp import support_mask

    df = pd.read_parquet(DATA / f"{gsm}_points_ref.parquet")
    df = df[df.x_um.between(x0, x0 + size, inclusive="left")
            & df.y_um.between(y0, y0 + size, inclusive="left")]  # fmt: skip
    with np.load(DATA / f"{gsm}_domain.npz") as z:
        labels, px, (ox, oy) = z["labels"], float(z["px_um"]), z["origin"]
        names = json.loads(str(z["names"]))
    c0, r0, n = int((x0 - ox) // px), int((y0 - oy) // px), int(size // px)
    sub = labels[r0 : r0 + n, c0 : c0 + n].copy()
    origin = (float(ox + c0 * px), float(oy + r0 * px))
    domain = Domain.from_labels(sub, px_um=px, origin=origin,
                                names={int(k): v for k, v in names.items()})  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pattern = PointPattern.from_dataframe(df, "x_um", "y_um", "mark", block="block")
    df = df[support_mask(pattern, domain, SUPPORT)]
    return (
        df[["x_um", "y_um", "block", "mark", "part_ref"]].reset_index(drop=True),
        sub,
        px,
        origin,
        names,
    )


def cells_of(gsm: str, points: pd.DataFrame):
    """AnnData of the cells among ``points``, matched to the cell AnnData by coordinates."""
    import anndata

    from smalti.pp.expression import _match_rows

    cells = points[points.block == "cell"]
    adata = anndata.read_h5ad(ST / "data" / "processed" / f"{gsm}_cell_host.h5ad")
    rows = _match_rows(cells[["x_um", "y_um"]].to_numpy(np.float64), adata.obsm["spatial"])
    obs = pd.DataFrame(
        {"x_um": cells.x_um.to_numpy(), "y_um": cells.y_um.to_numpy(),
         "cell_type": pd.Categorical(  # object categories: anndata cannot write Arrow strings
             cells.mark.astype(str).to_numpy(dtype=object),
             categories=pd.Index(sorted(set(cells.mark.astype(str))), dtype=object))},
        index=pd.Index([f"cell{i}" for i in range(len(cells))], dtype=object),
    )  # fmt: skip
    var = pd.DataFrame(index=pd.Index(np.asarray(adata.var_names, dtype=object), name="gene"))
    x = adata.X[rows]
    out = anndata.AnnData(X=x.tocsr() if hasattr(x, "tocsr") else x, obs=obs, var=var)
    out.obsm["spatial"] = cells[["x_um", "y_um"]].to_numpy(np.float64)
    return out


def sizes_of(section: str) -> pd.DataFrame:
    cells = pd.read_parquet(ST / "results" / "baseline" / section / "cells.parquet")
    r = cells.groupby("celltype", observed=True).r_gyr.median()
    return pd.DataFrame({"cell_type": r.index.astype(str), "r_gyr_median_um": r.to_numpy()})


README = """# smalti tutorial data v0.2.0

Data of the smalti tutorial "Host-microbe workflow" (`docs/tutorials/host_microbe.ipynb`):
three windows of 2.5 x 2.5 mm of mouse ileum sections with host cells and microbial
reads.

## Source and licence

The data are derived from

I. Ntekas, L. Takayasu, D. W. McKellar, B. Grodner, C. Holdener, P. Schweitzer,
Y. S. Park, M. Sauthoff, Q. Shi, I. L. Brito and I. De Vlaminck. *Spatial
transcriptomics maps host-gut microbiome biogeography at high resolution.* Nature
Microbiology 11(5), 1193-1204 (2026). doi:10.1038/s41564-026-02286-7

licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The raw data
are available from GEO:

| File prefix | Section | GEO sample | GEO series | Window (x0, y0) in µm |
|---|---|---|---|---|
{rows}

Changes made: the bins were aggregated to the segmented cells and the microbial reads
assigned to genera (the analysis repository st-analysis, `scripts/run_baseline.py` and
`scripts/export_points.py`, commit e1a3797 with local changes); the points, the label
raster and the cells were cut to the windows above. If you use these data, cite the
original publication.

## Files per section

- `<GSM>_points.parquet`: one row per point, columns `x_um`, `y_um` (µm), `block`
  (`cell` or `microbe`), `mark` (cell type or genus; `andere` = other genera) and
  `part_ref` (`fit`, `val` or `test`: the split used for the poster).
- `<GSM>_domain.npz`: `labels` (int8 raster, -1 not observed, 0 empty, 1 tissue,
  2 lumen), `px_um` (pixel size), `origin` (µm of the corner of pixel (0, 0)), `names`
  (JSON of the label names).
- `<GSM>_cells.h5ad`: raw host counts of the cells of the window (cells x genes,
  sparse), `obs` with `x_um`, `y_um`, `cell_type`, coordinates in `obsm["spatial"]`.
- `<GSM>_cell_sizes.csv`: median radius of gyration per cell type over the whole
  section (µm).

Generated by `examples/ntekas/export_tutorial_data.py` of smalti.
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for gsm, (label, section, gse, x0, y0) in SECTIONS.items():
        files = {k: OUT / f"{gsm}_{k}" for k in ("points.parquet", "domain.npz", "cells.h5ad",
                                                  "cell_sizes.csv")}  # fmt: skip
        if all(f.exists() for f in files.values()):
            print(f"{gsm}: files exist, not overwritten")
        else:
            points, labels, px, origin, names = crop(gsm, x0, y0)
            points.to_parquet(files["points.parquet"], index=False)
            np.savez_compressed(files["domain.npz"], labels=labels, px_um=px,
                                origin=np.array(origin), names=json.dumps(names))  # fmt: skip
            with warnings.catch_warnings(), pd.option_context("future.infer_string", False):
                warnings.simplefilter("ignore")  # the option is deprecated in pandas 3
                # anndata 0.12 cannot write the Arrow strings of pandas 3
                cells_of(gsm, points).write_h5ad(files["cells.h5ad"], compression="gzip")
            sizes_of(section).to_csv(files["cell_sizes.csv"], index=False)
            print(f"{gsm}: {len(points):,} points ({int((points.block == 'cell').sum()):,} cells)")
        rows.append(f"| `{gsm}_` | {label} | {gsm} | {gse} | ({x0:g}, {y0:g}) |")
    readme = OUT / "README.md"
    if not readme.exists():
        readme.write_text(README.replace("{rows}", "\n".join(rows)))
    archive = OUT.parent / f"{NAME}.zip"
    if not archive.exists():
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(OUT.iterdir()):
                z.write(f, f"{NAME}/{f.name}")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:32s} {f.stat().st_size / 1e6:7.2f} MB")
    print(f"  {archive.name:32s} {archive.stat().st_size / 1e6:7.2f} MB")


if __name__ == "__main__":
    sys.exit(main())
