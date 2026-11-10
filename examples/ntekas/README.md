# Ntekas et al. (GSE277197), section GSM8516368

Point patterns of host cells and intestinal microbes from Stereo-seq
(Ntekas et al.), used to develop and test smalti.

## Data

The data are not in this repository. They are exported from the analysis repo
`st-analysis` with `scripts/export_points.py` and `scripts/export_domain.py`, which need
the raw GEO files:

```bash
# in st-analysis
uv run python scripts/export_points.py --section GSM8516368 --out-dir ../smalti/data/ntekas --tag ref
uv run python scripts/export_points.py --section GSM8516368 --out-dir ../smalti/data/ntekas \
    --tag full --mic-max 0 --no-support-filter --reads-mode weighted --merge-taxa
uv run python scripts/export_domain.py --section GSM8516368 --out-dir ../smalti/data/ntekas
```

`export_domain.py` reads `<section>_points_full.parquet` for its check, so it runs last.

### Points

| Tag | Content |
|---|---|
| `ref` | the pattern of the reference fits: 48,272 points, microbes thinned to 40,000 and filtered to the support, reference split in `part_ref` |
| `full` | all points: 19,610 cells, 5,537,194 microbe points (one per bin and genus), `in_support_ref`, `n_reads` |

Columns: `x_um`, `y_um`, `block` (`cell` / `microbe`), `mark` (cell type or genus,
12 genera plus `andere`), and depending on the tag `part_ref`, `in_support_ref`, `n_reads`.

### Domain

`<section>_domain.npz` is the observation window as one label raster, read with
`smalti.Domain.from_labels`. Keys: `labels` (int8, H × W), `px_um`, `origin` (`[x0, y0]` in µm
of the corner of pixel `[0, 0]`; rows follow y, columns follow x) and `names` (JSON).

| Label | Meaning |
|---|---|
| -1 | not observed: outside the chip's capture area (or off the raster) |
| 0 | observed, empty |
| 1 | `tissue`: the support of the cells |
| 2 | `lumen`: together with `tissue` the support of the microbes |

The raster reproduces the support filter of the reference fits exactly: cells with label 1
and microbes with label 1 or 2 are the points with `in_support_ref == True`.
`<section>_domain_meta.json` has the areas and the provenance.

## Scripts

- `explore.py`: read an export into `PointPattern` and the domain into `Domain`, then follow
  the recommended order:
  1. check the points against the domain with `check_alignment` and keep the points in their
     support with `support_mask` (`{"cell": "tissue", "microbe": ["tissue", "lumen"]}`, which
     equals `in_support_ref`);
  2. subsample the microbes with `subsample`;
  3. split with `thin`.

```bash
uv run python examples/ntekas/explore.py
```

It can also be run cell by cell (`# %%`) in VS Code.
