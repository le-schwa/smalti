# Ntekas et al. (GSE277197), section GSM8516368

Point patterns of host cells and intestinal microbes from Stereo-seq
(Ntekas et al.), used to develop and test smalti.

## Data

The data are not in this repository. They are exported from the analysis repo
`st-analysis` with `scripts/export_points.py`, which needs the raw GEO files:

```bash
# in st-analysis
uv run python scripts/export_points.py --section GSM8516368 --out-dir ../smalti/data/ntekas --tag ref
uv run python scripts/export_points.py --section GSM8516368 --out-dir ../smalti/data/ntekas \
    --tag full --mic-max 0 --no-support-filter --reads-mode weighted --merge-taxa
```

| Tag | Content |
|---|---|
| `ref` | the pattern of the reference fits: 48,272 points, microbes thinned to 40,000 and filtered to the support, reference split in `part_ref` |
| `full` | all points: 19,610 cells, 5,537,194 microbe points (one per bin and genus), `in_support_ref`, `n_reads` |

Columns: `x_um`, `y_um`, `block` (`cell` / `microbe`), `mark` (cell type or genus,
12 genera plus `andere`), and depending on the tag `part_ref`, `in_support_ref`, `n_reads`.

## Scripts

- `explore.py`: read an export into `PointPattern`, split it with `thin`, print a report,
  optionally save an overview figure.

```bash
uv run python examples/ntekas/explore.py --data-dir data/ntekas
uv run --with matplotlib python examples/ntekas/explore.py --data-dir data/ntekas --plot data/ntekas/overview.png
```
