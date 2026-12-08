# Example data: Ntekas et al. (host–microbe spatial transcriptomics)

Ntekas et al. used in situ polyadenylation to capture host and microbial RNA
together in sections of mouse intestine (Stereo-seq; ApcMin/+ and wild-type
C57BL/6 mice). <!-- TODO: verify whether any series also uses Visium; only Stereo-seq is documented in st-analysis/data/samples.yaml -->
smalti uses three of these sections: the reference section GSM8516368 as its
worked example (`examples/ntekas/`, `studies/genes/`), and the healthy section
G511 against the tumour section E514 (`studies/tumour/`, the ml4spatialbio
poster).
**The data are not shipped with smalti**; they belong to the original authors
and are available from GEO.

## Source

I. Ntekas, L. Takayasu, D. W. McKellar, B. Grodner, C. Holdener, P. Schweitzer,
Y. S. Park, M. Sauthoff, Q. Shi, I. L. Brito and I. De Vlaminck. *Spatial
transcriptomics maps host–gut microbiome biogeography at high resolution.* Nature
Microbiology 11(5), 1193–1204 (2026). doi:10.1038/s41564-026-02286-7
<!-- TODO: verify the DOI; taken from st-analysis/docs/references.bib, not from the journal page -->

| GEO series | Contains | Size of `_RAW.tar` |
|---|---|---|
| GSE277197 | GSM8516368: ileum, ApcMin/+, with in situ polyadenylation (the reference section of the examples) | 4.4 GB |
| GSE316608 | GSM9456848 (E514), GSM9456849 (E611), GSM9456850 (A612): ileum with tumour, C57BL/6 | 9.2 GB |
| GSE308507 | GSM9247060–GSM9247064: cecum, colon and small intestine, wild-type C57BL/6; smalti uses GSM9247063 (G511) | 14 GB |
| GSE316962 | GSM9463185: a different experiment (the method itself, on testis and heart tissue), not used by smalti | 3.0 GB |

<!-- TODO: verify the "Contains" column against the GEO series pages (taken from
st-analysis/data/samples.yaml, which copied it from GEO; the GEO pages block
automated access). Sizes are from the NCBI FTP listings. -->

## Which files smalti needs

| Section | GSM | Series | Raw files | Metadata (st-analysis `data/samples.yaml`) | Used by |
|---|---|---|---|---|---|
| reference | GSM8516368 | GSE277197 | `GSM8516368_adata_host.h5ad` (2.9 GB), `GSM8516368_adata_unmap.h5ad` (1.6 GB) | ileum, ApcMin/+, C57BL/6, 13 weeks, with in situ polyadenylation; no tumour status in GEO | `examples/ntekas/`, `studies/genes/`, `studies/latent/`, `studies/scales/`, `benchmarks/`, poster sections 3, 4 and 6 |
| G511 (healthy) | GSM9247063 | GSE308507 | `GSM9247063_G511_adata_host.h5ad` (2.3 GB), `GSM9247063_G511_adata_unmap.h5ad` (208 MB) | ileum, wild-type C57BL/6, male, 13 weeks, with in situ polyadenylation, no tumour | `studies/tumour/` (`--tag _g511`), poster section 5 |
| E514 (tumour) | GSM9456848 | GSE316608 | `GSM9456848_E514_host.h5ad` (3.6 GB), `GSM9456848_E514_unmap.h5ad` (448 MB) | ileum with tumour, C57BL/6, female, 13 weeks (replicate 1, section a) | `studies/tumour/`, poster section 5 |

E611 (GSM9456849) and A612 (GSM9456850) of GSE316608 are not used.

`*_host.h5ad` holds the host (polyadenylated) transcripts per bin, `*_unmap.h5ad`
the reads that did not map to the mouse genome, which carry the microbial
signal.

## Tutorial data

The host–microbe tutorial (`docs/tutorials/host_microbe.ipynb`) needs only three
2.5 × 2.5 mm windows of the sections (about 8 MB: points, label rasters, host counts of
the cells in the windows, cell sizes). They are attached to the GitHub release v0.2.0 as
`smalti_tutorial_data_v0.2.0.zip`, with a README on source and licence (Ntekas et al.,
CC BY 4.0), and the notebook downloads them into `data/tutorial/`. They are made by
`examples/ntekas/export_tutorial_data.py` from the full exports described below.

## Download

The archives are several GB each, so download only the series you need. Use the
NCBI FTP mirror: unlike the `geo/download/?acc=...` links, it supports resuming
an interrupted download (`wget -c`, `curl -C -`).

Whole series (from the repository root):

```bash
mkdir -p data/raw && cd data/raw
wget -c https://ftp.ncbi.nlm.nih.gov/geo/series/GSE277nnn/GSE277197/suppl/GSE277197_RAW.tar
mkdir -p GSE277197 && tar -xf GSE277197_RAW.tar -C GSE277197
```

```bash
wget -c https://ftp.ncbi.nlm.nih.gov/geo/series/GSE316nnn/GSE316608/suppl/GSE316608_RAW.tar
mkdir -p GSE316608 && tar -xf GSE316608_RAW.tar -C GSE316608
```

<!-- TODO: check whether the files inside the _RAW.tar archives are gzipped (filelist.txt was not inspected) -->

Without `wget`, the same with curl:

```bash
curl -L -C - -O https://ftp.ncbi.nlm.nih.gov/geo/series/GSE277nnn/GSE277197/suppl/GSE277197_RAW.tar
```

Lighter: only the files of one section, straight from its GSM folder (for the
reference section 4.5 GB instead of the series tar):

```bash
mkdir -p data/raw/GSE277197 && cd data/raw/GSE277197
for f in GSM8516368_adata_host.h5ad GSM8516368_adata_unmap.h5ad; do
  wget -c "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8516nnn/GSM8516368/suppl/$f"
done
```

The sections of GSE316608 lie at
`https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9456nnn/<GSM>/suppl/<file>`, e.g.
`.../GSM9456nnn/GSM9456848/suppl/GSM9456848_E514_host.h5ad`.

## Preprocessing

smalti reads point tables, a label raster and cell-level counts, not the raw
`.h5ad` files. These inputs are produced by the analysis repository
st-analysis (expected next to smalti, at `../st-analysis`), not by smalti. The
exports in `data/ntekas/` were written with st-analysis commit `e1a3797` with
uncommitted changes (`st_analysis_dirty: true` in the `*_meta_*.json` files).
<!-- TODO: port the export to smalti (see docs/dev/cleanup_plan.md); for v0.2.0 it is documented here -->

| Input of smalti | Produced by (st-analysis) | Settings of the files used | Read by |
|---|---|---|---|
| `data/processed/<GSM>_cell_host.h5ad`, `_cell_unmap.h5ad`: host counts and microbial counts per segmented cell | `scripts/run_baseline.py` → `st_analysis.baseline.run_baseline` → `st_analysis.aggregate.aggregate_to_cells`: sums the counts of all bins with the same cell id (cell ids and types from the GEO host object, harmonised by `st_analysis.io`); cell position = mean of its bins | `BaselineParams(px_um=2.0, radius_um=50.0, k_nn=8)` | `smalti.pp.expression_field` (gene input, via `examples/ntekas/genes.py`), `studies/genes/build*.py`, `studies/tumour/run_common.py` |
| `results/baseline/<section>/cells.parquet`: the cell table, among others the radius of gyration `r_gyr` (sqrt of the summed variance of the bin coordinates of a cell, `st_analysis.qc.per_cell_bin_stats`) | `scripts/run_baseline.py` (as above) | as above | cell sizes of I_rel: `studies/tumour/difference_common.sizes` (median `r_gyr` per type; 2 µm for microbes), `studies/poster/make_figures.py` |
| `data/ntekas/<GSM>_points_ref.parquet`, `_meta_ref.json`: cells and microbes (top 12 genera per section + `andere`, one point per (bin, taxon)), filtered to their supports, with the split `part_ref` | `scripts/export_points.py` (data part of `run_baseline_sivae.py`: `build_base`, `TOP_GENERA`, `neural_cox.microbe_points`, `thin_cells`, `assign_parts`, `sivae.filter_to_support`) | `--mic-max 40000 --mic-seed 0 --cell-thin-seed 0 --init-seed 0`, support filter on, `--reads-mode presence` (all defaults, tag `ref`) | `examples/ntekas/evaluate.load_data`, `studies/tumour/microbes.py` (keeps the cells and their `part_ref`, rebuilds the microbes from the raw unmapped reads) |
| `data/ntekas/<GSM>_points_full.parquet`, `_meta_full.json` | `scripts/export_points.py --tag full --mic-max 0 --no-support-filter --reads-mode weighted --merge-taxa` | | check of `export_domain.py` |
| `data/ntekas/<GSM>_domain.npz`, `_domain_meta.json`: label raster (-1 not observed, 0 empty, 1 tissue, 2 lumen), 2 µm per pixel | `scripts/export_domain.py` (`run_baseline(...).geom`, `geometry.detect_capture_area`) | `--extent capture` (default) | `examples/ntekas/evaluate.load_data`, `studies/tumour/` |

Commands (in st-analysis, raw files at `data/raw/<GSE>/` as listed in its
`data/samples.yaml`; for every section of the table above):

```bash
uv run scripts/run_baseline.py --section GSM8516368
uv run python scripts/export_points.py --section GSM8516368 --out-dir ../smalti/data/ntekas
uv run python scripts/export_points.py --section GSM8516368 --out-dir ../smalti/data/ntekas \
    --tag full --mic-max 0 --no-support-filter --reads-mode weighted --merge-taxa
uv run python scripts/export_domain.py --section GSM8516368 --out-dir ../smalti/data/ntekas
```

The columns of the files are described in
[`examples/ntekas/README.md`](https://github.com/le-schwa/smalti/blob/main/examples/ntekas/README.md). Without these
inputs, the gene input, the equivalence test (`tests/test_release_equivalence.py`)
and the host-microbe tutorial cannot run; the test is skipped.

## Expected folder layout

```
data/
├── README.md                          this file (the only file under data/ in git)
├── raw/                               downloaded GEO files
│   ├── GSE277197/                      GSM8516368_adata_{host,unmap}.h5ad
│   ├── GSE308507/                      GSM9247063_G511_adata_{host,unmap}.h5ad
│   └── GSE316608/                      GSM9456848_E514_{host,unmap}.h5ad
└── ntekas/                            exports read by the examples and studies,
    ├── <GSM>_points_ref.parquet        for <GSM> = GSM8516368, GSM9247063, GSM9456848
    ├── <GSM>_meta_ref.json
    ├── <GSM>_points_full.parquet
    ├── <GSM>_meta_full.json
    ├── <GSM>_domain.npz
    └── <GSM>_domain_meta.json

../st-analysis/
├── data/processed/<GSM>_cell_host.h5ad   cell-level counts (gene input)
└── results/baseline/<section>/cells.parquet   cell sizes (I_rel)
```

`studies/tumour/microbes.py` also reads the raw unmapped objects: the
reference from `data/raw/` here, G511 and E514 from st-analysis `data/raw/`.
