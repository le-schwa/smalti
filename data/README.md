# Example data: Ntekas et al. (host–microbe spatial transcriptomics)

Ntekas et al. used in situ polyadenylation to capture host and microbial RNA
together in sections of mouse intestine (Stereo-seq; ApcMin/+ and wild-type
C57BL/6 mice). <!-- TODO: verify whether any series also uses Visium; only Stereo-seq is documented in st-analysis/data/samples.yaml -->
smalti uses one of these sections as its worked example (`examples/ntekas/`).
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
| GSE308507 | GSM9247060–GSM9247064: cecum, colon and small intestine, wild-type C57BL/6 (not used by smalti) | 14 GB |
| GSE316962 | GSM9463185: a different experiment (the method itself, on testis and heart tissue), not used by smalti | 3.0 GB |

<!-- TODO: verify the "Contains" column against the GEO series pages (taken from
st-analysis/data/samples.yaml, which copied it from GEO; the GEO pages block
automated access). Sizes are from the NCBI FTP listings. -->

## Which files smalti needs

The examples read only the reference section, and only after preprocessing
(see below):

| Section | GSM | Series | Raw files read | Used by |
|---|---|---|---|---|
| reference | GSM8516368 | GSE277197 | `GSM8516368_adata_host.h5ad` (2.9 GB), `GSM8516368_adata_unmap.h5ad` (1.6 GB) | `examples/ntekas/`, `studies/latent/`, `studies/scales/`, `benchmarks/` |
| E514 | GSM9456848 | GSE316608 | `GSM9456848_E514_host.h5ad` (3.3 GB), `GSM9456848_E514_unmap.h5ad` (428 MB) | not yet by smalti (st-analysis cohort) |
| E611 | GSM9456849 | GSE316608 | `GSM9456849_E611_host.h5ad` (2.9 GB), `GSM9456849_E611_unmap.h5ad` (1.3 GB) | not yet by smalti (st-analysis cohort) |
| A612 | GSM9456850 | GSE316608 | `GSM9456850_A612_host.h5ad` (605 MB), `GSM9456850_A612_unmap.h5ad` (712 MB) | not yet by smalti (st-analysis cohort) |

`*_host.h5ad` holds the host (polyadenylated) transcripts per bin, `*_unmap.h5ad`
the reads that did not map to the mouse genome, which carry the microbial
signal.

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

smalti reads point tables and a label raster, not the raw `.h5ad` files. They
are produced by the analysis repository st-analysis, not by smalti:
<!-- TODO: port export script to smalti -->

1. `scripts/run_baseline.py` aggregates the bins of the host and unmap objects
   to segmented cells and writes `data/processed/<GSM>_cell_host.h5ad` and
   `<GSM>_cell_unmap.h5ad` (st-analysis expects the raw files at
   `data/raw/<GSE>/`, as listed in its `data/samples.yaml`).
2. `scripts/export_points.py` writes the point tables
   (`<GSM>_points_<tag>.parquet` and `<GSM>_meta_<tag>.json`).
3. `scripts/export_domain.py` writes the observation window
   (`<GSM>_domain.npz`, `<GSM>_domain_meta.json`).

The exact export commands and the columns of the files are in
[`examples/ntekas/README.md`](../examples/ntekas/README.md).

## Expected folder layout

```
data/
├── README.md                          this file (the only file under data/ in git)
├── raw/                               downloaded GEO files
│   ├── GSE277197/
│   │   ├── GSM8516368_adata_host.h5ad
│   │   └── GSM8516368_adata_unmap.h5ad
│   └── GSE316608/                      optional
└── ntekas/                            exports read by the examples
    ├── GSM8516368_points_ref.parquet
    ├── GSM8516368_meta_ref.json
    ├── GSM8516368_points_full.parquet
    ├── GSM8516368_meta_full.json
    ├── GSM8516368_domain.npz
    └── GSM8516368_domain_meta.json
```

Some examples (`examples/ntekas/covariates.py`, `from_scverse.py`) also read the
aggregated cell objects of step 1 directly from
`../st-analysis/data/processed/`.
