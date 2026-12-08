# Encoder on type-corrected gene expression (tissue and lumen), no PCA

## Summary

- **Question.** Can the latent field read gene expression directly (no PCA, depth or
  geometry), and which construction of that input works best on GSM8516368?
- **Result.** 114 type-corrected genes alone give the best latent model (val PNLL 10.393).
  A lumen kernel of 800 µm instead of 300 µm keeps the PNLL (differences up to 0.007, within
  the seed spread) but removes the wedge-shaped sectors that split the lumen in the latent
  field, and the fits vary less over the seeds.
- **Design decision.** `smalti.pp.expression_field` with kernel sd 150 µm (tissue) and
  800 µm (lumen), each gene standardised per region, reconstruction weight `9 / F`.

## Details

### Question

Can the latent field read gene expression directly (no PCA, no depth, no geometry), and
which construction of that input gives the best model on the reference section GSM8516368?

#### Result

- Of the latent models compared by the archived `analyse_final.py`, the final input with a
  300 µm lumen kernel (114 type-corrected genes only, 150 µm in the tissue) has the lowest
  val PNLL. Only Region, which has no latent field, is lower (`out/summary_final.csv`):

  | Model | Val PNLL |
  |---|---|
  | `Genes_final` | 10.393 |
  | version 3 (`Genes_s150`) | 10.406 |
  | `G_geo` | 10.407 |
  | `N_nodepth` | 10.411 |
  | version 4 | 10.416 |
  | Region | 10.386 |

  Its simulations match the observed counts within 3 % for cells and microbes
  (`out/sim_counts_final.csv`).
- The release model `Genes_final_l800` (lumen kernel 800 µm, seeds 0-4):
  - 153 of 595 pairs are reproducible over the seeds (`out/heatmap_ref_5seeds_log.txt`);
  - the G envelopes of the three block pairs are not rejected (p_BH 0.18, 0.18, 0.075;
    `out/g_envelopes_ref_tests.csv`);
  - one simulation has 25,228 points against 24,105 in the fit part
    (`out/sim_compare_ref_log.txt`);
  - 7 of the 8 latent clusters lie entirely in the lumen or the tissue
    (`out/plots_final_l800_log.txt`).

### Lumen kernel: 300 µm against 800 µm

With 300 µm, straight boundaries cut the lumen of the latent field into four wedge-shaped
clusters; with 800 µm, three bands follow the shape of the lumen
(`out/latent_clusters_final.png` against `out/latent_clusters_final_l800.png`, 8 k-means
clusters on the UMAP of seed 0). `compare_lumen_kernel.py` compares the saved fits (seeds
0, 1, 2 of each, no new fit). PNLL per point, mean (sd) over the seeds
(`out/lumen_kernel_pnll_summary.csv`; split exactly by the block of the type and the
region of the location; cells lie only in the tissue):

| Part | Block | Region | 300 µm | 800 µm | 800 - 300 |
|---|---|---|---|---|---|
| val | all | all | 10.3932 (0.0067) | 10.3941 (0.0014) | +0.0009 |
| val | all | tissue | 10.8311 (0.0089) | 10.8369 (0.0031) | +0.0058 |
| val | all | lumen | 10.1349 (0.0054) | 10.1329 (0.0025) | -0.0020 |
| val | cell | tissue | 10.5328 (0.0078) | 10.5399 (0.0043) | +0.0071 |
| val | microbe | all | 10.3269 (0.0061) | 10.3249 (0.0029) | -0.0020 |
| val | microbe | tissue | 12.7948 (0.0170) | 12.7922 (0.0078) | -0.0026 |
| test | all | all | 10.0216 (0.0027) | 10.0241 (0.0036) | +0.0024 |
| test | all | tissue | 10.4896 (0.0057) | 10.4962 (0.0053) | +0.0066 |
| test | all | lumen | 9.7379 (0.0040) | 9.7378 (0.0031) | -0.0001 |
| test | cell | tissue | 10.1757 (0.0057) | 10.1818 (0.0029) | +0.0061 |
| test | microbe | all | 9.9482 (0.0049) | 9.9489 (0.0043) | +0.0007 |
| test | microbe | tissue | 12.3444 (0.0207) | 12.3540 (0.0204) | +0.0096 |

The microbes in the lumen are the "all, lumen" rows. The wider lumen kernel costs at most
0.007 per point in the tissue and gains up to 0.002 in the lumen, within about one seed sd;
the val PNLL varies about five times less over the seeds (sd 0.0014 against 0.0067).

`I_rel` over 1-2 contact diameters, mean over the three seeds, correlated between the two
versions over the type pairs (`out/lumen_kernel_irel_corr.csv`):

| Block pair | Pairs | Pearson | Spearman |
|---|---|---|---|
| all | 595 | 0.91 | 0.92 |
| cell-cell | 231 | 0.76 | 0.78 |
| cell-microbe | 273 | 0.65 | 0.68 |
| microbe-microbe | 91 | 0.87 | 0.90 |

The interactions keep their overall pattern; the cell-microbe pairs agree least.

**Why 800 µm.** The PNLL does not decide between the two kernels. The 800 µm kernel is chosen
because the latent field then has no artificial sectors in the lumen and is more stable over
the seeds.

### Design decision

`smalti.pp.expression_field` with the settings in `examples/ntekas/genes.py` is the encoder
input of the default model:

- genes expressed in at least 5 % of the fit cells, type-corrected log expression;
- Gaussian kernel means with sd 150 µm in the tissue and 800 µm in the lumen;
- each gene standardised per region;
- no other channels.

The default reconstruction weight `9 / F` (`recon_channels=9`) also comes from these fits.

Only the `final_l800` chain is kept here. The versions v1-v4, v2fit and final (300 µm lumen
kernel), with their checks and analyses, moved to `studies/archive/genes_versions/` (see
`studies/archive/README.md`). Their outputs stay in `out/`. `build_final_l800.py` is now a
thin wrapper over `smalti.pp.expression_field` that gives the stored input bit for bit; the
original script is `studies/archive/genes_versions/build_final_l800.py`. The kept scripts:

- `build_final_l800.py`: the gene input;
- `compare_lumen_kernel.py`: 300 µm against 800 µm lumen kernel, from the saved fits;
- `run_final_l800.py`: the fits;
- `sim_compare_ref.py`, `sim_split_ref.py`: simulation and G envelopes;
- `plots_final_l800.py`, `plots_ref_*.py`, `curves_final_l800.py`, `curves_ref_*.py`,
  `heatmap_ref_styled.py`: figures.

```bash
caffeinate -i uv run python studies/genes/build_final_l800.py
caffeinate -i uv run python studies/genes/run_final_l800.py --jobs 3 --seeds 5
caffeinate -i uv run python studies/genes/sim_compare_ref.py
caffeinate -i uv run python studies/genes/plots_final_l800.py
```

The text below documents the earlier versions; their scripts are archived.

The encoder of the latent field reads gene expression directly as channels: in the
tissue type-corrected, in the lumen as the filtered composition of the host reads,
both smoothed on a large scale (sigma = 100 or 150 µm). No smoothing of the trend at
the output. Fallback and reference: `N_nodepth` of `studies/depth`.

## Files of version 1 (archived in `studies/archive/genes_versions/`)

- `build.py` (section 1): the gene filter, 500 HVG on the fit cells, the tissue
  input (Nadaraya-Watson mean of the type-corrected log expression of the fit
  cells) and the lumen input (kernel-pooled composition of the lumen bins without a
  cell), standardised per gene and region; writes `out/covariates_genes_s100.npz`,
  `out/covariates_genes_s150.npz` (format of the earlier covariate files),
  `out/aux_s*.npz`, `out/build_summary.json`, `out/hvg_genes.txt`,
  `out/removed_genes.json`.
- `checks.py` (section 2): coupling of the lumen input with the microbial reads
  (2a), how much of the tissue input the neighbouring cell types explain (2b),
  control maps (2c).
- `run.py`, `analyse.py` (sections 3 and 4): only after approval; they became the fits and
  the analysis of version 3 (below).

## Removed genes (before the HVG selection)

Gene names are upper case in these files. Removed, 29,475 genes in all:

- mitochondrial, `^MT-` (37): MT-TF, MT-RNR1, MT-TV, MT-RNR2, MT-TL1, MT-ND1, MT-TI,
  MT-TQ, MT-TM, MT-ND2, MT-TW, MT-TA, MT-TN, MT-TC, MT-TY, MT-CO1, MT-TS1, MT-TD,
  MT-CO2, MT-TK, MT-ATP8, MT-ATP6, MT-CO3, MT-TG, MT-ND3, MT-TR, MT-ND4L, MT-ND4,
  MT-TH, MT-TS2, MT-TL2, MT-ND5, MT-ND6, MT-TE, MT-CYTB, MT-TT, MT-TP;
- rRNA, `^RN\d+S` (7): RN7S6, RN5S, RN5S-PS1, RN7SK, RN7S1, RN7S2, RN18S-RS5 (no
  `RN18S` or `RN45S` in the file);
- snoRNAs, `^SNOR[AD]` (157);
- pseudogenes `^GM\d+$` (27,610; `GM2A`, a protein-coding gene, is kept) and
  `-PS\d*$` (1,655);
- genes that capture microbial reads in the lumen (9): CMSS1, LARS2, CDK8, HID1,
  CFAP77, CAMK1D, GPHN, IL31RA, PEAK1.

The full lists are in `out/removed_genes.json`, the 500 HVG in `out/hvg_genes.txt`.

```bash
caffeinate -i uv run python studies/archive/genes_versions/build.py  # archived, not expected to run
caffeinate -i uv run python studies/archive/genes_versions/checks.py  # archived, not expected to run
```

## Version 2 (archived in `studies/archive/genes_versions/`: `build_v2.py`, `checks_v2.py`; outputs `out/*_v2*`)

Only host genes of segmented tissue cells (fit cells), type-corrected and averaged.
Tissue nodes: Nadaraya-Watson mean of the type-corrected log expression, sigma 100 or
150 µm. Lumen nodes: the same channels with sigma_L = 300 µm (the state of the nearby
tissue) and `tissue_weight` (log of the kernel weight of the nearby cells). No lumen
bins. Extra filter beyond version 1: 5S rRNA genes (`N-R5S<n>`, 72), vault RNAs
(`VAULTRC`, 2), miRNA genes (`MIR<n>`, 1,192), and the 10 long genes of the version-1
lumen check (SGCD, BLNK, TTLL7, SETBP1, CTNNA3, NEU2, TET1, HIRIP3, UMPS, APOH).
After the filter 26,206 genes, of which only 114 are expressed in at least 5 % of the
fit cells; the 100 with the largest Moran's I (sigma = 100 µm, rook neighbours on the
20 µm grid) are kept. All Moran's I lie between 0.96 and 1.01 (smoothing at 100 µm on
a 20 µm grid makes every field smooth), so the ranking hardly selects.
The first build (before the extra filter, with N-R5S, VAULTRC5 and MIR6236 among the
candidates) is kept in `out/_v2_first_build/`.

The 100 genes (Moran's I, spatial sd of the smoothed type-corrected values):

| rank | gene | Moran's I | spatial sd |
|---|---|---|---|
| 1 | REG3B | 1.0085 | 0.5925 |
| 2 | LYPD8 | 0.9972 | 0.1871 |
| 3 | IGHA | 0.9962 | 0.3048 |
| 4 | RPSA | 0.9961 | 0.2117 |
| 5 | FABP2 | 0.9961 | 0.6691 |
| 6 | RPS15 | 0.9954 | 0.1604 |
| 7 | FRAS1 | 0.9953 | 0.2317 |
| 8 | LGALS4 | 0.9947 | 0.2412 |
| 9 | TMEM38B | 0.9944 | 0.1991 |
| 10 | MT1 | 0.9942 | 0.1648 |
| 11 | RPLP1 | 0.9938 | 0.2702 |
| 12 | MGAM | 0.9936 | 0.2164 |
| 13 | SPINK4 | 0.9934 | 0.2056 |
| 14 | PIGR | 0.9933 | 0.1696 |
| 15 | SLC1A2 | 0.9931 | 0.1642 |
| 16 | EPB41L3 | 0.9931 | 0.1520 |
| 17 | RPS20 | 0.9926 | 0.1563 |
| 18 | TPT1 | 0.9924 | 0.2628 |
| 19 | ATP5A1 | 0.9922 | 0.1639 |
| 20 | PRSS45 | 0.9919 | 0.8957 |
| 21 | FCGBP | 0.9918 | 0.2770 |
| 22 | 2200002D01RIK | 0.9918 | 0.1961 |
| 23 | ZFP791 | 0.9917 | 0.5228 |
| 24 | CLEC2H | 0.9916 | 0.2475 |
| 25 | CNDP2 | 0.9909 | 0.1491 |
| 26 | EEF2 | 0.9905 | 0.1807 |
| 27 | GUCA2A | 0.9905 | 0.1647 |
| 28 | CRIP1 | 0.9903 | 0.3873 |
| 29 | ST3GAL4 | 0.9903 | 0.3607 |
| 30 | COX4I1 | 0.9903 | 0.1493 |
| 31 | PSD | 0.9902 | 0.1488 |
| 32 | GRIN2B | 0.9902 | 0.2099 |
| 33 | ACTB | 0.9899 | 0.3858 |
| 34 | ANPEP | 0.9898 | 0.2438 |
| 35 | HDHD5 | 0.9893 | 0.5967 |
| 36 | TFAP4 | 0.9889 | 0.1609 |
| 37 | MAF | 0.9885 | 0.1564 |
| 38 | SLTM | 0.9884 | 0.5672 |
| 39 | ATP1B1 | 0.9878 | 0.1577 |
| 40 | CHD5 | 0.9876 | 0.2272 |
| 41 | FABP1 | 0.9876 | 0.2082 |
| 42 | TFF3 | 0.9871 | 0.3308 |
| 43 | SLC5A1 | 0.9871 | 0.1524 |
| 44 | ICA1 | 0.9871 | 0.2969 |
| 45 | SIS | 0.9866 | 0.1599 |
| 46 | ASIC2 | 0.9865 | 0.2504 |
| 47 | KCNN4 | 0.9865 | 0.1762 |
| 48 | MUC2 | 0.9865 | 0.2631 |
| 49 | TM4SF5 | 0.9863 | 0.1613 |
| 50 | ZG16 | 0.9863 | 0.5000 |
| 51 | PRDX1 | 0.9856 | 0.1585 |
| 52 | SLC9A3R1 | 0.9851 | 0.1840 |
| 53 | DEFA24 | 0.9850 | 0.4554 |
| 54 | APOA1 | 0.9848 | 0.4197 |
| 55 | ALDOB | 0.9844 | 0.1946 |
| 56 | LCT | 0.9842 | 0.1690 |
| 57 | 6230400D17RIK | 0.9839 | 0.2218 |
| 58 | CDH17 | 0.9837 | 0.1706 |
| 59 | FGFR2 | 0.9837 | 0.1819 |
| 60 | HEXB | 0.9829 | 0.3349 |
| 61 | RFK | 0.9827 | 0.1962 |
| 62 | TMBIM6 | 0.9824 | 0.1794 |
| 63 | SLC15A1 | 0.9823 | 0.1602 |
| 64 | ELF1 | 0.9821 | 0.2148 |
| 65 | CHST11 | 0.9817 | 0.1272 |
| 66 | BSG | 0.9811 | 0.1682 |
| 67 | TRIM2 | 0.9808 | 0.1791 |
| 68 | LYZ1 | 0.9808 | 0.3323 |
| 69 | APOC3 | 0.9808 | 0.2195 |
| 70 | FILIP1L | 0.9806 | 0.1339 |
| 71 | CLDN7 | 0.9805 | 0.1634 |
| 72 | ANXA4 | 0.9805 | 0.1614 |
| 73 | PLS1 | 0.9804 | 0.1448 |
| 74 | SMIM24 | 0.9803 | 0.2130 |
| 75 | UBB | 0.9801 | 0.2433 |
| 76 | CES2E | 0.9799 | 0.1422 |
| 77 | MCOLN2 | 0.9799 | 0.2232 |
| 78 | P4HB | 0.9798 | 0.1461 |
| 79 | ATP1A1 | 0.9796 | 0.1841 |
| 80 | GDA | 0.9794 | 0.1957 |
| 81 | DUSP10 | 0.9787 | 0.1312 |
| 82 | FCGR3 | 0.9787 | 0.2938 |
| 83 | B2M | 0.9784 | 0.1767 |
| 84 | MTTP | 0.9781 | 0.1373 |
| 85 | DEFA30 | 0.9778 | 0.3064 |
| 86 | SCAPER | 0.9776 | 0.3063 |
| 87 | DEFA17 | 0.9772 | 0.3272 |
| 88 | LRRC8D | 0.9767 | 0.4790 |
| 89 | GUCA2B | 0.9765 | 0.1984 |
| 90 | H2-K1 | 0.9764 | 0.2435 |
| 91 | CALM1 | 0.9753 | 0.1652 |
| 92 | PLB1 | 0.9753 | 0.1504 |
| 93 | PRAP1 | 0.9746 | 0.2276 |
| 94 | ACE2 | 0.9736 | 0.1631 |
| 95 | MUC13 | 0.9734 | 0.1948 |
| 96 | AOC1 | 0.9730 | 0.1528 |
| 97 | APOB | 0.9729 | 0.2335 |
| 98 | SPINK1 | 0.9728 | 0.3441 |
| 99 | MUC3 | 0.9728 | 0.1976 |
| 100 | ITLN1 | 0.9727 | 0.2350 |

## Version 3 (archived in `studies/archive/genes_versions/`: `build_v3.py`, `checks_v3.py`, `run.py`, `analyse.py`; outputs `out/*_v3*`)

- Genes: the filter of version 2, then all 114 genes expressed in at least 5 % of the
  fit cells (no selection by Moran's I).
- Tissue: as version 2 (type-corrected, Nadaraya-Watson at the tissue nodes, sigma
  100 or 150 µm), then neighbourhood-corrected: every channel regressed (Ridge,
  alpha 1) on the type shares of the fit cells within 30, 60 and 90 µm of the node
  (plus a no-cell indicator per radius); only the residuals are kept.
- Lumen: the same corrected channels from the fit cells (each cell corrected with
  the same coefficients and its own type shares), Gaussian kernel sd 300 µm over all
  cells without a cut-off, `sum K r' / (sum K + c)` with `c` = 5 % of the median
  kernel sum at the lumen nodes within 20 µm of the tissue (c = 10.7), so the
  channels go smoothly to 0 deep in the lumen; `tissue_weight` as version 2, without
  a cut-off.
- Channels: 114 genes, `tissue_weight`, `is_lumen` (116).
- Checks: the neighbourhood correction cross-validated (fitted on 4 of 5 spatial
  folds, applied to the fifth), R^2 of the type shares within 90 µm on the first 3
  principal axes; spatial sd before and after; control maps; the coupling of the
  lumen channels with the microbial reads (reported only).
- Fits (`run.py`): Latent on these channels, R = 90 µm, no trend smoothing, current
  defaults, reconstruction weight 9/116 (`latent_kw["weights"]`), sigma 100 and
  150 µm, seeds 0-2.
- `analyse.py`: the comparison with Region, `N_nodepth` and `G_geo`, and
  `out/poster_genes_v3.{png,pdf}` for the better sigma.

```bash
caffeinate -i uv run python studies/archive/genes_versions/build_v3.py  # archived, not expected to run
caffeinate -i uv run python studies/archive/genes_versions/checks_v3.py  # archived, not expected to run
caffeinate -i uv run python studies/archive/genes_versions/run.py --jobs 3  # archived, not expected to run
caffeinate -i uv run python studies/archive/genes_versions/analyse.py  # archived, not expected to run
```

## Version 4 (archived in `studies/archive/genes_versions/`: `build_v4.py`, `checks_v4.py`, `run_v4.py`, `analyse_v4.py`; outputs `out/*_v4*`)

As version 3 at sigma = 150 µm only, but the neighbourhood correction works on the
scale of the input: the type shares of the fit cells are smoothed onto the tissue
nodes with the same Gaussian kernel (sd 150 µm, Nadaraya-Watson) and every channel is
regressed (Ridge) on these smoothed shares only. Lumen channels as version 3 from the
corrected cell values. `checks_v4.py` compares v3 and v4 cross-validated (R^2 of the
type shares in 30, 60 and 90 µm on the first 3 principal axes), with the spatial sd
and maps; `analyse_v4.py` adds `Genes_v4` to the comparison of `analyse.py`, with
version 3 (sigma = 150 µm) as a further reference, and draws
`out/poster_genes_v4.{png,pdf}`.

```bash
caffeinate -i uv run python studies/archive/genes_versions/build_v4.py  # archived, not expected to run
caffeinate -i uv run python studies/archive/genes_versions/checks_v4.py  # archived, not expected to run
caffeinate -i uv run python studies/archive/genes_versions/run_v4.py --jobs 3  # archived, not expected to run
caffeinate -i uv run python studies/archive/genes_versions/analyse_v4.py  # archived, not expected to run
```

## v2fit (archived in `studies/archive/genes_versions/`: `build_v2fit.py`, `run_v2fit.py`, `analyse_v2fit.py`; outputs `out/*_v2fit*`)

The 114 genes of version 3 at sigma = 150 µm, type-corrected, without any
neighbourhood correction (the tissue channels equal those of version 3 before the
correction); the lumen built as version 3 from the uncorrected cell values (no
cut-off, soft decay). The version-2 file itself (100 genes, lumen cut at 3 sd) is not
used. Three fits (seeds 0-2, R = 90 µm, recon 9/116), compared with N_nodepth,
version 3 and version 4; poster `out/poster_genes_v2fit.{png,pdf}`.

```bash
caffeinate -i uv run python studies/archive/genes_versions/build_v2fit.py  # archived, not expected to run
caffeinate -i uv run python studies/archive/genes_versions/run_v2fit.py --jobs 3  # archived, not expected to run
caffeinate -i uv run python studies/archive/genes_versions/analyse_v2fit.py  # archived, not expected to run
```

## Final version (archived in `studies/archive/genes_versions/`: `build_final.py`, `checks_final.py`, `run_final.py`, `analyse_final.py`; outputs `out/*_final*`)

The 114 genes (filter of versions 3 and 4, expressed in at least 5 % of the fit
cells); per fit cell the type-corrected log expression; at every node the Gaussian
kernel mean over all fit cells without a cut-off, sd 150 µm at the tissue nodes and
300 µm at the lumen nodes; every gene standardised per region. No further channels
(no `is_lumen`, `tissue_weight` or depth), no neighbourhood correction, no lumen bins.
Latent as `N_nodepth` with this input, R = 90 µm, recon 9/114, seeds 0-2.
`checks_final.py`: coupling of the input axes with the microbial reads (tissue and
lumen), R^2 of the type shares on the tissue axes, control maps. `analyse_final.py`:
the comparison with Region, `N_nodepth`, `G_geo`, versions 3 and 4, the agreement of
the interaction strengths between all models (`agreement_*_final.csv`), and the
poster figures `poster_genes_final`, `agreement_short_final`, `input_maps_final`.

```bash
caffeinate -i uv run python studies/archive/genes_versions/build_final.py  # archived, not expected to run
caffeinate -i uv run python studies/archive/genes_versions/checks_final.py  # archived, not expected to run
caffeinate -i uv run python studies/archive/genes_versions/run_final.py --jobs 3  # archived, not expected to run
caffeinate -i uv run python studies/archive/genes_versions/analyse_final.py  # archived, not expected to run
```
