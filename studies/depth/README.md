# Latent field without depth as input

## Summary

- **Question.** Does the latent field order the tissue by lumen depth only because depth is
  an encoder input?
- **Result.** Yes: the cross-validated R^2 of depth on the latent means is 0.97 with depth
  as input and 0.29 without; the interactions hardly change (Spearman 0.94 short window,
  0.86 long).
- **Design decision.** No depth channel in the encoder.

## Details

### Question

Does the latent field order the tissue by lumen depth only because depth is an encoder
input?

### Result

Yes. Cross-validated R^2 of depth on the latent means (Ridge) is 0.97 with depth as input
and 0.29 without it. That is no more than the expression PCs give (0.23) and less than the
local cell-type composition (0.38) (`out/r2_summary.csv`). The interactions hardly change:
Spearman of `I_rel` between the two models is 0.94 in the short window and 0.86 in the long
one (`out/spearman.csv`). Val PNLL is 10.411 without depth and 10.399 with it
(`out/summary.csv`).

### Design decision

No depth channel in the encoder. The final model (`studies/genes`) reads gene expression
only.

The results were made before the v0.2.0 defaults. `run.py` sets R = 90 µm and
`"recon_channels": None` explicitly, so rerunning reproduces them.

### Study

Reviewer question: the signed lumen depth is an input of the latent encoder, so a
latent field ordered by depth is no surprise. Does the field `z` still map depth
when the encoder does not see it, and does the model add anything beyond the
expression alone?

- `run.py`: fits `N_nodepth`, Latent on the 8 smoothed expression PCs only
  (`covariates_ref_nodens.npz` without `depth_t`; every channel was standardised on
  its own, so dropping the column leaves the others exactly unchanged). Otherwise as
  the latent fits of Part D of the scale study: no density channels, current
  defaults, `R = 90` µm, `trend_scale_um=None`, seeds 0, 1, 2. The reference
  `N_depth` are the fits `studies/scales/out/fits/L_R90_s<seed>.pt` (not refitted).
- `analyse.py`:
  1. depth (distance to the lumen, µm) at the tissue nodes regressed on the shared
     latent means of either model, the expression PCs and the local cell-type
     composition (Gaussian, sd 50 µm), with spatial cross-validation (500 µm tiles,
     5 folds), Ridge and gradient boosting;
  2. PNLL, cell accuracy, seed stability of the interaction strengths, `N_nodepth`
     against `N_depth`, and the G envelope of Mesothelial x TA cells;
  3. poster figures (PNG at 300 dpi and PDF).

```bash
caffeinate -i uv run python studies/depth/run.py --jobs 3
caffeinate -i uv run python studies/depth/analyse.py
```

Outputs in `out/`: `fits/`, `r2_folds.csv`, `r2_summary.csv`, `per_fit.csv`,
`summary.csv`, `spearman.csv`, `sims_N_nodepth_s0.npz`, and the figures
`r2_depth`, `umap_latent_depth`, `map_pc1_depth`, `envelope_mesothel_ta`.
