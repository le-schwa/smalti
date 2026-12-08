# Latent field from geometry only

## Summary

- **Question.** How good is a latent field whose encoder sees only the geometry of the
  domain?
- **Result.** `G_geo` reaches val PNLL 10.407 against 10.411 for `N_nodepth`; its short-
  window interactions agree with `N_nodepth` (Spearman 0.87) and Region (0.85).
- **Design decision.** No geometric channels in the default encoder; `G_geo` stays a
  reference model.

## Details

### Question

How good is a latent field whose encoder sees only the geometry of the domain (8 channels
from the tissue and lumen masks) and no expression?

### Result

`G_geo` reaches val PNLL 10.407, against 10.411 for `N_nodepth`, 10.399 for `N_depth` and
10.386 for Region (`out/summary.csv`). Its short-window interactions agree with `N_nodepth`
(Spearman 0.87) and with Region (0.85) (`out/spearman.csv`).

In the lumen, `G_geo` follows the rise of the microbe density with the distance to the
tissue more closely than `N_nodepth` (`out/lumen_profile.csv`, microbe points of the fit
part per µm^2):

| Distance to tissue | Observed | `G_geo` | `N_nodepth` |
|---|---|---|---|
| 0-10 µm | 0.00011 | 0.00037 | 0.00058 |
| > 640 µm | 0.0018 | 0.0016 | 0.0014 |

The Mesothelial x TA G envelope gives p = 0.10 (`out/envelope_G_geo.csv`).

### Design decision

No geometric channels in the encoder of the default model. Geometry alone gives a comparable
fit, so the interactions do not depend on the expression input. The final model
(`studies/genes`) reads gene expression only, and `G_geo` stays a reference model. The
results were made before the v0.2.0 defaults. `run.py` sets R = 90 µm and
`"recon_channels": None` explicitly, so rerunning reproduces them.

### Study

The encoder of the latent field summarises geometry instead of expression.
Geometric channels come from the domain alone: they do not know the points, so
they cannot rebuild neighbourhoods (the interaction), and they are defined in the
lumen as well, where there is no expression.

- `covariates.py`: 8 channels from the domain raster (2 µm), read at the nodes of
  the reference quadrature and standardised per channel: `d_signed`, `d_out`,
  `wall`, `t_rel`, `lumen_frac_50`, `lumen_frac_150`, `lumen_rel`, `is_lumen`
  (definitions in the module docstring). Writes
  `examples/ntekas/out/covariates_geometry.npz` (never overwritten) and the control
  map `out/geometry_channels.png`.
- `run.py`: fits `G_geo` (Latent on the geometric channels only; otherwise as Part D
  of the scale study: no density channels, current defaults, `R = 90` µm, no trend
  smoothing; seeds 0, 1, 2). References, not refitted: `N_depth`
  (`studies/scales/out/fits/L_R90_s*`), `N_nodepth` (`studies/depth/out/fits`),
  Region (`studies/scales/out/fits/R_R90_s*`).
- `analyse.py`: the core comparison (PNLL, cell accuracy, seed stability of the
  interaction strengths, agreement with Region and `N_nodepth`), the G envelope of
  Mesothelial x TA cells and the simulated counts (microbes split by lumen and
  tissue), the microbe density in the lumen by distance to the tissue (observed
  against the trend), and a poster figure.

```bash
uv run python studies/geometry/covariates.py
caffeinate -i uv run python studies/geometry/run.py --jobs 3
caffeinate -i uv run python studies/geometry/analyse.py
```

Outputs in `out/`: `fits/`, `per_fit.csv`, `summary.csv`, `spearman.csv`,
`sim_counts.csv`, `envelope_G_geo.csv`, `sims_G_geo_s0.npz`, `lumen_profile.csv`,
and the figures `geometry_channels.png`, `envelope_mesothel_ta_G_geo.png`,
`lumen_profile.png`, `poster_geometry.{png,pdf}`.

Note: the same seed means the same split of the data in every model, so the
agreement of interaction strengths between models is slightly optimistic.
