# Identifiability of trend and interaction

## Summary

- **Question.** Can a fit separate a spatial trend (zonation) from the interaction?
- **Result.** Latent fits on the densities of the fit points call every null pair (share
  1.00) and invent zonation (sd 0.93 against 0.05); a latent field on the true depth shows
  no false findings at short range.
- **Design decision.** No channels built from the fitted points in the encoder; its input
  must come from other data (expression in the final model).

## Details

### Question

Can a fit separate a spatial trend (zonation) from the interaction? The truth is
`truth_zoned.py`: types A-D in a 1.5 mm window, with zonation at L = 300, 150, 75 or
40 µm and/or interaction curves, 5 realisations per setting.

- S0: the curves of `truth.py`, no zonation;
- S1: zonation only;
- S2: all 4 curves, no zonation;
- S3: zonation and all 4 curves.

### Result

- Latent fits on the per-type log densities of the fit points (F3, F4) find interactions
  that are not there. In S0 every null pair is called (q < 0.05) at 6-20 and 20-50 µm, a
  share of 1.00 (`out/false_findings.csv`). The signal-pair RMSE of `I` at 6-20 µm is
  13.3 against 2.1-2.2 for Region (F1, F2) (`out/log_analyse.txt`).
- The same fits invent zonation where there is none. The sd of the fitted `log lambda_c`
  in S0/S2 is 0.93-0.94 for F3/F4, against 0.05 for F2 (`out/trend.csv`).
- A latent field on the true depth only (F8) shows no false findings at short range in S0
  (`out/false_findings.csv`). The densities of the val part (F9) still give 0.57 at
  6-20 µm.
- A smooth depth trend (F6) correlates 0.74-0.89 with the true trend (`out/trend.csv`).
  The model the val PNLL picks has a curve error 0.002-0.10 above the best of F1-F6
  (mean per setting; `out/log_analyse.txt`, `out/model_choice.csv`).

### Design decision

The log-density channels of the fit points were removed from smalti's default covariates.
`smalti.pp.covariates.log_density` now warns, because covariates built from the points
being fitted give the trend a self-signal. The encoder input must come from data other than
the point positions: expression in the final model (`studies/genes`). The fits use variant
c of `studies/regularisation`.

## Scripts

- `truth_zoned.py`: the zoned truth and its simulation (cached in `out/patterns/`).
- `run.py`: fits F1-F7, and the diagnostics F8 and F9 (`--configs F8 F9`).
- `analyse.py`: interaction integrals, false findings, curve distances, trend correlation,
  model choice and figures.

```bash
caffeinate -i uv run python studies/identifiability/truth_zoned.py --pilot --jobs 6
caffeinate -i uv run python studies/identifiability/run.py --simulate --jobs 6
caffeinate -i uv run python studies/identifiability/run.py --jobs 6
caffeinate -i uv run python studies/identifiability/run.py --configs F8 F9 --jobs 6
caffeinate -i uv run python studies/identifiability/analyse.py
```

The results were made with the smalti 0.1 defaults. `run.py` now sets them explicitly:
`basis=RadialBasis.quadratic(120.0, 8)`, and `latent_kw` with `"private_dims": {}` and
`"recon_channels": None`. Rerunning reproduces the stored results.
