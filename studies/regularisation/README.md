# Regularisation of the interaction curves

## Summary

- **Question.** Which regularisation of the interaction recovers known curves best on
  simulated patterns?
- **Result.** Penalties chosen on val shrink the signal pairs more than early stopping (`I /
  I_true` 0.32 against 0.35) and never lower the signal error; the best fixed strength
  (group) can only be found knowing the truth.
- **Design decision.** All interaction penalties are 0 by default; the fit uses early
  stopping on val.

## Details

### Question

Which regularisation of the interaction recovers known curves best? The variants are early
stopping, no penalty, ridge, group, smooth, `ridge_curve`, `group_curve`, and a mask on the
bumps inside the hard core. The data are 10 simulated patterns of
`examples/synthetic/truth.py` (3 signal pairs, 7 null pairs), fitted with Region and a
linear or embedding interaction.

### Result

- With the strength chosen on val (smallest val PNLL), every penalty shrinks the signal
  pairs more than the default early stopping (variant a). Embedding interaction:
  - a: signal error 1.64, mean `I / I_true` 0.35;
  - ridge (d): signal error 1.83, `I / I_true` 0.32;
  - group (e): signal error 1.81, `I / I_true` 0.32.

  The penalties lower the null-pair error (a 0.41; d 0.22; e 0.15), but none improves the
  signal error (`out/summary.csv`).
- With the strength chosen knowing the truth, group (e) reaches signal + null error 1.67,
  against 2.04 for a and 1.96 for c (no penalty, last epoch). Val does not select that
  strength (`out/best_fixed.csv`).
- The hard-core mask without a penalty (j) behaves like c: signal error 1.07 against 1.09,
  null error 0.68 against 0.86 (`out/summary.csv`).

### Design decision

All interaction penalties in `Smalti` (`ridge`, `group`, `smooth`, `ridge_curve`,
`group_curve`) stay 0 by default. The fit keeps early stopping on val. The settings of
variant c (no penalty, last epoch) are used as the fit of `studies/identifiability`.

## Scripts

- `run.py`: simulates the patterns (cached in `out/patterns/`) and runs all fits (one row
  per fit in `out/fits.csv`). `--pilot` sets the strength grids (`out/pilot.csv`).
- `analyse.py`: `out/summary.csv`, `out/selected.csv`, `out/fixed_gamma.csv`,
  `out/best_fixed.csv`, error profiles by distance, and the figures.
- `curves_band.py`: mean fitted curve with a band over the patterns for variants a, c, e,
  j and k.

```bash
caffeinate -i uv run python studies/regularisation/run.py --pilot ridge_curve group_curve
caffeinate -i uv run python studies/regularisation/run.py --jobs 4
caffeinate -i uv run python studies/regularisation/analyse.py --jobs 8
caffeinate -i uv run python studies/regularisation/curves_band.py --jobs 8
```

The results were made with smalti 0.1, using Region fits with no covariates. The scripts
now pass the basis of the truth (`basis=T.basis`, `RadialBasis.quadratic(120, 8)`) and the
6 µm hard core explicitly. The new defaults (R = 90 µm) therefore do not apply, and
rerunning reproduces the stored results.
