# Scale separation of the latent trend and the interaction

## Summary

- **Question.** Which interaction range R should the model use, and does smoothing the trend
  separate trend from interaction?
- **Result.** R = 90 µm is as good as 120 µm (val PNLL 10.399 against 10.397). Smoothing the
  trend at every scale (50-250 µm), also within regions, raises val PNLL to 10.60-11.12 and
  makes the simulations overproduce microbes.
- **Design decision.** `RadialBasis.quadratic(90, 8)` and `trend_scale_um=None` are the
  defaults.

## Details

### Question

Which interaction range R should the model use, and does smoothing the trend on a scale
`ell > R` separate trend from interaction?

### Result

- R: Latent test PNLL at R = 90 µm is within twice the seed sd of R = 120 µm. Val PNLL is
  10.399 against 10.397 (`out/a2_summary.csv`), so R* = 90 µm.
- Trend smoothing hurts on Ntekas at every `ell` (50-250 µm). At R = 90 µm, val PNLL rises
  from 10.399 without smoothing to 10.60-11.12, and the simulations overproduce microbes:
  e.g. 39,411 at `ell` = 50 µm against 17,712 without smoothing (`out/d_summary.csv`,
  `out/d_analysis_log.txt`).
- Smoothing only within regions (`regionmask.py`, `ell` = 150 µm) still gives val PNLL
  10.867 and simulated microbes at 2.0 times the observed count (decision "STOP";
  `out/check_regionmask_log.txt`).
- On the synthetic truth (Part C), smoothing does lower the short-range error of `phi`
  (`out/c_errors.csv`), but this does not carry over to Ntekas.

### Design decision

The default basis is `RadialBasis.quadratic(90, 8)` (R = 90 µm, `DEFAULT_R_MAX`). The
default is `trend_scale_um=None` (no trend smoothing). The text below was written when the
default was R = 120 µm. The scripts set the values of that time explicitly
(`"recon_channels": None`, and R per part), so rerunning reproduces the stored results.

### Study

The interaction reaches `R = r_max` (120 µm by default). A latent trend can
vary on any scale its covariates and its mark network allow, so between ~50
and ~120 µm trend and interaction can explain the same structure. On the
Ntekas section the long-range interaction (2-5 contact diameters) of latent
fits was hardly reproducible between seeds (Spearman 0.39-0.41, Region
0.74; `studies/latent/out/nodens`). This study fixes the scale `ell` of the
trend (`Smalti(trend_scale_um=ell)`: the final `log lambda_c` smoothed with
a Gaussian of sd `ell` on the node grid, per support with an edge
correction; see `smalti.model.smoothing`) and asks whether a gap `ell > R`
separates trend and interaction.

```
uv run python studies/scales/run.py --part A2 --jobs 5   # Ntekas, R in 40-120 µm
uv run python studies/scales/run.py --part C --jobs 8    # synthetic truth
uv run python studies/scales/run.py --part D --jobs 5    # Ntekas, ell x R
uv run python studies/scales/analyse.py --part A1 A2 C D --jobs 6
```

## Part A (no change to the model)

- **A1** `analyse.py`: the correlogram of the fitted `log lambda_c` at the
  nodes (centred over each type's support, pairs within the support, FFT on
  the node grid, bins of 10 µm; empty bins of the 20 µm grid left out),
  weighted over the types by their fit points, and its 1/e length; per block
  too. Fits: Latent-rec without density (N) and Region (R) of
  `studies/latent/nodens.py`.
- **A2** `run.py --part A2`: fits with `R` in {40, 60, 90, 120} µm (basis
  `RadialBasis.quadratic(R, 8)`), Latent and Region, 3 seeds. `R*` is the
  smallest `R` whose mean test PNLL is at most twice the seed sd worse than
  at `R = 120`: 90 µm for Latent (Region: 120).

## Part C: a known truth (`synthetic.py`)

Truth: scenario S3 of `studies/identifiability/truth_zoned.py` (zonation at
`L` = 300, 150, 75, 40 µm, the four interaction curves, hard core 6 µm) and
S2 (the same curves, no zonation; column "none"). Patterns are simulated
again with the current sampler (numba, sweeps of `ceil(Z)` steps, 400
sweeps, burn-in 200), 5 realisations each.

**Expression-like channels.** Every simulated point `i` of type `c_i` at
`u_i` carries 8 channels

    e_i = mu[c_i] + 0.5 * W f(u_i) + eps_i,   eps_i ~ N(0, 1.5^2 I_8)

- `mu` (4 x 8): a mean profile per type, entries N(0, 1);
- `f(u)`: the four true zonation profiles `1.5 * profile_c(x)` of the truth
  (0 for type D; all 0 in S2);
- `W` (8 x 4): a fixed projection, entries N(0, 1);
- `mu` and `W` drawn once with seed 2024; the noise per point with a seed
  per realisation.

Per point the zonation part has an sd of ~0.7 against a noise sd of 1.5 and
type means of sd 1: a single point says little, the ~30 fit points within a
50 µm kernel make the zonation visible but not exact. As on Ntekas the
channels of the fit points are smoothed onto the nodes with a Gaussian of
sd 50 µm (the Nadaraya-Watson smoother of `expression_pcs`) and
standardised. Like real expression they also carry the local type
composition of the fit points (through `mu`).

**Fits.** Latent with `ell` in {none, 50, 100, 150, 250} µm x `R` in {90,
120} µm; references at both `R`: Region on the window (a homogeneous trend
per type) and the oracle (the true trend shape fixed, a level per type
fitted). Embedding interaction, `Smalti` defaults otherwise (split
0.5/0.2/0.3 with the realisation as seed, 500 epochs, early stopping on
val, `LATENT_DEFAULTS`).

**Errors.** Against the true `phi` on `[r0, R]`: the mean squared error of
`phi` over all 10 pairs, for short (`r < R/3`) and long (`r >= R/3`)
distances; and the share of (pair, range) with a wrong sign: a range whose
true integral `|I| > 0.25` µm counts as wrong if the fitted integral has the
other sign, a range with a true `|I| <= 0.25` µm counts as wrong if the
fitted `|I| > 0.5` µm.

## Part D: Ntekas

Latent (current defaults, no density channels) with `ell` in {none, 50,
100, 150, 250} µm x `R` in {90, 120} µm, 3 seeds; Region at both `R`.
Reported per configuration: val and test PNLL, cell accuracy; the
seed-against-seed Spearman of `I_rel` over the 595 pairs in the windows 1-2
and 2-5 contact diameters, each cut at `R`; the correlation length of the
fitted trend (A1); the G envelope of Mesothelial x TA cells (39 simulations
of the seed-0 fit with the default chain, 600 sweeps, burn-in 400) with its
p-value.

Outputs: `out/` (tables `a1_*`, `a2_*`, `c_*`, `d_*`, figures
`a1_correlogram.png`, `c_heatmap_long.png`, `d_overview.png`,
`d_envelope_mesothel_ta_R90.png`, `d_envelope_mesothel_ta_R120.png`).

**`out/d_analysis_log.txt` ends in a traceback** (`pl.envelope`: "at most 8 models", in
`d_figures`). The tables of Part D (`d_per_fit.csv`, `d_summary.csv`, `d_spearman.csv`)
were written before the error and are complete; the numbers above come from them. The Part D
figures were drawn afterwards, one envelope figure per R (`d_envelope_mesothel_ta_R90.png`,
`_R120.png`, `d_overview.png`). Nothing used elsewhere (`studies/depth` and
`studies/geometry` call `d_envelope`, not `d_figures`) comes from the failed step.
