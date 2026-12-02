# Scale separation of the latent trend and the interaction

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
`d_envelope_mesothel_ta.png`).
