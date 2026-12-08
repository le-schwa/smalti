# Round 5: sensitivity to the saturation bound sat

- **Scripts:** `studies/sat_sweep/` (`consistency.py`, `sampler_corrected.py`, `fits.py`, `sat3.py`, `analyse.py`).
- **Tables:** `out/sat_sweep_table.csv`, `out/sat_sweep_case.csv`, `out/sim_metrics_*.csv`, `out/fits.csv`.
- **Figures:** `figures/sat_sim_snapshots_E514.png`, `figures/sat_sim_snapshots_G511.png`, `figures/sat_summary.png`.
- No default of smalti was changed.

## 0. Consistency check: training vs sampler (E514, sat = 3, 1000 random (u, c), configuration = fit part)

| part of log lambda* | max abs difference | where |
|---|---|---|
| interaction sat(S) - penalty·h (saturation 3 soft, hard core 7.6 µm with penalty 30, r_max 90 µm) | 3.2e-6 | float32 rounding; 42 of the 1000 points lay inside a hard core and agree |
| numba vs Python sampler | 2.5e-11 | |
| trend log lambda_c | **1.30** (> 1e-4 at 8 of 1000) | exactly the 8 points whose 20 µm node square straddles the tissue/lumen boundary |

**Deviation found:**
- The sampler proposes a point uniformly in the square of a quadrature node and uses the trend of the *node*. It never corrects for the trend at the point itself.
- Points in boundary squares therefore get the trend of the wrong region, and a type not allowed in the point's own region can be born there.
- Saturation, hard core and range are implemented identically in both paths.

**Correction:**
- In a copy (`sampler_corrected.py`, default unchanged): an exact Metropolis-Hastings factor `delta = log lambda_c(u) - log lambda_c(node)`, added to the birth and subtracted for the death of that point. Births where `c` is not allowed at `u` are rejected.
- The corrected sampler reproduces the training intensity to 3.2e-6 at all 1000 points.
- All simulations below use it (39 chains each, 600 sweeps, burn-in 400, root seed 0).
- The deviation concerns 0.8 % of the locations. Under the corrected sampler the sat = 3 results are the same as before (E514 clumping 8.6 %, Round 3: 8.5 %), so it is **not** the cause of the clumps.

## Table (seeds 0-4 for PNLL, accuracy, curves; simulations of the seed-0 fit)

| section | sat | Δ test PNLL vs sat 3 (seed-paired) | Δ val PNLL | Δ cell acc. | sim / data points | min BH p of the 3 envelopes (host-host / host-microbe / microbe-microbe) | clumping data | clumping sim: mean (range) | host-host r* (µm) | Spearman host-host I_rel vs sat 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| E514 | 1 | +0.0128 ± 0.0032 | +0.016 | −0.000 | 1.06 | 0.0375 (0.0375 / 0.30 / 0.0375) | 2.0 % | 0.83 % (0.57-1.03) | 22.2 ± 0.6 | 0.89 |
| E514 | 2 | +0.0011 ± 0.0028 | +0.002 | +0.001 | 1.08 | 0.0375 (0.0375 / 0.225 / 0.0375) | 2.0 % | 3.1 % (2.2-3.6) | 22.2 ± 0.7 | 0.96 |
| E514 | 3 | 0 | 0 | 0 | 1.03 | 0.025 (0.025 / 0.025 / 0.025) | 2.0 % | 8.6 % (7.4-10.2) | 22.3 ± 0.9 | 1 |
| E514 | 5 | +0.0044 ± 0.0034 | +0.003 | −0.000 | **4.71** | 0.0375 | 2.0 % | **86 %** (85-86) | 22.4 ± 0.7 | 0.95 |
| G511 | 1 | +0.0099 ± 0.0083 | +0.016 | −0.005 | 1.15 | 0.075 (0.15 / 0.375 / 0.075) | 0.56 % | 0.27 % (0.13-0.49) | 23.5 ± 0.2 | 0.41 |
| G511 | 2 | −0.0052 ± 0.0039 | −0.004 | −0.002 | 1.16 | 0.075 (0.26 / 0.55 / 0.075) | 0.56 % | 0.96 % (0.66-1.28) | 23.2 ± 0.5 | 0.87 |
| G511 | 3 | 0 | 0 | 0 | 1.26 | 0.0375 (0.0375 / 0.875 / 0.0375) | 0.56 % | 10.7 % (9.6-11.9) | 23.6 ± 0.8 | 1 |
| G511 | 5 | +0.0043 ± 0.0032 | +0.003 | +0.003 | **5.41** | 0.0375 | 0.56 % | **87 %** (87-88) | 23.7 ± 0.4 | 0.91 |
| reference | 1 | +0.0077 ± 0.0026 | +0.009 | −0.002 | 1.04 | 0.0375 (0.0375 / 0.825 / 0.0375) | 0.24 % | 0.24 % (0.11-0.39) | 21.8 ± 0.2 | 0.55 |
| reference | 2 | +0.0018 ± 0.0017 | +0.002 | −0.001 | 1.04 | 0.025 (0.025 / 0.025 / 0.025) | 0.24 % | 0.27 % (0.13-0.51) | 21.7 ± 0.3 | 0.89 |
| reference | 3 | 0 | 0 | 0 | 1.05 | 0.075 (0.075 / 0.375 / 0.075) | 0.24 % | 0.27 % (0.18-0.40) | 21.7 ± 0.3 | 1 |
| reference | 5 | −0.0011 ± 0.0017 | −0.002 | −0.001 | 1.07 | 0.075 (0.19 / 0.55 / 0.075) | 0.24 % | 0.27 % (0.14-0.41) | 21.8 ± 0.3 | 0.90 |

- Clumping: share of microbial reads with ≥ 5 reads of the same genus within 20 µm.
- Data reference values from the task: E514 22 % is the reference-style export (Round 4). In the case-study export used here it is 2.0 %.
- Reference envelope p (Mesothelial × TA, tab:encoders), sat 1 / 2 / 3 / 5: 0.43 / 0.05 / 0.20 / 0.55 (old SIREN value 0.60 was with the old sampler).
- r*: on the seed-mean curves; 230 pairs in E514, 136 in G511, 190 in the reference.

**Case study (E514 − G511, Welch over 5 seeds, BH)**

| sat | microbe-microbe: gain attraction (of 105) | of these q < 0.05 | median ΔI_rel | host-microbe: increase (of 224) | host-microbe q < 0.05 | host-host q < 0.05 (of 136) | host-host same sign |
|---|---|---|---|---|---|---|---|
| 1 | 59 | 9 | +0.028 | 100 | 31 | 78 | 136 |
| 2 | 99 | 63 | +0.163 | 115 | 24 | 58 | 135 |
| 3 | 96 | 49 | +0.145 | 111 | 33 | 64 | 136 |
| 5 | 92 | 44 | +0.112 | 92 | 25 | 71 | 136 |

- The task called "96 of 105" the number of sign changes and "111 of 224" the host-host shift. These are the microbe-microbe pairs that gain attraction and the host-microbe pairs that increase (as in `case_difference.csv`).

## Assessment

- **sat = 5:** the chain explodes (4.7-5.4 times the points, 86-87 % of the reads in clumps). Larger bounds are worse.
- **sat = 1:**
  - Removes the clumps completely. The simulated clumping drops even below the data in E514 (0.8 % against 2.0 %) and in G511.
  - It costs PNLL above the 0.01-nat limit: E514 +0.013, G511 +0.010, reference +0.008.
  - The host-host curves change clearly against sat = 3 (Spearman 0.41 in G511, 0.55 in the reference).
  - The microbe-microbe shift almost vanishes: 59 of 105 pairs gain attraction, 9 at q < 0.05.
- **sat = 2:**
  - Meets two of the three criteria.
    - PNLL changes by less than 0.01 nats everywhere: E514 +0.001, G511 −0.005 (better), reference +0.002.
    - The host-host results stay stable: r* unchanged, Spearman 0.87-0.96, 135 of 136 pairs with the same sign in the case study.
    - The clumping drops from 8.6 to 3.1 % in E514 (data 2.0 %) and from 10.7 to 0.96 % in G511 (data 0.56 %), so most of the excess disappears. A residual excess of about 1.5-1.7 times the data remains, and small clumps are still visible in E514 (snapshots).
  - The envelope tests do not improve consistently:
    - E514 is rejected at every sat (host-host and microbe-microbe, BH p = 0.0375, also at sat 1).
    - G511 passes at sat 1 and 2.
    - The reference fails at sat 2 (all three tests at 0.025) and at sat 1, but passes at sat 3 and 5.
  - The rejection in E514 is therefore not caused by the clumps alone.
- **Does the microbe-microbe shift survive at sat = 2?** Yes, even more clearly: 99 of 105 pairs gain attraction (sat 3: 96), 63 at q < 0.05 (49), median ΔI_rel +0.16 (+0.14). It only collapses at sat = 1, where the bound caps any attraction at e^1 per point.

## Recommendation (no default changed)

- Keep sat = 3 as the default: the reference section, the basis of the paper, simulates best with it, and the PNLL of all sections is flat between 2 and 5.
- For the case study, report sat = 2 as a sensitivity analysis. It removes most of the simulated clumping at no measurable PNLL cost and leaves the host-host results and the microbe-microbe shift unchanged (99/105, 63 at q < 0.05).
- E514 still fails the envelope tests at every sat. The text should therefore not claim that the tumour section is reproduced generatively, independent of sat.
