# Synthetic recovery: does smalti find known interaction curves?

An example without private data. A marked Gibbs model with hand-set interaction
curves (the *truth*) is simulated with `birth_death`; the pattern is fitted with
`Smalti`, and the fitted curves are compared with the truth. Since the same
model is simulated and fitted, this is also a first check that the sampler and
the pseudolikelihood agree.

```bash
uv run python examples/synthetic/recovery.py     # about 2 minutes on a laptop
```

The script has `# %%` cells. Figures go to `examples/synthetic/out/` (not under
version control).

## Setup

| | |
|---|---|
| window | `Domain.rectangle(1500, 1500, px_um=5)`, one compartment `"window"` |
| types | one block `"cell"`, marks A, B, C, D |
| model | `RadialBasis.quadratic(120, 8)`, `Saturation(3, "soft")`, hard core 6 µm |
| A × A | repulsion, `-1.5 exp(-(r/15)²)` |
| A × B | bump, `0.6 exp(-((r-25)/10)²)` |
| C × C | mild attraction, `0.4 exp(-(r/30)²)` |
| other 7 pairs | exactly 0 (controls for false findings) |
| trend | constant per type (`HomogeneousIntensity`), Poisson counts A 900, B 680, C 825, D 1220, tuned in a pilot run to give about 1,000 points per type |
| chain | joint birth-death chain from scratch, 400 sweeps, burn-in 200, seeds 1 and 2 |
| fit | `Smalti(sim, domain, {"cell": "window"}, hard_core={"cell": 6}, interaction=...)`, `"linear"` and `"embedding"`, all other settings default (Region trend, split 50/20/30, 500 epochs, early stopping on `"val"`) |

The target curves are projected onto the basis (L² on `[r0, r_max]` with the
trapezoidal rule, as the Gram matrix of `PinnedInteraction`), so the truth lies
exactly in the basis. A × A and C × C are reproduced to within 0.006; the A × B
bump is narrower than the basis functions around 25 µm, so its projection
differs from the target by up to 0.06 (at 37 µm, peak 0.6) and has small side
lobes (`out/truth.png`).

Two things are not in the package and are solved in the script:

- `birth_death` needs a pattern for the vocabulary; a joint chain starts from
  scratch, so an empty `PointPattern` with the vocabulary is passed.
- The trace of `birth_death` counts points per *block*, and the function returns
  only the final pattern. To follow every type over the sweeps (and to average
  `G(r)` over the second half), the script drives the private chain object
  `smalti.model.simulate._Chain` one sweep at a time. With the same generator
  this is draw for draw the same chain; the script checks that `birth_death`
  gives the identical pattern.

## Results (seed as in the script)

**Stationarity.** Both chains reach their plateau after about 40 sweeps. Over
the second half the mean counts per type are A 998 / 995, B 992 / 981,
C 1037 / 1007, D 989 / 987 (chain 1 / chain 2; at most 2.9 % apart, about one
standard deviation of the chain). The mean `G(r)` per type differs by at most
0.015 between the chains. The smallest distance within the block is 6.00 µm
(`out/chain_stationarity.png`).

**Default fits.** Early stopping selects epoch 15 (linear) and epoch 0
(embedding): on `"val"` the PNLL of the fitted curves rises above that of the
Poisson start after a few epochs (`out/traces.png`). The linear curves therefore
have the right sign and shape but are shrunk to about half (interaction strength
`I = ∫₁₀¹²⁰ φ dr`: A × A −3.0 vs. −6.9, A × B 3.7 vs. 10.4, C × C 3.2 vs. 6.8);
the embedding curves are all 0. Some null pairs reach |I| ≈ 2.5 (A × C, B × B)
(`out/compare_interaction.png`, `out/interaction_heatmaps.png`).

**Test PNLL.** The truth (interaction frozen, Region trend trained on the same
split) has the lowest test PNLL: 9.802, linear 9.815, embedding 9.824. The fits
are therefore not limited by the model class but by noise and the stopping
rule.

**Without early stopping** (cell 4d, the parameters of the last epoch;
`out/compare_interaction_last_epoch.png`), both interactions recover the
signals much better: A × A −6.7 / −6.6 (linear / embedding) vs. −6.9, A × B
8.2 / 8.6 vs. 10.4, C × C 4.3 / 4.4 vs. 6.8. Linear and embedding then give
nearly the same curves. The price is larger false signals in the null pairs
(B × B and A × C about −3.9) and a worse val/test PNLL than the early-stopped
fits.

## Interpretation

- The **repulsion** (A × A) is recovered best: right shape, right range, and
  without early stopping almost the full strength.
- The **bump** (A × B) is found at the right distance, but too low and too
  broad; part of this is the basis (the truth itself is smoothed), part is
  noise.
- The **mild attraction** (C × C) is the weakest signal and comes out at about
  2/3 of its strength.
- **Null pairs** are not exactly 0 in a single fit; |I| up to about 4 on this
  pattern. Refits on other simulated patterns put the false B × B repulsion
  down to noise of the pattern (it is −0.7 and +0.2 on two others), so a single
  fit should be read with that spread in mind (replicates and stars of
  `interaction_strength`).
- **Linear vs. embedding.** With the defaults they differ because early stopping
  treats them differently (embedding stops at epoch 0). Without early stopping
  they agree closely.
- **Split.** The fits see only the `"fit"` part (50 % of the points) as
  neighbours, while the truth is the potential of the whole pattern. Over three
  simulated patterns and five split seeds each (without early stopping) the
  signals come out about 15 % weaker on average (A × A −5.8, A × B 9.0, C × C 5.8
  vs. −6.9, 10.4, 6.8), and on a small 600 × 600 µm window (the CI test) with
  a 50 % fit part they are roughly halved, while a 90 % fit part brings them
  close to the truth. This points to an attenuation from thinning the
  neighbours, but the spread between patterns is large; whether and how much the
  split biases φ is left to a separate study.

The fast version of this check is `tests/test_recovery.py` (2 types, a 600 ×
600 µm window, a 150-sweep chain, 150 epochs, a 90/10 split, the last epoch).
