# Latent field: mark cross-entropy, weight decay and density channels

## Summary

- **Question.** Does Latent-rec fit better with another mark cross-entropy (weight, class
  balancing) or with weight decay, and how much do the density channels of the fit points
  matter?
- **Result.** Weight 5 without class balancing (A5) lowers val PNLL from 10.491 to 10.388
  and matches the observed type shares; no cross-entropy (A4) or weight decay is no better,
  and A4 loses the Mesothelial x TA structure. Without the density channels val PNLL rises
  by 0.011.
- **Design decision.** `LATENT_DEFAULTS` = A5 (`mark_ce_weight=5`, `class_balanced=False`),
  no weight decay, no density channels.

## Details

### Question

Does the latent field of Latent-rec (Ntekas reference split, seeds 0-2) fit better with
another weight or class balancing of the mark cross-entropy, or with weight decay? And how
much does the fit change without the two log-density channels of the fit points?

### Result

- Class balancing pulled the fitted type shares towards uniform. L1 gap of fitted and
  observed shares in the tissue (cells): 0.56 for A1 (weight 20, balanced, the old default),
  0.09 for A5 (weight 5, not balanced) (`out/shares.csv`).
- Val PNLL drops from 10.491 (A1) to 10.388 (A5). A4 (no cross-entropy, 10.387) and
  B1-B3 (weight decay 1e-5 to 1e-3, 10.387-10.395) are no better than A5 within the seed sd
  (`out/pnll.csv`).
- A4 loses structure that A5 keeps. G envelope of Mesothelial x TA cells: p = 0.025 for A4
  (and Region), 0.275 for A5 (`out/envelopes_G.csv`, `out/envelopes_G_A1-A2-A5.csv`).
- Without the density channels (configuration N), val PNLL changes from 10.386 to 10.397.
  Spearman of `I_rel` between D and N is 0.82 (contact diameters 1-5) and 0.89 (1-2).
  Seed-to-seed Spearman in the long window (2-5) stays low: 0.39 (D), 0.41 (N), 0.74
  (Region) (`out/nodens/summary.csv`, `out/nodens/spearman.csv`).

### Design decision

`LATENT_DEFAULTS` in `smalti/_smalti.py` is variant A5: `mark_ce_weight=5`,
`class_balanced=False`. There is no weight decay on the latent field
(`weight_decay_latent=0`). The density channels were dropped from the defaults (see also
`studies/identifiability`). The low long-range reproducibility led to `studies/scales`.

## Scripts

- `run.py`: stage A (A1-A5, Region) and stage B (weight decay on the best variant).
- `analyse.py`: PNLL, mark accuracy, type shares, interaction strength, G and g envelopes.
- `nodens.py`: Latent-rec with (D) and without (N) density channels, against Region (R).
- `nodens_fixedsweep.py`: the N envelope again with the fixed-length sweep of the current
  sampler (p = 0.050 at 300 sweeps, 0.125 at 600; `out/nodens/fixedsweep_log.txt`).

```bash
caffeinate -i uv run python studies/latent/run.py --stage A --jobs 4
caffeinate -i uv run python studies/latent/run.py --stage B --best A4 --jobs 4
caffeinate -i uv run python studies/latent/analyse.py --jobs 6
caffeinate -i uv run python studies/latent/nodens.py --jobs 4
caffeinate -i uv run python studies/latent/nodens_fixedsweep.py --jobs 6
```

These results were made with the smalti 0.1 defaults. The scripts now set those values
explicitly: `basis=RadialBasis.quadratic(120.0, 8)`, a hard core of 8.4 µm, and
`latent_kw` with `"recon_channels": None` (reconstruction weight 1). Rerunning them
reproduces the stored results. Stage B was run on A4, which the PNLL rule picked
(`out/log_A5.txt`). A5 was added afterwards, so there is no weight-decay run on A5.

**Stage B ran on A4, not on A5.** The weight-decay variants B1-B3 are A4 with weight decay;
A5, the variant that became `LATENT_DEFAULTS`, has no weight-decay run.

**`out/log_B_analyse.txt` ends in a traceback** (`pd.concat` of a dict, in `per_fit`). That
run (1 December, 21:21) wrote no table. All tables of this study, including the rows of
B1-B3, come from a later complete run of `analyse.py` (23:42), and the envelopes from the
runs logged in `out/log_analyse.txt` and `out/log_A5.txt`. No number used here or
elsewhere comes from the failed run.
