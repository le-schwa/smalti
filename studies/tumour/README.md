# Healthy against tumour with one microbe vocabulary

## Summary

- **Question.** Do the interactions differ between the healthy section G511 and the tumour
  section E514, fitted with the final model and one shared microbe vocabulary (poster
  section 5)?
- **Result.** 149 of 465 pairs differ (q < 0.05), microbe x microbe pairs most (62 of 105,
  mostly stronger attraction in E514; Lactobacillus with itself `I_rel` 0.56 against 0.14).
  Reference against E514: 9 of 595. One section per condition: a star means beyond the
  spread of refits.
- **Design decision.** Compared sections share one microbe vocabulary; hard core 7.6 µm in
  both (`"auto"` gives 7.6 µm in E514, G511 is set explicitly).

## Details

### Question

Do the interactions differ between a healthy section (G511, GSM9247063) and a tumour section
(E514, GSM9456848) when both sections are fitted with the final model? Both use the same
microbe vocabulary: 13 bacterial genera plus `andere` (`microbes.py`). This is section 5 of
the ml4spatialbio poster.

### Result

- E514 against G511, 5 seeds per section, `I_rel` over 1-2 contact diameters
  (`out/difference_common_g511_summary.csv`):
  - all pairs: 149 of 465 have q < 0.05;
  - microbe x microbe: 62 of 105, mean delta +0.18, only 6 % negative, so the microbes
    attract each other more in the tumour section;
  - cell x cell: 63 of 136;
  - cell x microbe: 24 of 224.
- Lactobacillus, `I_rel` E514 / G511 (`out/difference_common_g511.csv`): with itself 0.56 / 0.14
  (q = 0.003), with Faecalibaculum 0.27 / 0.06 (q = 0.003), with Clostridium 0.37 / 0.04
  (q = 0.016).
- E514 against the reference section GSM8516368, 3 seeds: only 9 of 595 pairs have
  q < 0.05 (`out/difference_common_summary.csv`).
- Caveats: there is one section per condition, so a star means larger than the spread
  between refits, not a biological effect. The microbes were thinned per genus with
  different keep probabilities in the two sections (`out/microbe_marks_g511_*.csv`).

### Design decision

Sections that are compared must share one microbe vocabulary. With each section's own top-12
genera, genera that dominate one section were dropped from the comparison (see
`studies/archive/README.md`, tumour_reference). `hard_core="auto"` cuts the 8.4 µm default
below the smallest distance of two cells: 7.6 µm in E514. G511 is set explicitly to 7.6 µm,
so the pair follows one rule (`"auto"` would give 8.3 µm there; `run_common.py`).

## Scripts

- `microbes.py`: the common vocabulary, the points, and stratified thinning (at most 3000
  points per genus).
- `run_common.py`: fits with `smalti.pp.expression_field` (150 µm tissue, 800 µm lumen) and
  the default model.
- `difference_common.py`: abundance, `compare.difference`, and the heatmap of deltas.
- `curves_g511.py`: the three Lactobacillus curves, E514 against G511.
- `sections_fig3a.py`: the reference section and E514 drawn in the style of Ntekas et al.,
  Fig. 3a.

```bash
caffeinate -i uv run python studies/tumour/microbes.py --sections GSM9247063 GSM9456848 --tag _g511
caffeinate -i uv run python studies/tumour/run_common.py --jobs 3 --sections GSM9247063 GSM9456848 --tag _g511 --seeds 5
caffeinate -i uv run python studies/tumour/difference_common.py --sections GSM9247063 GSM9456848 --tag _g511 --seeds 5
caffeinate -i uv run python studies/tumour/curves_g511.py
caffeinate -i uv run python studies/tumour/sections_fig3a.py
```

Without the flags, the scripts compare the reference section with E514 (3 seeds). The fits
used the poster's settings, which are now the defaults, so no old values are pinned. Some
inputs come from the sibling `st-analysis` project; for the data, see `data/README.md`. In
`out/`, `fits/`, `run_log.txt`, `fit_times.csv`, `difference_summary.csv`,
`difference_*E514_minus_ref*`, `covariates_GSM9456848.npz` and `genes_GSM9456848.txt` come
from the archived `studies/archive/tumour_reference/`.
