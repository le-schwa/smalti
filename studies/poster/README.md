# Figures of the ml4spatialbio poster

## Summary

- **Question.** What do the panels of the workshop poster show, and which fits do they come
  from?
- **Result.** One PNG and one PDF per panel, drawn from stored fits: sections 3, 4 and 6
  from `studies/genes` (`final_l800`), section 5 from `studies/tumour` (G511 and E514).
  Nothing is fitted here.
- **Design decision.** None of its own; the poster model is smalti's default model.

## Details

### Question

What do the panels of the workshop poster (DIN A1) show, and which fits do they come from?
`make_figures.py` only draws. It reads stored fits and tables and fits nothing.

### Result

One PNG (600 dpi) and one PDF per panel in `out/`:

| Section | Panels | Source |
|---|---|---|
| 3, trend | `s3_zones`, `s3_trends` | seed-0 fit of `studies/genes/run_final_l800.py`, reference GSM8516368 |
| 4, interactions | `s4_curves`, `s4_heatmap` | the same model, seeds 0-4 |
| 5, healthy against tumour | `s5_curves`, `s5_heatmap` | G511 and E514, 5 seeds each (`studies/tumour/run_common.py --tag _g511`) |
| 6, generative model | `s6_cells`, `s6_microbes`, `s6_G` | seed-0 reference fit, one birth-death simulation, and the G envelopes of `studies/genes/sim_compare_ref.py` |

- Section 4: 153 of 595 pairs are starred, i.e. reproducible over the 5 seeds. The count
  comes from `studies/genes/heatmap_ref_styled.py`, which uses the same fits and stars
  (`studies/genes/out/heatmap_ref_5seeds_log.txt`).
- Section 5: the three Lactobacillus pairs differ with q = 0.003-0.016
  (`studies/tumour/out/difference_common_g511.csv`).
- Section 6: the simulation is not rejected by the G envelope tests (39 simulations,
  Benjamini-Hochberg): cell x cell p = 0.18, cell x microbe 0.18, microbe x microbe 0.075
  (`studies/genes/out/g_envelopes_ref_tests.csv`).

### Design decision

None of its own. The poster shows the release model, whose settings are now smalti's
defaults (`studies/genes`). The tumour comparison follows the rules of `studies/tumour`.

## Scripts

- `make_figures.py`: all panels. Pass section numbers to draw only some of them
  (`3 4 5 6`).

```bash
caffeinate -i uv run python studies/genes/run_final_l800.py --jobs 3 --seeds 5
caffeinate -i uv run python studies/genes/sim_compare_ref.py
caffeinate -i uv run python studies/tumour/microbes.py --sections GSM9247063 GSM9456848 --tag _g511
caffeinate -i uv run python studies/tumour/run_common.py --jobs 3 --sections GSM9247063 GSM9456848 --tag _g511 --seeds 5
caffeinate -i uv run python studies/poster/make_figures.py
```

The fits were made with the poster's settings, now the defaults.
`tests/test_release_equivalence.py` checks that the default API gives the same reference
model. The cell sizes of the reference section are read from the sibling `st-analysis`
project (`results/baseline/GSM8516368/cells.parquet`). Data: `data/README.md`.
