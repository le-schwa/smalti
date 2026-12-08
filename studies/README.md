# Studies

Research studies behind smalti's defaults and the ml4spatialbio workshop poster. Each folder
has a README with the question, the result with its source files, the design decision, and
the commands to run the scripts. Outputs go to `<study>/out/` and are not tracked. The data
(Ntekas et al.; reference section GSM8516368, healthy G511, tumour E514) are not shipped
with smalti. `data/README.md` describes where to get them and how they were preprocessed.

## Map

| Study | Question | Result | Design decision |
|---|---|---|---|
| `latent` | Which mark cross-entropy and weight decay suit the latent field? | Weight 5 without class balancing (A5): val PNLL 10.388 against 10.491, and type shares match | `LATENT_DEFAULTS` = A5; no weight decay; density channels dropped |
| `regularisation` | Which penalty recovers known curves? | Penalties chosen on val shrink the signals and do not beat early stopping | All penalties stay 0; early stopping on val |
| `identifiability` | Can trend and interaction be told apart? | Latent fits on the fit points' own densities call every null pair at short range and invent zonation | No density channels; encoder input must not come from the points themselves |
| `scales` | Which R, and does smoothing the trend help? | R = 90 µm is as good as 120 µm; every trend smoothing worsens the fit and the simulations | `RadialBasis.quadratic(90, 8)`; `trend_scale_um=None` |
| `depth` | Is the depth order of the field only an echo of a depth input? | Without depth input, R^2 of depth falls from 0.97 to 0.29; interactions agree (Spearman 0.94) | No depth in the encoder |
| `geometry` | How good is a field from geometry alone? | Val PNLL comparable to the expression fields; interactions agree (0.87 with `N_nodepth`) | No geometry in the encoder; `G_geo` stays a reference |
| `genes` | Can the encoder read gene expression directly? | Type-corrected genes only give the best latent val PNLL (10.393 at a 300 µm lumen kernel); the release model uses 800 µm | `smalti.pp.expression_field` (114 genes, 150 / 800 µm, per-region standardisation), reconstruction weight `9 / F` |
| `tumour` | Do interactions differ between healthy G511 and tumour E514? | 149 of 465 pairs differ (q < 0.05), microbe x microbe mostly stronger in E514 | One microbe vocabulary for compared sections; `hard_core="auto"` (7.6 µm in E514) |
| `poster` | The poster panels | Drawn from the stored fits | None of its own |
| `archive` | Superseded gene versions and the own-vocabulary tumour comparison | See `archive/README.md` | Not expected to run |

Studies made before v0.2.0 (`latent`, `regularisation`, `identifiability`, `scales`, `depth`,
`geometry`) set the defaults of their time explicitly, so rerunning them reproduces the
stored results.

## Poster

| Poster section | Fits | Figures |
|---|---|---|
| 3 (trend), 4 (interactions), 6 (generative model) | `studies/genes/run_final_l800.py --seeds 5`, then `studies/genes/sim_compare_ref.py` for the simulation and G envelopes | `studies/poster/make_figures.py` |
| 5 (healthy against tumour) | `studies/tumour/microbes.py` and `studies/tumour/run_common.py`, both with `--tag _g511` (sections GSM9247063 and GSM9456848) | `studies/poster/make_figures.py` |

```bash
caffeinate -i uv run python studies/genes/run_final_l800.py --jobs 3 --seeds 5
caffeinate -i uv run python studies/genes/sim_compare_ref.py
caffeinate -i uv run python studies/tumour/microbes.py --sections GSM9247063 GSM9456848 --tag _g511
caffeinate -i uv run python studies/tumour/run_common.py --jobs 3 --sections GSM9247063 GSM9456848 --tag _g511 --seeds 5
caffeinate -i uv run python studies/poster/make_figures.py
```
