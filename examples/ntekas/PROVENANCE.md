# Provenance: smalti and st-analysis

smalti was ported from the private analysis repository `st-analysis`
(`src/st_analysis/`), in which the fits of the workshop paper (Schwarzmeier & Müller,
2026) were made. The package docstrings describe smalti on its own; this file keeps the
mapping to the original code, so that results can be traced back. Paths are relative to
`st-analysis/src/st_analysis/` unless stated otherwise.

## Modules and classes

| smalti | st-analysis counterpart | Deviations |
|---|---|---|
| `model.interaction.EmbeddingInteraction` | `neural_gibbs.py`: `Interaction` (`matrices`); widths from `GibbsParams.embed_dim`, `GibbsParams.hidden_pair` | Same initialisation order as `Interaction.__init__` (checked by `test_embedding_initialisation_is_fixed`). Default `seed=2` equals the `seed + 2` with which `sivae.Sivae(..., seed=0)` seeds its interaction, so a fresh model has the initial weights of the paper fits. Parameters float32, as in st-analysis. |
| `model.ground_mark.GroundMarkIntensity` | `neural_cox.py`: `IntensityNet`, `MarkNet`; `sivae.py` | Same ground × mark structure with fixed offsets and zero-initialised trainable parts. smalti keeps a per-region base and a softmax over the types allowed at a location; st-analysis uses one global base and an unmasked softmax over all types. |
| `model.latent.Latent` | `sivae.py`: `Sivae` (`encode`, `latent`), `SplitMarkNet`, `SivaeParams.genus_private_dim`; ground and mark nets as `neural_cox.IntensityNet` / `MarkNet` with `features="z"` | Private dimensions generalised from one block (`genus_private_dim`) to a mapping `private_dims`; with one block the layout and seeds equal `SplitMarkNet` with `latent_seed == seed` (checked by `test_one_private_block_layout_and_seeds`). Parameters are created in float32 in the st-analysis RNG order and cast to float64. Mark cross-entropy under the masked softmax of the intensity instead of the unmasked softmax of the mark net. `smooth_lambda` runs only over (edge, type) pairs allowed at both nodes (st-analysis has no mask, its log λ is finite everywhere). Not ported: residual fields and the latent interaction. |
| `model.latent.Latent` loss terms | `sivae.py`: `sivae_loss` (terms always active) | Same four terms (recon, kl, smooth_z, smooth_lambda); mark CE optional as in st-analysis. |
| `model.latent._mlp` | `latent_joint.py`: `_mlp` | – |
| `model.latent.SineLayer` | `neural_cox.py`: `SineLayer` | – |
| `model.latent._head_net` | `neural_cox.py`: `build_trunk` with `features="z"` | – |
| `model.latent.grid_adjacency` | `neural_joint.py`: `grid_adjacency` | Edges only between support nodes; st-analysis builds them on its whole bounding-box window. |
| `model.latent.dirichlet_energy` | `neural_joint.py`: `dirichlet_energy` | Optional mask. |
| `model.latent.class_weights` | `sivae.py`: `class_weights` with `block` | – (the test helper `reference_class_weights` in `tests/test_latent.py` is a numpy copy of it). |
| `model.latent.mark_cross_entropy` | `sivae.py`: `(ce * w).mean()` in `sivae_loss` | Masked softmax, see `Latent`. |
| `model.likelihood.mass_calibration` | `sivae.py`: `sivae_loss` with `calib_by_block=True` | Mass floored at 1e-8 before the log, as in st-analysis. |
| `model.training.Ramp` | `sivae.py`: `SivaeParams.alpha_at` | – |
| `model.training.fit` (`select_from`, `weight_decay=0`) | training of the SI-VAE fits (`sivae.py`) | st-analysis selects only from the end of the ramp on (`select_from = ramp.ready`). |
| `model.simulate.birth_death` | `birth_death.py` | st-analysis stores the frozen field already saturated and saturates the live part on its own (`sat(S_live) + sat(S_frozen)`); smalti saturates the total by default, `saturate_frozen_separately=True` reproduces st-analysis. |
| `model.basis.RadialBasis.quadratic`, `min_width=None` | basis of the paper fits (`r_max=120`, `n=8`), width floor `r_max / (2K)` | – |
| `model.basis.neighbour_sums` (`exclude_zero`, float32) | neighbour sums of the st-analysis Gibbs fits | Drops coincident pairs as st-analysis does; values float32 as in st-analysis. |
| `model.quadrature.quadrature` | quadrature of the paper fits (`spacing_um=20`) | smalti has nodes on the support only; st-analysis covers the whole bounding box. |
| `pp.covariates.Covariates.standardise` | `sivae.py`: `encoder_input`, standardisation once on the concatenated channels | – |
| `pp.covariates.Covariates.at` | `neural_cox.py`: `Covariates.at` | Where st-analysis finds no node in the cell and returns 0, smalti returns the nearest node. |
| `pp.covariates` (whole module) | `sivae.py`: `encoder_input` with `encoder_input="expression"`, `use_depth=True` | – |
| `pp.covariates.expression_pcs` | `neural_cox.py`: `expression_fields` | Same scanpy steps. |
| `pp.covariates._kernel_smooth` | `neural_cox.py`: `_kernel_smooth` | – |
| `pp.covariates.log_density` | `latent_joint.py`: `blurred_counts` + `local_log_density` | Raster is the bounding box of the nodes extended to every point (st-analysis: its window, the bounding box of all points). st-analysis blurs every type and sums; smalti blurs the total (identical, the filter is linear). st-analysis names the microbe channel `"mic:logdens"`. Since the identifiability study the density channels are no longer a default: `covariates.py` writes `covariates_ref_nodens.npz` (9 channels, the default) and `covariates_ref_nb68.npz` (all 11, for the reproduction and the saved reference fits); `log_density` warns. |
| `pp.covariates.signed_distance` | `geometry.py`: depth `t` of `build_geometry` | No halo: st-analysis keeps `t` only within 60 µm of the observed body and fills the rest from the nearest kept cell. st-analysis computes the transform on its geometry raster, whose edge counts as "no pixel"; smalti uses the domain raster, which may be larger, so a compartment touching the edge of the geometry raster can have smaller distances inside. Nodes read by pixel lookup (truncation, as in st-analysis). Channel name `"depth_t"` as in st-analysis. |
| `pp.subsample.subsample` (`n`) | `neural_cox.py`: `microbe_points(n_max=...)` | – |
| `Smalti(latent_kw=...)` | `private_dims={"microbe": 16}`, `private_hidden=(32,)` of the st-analysis fits | Not a default in smalti. |

## Notebooks

| Statement in smalti | st-analysis notebook |
|---|---|
| Tanh in the mark net improved the test PNLL over a SIREN of matched capacity by 0.029 ± 0.013 (three seeds, second section) | `notebooks/80_siren_vs_tanh_matched_capacity.ipynb` |
| Tanh adopted as the default of the mark net (`Latent(mark_siren_w0=None)`) | `notebooks/86_interaction_ablation_study.ipynb` |
| SIREN with `w0 = 5` is the mark net of the earlier fits (`Smalti` default) | `notebooks/68_interaction_identifiability_gsm8516368.ipynb`, configuration `recommended-sat` (`mark_siren=True`) |
