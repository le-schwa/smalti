# Cleanup plan for smalti v0.2.0 (Phase A)

Internal working document, not part of the Read the Docs navigation. Goal: the
model version of the ml4spatialbio poster ("final_l800") becomes the first
official release, smalti v0.2.0, with unchanged numerical results.

State inspected: commit `59ab2bf` on `main`. **Note:** the tag
`ml4spatialbio-poster` does not exist, neither locally nor on `origin`
(`git tag -l` and `git ls-remote --tags origin` are empty). Suggested:
`git tag ml4spatialbio-poster 59ab2bf` before Phase B.

---

## 1. The final model, derived from the code

Sources: `studies/genes/build_final_l800.py` (gene input), which imports
`studies/genes/build.py`, `build_v2.py` and `build_v3.py`;
`studies/genes/run_final_l800.py` (fit); `studies/tumour/run.py` and
`run_common.py` (the same model on E514 and G511);
`studies/genes/sim_compare_ref.py` (simulation and G envelopes);
`studies/tumour/difference_common.py` (I_rel settings). The saved fit
`studies/genes/out/fits_final_l800/Genes_final_l800_seed0.pt` was read back to
confirm the settings.

### 1.1 Gene input (encoder covariates)

Data: cell-level host counts `GSM8516368_cell_host.h5ad`, read from
`../st-analysis/data/processed/`, which is **outside this repository** (see
section 5, item 1). Only the fit cells of the reference split are used.

1. **Matching cells.** The fit cells (block `cell` of `split.fit`) are matched
   one to one to rows of the AnnData by exact coordinates
   (`obsm["spatial"]` against `fit.xy`), in `build.fit_cells`.
   `tumour/run.build_input` does the same with a slightly different check.
   Types come from the point pattern's vocab, not from `adata.obs`.
2. **Gene filter.** The order matters, because `total` is computed after step
   a and before step b.
   1. Remove the following genes:
      - artefact patterns from `build.ARTEFACT_PATTERNS`:
        - `^MT-` (mitochondrial)
        - `^RN\d+S` (rRNA)
        - `^SNOR[AD]` (snoRNA)
        - `^GM\d+$` (pseudogene GM)
        - `-PS\d*$` (pseudogene -PS)
      - further patterns from `build_v2.EXTRA_ARTEFACTS`:
        - `^N-R5S` (rRNA 5S)
        - `^VAULTRC` (vault RNA)
        - `^MIR\d` (miRNA)
      - dataset-specific lists:
        - 9 lumen-capture genes (`build.LUMEN_CAPTURE`): CMSS1, LARS2, CDK8,
          HID1, CFAP77, CAMK1D, GPHN, IL31RA, PEAK1;
        - 10 long genes (`build_v2.LONG_GENES`): SGCD, BLNK, TTLL7, SETBP1,
          CTNNA3, NEU2, TET1, HIRIP3, UMPS, APOH.
   2. `total_i` = sum of the counts of cell `i` over the remaining genes.
   3. Keep the genes with count > 0 in at least 5 % of the fit cells
      (`build_v2.MIN_SHARE = 0.05`). On the reference section this leaves
      114 genes, in AnnData order.
3. **Expression.** `x_ig = log1p(1e4 * count_ig / total_i)`, in float64.
4. **Type residuals.** `r_ig = x_ig - mean over the fit cells of type c_i of
   x_g` (pandas `groupby(types).transform("mean")`).
5. **Kernel mean.** At every node `u`,
   `X_g(u) = sum_i K(u - x_i) r_ig / sum_i K(u - x_i)`:
   - Gaussian kernel with `K(0) = 1`, **no cut-off**, over **all** fit cells;
   - chunks of 1500 nodes (`build_v3.kernel_mean`);
   - sd 150 µm at tissue nodes and 800 µm at lumen nodes;
   - region from `domain.label_at(quad.xy)`, names `tissue` and `lumen`;
   - zero kernel weight raises an error.
6. **Standardisation.** Every gene separately per region: tissue nodes with
   tissue statistics, lumen nodes with lumen statistics (`build_v3.std`:
   population sd, floor 1e-8).
7. **Output.**
   - `Covariates(values (N, 114), names "g:<gene>", quad)`. No further
     channels: no `is_lumen`, no `tissue_weight`, no density channels.
   - Reference file: `studies/genes/out/covariates_genes_final_l800.npz`. Its
     `xy` is taken from `examples/ntekas/out/covariates_ref_nodens.npz` and
     must equal `quad.xy`.
   - Nodes: 53,151 (`terms.0.x` in the saved fit).

### 1.2 Smalti configuration

The `Smalti(...)` call in `run_final_l800.build` (reference) and in
`tumour/run_common.build` (E514/G511):

| Setting | Final model | Source |
|---|---|---|
| data | `examples/ntekas/evaluate.load_data()` | `data/ntekas/GSM8516368_points_ref.parquet`, `_domain.npz` |
| support | `{"cell": "tissue", "microbe": ["tissue", "lumen"]}` | `evaluate.SUPPORT` |
| split | fixed `part_ref` column of the export, fracs fit 0.5 / val 0.2 / test 0.3, `seed=None` | `load_data` |
| intensity | `"latent"` | |
| covariates | gene input of 1.1 (114 channels) | `GeneCovariates` |
| basis | `RadialBasis.quadratic(90, 8)`, centres `90 * ((k-1)/7)^2` | `R_MAX = 90` |
| interaction | `"embedding"` (embed_dim 8, pair net (32,), seed `seed + 2`) | default |
| saturation | `Saturation(3.0, "soft")` | default |
| hard core | `{"cell": 8.4}` reference; `{"cell": 7.6}` E514 and G511; penalty 30; microbes none | `HARD_CORE` |
| spacing | 20 µm | default |
| `latent_kw` | `{"private_dims": {"microbe": 16}, "private_hidden": (32,), "weights": {"recon": 9 / F}}`, F = 114, so 0.0789 | `latent_kw()` |
| latent defaults | `LATENT_DEFAULTS = {"mark_siren_w0": 5.0, "mark_ce_weight": 5.0, "class_balanced": False}` | `_smalti.py` |
| `Latent` defaults used | latent_dim 16, hidden (64, 64), ground (64, 64), mark (64, 64) SIREN, mc_samples 16, weights kl 0.1, smooth_z 1, smooth_lambda 10 | `latent.py` |
| `calib_weight` | 1.0 (latent default) | default |
| `trend_scale_um` | `None` (no trend smoothing) | explicit, equals the default |
| penalties | ridge, group, smooth, ridge_curve, group_curve all 0 | default |
| `mask_hard_core` | False | default |
| seeds | 0, 1, 2 (reference: 0 to 4 exist and the poster uses 5); G511/E514: 0 to 4 (`--tag _g511 --seeds 5`) | |
| fit | `sm.fit()`: 500 epochs, Adam lr 0.01, early stopping on val PNLL, PNLL ramp `Ramp(150, 150, 1.0)`, selection from epoch 300 | `Smalti.fit` defaults |
| threads | `SMALTI_THREADS = cores // 3`, 3 processes | |

Saved shapes confirm these settings:

- encoder trunk 114 → 64 → 64 → 64, then heads to 16;
- private microbe trunk 114 → 32 → 32, then heads to 16;
- decoder 16 → 64 → 64 → 114;
- ground net 16 → 64 → 64 → 1;
- shared mark net 16 → 64 → 64 → 21 (SIREN);
- private microbe mark net 32 → 64 → 64 → 13.

### 1.3 Evaluation settings (poster)

- **Simulation.** `sm.simulate(rng=default_rng(0))` uses `birth_death` with
  600 sweeps, burn-in 400 and the numba engine, all defaults.
- **G envelopes.** `sm.envelope("G", PAIRS, n_sim=39, seed=0)` with the global
  rank envelope test. The default `n_sim` is 199. The poster reports
  Benjamini–Hochberg (BH) over the 6 tests.
- **I_rel.** `compare.interaction_strength(fits, window=(1, 2), sizes=...)`:
  - sizes are the median radius of gyration per cell type, from
    `../st-analysis/results/baseline/<section>/cells.parquet` (outside this
    repository), and 2 µm for microbes;
  - types with fewer than 50 fit points are left out (`MIN_FIT = 50`);
  - stars come from BH over the pairs.

### 1.4 Differences from the current package defaults

| Setting | Package default | Final model |
|---|---|---|
| `intensity` | `"region"` | `"latent"` |
| `basis` | `RadialBasis.quadratic(120, 8)` | `RadialBasis.quadratic(90, 8)` |
| `hard_core` | None | `{"cell": 8.4}` (section-specific) |
| `latent_kw["private_dims"]` | None | `{"microbe": 16}` |
| `latent_kw["weights"]["recon"]` | 1.0 | `9 / F` |
| `split` | `thin(pattern, 0.5/0.2/0.3, seed)` | fixed exported split (`part_ref`) |
| `envelope(n_sim=...)` | 199 | 39 |

Everything else is at the default:

- `private_hidden=(32,)`;
- `trend_scale_um=None`;
- the embedding interaction and saturation;
- spacing 20 µm;
- the fit schedule;
- the sampler settings.

---

## 2. Inventory of `src/smalti`

Notation: public means exported in an `__all__`, private means underscore
names or not exported. "Final" means used by the final workflow (fit, curves,
I_rel, simulation, envelopes, trend maps).

| Module | Purpose | Visibility | Final | Notes |
|---|---|---|---|---|
| `__init__.py` | lazy top level; `set_threads`, `available_cores`, `threads_per_process` | public | yes | exports `LATENT_NB68` (legacy) |
| `_smalti.py` | `Smalti` wrapper: build, fit, save/load, simulate, envelope, `sm.pl` | public (`Smalti`) | yes | `LATENT_NB68` still needed to load files saved before `latent_defaults` existed |
| `_support.py`, `_xy.py` | support resolution, grouping by location | private | yes | |
| `compare.py` | `curves`, `compare_curves`, `interaction_strength`, `difference`, `difference_summary`, `shared_scale` | public | yes | |
| `data/domain.py`, `data/pattern.py` | `Domain`, `PointPattern` | public | yes | |
| `evaluate/envelopes.py` | `simulate_many`, `rank_envelope_test`, `envelope` | public | yes | |
| `evaluate/stats.py` | G, K, L, g, `default_r`, `overlap_area` | public | G only | `stoyan_bandwidth` is public in the module but not in `evaluate.__all__` |
| `evaluate/marks.py` | mark and block accuracy | public | no | kept as a feature |
| `io/_anndata.py`, `io/_spatialdata.py` | scverse readers | public | no (Ntekas uses its own parquet export) | needed for the tutorial |
| `model/basis.py` | `RadialBasis`, `NeighbourSums` | public | yes | |
| `model/ground_mark.py` | `GroundMarkIntensity`, `Term`, `Const`, `Region`, `GibbsModel` | public | yes (`Region` for the Region model) | |
| `model/hardcore.py` | `HardCore`, `hard_core_mask` | public | `HardCore` yes, mask no | |
| `model/intensity.py` | `Intensity`, `HomogeneousIntensity` | public | base class yes | `HomogeneousIntensity` in tests, examples, docs |
| `model/interaction.py` | `BasisInteraction`, `Embedding…`, `Linear…`, `Pinned…` | public | `Embedding` | `Linear` and `Pinned` are features (pin is used in examples and tests) |
| `model/latent.py` | `Latent` and building blocks | public | yes | `class_balanced` and `mark_ce_weight` options: the defaults changed, the options stay |
| `model/likelihood.py` | design, PNLL, loss terms, mass calibration | public | yes | |
| `model/quadrature.py` | `Quadrature`, `quadrature` | public | yes | |
| `model/saturation.py` | `Saturation`, `saturate` | public | yes | |
| `model/simulate.py` | `birth_death` with `engine="numba"` or `"python"` | public | numba yes | the Python engine is used only by `tests/test_simulate_engines.py` and `benchmarks/sampler.py` |
| `model/_simulate_numba.py` | compiled sweep | private | yes | |
| `model/smoothing.py` | `TrendSmoother` (`trend_scale_um`) | public via `trend_scale_um` | no (`None`) | used in `studies/scales`, `studies/depth`, `benchmarks`; `_convolve_direct` is referenced nowhere, not even in tests (dead reference implementation) |
| `model/training.py` | `fit`, `Ramp`, parameter groups | public | yes | |
| `pl/*` | plots | public | yes | |
| `pp/covariates.py` | `Covariates`, `log_density`, `signed_distance`, `expression_pcs` | public | `Covariates` only | `expression_pcs` (scanpy HVG + PCA) is superseded by the gene input; `log_density` and `signed_distance` are kept as features |
| `pp/check.py`, `pp/split.py`, `pp/subsample.py` | alignment check, splits, subsampling | public | check and split yes | |
| `tl.py` | `fields`, `latent_umap`, `latent_clusters`, `cluster_agreement` | public | yes | |

Findings:

- `ruff check` (src, tests, examples, studies) passes, and `ruff format
  --check` (src, tests) passes.
- An AST scan of `src` finds one unreferenced private function,
  `TrendSmoother._convolve_direct`.

Obsolete or optional options that are public:

| Option | Proposal (Phase C) |
|---|---|
| `pp.expression_pcs` | `DeprecationWarning`, pointing to the new gene-input function; remove in 0.3 |
| `LATENT_NB68` (top-level export) | keep as documented legacy (needed by `Smalti.load` for old files); see 4b |
| `engine="python"` | see 4c |
| `trend_scale_um` / `TrendSmoother` | keep: tested and documented; the scales study showed it is not needed for the final model, but it is a valid option. Optionally add a docs note that the final model does not use it. |
| `class_balanced`, `mark_ce_weight`, `calib_weight`, `weight_decay_latent`, `ridge`, `group`, `smooth`, `ridge_curve`, `group_curve`, `mask_hard_core`, `saturate_frozen_separately`, `stop_if_n_exceeds`, `proposals_per_sweep` | keep: features with tests, not deprecated |
| `_convolve_direct` | either use it in `tests/test_smoothing.py` (FFT against direct) or remove it; it is private, so it needs your approval |

---

## 3. Inventory of `studies/` and `examples/`

### 3.1 Chain behind the poster figures

`studies/poster/make_figures.py` imports:

- **`studies/genes/run_final_l800.py`**: `load`, seeds 0 to 4, used for
  sections 3, 4 and 6. It depends on:
  - `examples/ntekas/evaluate.py` (`load_data`, `SUPPORT`);
  - `studies/genes/out/covariates_genes_final_l800.npz`, written by
    `build_final_l800.py`. That script depends on `build.py`, `build_v2.py`
    and `build_v3.py`, and reads `../st-analysis/.../GSM8516368_cell_host.h5ad`.
- **`studies/tumour/run_common.py`**: fits G511/E514 with the tag `_g511`,
  used for section 5. It depends on:
  - `studies/tumour/run.py` (`build_input`, constants), which depends on
    `build.py`, `build_v2.py` and `build_v3.py`;
  - `studies/tumour/microbes.py` (points with one microbe vocabulary).
- **`studies/tumour/difference_common.py`**: `sizes`, `MIN_FIT`,
  `style_blocks`. It reads `../st-analysis/results/baseline`.
- **`studies/tumour/sections_fig3a.py`**: palettes.
- **`studies/genes/out/g_envelopes_ref_*.csv`**, written by
  `studies/genes/sim_compare_ref.py`.

So these files are part of the reproduction and must not move away from the
code that imports them unless the imports are updated:

- `genes/build.py`, `build_v2.py`, `build_v3.py`, `build_final_l800.py`,
  `run_final_l800.py`, `sim_compare_ref.py`;
- `tumour/run.py`, `run_common.py`, `microbes.py`, `difference_common.py`,
  `sections_fig3a.py`.

After Phase B the gene input comes from the package, and `build*.py` drop out
of this chain.

### 3.2 Intermediate stages and other studies

| Folder | Content | Status |
|---|---|---|
| `studies/genes` (35 files) | versions v1 to v4, v2fit, final with 300 µm lumen kernel, final_l800; checks, analyses, plot variants (`plots_ref_*`, `curves_ref_*`, `heatmap_ref_styled`, `sim_final`, `sim_split_ref`) | final_l800 chain is the release state; v1 to v4, v2fit and final (300) are superseded |
| `studies/tumour` | `run.py` (E514 against the reference, own vocabulary), `difference.py` (its comparison), the `*_common` scripts, `curves_g511.py` | `run.py` and `difference.py` are superseded by the common-vocabulary version, but `run.py` is still imported |
| `studies/latent` (tracked) | choice of `LATENT_DEFAULTS` (variant A5), density channels | justifies a default; cited in `_smalti.py` |
| `studies/regularisation` (tracked) | which penalty recovers curves (penalties stay 0) | justifies defaults |
| `studies/identifiability` (tracked) | trend against interaction identifiability | supporting result |
| `studies/scales` | scale separation, `trend_scale_um`, region mask; Part D defines R = 90 and `trend_scale_um=None` | justifies the final settings |
| `studies/depth` | does the latent field order by lumen depth | supporting result |
| `studies/geometry` | latent field from geometry only (`G_geo`) | comparison model in `genes/analyse*.py` |
| `examples/ntekas` | early fits (linear, hard core, saturation, Region, Latent with nb68 channels), verifications against st-analysis, plots, scverse reader | historical; `evaluate.py` (`load_data`, `SUPPORT`) is used by the final chain |
| `examples/synthetic` | recovery without private data | used by the `recovery` tutorial and tests |

Output folders (gitignored, not touched): `genes/out` 4.7 GB, `tumour/out`
2.1 GB, `scales/out` 1.8 GB, `latent/out` 1.5 GB, and others under 150 MB. The
internal disk has 6.1 GB free.

---

## 4. Decisions for approval

### 4a. API for the gene input

Proposal: one public function in `smalti.pp`, with the arithmetic in a
private array-level core that is tested separately.

```python
smalti.pp.expression_field(
    adata,                      # AnnData, cells x genes, raw counts in X (sparse)
    quad: Quadrature,
    domain: Domain,
    cells: PointPattern,        # the fit part (split.fit); its block `block` is matched to adata rows
    *,
    region_sd: Mapping[str, float],          # {"tissue": 150.0, "lumen": 800.0}
    block: str = "cell",
    spatial_key: str = "spatial",            # coordinates to match adata rows to the cells
    exclude_genes: Iterable[str] = (),
    exclude_patterns: Iterable[str] = (),    # regular expressions on var_names
    min_frac: float = 0.05,
    target_sum: float = 1e4,
) -> Covariates
```

- Types come from `cells` (the marks), so no `type_key` is needed. The
  alternative is a `type_key` in `adata.obs`.
- Every node must lie in one of the regions of `region_sd`; otherwise the
  function raises an error, as `tumour/run.py` does.
- Gene names: `g:<gene>`. A summary (removed genes per reason, minimum kernel
  weights) goes to a separate return value or `Covariates.meta`. My
  preference: a `return_info=True` flag, so the signature stays lean.
- Use in `Smalti`:
  `covariates=functools.partial(expression_field, adata, domain=..., cells=..., region_sd=...)`
  needs the call order `(quad, split)`. Better is a small picklable callable
  class `ExpressionField(adata_path or adata, ...)` with
  `__call__(quad, split)`, which uses `split.fit` itself. This matters for
  process pools; the studies use a picklable class for that reason.
  **Decision:** function only, or function plus callable class?
- Ntekas-specific lists go to `examples/ntekas/genes.py`:
  - `LUMEN_CAPTURE` (9 genes) and `LONG_GENES` (10 genes);
  - the artefact regular expressions (mouse naming: `MT-`, `GM\d+`, ...).

  **Decision:** should a generic constant
  `smalti.pp.ARTEFACT_PATTERNS` (mitochondrial, rRNA, snoRNA, miRNA, vault,
  pseudogenes) go into the package as an opt-in? My recommendation: no;
  everything goes to `examples/ntekas` and the package filters nothing by
  default.
- Test: `np.allclose` against `covariates_genes_final_l800.npz` and the same
  gene list. The test is skipped if the private data are missing, so it does
  not run in CI. A small synthetic test (a few cells, two regions) is checked
  against a hand-computed result.
- Open point: `anndata` is an optional dependency (extra `anndata`). The
  function imports it lazily.

### 4b. How the final model is called

| Option | Pros | Cons |
|---|---|---|
| **New defaults** (R = 90, `private_dims={"microbe": 16}`, recon `9/F`) | shortest call | breaks the standing rule "do not change package defaults"; changes every existing fit and test that relies on R = 120; `private_dims={"microbe": ...}` is data-specific (block name) |
| **Named preset** | defaults stay; the poster model is versioned and citable; reproducible after future changes; old fits stay loadable | one more concept; hard core and support still per dataset |

Recommendation: a preset as a frozen dataclass in a new module
`smalti.presets`:

```python
@dataclass(frozen=True)
class Preset:
    r_max: float; n_basis: int; private_dims: Mapping[str, int]; private_hidden: tuple[int, ...]
    recon_channels: float; trend_scale_um: float | None
    def smalti_kwargs(self, n_channels: int) -> dict: ...   # basis, intensity, latent_kw, trend_scale_um

HOST_MICROBE_2026 = Preset(r_max=90.0, n_basis=8, private_dims={"microbe": 16},
                           private_hidden=(32,), recon_channels=9, trend_scale_um=None)
```

The call would be:

```python
Smalti(pp, domain, support, covariates=cov, hard_core={"cell": 8.4}, split=split,
       seed=s, **HOST_MICROBE_2026.smalti_kwargs(cov.n_channels))
```

As convenience, `Smalti(..., preset=HOST_MICROBE_2026)` could compute the
channel count from the covariates itself.

**Decision:** `**kwargs` only, or also a `preset=` parameter? `preset=` is
nicer, but it adds a branch in the constructor and an entry in `save`/`load`.
I would store it in `settings["preset"]` for information only and keep the
resolved values as now.

Recon weight `9 / F` stays exactly as before: float `9 / 114`, not a mean, to
keep the numbers bit-identical.

`LATENT_NB68`: keep as legacy, without a warning. It is a constant and
`Smalti.load` needs it. In the docs, list it under "Legacy" and remove it
from the README and quick start. Alternative: a `DeprecationWarning` on access
through `smalti.LATENT_NB68` via `__getattr__` (simple, because it is lazy);
the four uses in `examples/ntekas` would then warn.

Name: `HOST_MICROBE_2026` as proposed, or `ML4SPATIALBIO_2026`, which names
where it comes from. My recommendation: `HOST_MICROBE_2026`, with a docstring
reference to the workshop paper. A later change gets a new name.

### 4c. Python sampler engine

Recommendation: keep it as the reference implementation, with no deprecation.

- `tests/test_simulate_engines.py` compares both engines with the same seed.
  This is the only check of the numba code against readable Python.
- `benchmarks/sampler.py` uses it.
- Docs: `engine="python"` is described as "reference implementation, slow,
  for tests and debugging".

### 4d. Structure of `studies/`

Proposal: move, do not delete; the `out/` folders move with their scripts.
Moving on the same volume is a rename and needs no extra space.

```
studies/
  README.md                 # map: what reproduces what
  poster/                   # make_figures.py (unchanged location)
  genes/                    # only the final chain: build_final_l800.py (then a thin wrapper
                            #   over the package), run_final_l800.py, sim_compare_ref.py,
                            #   checks_final.py, analyse_final.py, plots_ref_*, curves_ref_*
  tumour/                   # microbes.py, run_common.py, difference_common.py,
                            #   sections_fig3a.py, curves_g511.py
  latent/ regularisation/ identifiability/ scales/   # evidence for defaults, stay
  archive/
    README.md               # one paragraph per study: question, result, superseded by
    genes_versions/         # build/run/checks/analyse v1–v4, v2fit, final (300 µm)
    tumour_reference/       # run.py, difference.py (E514 against the reference, own vocabulary)
    depth/  geometry/       # supporting studies not needed for the release
```

Open points:

- `tumour/run.py` is imported by `run_common.py` (`build_input`, `DATA`,
  `FRACS`, ...). After Phase B, `run_common.py` uses the package function and
  owns its constants; only then can `run.py` move.
- `genes/out` (4.7 GB) holds the outputs of all versions. Splitting it is
  optional; my recommendation is to leave `out/` as it is and adjust the paths
  of archived scripts to `../../genes/out`, or to leave them as they are
  (archived scripts need not run).
- `geometry` is the comparison model `G_geo` in `analyse_final.py`.
  **Decision:** archive it, or keep it next to `latent`/`scales`?
- `examples/ntekas`: stays; a `README` marks which scripts are historical
  (nb68 era). `evaluate.load_data` and `SUPPORT` move into a small
  `examples/ntekas/data.py` that the final chain imports.

### 4e. Acronym

The two variants are:

- "Spatial Marked point processes with **Analysis**, Latent Trends and
  Interactions": `pyproject.toml` and the printed poster;
- "... **Associations** ...": `README.md` and `docs/index.md`.

Recommendation: **Analysis**. The poster is printed and cannot be changed, and
"Associations" overlaps in meaning with "Interactions". README and docs
change.

### 4f. Author e-mail

`pyproject.toml` has a private address. Recommendation: the institutional
address, the same one in `CITATION.cff`. **Please send it to me**; I will not
look it up.

---

## 5. Other findings (no decision needed, for the record)

1. **Data outside the repository.** The final model needs three things from
   `../st-analysis`:
   - `data/processed/<GSM>_cell_host.h5ad` (cell-level counts);
   - `results/baseline/<section>/cells.parquet` (cell sizes for I_rel);
   - the `points_ref` and `domain` export.

   The tutorial (Phase D) and the equivalence tests can therefore only run
   locally. `data/README.md` describes this partly, but is out of date:
   - E514 and G511 (GSM9247063, series GSE308507) are listed as "not used by
     smalti";
   - G511 is used by the poster.
2. **Docstring errors.**
   - `build_final_l800.py`: the copied description says "300 µm at the lumen
     nodes" and names the `_final` output files.
   - `run_final_l800.py`: says the input has "114 gene channels of
     `build_final.py` (114 genes, `tissue_weight`, `is_lumen`)". It is 114
     gene channels of `build_final_l800.py`, without `tissue_weight` or
     `is_lumen`.
   - Fixed in Phase B5.
3. **Sphinx and `docs/dev/`.** This file is not in a toctree. With `-W` in
   Phase D it would raise "document isn't included in any toctree". Phase D
   adds `"dev/**"` to `exclude_patterns` in `docs/conf.py`.
4. **`uv 2.lock`** (untracked, differs from `uv.lock`): an iCloud conflict
   copy. Only reported, not deleted.
5. **Equivalence in Phase B3.** The new path must give the same `Covariates`
   (allclose) and the same `Smalti` settings. With the same seed, the same
   parameters after a few epochs follow if the covariates are bit-identical.
   With only allclose, the parameters are also only allclose; the test then
   compares with a tolerance.
6. **Seeds.** The poster heatmap uses 5 reference fits (seeds 0 to 4); the
   `run_final_l800.py` default is 3 (`--seeds 5` was used). This is the same in
   the docs.
