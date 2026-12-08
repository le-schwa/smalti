# Release notes

## 0.2.0 (unreleased)

The first release. The model of the ml4spatialbio workshop poster ("final_l800")
is now smalti's default model, with a tanh instead of a SIREN mark net:
`Smalti(pattern, domain, support, covariates=expression_field(...), split=split)`
gives it, and `latent_kw={"mark_siren_w0": 5.0}` adds the SIREN mark net of the
poster.

### Added

- `smalti.model.BinBasis` (`RadialBasis.bins(r_max, n)`): disjoint indicator bins, so the
  neighbour sums are exact neighbour counts per bin and phi is a step function; and
  `smalti.model.FreeFormInteraction`, phi from one MLP of the distance (Fourier
  features) and the pair embedding, evaluated at the bin centres in the neighbour sum.
  Both are for the ablation of the radial basis; `birth_death` and `Smalti.save` do
  not support them.
- `smalti.pp.expression_field`: the encoder input of the latent field from
  cell-level gene expression. It applies these steps in order:
  1. gene filter;
  2. library size after the filter;
  3. genes expressed in at least 5 % of the cells;
  4. `log1p` of the normalised counts;
  5. type residuals;
  6. Gaussian kernel mean per region, without a cut-off;
  7. standardisation per region.

  An optional generic artefact filter is available as
  `smalti.pp.ARTEFACT_PATTERNS`. The Ntekas-specific gene lists are in
  `examples/ntekas/genes.py`.
- `Latent(recon_channels=...)`: the reconstruction weight `recon_channels / F`
  for `F` covariate channels.
- Documentation:
  - the pages {doc}`model` (the model with its formulas and code locations),
    {doc}`interpreting` and {doc}`migration`;
  - the tutorial {doc}`tutorials/host_microbe`;
  - runnable examples in the docstrings of the data objects and building blocks
    (`tests/test_docstring_examples.py`).
- `Smalti.load` fills in the 0.1 defaults for settings that old files do not store
  (`tests/test_load_old_fits.py`).

### Deprecated

- `smalti.pp.expression_pcs`: superseded by `smalti.pp.expression_field`; it warns
  and will be removed in 0.3.

### Changed defaults

| Setting | Old | New | Why |
|---|---|---|---|
| `Smalti(basis=...)` | `RadialBasis.quadratic(120, 8)` | `RadialBasis.quadratic(90, 8)` | The interactions are short-ranged; R = 90 µm separates them better from the trend (`studies/scales`, Part D). |
| `Smalti(intensity=...)` | `"region"` | `"auto"`: `"latent"` with `covariates`, else `"region"` | Covariates are only used by the latent field, so passing them means the latent model. |
| `Smalti(hard_core=...)` | None | `"auto"`: 8.4 µm for block `"cell"`, cut below the smallest distance of two cells (rounded down to 0.1 µm, with a warning); none for other blocks | Segmented cells cannot overlap; 8.4 µm lies just below the closest cells of the reference section (8.48 µm), and the cut keeps sections with closer cells valid (E514: 7.6 µm). |
| `LATENT_DEFAULTS["mark_siren_w0"]`, the mark net of `Smalti` | 5.0 (SIREN) | None (tanh) | Tanh improved the test PNLL over a SIREN of matched capacity by 0.029 ± 0.013 (three seeds and a second section); all MLPs of smalti are now tanh by default. The poster and the workshop paper used the SIREN. |
| `latent_kw["private_dims"]` in `Smalti` | none | `{"microbe": 16}` if the pattern has a block `"microbe"` | Gives the microbe marks a part of the field of their own, apart from the host cells; the setting of every latent fit since st-analysis nb68 and of the poster. |
| `Latent(recon_channels=...)`, the reconstruction weight | weight 1 | `9 / F` (`recon_channels=9`); an explicit `weights["recon"]` wins | The reconstruction term sums over the channels; `9 / F` keeps its size, chosen on 9 channels, for the 114 gene channels. |
| `Smalti.envelope(n_sim=...)` | 199 | 39 | Affordable on a whole section (the poster used 39). For a correction over many pairs pass more; `envelope` warns and names the number. |

Unchanged:

- the split, a random thinning 0.5 / 0.2 / 0.3. A fixed split such as the
  `part_ref` of the Ntekas export belongs to the dataset and is passed as
  `split=`;
- `trend_scale_um=None`, the mark cross-entropy of `LATENT_DEFAULTS` (weight 5, not
  class-balanced) and the fit schedule.

`LATENT_NB68` stays as the legacy setting of the workshop paper. It now also
sets `recon_channels=None`, which gives weight 1.

### Compatibility

See {doc}`migration` for building a model with the old defaults.

- `Smalti.load` loads files saved before 0.2.0 unchanged. Where a file stores
  neither `private_dims` nor a reconstruction weight, the old defaults (none,
  and 1) apply. `tests/test_load_old_fits.py` checks this.
- Code that relied on the old defaults changes its model and must pass the old
  values explicitly:
  - `basis=RadialBasis.quadratic(120.0, 8)`;
  - `hard_core=None`;
  - `latent_kw={"private_dims": {}, "recon_channels": None}`;
  - `intensity="region"` when covariates are passed for another purpose.

### Known limitations

- The cell-level counts, the cell sizes and the point and domain exports of
  the Ntekas sections come from the st-analysis repository. The exports were
  made from an uncommitted state of commit `e1a3797`. See `data/README.md`.

## 0.1.0

First development version, not released.
