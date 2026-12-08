# Changed defaults and migration

smalti 0.2.0 made the model of the ml4spatialbio workshop poster the default, with a tanh
instead of a SIREN mark net. The table
in the {doc}`changelog` lists every changed default with its reason. This page shows how to
get the old behaviour back and what happens to models saved with smalti 0.1.

## Old and new defaults

| Setting | smalti 0.1 | smalti 0.2 |
|---|---|---|
| `Smalti(basis=...)` | `RadialBasis.quadratic(120.0, 8)` (R = 120 µm) | `RadialBasis.quadratic(90.0, 8)` (R = 90 µm) |
| `Smalti(intensity=...)` | `"region"` | `"auto"`: `"latent"` with `covariates`, else `"region"` |
| `Smalti(hard_core=...)` | None | `"auto"`: 8.4 µm for block `"cell"`, below the closest two cells |
| `latent_kw["mark_siren_w0"]` | 5.0 (SIREN) | None (tanh) |
| `latent_kw["private_dims"]` | none | `{"microbe": 16}` if the pattern has a block `"microbe"` |
| `Latent(recon_channels=...)` | reconstruction weight 1 | weight `9 / F` |
| `Smalti.envelope(n_sim=...)` | 199 | 39 |

## A model with the old defaults

Pass the old values explicitly:

```python
from smalti import Smalti
from smalti.model import RadialBasis

sm = Smalti(
    pattern, domain, support,
    covariates=cov,
    intensity="latent",                         # or "region" (also with covariates)
    basis=RadialBasis.quadratic(120.0, 8),      # R = 120 µm
    hard_core=None,                             # or e.g. {"cell": 8.4}
    latent_kw={"mark_siren_w0": 5.0,            # SIREN mark net
               "private_dims": {}, "recon_channels": None},  # no private columns, weight 1
)
curves, tests = sm.envelope("G", pairs, n_sim=199)
```

Without covariates only `basis` and `hard_core` matter. To reproduce the fits of the
workshop paper (st-analysis notebook 68), start from `smalti.LATENT_NB68`, which sets the
mark cross-entropy of that time and `recon_channels=None`:

```python
from smalti import LATENT_NB68

latent_kw = LATENT_NB68 | {"private_dims": {"microbe": 16}, "private_hidden": (32,)}
```

The poster model is the new defaults with `latent_kw={"mark_siren_w0": 5.0}`.

## A model with the new defaults

With covariates, nothing else is needed:

```python
from smalti.pp import expression_field

cov = expression_field(adata, quad, domain, split.fit, region_sd={"tissue": 150.0, "lumen": 800.0})
sm = Smalti(pattern, domain, support, covariates=cov, split=split)
```

The covariates must lie on the model's quadrature: build `quad` with
`smalti.model.quadrature(domain, split.fit, support)`, or pass a callable
`covariates(quad, split)`. The {doc}`tutorials/host_microbe` tutorial shows the whole
workflow.

## Saved models

{meth}`Smalti.load <smalti.Smalti.load>` loads files saved with smalti 0.1 unchanged. Every
setting that a file stores (basis, hard core, intensity, interaction) is used as stored.
Two settings were not always stored, the private latent columns and the reconstruction
weight; for files without them `load` uses the 0.1 defaults (none, and weight 1).
`tests/test_load_old_fits.py` checks this on fits of every kind: the loaded model gives the
validation PNLL its training recorded.

## Scripts

Code written for smalti 0.1 that relied on the old defaults builds a different model under
0.2 without an error. Look for `Smalti(...)` calls without `basis=`, without `hard_core=`,
with `covariates` but without `intensity=`, or with `latent_kw` without `private_dims`
and reconstruction weight, and pass the old values as above. The examples and studies of
this repository were updated in this way.
