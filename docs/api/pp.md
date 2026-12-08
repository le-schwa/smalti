# Preprocessing `pp`

```{eval-rst}
.. module:: smalti.pp

.. currentmodule:: smalti

.. autosummary::
   :toctree: generated

   pp.thin
   pp.Split
   pp.subsample
   pp.support_mask
   pp.check_alignment
```

## Covariates

The encoder input of the latent field. {func}`~smalti.pp.expression_field` builds the
gene input of the default model; `expression_pcs` is deprecated since 0.2.0.

```{eval-rst}
.. currentmodule:: smalti

.. autosummary::
   :toctree: generated

   pp.Covariates
   pp.expression_field
   pp.ARTEFACT_PATTERNS
   pp.signed_distance
   pp.log_density
   pp.expression_pcs
```
