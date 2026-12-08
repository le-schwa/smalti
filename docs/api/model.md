# Model building blocks `model`

Lower-level pieces that {class}`~smalti.Smalti` assembles; use them to build or
inspect a model by hand.

```{eval-rst}
.. module:: smalti.model

.. currentmodule:: smalti
```

## Geometry and quadrature

```{eval-rst}
.. autosummary::
   :toctree: generated

   model.RadialBasis
   model.BinBasis
   model.NeighbourSums
   model.neighbour_sums
   model.Quadrature
   ~model.quadrature.quadrature
   model.HardCore
   model.hard_core_mask
```

## Intensity (first-order trend)

```{eval-rst}
.. autosummary::
   :toctree: generated

   model.Intensity
   model.HomogeneousIntensity
   model.GroundMarkIntensity
   model.Term
   model.Const
   model.Region
   model.Latent
```

## Interaction

```{eval-rst}
.. autosummary::
   :toctree: generated

   model.LinearInteraction
   model.EmbeddingInteraction
   model.FreeFormInteraction
   model.BasisInteraction
   model.PinnedInteraction
   model.Saturation
   model.saturate
```

## Gibbs model, likelihood and fitting

```{eval-rst}
.. autosummary::
   :toctree: generated

   model.GibbsModel
   model.GibbsDesign
   model.gibbs_design
   model.pseudo_nll
   model.loss_terms
   model.saturation_report
   model.fit
   model.Ramp
```

## Simulation

```{eval-rst}
.. autosummary::
   :toctree: generated

   model.birth_death
```
