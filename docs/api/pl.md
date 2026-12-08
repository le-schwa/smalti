# Plotting `pl`

```{eval-rst}
.. module:: smalti.pl

.. currentmodule:: smalti
```

## Data

```{eval-rst}
.. autosummary::
   :toctree: generated

   pl.pattern
   pl.domain
```

## Interactions

```{eval-rst}
.. autosummary::
   :toctree: generated

   pl.interaction
   pl.compare_interaction
   pl.interaction_heatmap
```

## Fields and latent space

```{eval-rst}
.. autosummary::
   :toctree: generated

   pl.field
   pl.dominant
   pl.latent_umap
   pl.clusters_on_section
```

## Evaluation and training

```{eval-rst}
.. autosummary::
   :toctree: generated

   pl.envelope
   pl.trace
```

## Colours

```{eval-rst}
.. autosummary::
   :toctree: generated

   pl.colors
   pl.cluster_colors
```

## Style constants

The palette and sizes shared by all plots, importable from `smalti.pl`:

| Name | Value | Meaning |
|---|---|---|
| `CATEGORICAL` | list of 8 colours | categorical slots, in this order; colour-blind safe |
| `OTHER` | `"#c8c8c8"` | everything not coloured |
| `TEXT` | `"#191919"` | primary text colour |
| `TEXT_2` | `"#666666"` | secondary text colour (labels, notes) |
| `AXIS` | `"#c8c8c8"` | axis lines and ticks |
| `GRID` | `"#ececec"` | grid lines |
| `LINE_WIDTH` | `1.5` | line width in points |
| `POINT_SIZE` | `2.0` | scatter marker area in points² |
| `Type` | `tuple[str, str]` | a type as `(block, mark)` |
