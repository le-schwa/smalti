"""Static plots of the data and the fits (matplotlib).

Four functions, each ``f(obj, ..., *, ax=None, **kw) -> Axes``: `pattern`
(the points, coloured by block or type), `domain` (the label raster),
`interaction` (pair potentials of chosen type pairs) and `trace` (PNLL per
epoch of a fit); `compare_interaction`, small multiples of the curves of
several models, which returns a Figure; and `interaction_heatmap`, the
integrated strength of every pair as a matrix; `envelope`, a statistic of the
data against the envelopes of simulations of one or more models (a Figure);
and the maps of `smalti.tl`: `field` (one column of `smalti.tl.fields` on the
node grid), `dominant` (the most likely type), `latent_umap` and
`clusters_on_section` (latent clusters in the embedding and on the section,
in the same colours, `cluster_colors`).
Without ``ax`` each makes a new figure; none calls
``plt.show()``. ``**kw`` go to the central matplotlib call (named in each
docstring). `colors` gives the colour of every coloured unit, as the plots use
it.

Colours follow the unit, not its rank: the slots of `CATEGORICAL` go to the
blocks or types in vocabulary order, so the same selection has the same colours
in every plot and after `PointPattern.subset`. The palette has 8 colours and is
never cycled; for more, pass ``palette=``. Every plot with two or more colours
has a legend.

Coordinates are in µm with y up, as in `Domain` (rows follow y, no flip).

matplotlib is an optional dependency, imported on first use; install it with
``pip install 'smalti[plot]'``.
"""

from __future__ import annotations

from smalti.pl._data import domain, pattern
from smalti.pl._evaluate import envelope
from smalti.pl._fields import cluster_colors, clusters_on_section, dominant, field, latent_umap
from smalti.pl._interaction import compare_interaction, interaction, interaction_heatmap, trace
from smalti.pl._style import (
    AXIS,
    CATEGORICAL,
    GRID,
    LINE_WIDTH,
    OTHER,
    POINT_SIZE,
    TEXT,
    TEXT_2,
    Type,
    colors,
)

__all__ = [
    "AXIS",
    "CATEGORICAL",
    "GRID",
    "LINE_WIDTH",
    "OTHER",
    "POINT_SIZE",
    "TEXT",
    "TEXT_2",
    "Type",
    "cluster_colors",
    "clusters_on_section",
    "colors",
    "compare_interaction",
    "domain",
    "dominant",
    "envelope",
    "field",
    "interaction",
    "interaction_heatmap",
    "latent_umap",
    "pattern",
    "trace",
]
