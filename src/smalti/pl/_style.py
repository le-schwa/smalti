"""Shared base of `smalti.pl`: palette, style constants and helpers, the colour plan."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from smalti.data.pattern import PointPattern

if TYPE_CHECKING:
    from matplotlib.axes import Axes


#: categorical slots, in this order; validated, colour-blind safe
CATEGORICAL = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
#: everything not coloured
OTHER = "#c8c8c8"
#: primary text colour
TEXT = "#191919"
#: secondary text colour (labels, notes)
TEXT_2 = "#666666"
#: colour of axis lines and ticks
AXIS = "#c8c8c8"
#: colour of grid lines
GRID = "#ececec"
#: line width in points (2 px at 96 dpi)
LINE_WIDTH = 1.5
#: scatter marker area in points^2
POINT_SIZE = 2.0
_LIGHT_DOMAIN = 0.55  # mix with white, `domain`
_LIGHT_UNDER = 0.85  # mix with white, the domain under `pattern`

#: a type as ``(block, mark)``
Type = tuple[str, str]


# ----------------------------------------------------------------------
# matplotlib


def _import_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:
        raise ImportError(
            "smalti.pl needs matplotlib, an optional dependency of smalti; install the "
            "'plot' extra, e.g. `uv sync --extra plot` or `pip install 'smalti[plot]'`"
        ) from err
    return plt


def _axes(ax, figsize: tuple[float, float]) -> Axes:
    if ax is not None:
        return ax
    plt = _import_matplotlib()
    _, ax = plt.subplots(figsize=figsize, layout="constrained")
    return ax


def _style(ax: Axes, *, grid: bool = False) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, which="both")
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    if grid:
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def _legend(ax: Axes, handles: list, *, outside: bool) -> None:
    kw = {"frameon": False, "fontsize": 9, "labelcolor": TEXT}
    if outside:
        kw |= {"loc": "upper left", "bbox_to_anchor": (1.02, 1.0), "borderaxespad": 0.0}
    ax.legend(handles=handles, **kw)


def _dot(color: str, label: str):
    from matplotlib.lines import Line2D

    return Line2D([], [], ls="", marker="o", ms=6, mew=0, mfc=color, label=label)


def _patch(color: str, label: str):
    from matplotlib.patches import Patch

    return Patch(facecolor=color, edgecolor=AXIS, lw=0.6, label=label)


def _lighten(color: str, amount: float) -> tuple[float, float, float]:
    from matplotlib.colors import to_rgb

    rgb = np.asarray(to_rgb(color))
    return tuple(float(v) for v in rgb + (1.0 - rgb) * amount)


# ----------------------------------------------------------------------
# colours


def _resolve_type(vocab: Sequence[Type], t) -> Type:
    """``(block, mark)`` of ``t``, a type or a mark name unique in the vocab."""
    if isinstance(t, str):
        hits = [v for v in vocab if v[1] == t]
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise ValueError(f"unknown mark {t!r}; give a type as (block, mark)")
        raise ValueError(f"mark {t!r} is in several blocks: {hits}; give (block, mark)")
    t = tuple(t)
    if len(t) != 2 or t not in vocab:
        raise ValueError(f"unknown type {t!r}; types are (block, mark) of the vocab")
    return t


def _palette_colors(palette, units: list, resolve) -> dict:
    """Colours of ``units`` from a dict (keys resolved) or a colormap name."""
    import matplotlib as mpl
    from matplotlib.colors import ListedColormap, to_hex

    if isinstance(palette, Mapping):
        given = {resolve(k): to_hex(v) for k, v in palette.items()}
        return {u: given[u] for u in units if u in given}
    cmap = mpl.colormaps[palette]
    n = len(units)
    if isinstance(cmap, ListedColormap) and n <= cmap.N:
        values = [cmap(i) for i in range(n)]
    else:
        values = [cmap(x) for x in np.linspace(0.0, 1.0, max(n, 1))]
    return {u: to_hex(c) for u, c in zip(units, values)}


def _plan(
    pattern: PointPattern,
    color_by: Literal["block", "type"],
    types,
    palette,
    block: str | None,
    counts: np.ndarray | None = None,
) -> tuple[str, dict, int]:
    """``(unit kind, unit -> colour, number of uncoloured types)``; may warn."""
    vocab = list(pattern.vocab)
    if block is not None and block not in pattern.blocks:
        raise ValueError(f"unknown block {block!r}; blocks are {list(pattern.blocks)}")
    visible = [t for t in vocab if block is None or t[0] == block]
    if color_by not in ("block", "type"):
        raise ValueError(f"color_by must be 'block' or 'type', got {color_by!r}")

    if types is None and color_by == "block":
        units = [b for b in pattern.blocks if block is None or b == block]

        def resolve(b):
            if b not in pattern.blocks:
                raise ValueError(f"unknown block {b!r}; blocks are {list(pattern.blocks)}")
            return b

        if palette is not None:
            cmap = _palette_colors(palette, units, resolve)
        else:
            cmap = dict(zip(units, CATEGORICAL))  # at most 8 blocks are coloured
        return "block", cmap, 0

    def resolve(t):
        return _resolve_type(vocab, t)

    if types is not None:
        chosen = {resolve(t) for t in types}
        outside = sorted(chosen - set(visible))
        if outside:
            raise ValueError(f"types {outside} are not in block {block!r}")
        if palette is None and len(chosen) > len(CATEGORICAL):
            raise ValueError(
                f"{len(chosen)} types, the palette has {len(CATEGORICAL)} colours; "
                "pass palette= for more"
            )
        units = [t for t in visible if t in chosen]  # vocab order
    elif palette is not None or len(visible) <= len(CATEGORICAL):
        units = visible
    else:
        n_col = len(CATEGORICAL) - 1
        if counts is None:
            counts = np.bincount(pattern.mark, minlength=pattern.n_types)
        index = {t: i for i, t in enumerate(vocab)}
        ranked = sorted(visible, key=lambda t: (-counts[index[t]], index[t]))[:n_col]
        top = set(ranked)
        units = [t for t in visible if t in top]  # vocab order
        warnings.warn(
            f"{len(visible)} types; the {n_col} most frequent are coloured, the other "
            f"{len(visible) - n_col} are grey; choose them with types= or pass palette=",
            UserWarning,
            stacklevel=3,
        )
    if palette is not None:
        cmap = _palette_colors(palette, units, resolve)
    else:
        cmap = dict(zip(units, CATEGORICAL))
    return "type", cmap, len(visible) - len(cmap)


def colors(
    pattern: PointPattern,
    color_by: Literal["block", "type"] = "block",
    types: Sequence | None = None,
    *,
    block: str | None = None,
    palette: Mapping | str | None = None,
) -> dict:
    """The colour of every coloured block or type, as `pattern` draws it.

    Parameters
    ----------
    pattern : PointPattern
        Gives the vocabulary (and, for more than 8 types, the frequencies).
    color_by, types, block, palette
        As in `pattern`.

    Returns
    -------
    dict
        Block name (``color_by="block"``) or ``(block, mark)`` to a hex colour;
        units not in it are drawn in `OTHER`.

    Examples
    --------
    >>> smalti.pl.colors(pp, "type", ["Duncaniella", ("cell", "B cells")])
    {('cell', 'B cells'): '#257de0', ('microbe', 'Duncaniella'): '#f47230'}
    """
    return _plan(pattern, color_by, types, palette, block)[1]
