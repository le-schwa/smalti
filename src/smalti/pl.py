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

import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from smalti.model.hardcore import HardCore
    from smalti.model.interaction import BasisInteraction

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
TEXT = "#191919"
TEXT_2 = "#666666"
AXIS = "#c8c8c8"
GRID = "#ececec"
LINE_WIDTH = 1.5  # points; 2 px at 96 dpi
POINT_SIZE = 2.0  # scatter marker area in points^2
_LIGHT_DOMAIN = 0.55  # mix with white, `domain`
_LIGHT_UNDER = 0.85  # mix with white, the domain under `pattern`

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


# ----------------------------------------------------------------------
# domain raster


def _domain_rgb(domain: Domain, light: float) -> tuple[np.ndarray, list]:
    """(H, W, 3) colours of the labels and the legend patches."""
    keys = sorted(domain.names)
    if len(keys) > len(CATEGORICAL):
        warnings.warn(
            f"{len(keys)} compartments, the palette has {len(CATEGORICAL)} colours; "
            "the others are grey",
            UserWarning,
            stacklevel=3,
        )
    lut = {-1: _lighten(OTHER, 0.0 if light < 0.7 else 0.5), 0: (1.0, 1.0, 1.0)}
    for k, label in enumerate(keys):
        lut[label] = _lighten(CATEGORICAL[k], light) if k < len(CATEGORICAL) else (0.9,) * 3
    labels = np.asarray(domain.labels)
    rgb = np.ones((*labels.shape, 3))
    for label, c in lut.items():
        rgb[labels == label] = c
    box = _compartment_box(domain)
    seen = labels if box is None else labels[box[0] : box[1], box[2] : box[3]]
    present = set(np.unique(seen).tolist())  # in the view (the box of the compartments)
    patches = [_patch(lut[k], domain.names[k]) for k in keys if k in present]
    if 0 in present:
        patches.append(_patch(lut[0], "empty"))
    if -1 in present:
        patches.append(_patch(lut[-1], "not observed"))
    return rgb, patches


def _imshow(ax: Axes, domain: Domain, rgb: np.ndarray, **kw):
    xmin, ymin, xmax, ymax = domain.extent
    # row 0 covers the lowest y (Domain: y grows with the row), so origin="lower"
    return ax.imshow(
        rgb,
        extent=(xmin, xmax, ymin, ymax),
        origin="lower",
        interpolation="nearest",
        zorder=0,
        **kw,
    )


def _compartment_box(domain: Domain) -> tuple[int, int, int, int] | None:
    """``(row0, row1, col0, col1)``, end exclusive, of the pixels with a label >= 1."""
    rows, cols = np.nonzero(np.asarray(domain.labels) >= 1)
    if not len(rows):
        return None
    return int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1


def _frame(ax: Axes, domain: Domain | None, xy: np.ndarray, pad: float = 0.03) -> None:
    """Limits: the compartments (labels >= 1) and the points, a little padded."""
    boxes = []
    box = None if domain is None else _compartment_box(domain)
    if box is not None:
        boxes.append(domain._index_to_um(np.array([box[0], box[1]]), np.array([box[2], box[3]])))
    if len(xy):
        boxes.append(np.array([xy.min(axis=0), xy.max(axis=0)]))
    if not boxes:
        return
    both = np.vstack(boxes)
    lo, hi = both.min(axis=0), both.max(axis=0)
    margin = pad * max(float((hi - lo).max()), 1e-9)
    # the data limits, not fixed limits, so that the equal aspect can widen them
    ax.ignore_existing_data_limits = True
    ax.update_datalim([lo - margin, hi + margin])
    ax.margins(0.0)
    ax.autoscale_view()


# ----------------------------------------------------------------------
# 1. pattern


def pattern(
    pattern: PointPattern,
    domain: Domain | None = None,
    *,
    color_by: Literal["block", "type"] = "block",
    block: str | None = None,
    types: Sequence | None = None,
    palette: Mapping | str | None = None,
    max_points: int | None = 200_000,
    seed: int = 0,
    ax: Axes | None = None,
    **kw,
) -> Axes:
    """The points of a pattern, coloured by block or by type.

    Parameters
    ----------
    pattern : PointPattern
        The points; ``weight`` is not shown.
    domain : Domain, optional
        Drawn below as a pale raster, with the compartment names in the legend.
        The view is the box of the compartments and the points.
    color_by : {"block", "type"}
        One colour per block, or per type. With more than 8 types (and no
        ``palette``) the 7 most frequent get colours and the others are grey
        (``"other (k types)"``), with a warning.
    block : str, optional
        Draw only this block.
    types : sequence, optional
        Colour exactly these types (at most 8 without ``palette``); the other
        points are grey, drawn below. A type is ``(block, mark)`` or a mark
        name that is unique in the vocabulary. Implies ``color_by="type"``.
    palette : mapping or str, optional
        Unit (block name or type) to colour, or a matplotlib colormap name;
        used as given, also for more than 8 colours.
    max_points : int or None
        Draw a random subset of at most this many points (fixed ``seed``),
        noted in the title; None draws all.
    seed : int
        Seed of that subset.
    ax : Axes, optional
        Draw here; default a new figure.
    **kw
        Passed to ``ax.scatter``.

    Returns
    -------
    Axes

    Examples
    --------
    >>> smalti.pl.pattern(pp, domain, block="cell", color_by="type")
    """
    kind, cmap, n_other = _plan(pattern, color_by, types, palette, block)
    keep = np.ones(pattern.n, dtype=bool)
    if block is not None:
        keep = pattern.point_block == pattern.blocks.index(block)
    idx = np.flatnonzero(keep)
    n_visible = len(idx)
    if max_points is not None and n_visible > max_points:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, size=int(max_points), replace=False))

    if kind == "block":
        unit_of = [pattern.blocks[b] for b in pattern.point_block[idx]]
    else:
        unit_of = [pattern.vocab[m] for m in pattern.mark[idx]]
    point_color = np.array([cmap.get(u, OTHER) for u in unit_of], dtype=object)
    coloured = np.array([u in cmap for u in unit_of], dtype=bool)
    order = np.argsort(coloured, kind="stable")  # grey points below

    ax = _axes(ax, (8.0, 6.5))
    under = []
    if domain is not None:
        rgb, under = _domain_rgb(domain, _LIGHT_UNDER)
        _imshow(ax, domain, rgb)
    xy = pattern.xy[idx][order]
    style = {"s": POINT_SIZE, "linewidths": 0, "rasterized": True, "zorder": 2} | kw
    ax.scatter(xy[:, 0], xy[:, 1], c=list(point_color[order]), **style)
    _frame(ax, domain, pattern.xy[keep])

    blocks_shown = {u[0] for u in cmap} if kind == "type" else set()
    handles = []
    for u, c in cmap.items():
        if kind == "block":
            label = u
        else:
            label = u[1] if block is not None or len(blocks_shown) <= 1 else f"{u[1]} ({u[0]})"
        handles.append(_dot(c, label))
    if n_other:
        handles.append(_dot(OTHER, f"other ({n_other} types)"))
    if len(handles) < 2:
        handles = []
    if handles or under:
        _legend(ax, handles + under, outside=True)

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    title = [pattern.name] if pattern.name else []
    if len(idx) < n_visible:
        title.append(f"showing {len(idx):,} of {n_visible:,} points")
    ax.set_title(" · ".join(title), loc="left", fontsize=10)
    _style(ax)
    return ax


# ----------------------------------------------------------------------
# 2. domain


def domain(
    domain: Domain,
    pattern: PointPattern | None = None,
    *,
    ax: Axes | None = None,
    **kw,
) -> Axes:
    """The label raster of a domain, optionally with points on top.

    Compartments get light tones of `CATEGORICAL` in label order, empty
    pixels (0) are white and unobserved pixels (-1) grey; the legend names
    them. The view is the box of the compartments (and the points), not the
    whole raster.

    Parameters
    ----------
    domain : Domain
        The raster.
    pattern : PointPattern, optional
        Drawn on top as small dark grey points (all of them, unthinned).
    ax : Axes, optional
        Draw here; default a new figure.
    **kw
        Passed to ``ax.imshow``.

    Returns
    -------
    Axes

    Examples
    --------
    >>> smalti.pl.domain(domain, pp)
    """
    ax = _axes(ax, (8.0, 6.5))
    rgb, patches = _domain_rgb(domain, _LIGHT_DOMAIN)
    _imshow(ax, domain, rgb, **kw)
    if pattern is not None:
        ax.scatter(
            pattern.xy[:, 0],
            pattern.xy[:, 1],
            s=0.6 * POINT_SIZE,
            c="#404040",
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        patches = patches + [_dot("#404040", f"points ({pattern.n:,})")]
    _frame(ax, domain, np.empty((0, 2)) if pattern is None else pattern.xy)
    _legend(ax, patches, outside=True)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    if domain.name:
        ax.set_title(domain.name, loc="left", fontsize=10)
    _style(ax)
    return ax


# ----------------------------------------------------------------------
# 3. interaction


def interaction(
    interaction: BasisInteraction,
    pairs: Sequence[tuple],
    *,
    r: np.ndarray | Sequence[float] | None = None,
    hard_core: HardCore | None = None,
    pins: Sequence | None = None,
    ax: Axes | None = None,
    **kw,
) -> Axes:
    """Pair potentials ``phi(r)`` of chosen type pairs (before saturation).

    The saturation acts on the sum ``S`` over all neighbours, not on a single
    ``phi``, so the curves are unsaturated.

    Parameters
    ----------
    interaction : BasisInteraction
        E.g. a fitted `LinearInteraction` or `EmbeddingInteraction`; for a
        `PinnedInteraction` its pins are drawn.
    pairs : sequence of (type, type)
        At most 8 pairs; colours in this order. A type is ``(block, mark)`` or a
        mark name that is unique in the vocabulary.
    r : array of float, optional
        Distances in µm; default ``linspace(0, basis.r_max, 241)``.
    hard_core : HardCore, optional
        A pair of two types of one block with a radius ``r0`` (the rule of the
        model) is drawn from ``r0`` on only: below it no pair is observed and
        ``phi`` is not identified. Its legend entry names ``r0``. The area
        ``r < r0`` is shaded only if every pair has the same ``r0``.
    pins : sequence of (type, type, r_um, value), optional
        More points to mark (e.g. targets); drawn with the pins of a
        `PinnedInteraction`.
    ax : Axes, optional
        Draw here; default a new figure.
    **kw
        Passed to ``ax.plot`` of every curve.

    Returns
    -------
    Axes

    Raises
    ------
    ValueError
        For more than 8 pairs or an unknown type.

    Examples
    --------
    >>> smalti.pl.interaction(model.interaction, [("Duncaniella", "Duncaniella")])
    """
    pairs = list(pairs)
    if not pairs:
        raise ValueError("pairs is empty")
    if len(pairs) > len(CATEGORICAL):
        raise ValueError(
            f"{len(pairs)} pairs, the palette has {len(CATEGORICAL)} colours; "
            "split them over several plots"
        )
    vocab = list(interaction.vocab)
    pairs = [(_resolve_type(vocab, a), _resolve_type(vocab, b)) for a, b in pairs]
    r = np.linspace(0.0, interaction.basis.r_max, 241) if r is None else np.asarray(r, float)
    index = {t: i for i, t in enumerate(vocab)}
    all_pins = list(getattr(interaction, "pins", [])) + list(pins or [])
    all_pins = [
        (_resolve_type(vocab, a), _resolve_type(vocab, b), rr, v) for a, b, rr, v in all_pins
    ]

    r0_of = [_pair_hard_core(hard_core, a, b) for a, b in pairs]
    r_all = np.unique(np.concatenate([r, [x for x in r0_of if x is not None]]))
    phi = interaction.profile(r_all)

    ax = _axes(ax, (8.0, 5.0))
    ax.axhline(0.0, color=TEXT_2, lw=0.8, zorder=1)
    if r0_of[0] is not None and all(x == r0_of[0] for x in r0_of):
        r0 = r0_of[0]
        ax.axvspan(0.0, r0, color="#eeeeee", lw=0, zorder=0)
        ax.text(r0 / 2, 0.98, "hard core", transform=ax.get_xaxis_transform(), ha="center",
                va="top", color=TEXT_2, fontsize=8)  # fmt: skip

    valid = [0.0]
    for color, (a, b), r0 in zip(CATEGORICAL, pairs, r0_of):
        y = phi[:, index[a], index[b]]
        label = f"{a[1]} × {b[1]}"
        keep = np.ones(len(r_all), dtype=bool)
        if r0 is not None:  # phi below r0 is not identified: not drawn
            label += f" (hard core {r0:g} µm)"
            keep = r_all >= r0
        ax.plot(r_all[keep], y[keep], color=color, lw=LINE_WIDTH, label=label, zorder=3, **kw)
        valid.extend(y[keep])
        for pa, pb, rr, v in all_pins:
            if {pa, pb} == {a, b}:
                ax.plot([rr], [v], ls="", marker="o", ms=8, mew=0, color=color, zorder=4)
                valid.append(float(v))
    ax.set_xlim(float(r_all.min()), float(r_all.max()))
    lo, hi = float(np.min(valid)), float(np.max(valid))
    pad = 0.08 * (hi - lo) if hi > lo else 0.1
    ax.set_ylim(lo - pad, hi + pad)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="best")
    ax.set_xlabel("distance r (µm)")
    ax.set_ylabel("pair potential φ(r)")
    _style(ax, grid=True)
    return ax


def _pair_hard_core(hard_core: HardCore | None, type_a: Type, type_b: Type) -> float | None:
    """``r0`` of a pair (`HardCore.pair_r0`), or None without a hard core."""
    return None if hard_core is None else hard_core.pair_r0(type_a, type_b)


# ----------------------------------------------------------------------
# 4. trace


def trace(
    trace: pd.DataFrame,
    *,
    select_from: int | None = None,
    ax: Axes | None = None,
    **kw,
) -> Axes:
    """PNLL per point over the epochs of a fit, fit and val.

    Parameters
    ----------
    trace : pd.DataFrame
        The trace of `fit`: ``epoch``, ``nll_fit`` (or ``pnll`` for named
        terms), ``nll_val`` and ``best``.
    select_from : int, optional
        First selectable epoch (the end of a `Ramp`), marked with a dotted line.
    ax : Axes, optional
        Draw here; default a new figure.
    **kw
        Passed to ``ax.plot`` of both lines.

    Returns
    -------
    Axes

    Examples
    --------
    >>> smalti.pl.trace(sm.trace_)
    """
    fit_col = "nll_fit" if "nll_fit" in trace else "pnll"
    if fit_col not in trace:
        raise ValueError("trace has neither 'nll_fit' nor 'pnll'")
    ax = _axes(ax, (8.0, 4.5))
    ax.plot(trace.epoch, trace[fit_col], color=CATEGORICAL[0], lw=LINE_WIDTH, label="fit", **kw)
    if "nll_val" in trace:
        ax.plot(trace.epoch, trace.nll_val, color=CATEGORICAL[1], lw=LINE_WIDTH, label="val", **kw)
    xform = ax.get_xaxis_transform()
    if "best" in trace and trace.best.any():
        e = int(trace.epoch[trace.best].iloc[0])
        ax.axvline(e, color=TEXT_2, lw=1.0, ls="--", zorder=1)
        ax.text(e, 0.98, f" selected epoch {e}", transform=xform, ha="left", va="top",
                color=TEXT_2, fontsize=8)  # fmt: skip
    if select_from is not None:
        ax.axvline(select_from, color=TEXT_2, lw=1.0, ls=":", zorder=1)
        ax.text(select_from, 0.90, " end of ramp", transform=xform, ha="left", va="top",
                color=TEXT_2, fontsize=8)  # fmt: skip
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower left",
              bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2)  # fmt: skip
    ax.set_xlabel("epoch")
    ax.set_ylabel("PNLL per point")
    _style(ax, grid=True)
    return ax


# ----------------------------------------------------------------------
# 5. comparison of interaction curves


def compare_interaction(
    models: Mapping[str, object],
    pairs: Sequence[tuple] | None = None,
    *,
    n: int = 6,
    r: np.ndarray | Sequence[float] | None = None,
    hard_core: HardCore | None = None,
    ncols: int = 3,
    **kw,
) -> Figure:
    """``phi(r)`` of several models side by side, one panel per type pair.

    Parameters
    ----------
    models : mapping of str to model or curves
        2 to 8 models, anything `smalti.compare.curves` takes; one colour per
        model (slots of `CATEGORICAL` in this order), the same in every panel,
        with one legend for the figure.
    pairs : sequence of (type, type), optional
        The pairs to draw; a type is ``(block, mark)`` or a mark name that is
        unique among the types of every model. Default: the ``n`` pairs with
        the largest `smalti.compare.compare_curves` distance (over all model
        pairs).
    n : int
        Number of pairs when ``pairs`` is None.
    r : array of float, optional
        Distances for the curves of interactions (default ``linspace(0,
        r_max, 241)``) and the grid of the comparison; tables keep their own.
    hard_core : HardCore, optional
        As in `smalti.compare.curves`: a pair with a radius is drawn from
        ``r0`` on (a `Smalti` uses its own without it).
    ncols : int
        Panels per row.
    **kw
        Passed to ``ax.plot`` of every curve.

    Returns
    -------
    Figure
        The panels are ``fig.axes``, in the order of the pairs.

    Raises
    ------
    ValueError
        For more than 8 models, no pairs or an unknown type.

    Examples
    --------
    >>> fig = smalti.pl.compare_interaction({"linear": sm_lin, "embedding": sm_emb})
    """
    from smalti import compare

    if len(models) > len(CATEGORICAL):
        raise ValueError(
            f"{len(models)} models, the palette has {len(CATEGORICAL)} colours; "
            "compare at most 8 at a time"
        )
    if len(models) < 2:
        raise ValueError("models must map at least two names to models or curves")
    src = {m: compare._source(obj, hard_core) for m, obj in models.items()}
    tables = {m: None if t is None else compare._normalise(t) for m, (_, t, _) in src.items()}
    common = sorted(
        set.intersection(*(set(compare._types_of(i, tables[m])) for m, (i, _, _) in src.items()))
    )
    if pairs is None:
        cmp = compare.compare_curves(models, r=r, hard_core=hard_core).dropna(subset=["distance"])
        top = (
            cmp.groupby(["block_a", "mark_a", "block_b", "mark_b"], sort=False)
            .distance.max()
            .sort_values(ascending=False, kind="stable")
            .head(int(n))
        )
        chosen = [((ba, ma), (bb, mb)) for ba, ma, bb, mb in top.index]
    else:
        chosen = [
            compare._key(compare._resolve(common, a), compare._resolve(common, b)) for a, b in pairs
        ]
    if not chosen:
        raise ValueError("no pairs to draw")

    lines = {}
    for m, (inter, _, hc) in src.items():
        c = compare.curves(inter, r, hard_core=hc) if inter is not None else tables[m]
        if inter is None and hc is not None:
            c = compare._apply_hard_core(c, hc)
        key = [compare._key((ba, ma), (bb, mb))
               for ba, ma, bb, mb in zip(c.block_a, c.mark_a, c.block_b, c.mark_b)]  # fmt: skip
        c = c.assign(_key=key)
        lines[m] = {k: g for k, g in c.groupby("_key", sort=False) if k in set(chosen)}

    plt = _import_matplotlib()
    ncols = max(1, min(int(ncols), len(chosen)))
    nrows = -(-len(chosen) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.7 * nrows + 0.6),
                             sharex=True, squeeze=False, layout="constrained")  # fmt: skip
    axes = axes.ravel()
    for ax in axes[len(chosen) :]:
        fig.delaxes(ax)
    marks = [t[1] for t in common]
    ambiguous = {k for k in marks if marks.count(k) > 1}

    def name(t: Type) -> str:
        return f"{t[1]} ({t[0]})" if t[1] in ambiguous else t[1]

    r_hi = 0.0
    for ax, (a, b) in zip(axes, chosen):
        ax.axhline(0.0, color=TEXT_2, lw=0.8, zorder=1)
        for color, m in zip(CATEGORICAL, models):
            g = lines[m].get((a, b))
            if g is None or not len(g):
                continue
            ax.plot(g.r.to_numpy(), g.phi.to_numpy(), color=color, lw=LINE_WIDTH, label=m,
                    zorder=3, **kw)  # fmt: skip
            r_hi = max(r_hi, float(g.r.max()))
        ax.set_title(f"{name(a)} × {name(b)}", loc="left", fontsize=9)
        _style(ax, grid=True)
    for ax in axes[: len(chosen)]:
        ax.set_xlim(0.0, r_hi)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=c, lw=LINE_WIDTH, label=m) for c, m in zip(CATEGORICAL, models)]
    fig.legend(handles=handles, loc="outside upper center", ncol=min(len(models), 4),
               frameon=False, fontsize=9, labelcolor=TEXT)  # fmt: skip
    fig.supxlabel("distance r (µm)", fontsize=10, color=TEXT)
    fig.supylabel("pair potential φ(r)", fontsize=10, color=TEXT)
    return fig


# ----------------------------------------------------------------------
# 6. interaction strength as a heatmap


def interaction_heatmap(
    table: pd.DataFrame,
    *,
    stars: bool = True,
    order: Literal["row_mean", "table"] = "row_mean",
    norm: Literal["symlog", "linear"] = "symlog",
    vmax: float | None = None,
    linthresh: float | None = None,
    ax: Axes | None = None,
    **kw,
) -> Axes:
    """The strength of every pair (`smalti.compare.interaction_strength`) as a matrix.

    Red is positive (attraction), blue negative (repulsion), white 0. The blocks
    follow each other in the order they first appear in ``table``, separated by
    thin lines.

    Parameters
    ----------
    table : pd.DataFrame
        The result of `smalti.compare.interaction_strength` (``mean``,
        ``stars`` and ``attrs["window"]``, ``attrs["relative"]``).
    stars : bool
        Draw ``table["stars"]`` into the cells (reproducibility between the
        fits, not biological significance).
    order : {"row_mean", "table"}
        Within each block, sort the types by the row mean of the block's own
        diagonal part, or keep the order of ``table``.
    norm : {"symlog", "linear"}
        ``SymLogNorm(linthresh, -vmax, vmax, base=10)`` or ``TwoSlopeNorm``
        around 0; symmetric in both cases.
    vmax : float, optional
        Colour limit; default the 99.5th percentile of ``|mean|`` over all pairs.
    linthresh : float, optional
        Linear range of ``symlog``; default the 75th percentile of ``|mean|`` in
        the block-diagonal part with the smallest median ``|mean|``. Pass
        ``vmax`` and ``linthresh`` to put two heatmaps on one scale.
    ax : Axes, optional
        Draw here; default a new figure sized by the number of types.
    **kw
        Passed to ``ax.imshow``.

    Returns
    -------
    Axes

    Examples
    --------
    >>> table = smalti.compare.interaction_strength(fits, sizes={"cell": 8.0, "microbe": 2.0})
    >>> smalti.pl.interaction_heatmap(table)
    """
    from matplotlib import patheffects
    from matplotlib.colors import SymLogNorm, TwoSlopeNorm

    need = ["block_a", "mark_a", "block_b", "mark_b", "mean"]
    missing = [c for c in need if c not in table.columns]
    if missing:
        raise ValueError(f"table lacks the columns {missing}; use interaction_strength")
    if order not in ("row_mean", "table"):
        raise ValueError(f"order must be 'row_mean' or 'table', got {order!r}")
    if norm not in ("symlog", "linear"):
        raise ValueError(f"norm must be 'symlog' or 'linear', got {norm!r}")

    seen = dict.fromkeys(
        t for pair in zip(zip(table.block_a, table.mark_a), zip(table.block_b, table.mark_b))
        for t in pair
    )  # fmt: skip
    blocks = list(dict.fromkeys(t[0] for t in seen))
    types = [t for b in blocks for t in seen if t[0] == b]
    index = {t: i for i, t in enumerate(types)}
    n = len(types)
    M = np.full((n, n), np.nan)
    S = np.full((n, n), "", dtype=object)
    has_stars = stars and "stars" in table.columns
    for row in table.itertuples(index=False):
        i, j = index[(row.block_a, row.mark_a)], index[(row.block_b, row.mark_b)]
        M[i, j] = M[j, i] = row.mean
        if has_stars:
            S[i, j] = S[j, i] = row.stars or ""

    block_of = np.array([blocks.index(t[0]) for t in types])
    perm = []
    for k in range(len(blocks)):
        ii = np.flatnonzero(block_of == k)
        if order == "row_mean":
            ii = ii[np.argsort(np.nanmean(M[np.ix_(ii, ii)], axis=1), kind="stable")]
        perm.extend(ii.tolist())
    perm = np.array(perm)
    M, S = M[np.ix_(perm, perm)], S[np.ix_(perm, perm)]
    types = [types[i] for i in perm]
    block_of = block_of[perm]

    absval = np.abs(table["mean"].to_numpy(dtype=float))
    absval = absval[np.isfinite(absval)]
    vmax = float(vmax) if vmax is not None else float(np.percentile(absval, 99.5)) or 1.0
    if linthresh is None and norm == "symlog":
        iu = np.triu_indices(n)
        same = block_of[iu[0]] == block_of[iu[1]]
        parts = [np.abs(M[iu][same & (block_of[iu[0]] == k)]) for k in range(len(blocks))]
        parts = [p[np.isfinite(p)] for p in parts if np.isfinite(p).any()]
        quiet = min(parts, key=np.median) if parts else absval
        linthresh = float(np.percentile(quiet, 75)) or 1e-3
    colours = (
        SymLogNorm(linthresh=float(linthresh), vmin=-vmax, vmax=vmax, base=10)
        if norm == "symlog"
        else TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    )

    if ax is None:
        plt = _import_matplotlib()
        side = float(np.clip(0.3 * n + 3.0, 5.0, 14.0))
        _, ax = plt.subplots(figsize=(side * 1.12, side), layout="constrained")
    im = ax.imshow(M, cmap="RdBu_r", norm=colours, interpolation="nearest", **kw)

    fontsize = float(np.clip(220.0 / max(n, 1), 4.0, 9.0))
    names = [t[1][:24] for t in types]
    ax.set_xticks(range(n), names, rotation=90, fontsize=fontsize)
    ax.set_yticks(range(n), names, fontsize=fontsize)
    ax.tick_params(length=0, colors=TEXT)
    for side_ in ax.spines.values():
        side_.set_visible(False)
    edges = np.flatnonzero(np.diff(block_of)) + 0.5
    for e in edges:
        ax.axhline(e, color=TEXT, lw=0.8)
        ax.axvline(e, color=TEXT, lw=0.8)
    starts = np.concatenate([[0], np.flatnonzero(np.diff(block_of)) + 1, [n]])
    for k in range(len(starts) - 1):
        mid = (starts[k] + starts[k + 1] - 1) / 2
        ax.text(mid, -0.8, blocks[block_of[starts[k]]], ha="center", va="bottom",
                fontsize=fontsize + 1, color=TEXT_2, clip_on=False)  # fmt: skip
    if has_stars:
        pe = [patheffects.withStroke(linewidth=1.5, foreground="white")]
        for i, j in zip(*np.nonzero(S != "")):
            # "*" sits high in its em box; shift it down (rows grow downwards) to centre it
            ax.text(j, i + 0.22, S[i, j], ha="center", va="center", fontsize=fontsize + 1.5,
                    color=TEXT, path_effects=pe)  # fmt: skip

    lo, hi = table.attrs.get("window", (None, None))
    if table.attrs.get("relative"):
        label = (rf"$I_\mathrm{{rel}} = \int_{{{lo:g}}}^{{{hi:g}}}"
                 r"\varphi(x(\rho_c+\rho_{c'}))\,dx$")  # fmt: skip
    elif lo is not None:
        label = rf"$\int_{{{lo:g}}}^{{{hi:g}}}\varphi(r)\,dr$ (µm)"
    else:
        label = "interaction strength"
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(label, color=TEXT)
    cb.ax.tick_params(colors=TEXT_2, labelsize=8)
    cb.outline.set_edgecolor(AXIS)
    n_fits = int(table["n"].max()) if "n" in table.columns else 1
    title = f"mean of {n_fits} fits" if n_fits > 1 else "one fit"
    if has_stars and n_fits > 1:
        title += "; * q < 0.05, ** q < 0.01, *** q < 0.001 (BH, reproducibility between fits)"
    ax.set_title(title, loc="left", fontsize=9, color=TEXT, pad=fontsize + 10)
    return ax


# ----------------------------------------------------------------------
# 7. envelopes of a summary statistic

_STAT_LABEL = {"G": "G(r)", "K": "K(r)", "L": "L(r)", "g": "g(r)"}


def _with_L_minus_r(c: pd.DataFrame) -> pd.DataFrame:
    """K or L curves as ``L(r) - r`` (``L = sqrt(K / pi)``)."""
    c = c.copy()
    cols = [k for k in ("observed", "mean", "lo", "hi", "lo_global", "hi_global") if k in c]
    for k in cols:
        v = c[k].to_numpy(dtype=float)
        if (c.statistic == "K").any():
            v = np.where(c.statistic == "K", np.sqrt(np.clip(v, 0, None) / np.pi), v)
        c[k] = v - c.r.to_numpy()
    return c


def envelope(
    curves: pd.DataFrame | Mapping[str, pd.DataFrame],
    tests: pd.DataFrame | Mapping[str, pd.DataFrame] | None = None,
    pairs: Sequence[tuple[str, str]] | None = None,
    *,
    transform: Literal["L-r"] | None = None,
    ncols: int = 3,
    pointwise: bool = True,
    r_min: float | None = None,
) -> Figure:
    """The observed statistic against the envelopes of simulations, one panel per pair.

    The observed curve (dark), the mean of the simulations (dashed), the
    global rank envelope (band) and, thin, the pointwise envelope; the p-value
    of the global test in the title. With several models (mappings), one
    colour per model (slots of `CATEGORICAL`) and one band each; the observed
    curve is the first model's (all models are compared with the same data).

    Parameters
    ----------
    curves : DataFrame or mapping of str to DataFrame
        From `smalti.evaluate.envelope` (or `Smalti.envelope`).
    tests : DataFrame or mapping of str to DataFrame, optional
        The test tables, for the p-values (BH-adjusted, ``p_bh``).
    pairs : sequence of (str, str), optional
        ``(type_a, type_b)`` labels as in the tables; all by default.
    transform : {None, "L-r"}
        ``"L-r"`` draws ``L(r) - r`` for K and L curves (0 under complete
        spatial randomness).
    ncols : int
        Panels per row.
    pointwise : bool
        Draw the pointwise envelope.
    r_min : float, optional
        Lower end of the x axis (e.g. a hard-core radius).

    Returns
    -------
    Figure
        The panels are ``fig.axes``, in the order of the pairs.

    Examples
    --------
    >>> curves, tests = sm.envelope("pcf", [("block:cell", "block:cell")])
    >>> fig = smalti.pl.envelope(curves, tests)
    """
    models = dict(curves) if isinstance(curves, Mapping) else {"model": curves}
    tests_by = (
        dict(tests)
        if isinstance(tests, Mapping)
        else ({next(iter(models)): tests} if tests is not None else {})
    )
    if len(models) > len(CATEGORICAL):
        raise ValueError(f"at most {len(CATEGORICAL)} models")
    if transform not in (None, "L-r"):
        raise ValueError(f"transform must be None or 'L-r', got {transform!r}")
    first = next(iter(models.values()))
    stats_present = set(first.statistic)
    if transform == "L-r":
        if not stats_present <= {"K", "L"}:
            raise ValueError("transform='L-r' is for K or L curves")
        models = {m: _with_L_minus_r(c) for m, c in models.items()}
        first = next(iter(models.values()))
    if pairs is None:
        pairs = list(dict.fromkeys(zip(first.type_a, first.type_b)))
    if not pairs:
        raise ValueError("no pairs to draw")
    plt = _import_matplotlib()
    ncols = max(1, min(int(ncols), len(pairs)))
    nrows = -(-len(pairs) // ncols)
    extra = 0.18 * len(models) if tests_by else 0.0  # one title line per p-value
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, (2.9 + extra) * nrows + 0.9),
                             squeeze=False, layout="constrained")  # fmt: skip
    axes = axes.ravel()
    for ax in axes[len(pairs) :]:
        fig.delaxes(ax)
    one = len(models) == 1
    for ax, (a, b) in zip(axes, pairs):
        p_text = []
        for k, (m, c) in enumerate(models.items()):
            g = c[(c.type_a == a) & (c.type_b == b)]
            if r_min is not None:
                g = g[g.r >= r_min]
            if not len(g):
                continue
            color = CATEGORICAL[k]
            r = g.r.to_numpy()
            ax.fill_between(r, g.lo_global, g.hi_global, color=color, alpha=0.22, lw=0, zorder=1)
            if pointwise:
                for col in ("lo", "hi"):
                    ax.plot(r, g[col], color=color, lw=0.6, alpha=0.7, zorder=2)
            ax.plot(r, g["mean"], color=color, lw=1.0, ls="--", zorder=3)
            if k == 0:
                ax.plot(r, g.observed, color=TEXT, lw=LINE_WIDTH, zorder=4)
            t = tests_by.get(m)
            if t is not None:
                row = t[(t.type_a == a) & (t.type_b == b)]
                if len(row):
                    pv = float(row.p_bh.iloc[0])
                    p_text.append(f"p = {pv:.3g} (BH)" if one else f"{m}: p = {pv:.3g} (BH)")
        stat = str(first.statistic.iloc[0])
        title = f"{a} × {b}"
        ax.set_title("\n".join([title, *p_text]), loc="left",
                     fontsize=9)  # fmt: skip
        if transform is None and stat == "g":
            ax.axhline(1.0, color=TEXT_2, lw=0.6, zorder=0)
        if transform == "L-r":
            ax.axhline(0.0, color=TEXT_2, lw=0.6, zorder=0)
        _style(ax, grid=True)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Line2D([], [], color=TEXT, lw=LINE_WIDTH, label="observed")]
    for k, m in enumerate(models):
        color = CATEGORICAL[k]
        name = "" if one else f"{m}: "
        handles += [
            Line2D([], [], color=color, lw=1.0, ls="--", label=f"{name}mean of simulations"),
            Patch(facecolor=color, alpha=0.22, label=f"{name}global envelope"),
        ]
    if pointwise:
        handles.append(Line2D([], [], color=TEXT_2, lw=0.6, label="pointwise envelope"))
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 3),
               frameon=False, fontsize=9, labelcolor=TEXT)  # fmt: skip
    for k, ax in enumerate(axes[: len(pairs)]):
        if k + ncols >= len(pairs):  # the lowest panel of its column
            ax.set_xlabel("distance r (µm)", fontsize=9, color=TEXT)
    stat = str(first.statistic.iloc[0])
    ylab = "L(r) − r" if transform == "L-r" else _STAT_LABEL.get(stat, stat)
    fig.supylabel(ylab, fontsize=10, color=TEXT)
    return fig


# ----------------------------------------------------------------------
# 8. maps of the trend and the latent clusters (smalti.tl)


def _node_grid(fields: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, tuple, tuple[int, int]]:
    """``(row, col, extent, shape)`` of the nodes on their grid (pixel = node spacing)."""
    x, y = fields.x.to_numpy(dtype=float), fields.y.to_numpy(dtype=float)
    s = fields.attrs.get("spacing_um")
    if not s:
        ux = np.unique(x)
        s = float(np.diff(ux).min()) if len(ux) > 1 else 1.0
    x0, y0 = x.min(), y.min()
    col = np.rint((x - x0) / s).astype(np.int64)
    row = np.rint((y - y0) / s).astype(np.int64)
    shape = (int(row.max()) + 1, int(col.max()) + 1)
    extent = (x0 - s / 2, x0 + (shape[1] - 0.5) * s, y0 - s / 2, y0 + (shape[0] - 0.5) * s)
    return row, col, extent, shape


def _outline(ax: Axes, domain: Domain, max_px: int = 1500) -> None:
    """Boundaries of the compartments of ``domain`` as thin lines."""
    labels = np.asarray(domain.labels)
    step = max(1, int(np.ceil(max(labels.shape) / max_px)))
    lab = labels[::step, ::step]
    rows, cols = (
        np.arange(lab.shape[0]) * step + step / 2,
        np.arange(lab.shape[1]) * step + step / 2,
    )
    xy = (
        domain._index_to_um(rows, np.zeros_like(rows))[:, 1],
        domain._index_to_um(np.zeros_like(cols), cols)[:, 0],
    )
    for k in sorted(domain.names):
        mask = (lab == k).astype(float)
        if mask.any():
            ax.contour(xy[1], xy[0], mask, levels=[0.5], colors=TEXT_2, linewidths=0.5, zorder=3)


def _map_axes(ax: Axes, title: str, extent: tuple | None = None) -> None:
    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title(title, loc="left", fontsize=10)
    _style(ax)


def field(
    fields: pd.DataFrame,
    column: str,
    *,
    domain: Domain | None = None,
    log: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "viridis",
    ax: Axes | None = None,
    **kw,
) -> Axes:
    """One column of `smalti.tl.fields` as a map on the node grid.

    Every node is one pixel of the size of the node spacing (``imshow`` with
    its ``extent``, y up as in `domain`); nodes without a value are blank.

    Parameters
    ----------
    fields : pd.DataFrame
        From `smalti.tl.fields`.
    column : str
        A numeric column. ``log_lambda:<block>:<mark>`` holds natural logs:
        it is drawn as ``log10 lambda`` (``log=True``) or ``lambda``.
        Other columns are drawn as ``log10`` of the value with ``log=True``
        (intensities, ``total:<block>``) or as they are.
    domain : Domain, optional
        Draw the boundaries of its compartments.
    log : bool
        Logarithmic colour scale (base 10).
    vmin, vmax : float, optional
        Limits of the colour scale, in the drawn units (e.g. ``log10``); set
        them to share one scale between maps.
    cmap : str
        A sequential colormap.
    ax : Axes, optional
    **kw
        Passed to ``ax.imshow``.

    Returns
    -------
    Axes
        With a colorbar.

    Examples
    --------
    >>> f = smalti.tl.fields(sm)
    >>> smalti.pl.field(f, "log_lambda:cell:TA cells", domain=sm.domain, vmin=-6, vmax=-3)
    """
    if column not in fields.columns:
        raise ValueError(f"unknown column {column!r}")
    v = fields[column]
    import pandas as pd

    if not pd.api.types.is_numeric_dtype(v):
        raise TypeError(f"{column!r} is not numeric; draw the most likely type with pl.dominant")
    v = v.to_numpy(dtype=float)
    if column.startswith("log_lambda:"):
        v = v / np.log(10) if log else np.exp(v)
        label = ("log10 λ" if log else "λ") + " (points / µm²)"
    elif log:
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(v > 0, np.log10(np.where(v > 0, v, 1.0)), np.nan)
        label = f"log10 {column}"
    else:
        label = column
    row, col, extent, shape = _node_grid(fields)
    img = np.full(shape, np.nan)
    img[row, col] = v
    ax = _axes(ax, (6.5, 5.5))
    style = {"cmap": cmap, "vmin": vmin, "vmax": vmax, "interpolation": "nearest"} | kw
    im = ax.imshow(img, extent=extent, origin="lower", **style)
    if domain is not None:
        _outline(ax, domain)
    cb = ax.figure.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label(label, color=TEXT)
    cb.outline.set_visible(False)
    _map_axes(ax, column, extent)
    return ax


def dominant(
    fields: pd.DataFrame,
    block: str,
    *,
    types: Sequence[str] | None = None,
    domain: Domain | None = None,
    ax: Axes | None = None,
    **kw,
) -> Axes:
    """The most likely type of a block at every node (``dominant:<block>`` of `smalti.tl.fields`).

    Colours as in `pattern` with ``color_by="type"``: the slots of
    `CATEGORICAL` go to the coloured types in vocabulary order. Without
    ``types``, the types that are most likely somewhere are coloured if they
    are at most 8; otherwise the 7 most often dominant, the others grey
    (``other``). Pass ``types`` to give several maps the same colours.

    Parameters
    ----------
    fields : pd.DataFrame
        From `smalti.tl.fields`.
    block : str
    types : sequence of str, optional
        Marks of the block to colour (at most 8), in any order.
    domain : Domain, optional
        Draw the boundaries of its compartments.
    ax : Axes, optional
    **kw
        Passed to ``ax.imshow``.

    Returns
    -------
    Axes

    Examples
    --------
    >>> smalti.pl.dominant(smalti.tl.fields(sm), "cell", domain=sm.domain)
    """
    from matplotlib.colors import to_rgba

    column = f"dominant:{block}"
    if column not in fields.columns:
        raise ValueError(f"no column {column!r}; blocks are {fields.attrs.get('blocks')}")
    vals = fields[column].to_numpy(dtype=object)
    vocab = fields.attrs.get("vocab")
    marks = [m for b, m in vocab if b == block] if vocab else sorted({v for v in vals if v})
    counts = {m: int((vals == m).sum()) for m in marks}
    if types is not None:
        unknown = [t for t in types if t not in marks]
        if unknown:
            raise ValueError(f"unknown {block} types {unknown}")
        if len(set(types)) > len(CATEGORICAL):
            raise ValueError(f"at most {len(CATEGORICAL)} types")
        shown = [m for m in marks if m in set(types)]
    else:
        present = [m for m in marks if counts[m]]
        if len(present) <= len(CATEGORICAL):
            shown = present
        else:
            top = sorted(present, key=lambda m: (-counts[m], marks.index(m)))
            shown = [m for m in present if m in set(top[: len(CATEGORICAL) - 1])]
    color = dict(zip(shown, CATEGORICAL))
    row, col, extent, shape = _node_grid(fields)
    img = np.zeros((*shape, 4))
    for m in marks:
        sel = vals == m
        img[row[sel], col[sel]] = to_rgba(color.get(m, OTHER))
    ax = _axes(ax, (7.5, 5.5))
    ax.imshow(img, extent=extent, origin="lower", interpolation="nearest", **kw)
    if domain is not None:
        _outline(ax, domain)
    handles = [_patch(color[m], f"{m} ({counts[m]:,} nodes)") for m in shown if counts[m]]
    n_other = sum(1 for m in marks if m not in color and counts[m])
    if n_other:
        handles.append(_patch(OTHER, f"other ({n_other} types)"))
    _legend(ax, handles, outside=True)
    _map_axes(ax, f"most likely {block} type (trend)", extent)
    return ax


def cluster_colors(k: int) -> list[str]:
    """Colours of clusters ``0 .. k-1``: viridis along the order (the latent PC1).

    As in the workshop paper: ``viridis`` at ``linspace(0.04, 0.96, k)``, so
    neighbouring numbers are neighbouring positions on the leading latent
    axis. `latent_umap` and `clusters_on_section` both use it.
    """
    import matplotlib as mpl
    from matplotlib.colors import to_hex

    cmap = mpl.colormaps["viridis"]
    return [to_hex(cmap(x)) for x in np.linspace(0.04, 0.96, max(int(k), 1))]


def _cluster_handles(clusters: np.ndarray, colors: list[str]) -> list:
    return [_dot(colors[c], f"cluster {c} ({int((clusters == c).sum()):,} nodes)")
            for c in range(len(colors)) if (clusters == c).any()]  # fmt: skip


def latent_umap(
    embedding,
    clusters: np.ndarray,
    *,
    max_points: int | None = 30_000,
    seed: int = 0,
    ax: Axes | None = None,
    **kw,
) -> Axes:
    """The UMAP of the latent field, coloured by cluster (`cluster_colors`, i.e. along PC1).

    Parameters
    ----------
    embedding : np.ndarray or (np.ndarray, np.ndarray)
        From `smalti.tl.latent_umap` (also with ``subsample``).
    clusters : np.ndarray
        (M,) cluster per node from `smalti.tl.latent_clusters`.
    max_points : int or None
        Draw a random subset of at most this many nodes (30 000, as in the
        paper); the legend counts all.
    seed : int
        Seed of the subset.
    ax : Axes, optional
    **kw
        Passed to ``ax.scatter``.

    Returns
    -------
    Axes

    Examples
    --------
    >>> emb = smalti.tl.latent_umap(sm)
    >>> labels, _ = smalti.tl.latent_clusters(sm, embedding=emb)
    >>> smalti.pl.latent_umap(emb, labels)
    """
    clusters = np.asarray(clusters)
    if isinstance(embedding, tuple):
        emb, idx = embedding
        lab = clusters[idx] if len(clusters) != len(emb) else clusters
    else:
        emb, lab = embedding, clusters
    emb = np.asarray(emb)
    if len(emb) != len(lab):
        raise ValueError("embedding and clusters do not match")
    k = int(lab.max()) + 1
    colors = cluster_colors(k)
    keep = np.flatnonzero(lab >= 0)
    if max_points is not None and len(keep) > max_points:
        keep = np.sort(np.random.default_rng(seed).choice(keep, int(max_points), replace=False))
    ax = _axes(ax, (6.5, 5.5))
    style = {"s": 1.2, "linewidths": 0, "alpha": 0.5, "rasterized": True} | kw
    ax.scatter(emb[keep, 0], emb[keep, 1], c=[colors[c] for c in lab[keep]], **style)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(f"latent field: UMAP, {k} clusters (colour = rank along latent PC1)",
                 loc="left", fontsize=10)  # fmt: skip
    _legend(ax, _cluster_handles(lab[lab >= 0], colors), outside=True)
    _style(ax)
    return ax


def clusters_on_section(
    fields: pd.DataFrame,
    clusters: np.ndarray,
    *,
    domain: Domain | None = None,
    pattern: PointPattern | None = None,
    max_points: int = 50_000,
    ax: Axes | None = None,
    **kw,
) -> Axes:
    """The latent clusters on the section: every node a pixel in its cluster's colour.

    The same colours as `latent_umap` (`cluster_colors`). Nodes with cluster
    -1 (outside a subsample) are blank.

    Parameters
    ----------
    fields : pd.DataFrame
        From `smalti.tl.fields` (gives the node positions).
    clusters : np.ndarray
        (M,) cluster per node.
    domain : Domain, optional
        Draw the boundaries of its compartments.
    pattern : PointPattern, optional
        Draw its points on top, small and dark (a random subset of at most
        ``max_points``).
    ax : Axes, optional
    **kw
        Passed to ``ax.imshow``.

    Returns
    -------
    Axes

    Examples
    --------
    >>> smalti.pl.clusters_on_section(sm.fields(), labels, domain=sm.domain)
    """
    from matplotlib.colors import to_rgba

    clusters = np.asarray(clusters)
    if len(clusters) != len(fields):
        raise ValueError("one cluster per node (row of fields) is needed")
    k = int(clusters.max()) + 1
    colors = cluster_colors(k)
    row, col, extent, shape = _node_grid(fields)
    img = np.zeros((*shape, 4))
    for c in range(k):
        sel = clusters == c
        img[row[sel], col[sel]] = to_rgba(colors[c])
    ax = _axes(ax, (7.5, 6.0))
    ax.imshow(img, extent=extent, origin="lower", interpolation="nearest", **kw)
    if domain is not None:
        _outline(ax, domain)
    if pattern is not None:
        idx = np.arange(pattern.n)
        if len(idx) > max_points:
            idx = np.sort(np.random.default_rng(0).choice(idx, max_points, replace=False))
        ax.scatter(pattern.xy[idx, 0], pattern.xy[idx, 1], s=0.3, c=TEXT, linewidths=0,
                   alpha=0.4, rasterized=True, zorder=4)  # fmt: skip
    _legend(ax, _cluster_handles(clusters[clusters >= 0], colors), outside=True)
    _map_axes(ax, "latent clusters on the section (colour = rank along latent PC1)", extent)
    return ax
