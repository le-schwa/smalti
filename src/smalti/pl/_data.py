"""Plots of the data: `pattern` (the points) and `domain` (the label raster)."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.pl._style import (
    _LIGHT_DOMAIN,
    _LIGHT_UNDER,
    CATEGORICAL,
    OTHER,
    POINT_SIZE,
    _axes,
    _dot,
    _legend,
    _lighten,
    _patch,
    _plan,
    _style,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes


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
