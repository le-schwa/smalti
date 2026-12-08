"""Maps of `smalti.tl`: `field`, `dominant`, `latent_umap` and `clusters_on_section`."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.pl._style import CATEGORICAL, OTHER, TEXT, TEXT_2, _axes, _dot, _legend, _patch, _style

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes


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
    """Colours of clusters ``0`` to ``k - 1``: viridis along the order (the latent PC1).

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
    embedding: np.ndarray | tuple[np.ndarray, np.ndarray],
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
