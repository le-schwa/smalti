"""Plots of the fitted interaction: `interaction`, `trace`, `compare_interaction`
and `interaction_heatmap`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from smalti.pl._style import (
    AXIS,
    CATEGORICAL,
    LINE_WIDTH,
    TEXT,
    TEXT_2,
    Type,
    _axes,
    _import_matplotlib,
    _resolve_type,
    _style,
)

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from smalti.model.hardcore import HardCore
    from smalti.model.interaction import BasisInteraction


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
    value: str = "mean",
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
        ``stars`` and ``attrs["window"]``, ``attrs["relative"]``), or of
        `smalti.compare.difference` with ``value="delta"``.
    value : str
        The column drawn: ``"mean"`` (default) or ``"delta"`` of a
        `smalti.compare.difference` table (its stars are those of the Welch
        test, the labels come from ``attrs["labels"]``).
    stars : bool
        Draw ``table["stars"]`` into the cells (reproducibility between the
        fits, not biological significance).
    order : {"row_mean", "table"}
        Within each block, sort the types by the row mean of ``value`` in the
        block's own diagonal part, or keep the order of ``table``.
    norm : {"symlog", "linear"}
        ``SymLogNorm(linthresh, -vmax, vmax, base=10)`` or ``TwoSlopeNorm``
        around 0; symmetric in both cases.
    vmax : float, optional
        Colour limit; default the 99.5th percentile of ``|value|`` over all pairs.
    linthresh : float, optional
        Linear range of ``symlog``; default the 75th percentile of ``|value|``
        in the block-diagonal part with the smallest median ``|value|``. Pass
        ``vmax`` and ``linthresh`` to put two heatmaps on one scale
        (`smalti.compare.shared_scale` computes them over several tables).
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

    Two sections on one scale, and their difference:

    >>> scale = smalti.compare.shared_scale(t_tumour, t_healthy)
    >>> smalti.pl.interaction_heatmap(t_tumour, **scale)
    >>> smalti.pl.interaction_heatmap(t_healthy, **scale)
    >>> d = smalti.compare.difference(t_tumour, t_healthy, labels=("E514", "G511"))
    >>> smalti.pl.interaction_heatmap(d, value="delta")
    """
    from matplotlib import patheffects
    from matplotlib.colors import SymLogNorm, TwoSlopeNorm

    need = ["block_a", "mark_a", "block_b", "mark_b", value]
    missing = [c for c in need if c not in table.columns]
    if missing:
        raise ValueError(f"table lacks the columns {missing}; use interaction_strength")
    is_delta = value == "delta" and "labels" in table.attrs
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
        M[i, j] = M[j, i] = getattr(row, value)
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

    from smalti.compare import _scale

    default_vmax, default_linthresh = _scale([table], value)
    vmax = (float(vmax) if vmax is not None else default_vmax) or 1.0
    if linthresh is None and norm == "symlog":
        linthresh = default_linthresh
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
    if is_delta:
        la, lb = table.attrs["labels"]
        name = r"I_\mathrm{rel}" if table.attrs.get("relative") else "I"
        label = rf"$\Delta\,{name}$ ({la} − {lb})"
    elif table.attrs.get("relative"):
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
    if is_delta:
        la, lb = table.attrs["labels"]
        n_a, n_b = int(table[f"n_{la}"].max()), int(table[f"n_{lb}"].max())
        title = f"{la} − {lb}, means of {n_a} and {n_b} fits"
        if has_stars and min(n_a, n_b) > 1:
            title += ("; * q < 0.05, ** q < 0.01, *** q < 0.001 (Welch, BH; against the "
                      "spread between fits)")  # fmt: skip
    else:
        n_fits = int(table["n"].max()) if "n" in table.columns else 1
        title = f"mean of {n_fits} fits" if n_fits > 1 else "one fit"
        if has_stars and n_fits > 1:
            title += "; * q < 0.05, ** q < 0.01, *** q < 0.001 (BH, reproducibility between fits)"
    ax.set_title(title, loc="left", fontsize=9, color=TEXT, pad=fontsize + 10)
    return ax
