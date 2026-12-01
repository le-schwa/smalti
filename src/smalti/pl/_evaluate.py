"""Plot of `smalti.evaluate`: `envelope`, a statistic against simulation envelopes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from smalti.pl._style import CATEGORICAL, LINE_WIDTH, TEXT, TEXT_2, _import_matplotlib, _style

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.figure import Figure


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
