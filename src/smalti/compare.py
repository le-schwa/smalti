"""Compare the interaction curves ``phi(r)`` of fitted models.

`curves` turns an interaction (or a `GibbsModel`, a `Smalti`, or curves from
elsewhere as a table) into one long table of ``phi`` per unordered type pair;
`compare_curves` lines up two or more of them on a common grid and measures,
per pair, how far the curves are apart (`smalti.pl.compare_interaction` draws
the pairs). `interaction_strength` reduces every curve to one number, its
integral over a window (in µm or in contact diameters), with the spread over
replicate fits; `smalti.pl.interaction_heatmap` shows it for all pairs.
`difference` compares two such tables (two conditions, e.g. tumour against
healthy) pair by pair with a Welch test, `difference_summary` condenses it per
block pair and `shared_scale` puts several heatmaps on one colour scale.

``phi`` is the pair potential before the saturation (which acts on the sum over
the neighbours) and without the hard core. Below the hard-core radius ``r0`` of
a pair no pair is observed and ``phi`` is not identified, so those distances are
left out.

The module loads no torch itself; it only calls ``profile`` of an interaction
that was built already.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from smalti.model.hardcore import HardCore

Type = tuple[str, str]
COLUMNS = ["block_a", "mark_a", "block_b", "mark_b", "r", "phi"]
_N_R = 241
_RTOL, _ATOL = 1e-6, 1e-9  # agreement of the two orders of a pair in a table

__all__ = [
    "compare_curves",
    "curves",
    "difference",
    "difference_summary",
    "interaction_strength",
    "shared_scale",
]


# ----------------------------------------------------------------------
# sources


def _source(obj, hard_core: HardCore | None):
    """``(interaction or None, table or None, hard_core)`` of anything `curves` takes."""
    if isinstance(obj, pd.DataFrame):
        return None, obj, hard_core
    if hasattr(obj, "profile") and hasattr(obj, "vocab") and hasattr(obj, "basis"):
        return obj, None, hard_core  # a BasisInteraction
    if hasattr(obj, "model") and hasattr(obj, "split") and hasattr(obj, "hard_core"):
        return obj.model.interaction, None, obj.hard_core if hard_core is None else hard_core
    if hasattr(obj, "interaction") and hasattr(obj.interaction, "profile"):
        return obj.interaction, None, hard_core  # a GibbsModel
    raise TypeError(
        "expected a BasisInteraction, a GibbsModel, a Smalti or a DataFrame with the "
        f"columns {COLUMNS}, got {type(obj).__name__}"
    )


def _r0(hard_core: HardCore | None, a: Type, b: Type) -> float | None:
    return None if hard_core is None else hard_core.pair_r0(a, b)


def _types_of(inter, table: pd.DataFrame | None) -> list[Type]:
    if inter is not None:
        return [tuple(t) for t in inter.vocab]
    a = set(zip(table.block_a, table.mark_a))
    b = set(zip(table.block_b, table.mark_b))
    return sorted(a | b)


def _r_range(inter, table: pd.DataFrame | None) -> tuple[float, float]:
    if inter is not None:
        return 0.0, float(inter.basis.r_max)
    return float(table.r.min()), float(table.r.max())


# ----------------------------------------------------------------------
# curves


def curves(
    obj: Any,
    r: np.ndarray | Sequence[float] | None = None,
    *,
    hard_core: HardCore | None = None,
) -> pd.DataFrame:
    """``phi(r)`` of every unordered type pair, as one long table.

    Parameters
    ----------
    obj : BasisInteraction, GibbsModel, Smalti or pd.DataFrame
        An interaction (also a `PinnedInteraction`), a `GibbsModel` (its
        interaction), a `Smalti` (its interaction; ``hard_core`` defaults to
        ``sm.hard_core``), or a table in the format below, which is checked and
        normalised: each pair once, ordered by ``(block, mark)``, the two
        orders ``(a, b)`` and ``(b, a)`` merged (they must agree).
    r : array of float, optional
        Distances in µm; default ``linspace(0, basis.r_max, 241)``. Not used
        for a table, which keeps its own distances.
    hard_core : HardCore, optional
        A pair with a radius (`HardCore.pair_r0`) keeps only ``r >= r0``, with
        a row at ``r0`` itself (for a table: interpolated, if ``r0`` lies
        inside its distances).

    Returns
    -------
    pd.DataFrame
        Columns ``block_a, mark_a, block_b, mark_b, r, phi`` (``r`` and ``phi``
        float64), one row per pair and distance. For an interaction the pairs
        have ``a <= b`` in vocabulary order, the diagonal included; ``phi`` is
        ``interaction.profile(r)``, before the saturation.

    Raises
    ------
    TypeError
        For an object of another kind.
    ValueError
        For a table with missing columns, non-finite values, or two orders of
        a pair that disagree.

    Examples
    --------
    >>> smalti.compare.curves(sm).query("mark_a == 'Duncaniella' and mark_b == 'Duncaniella'")
    """
    inter, table, hard_core = _source(obj, hard_core)
    if table is not None:
        return _apply_hard_core(_normalise(table), hard_core)
    r = np.linspace(0.0, float(inter.basis.r_max), _N_R) if r is None else np.asarray(r, float)
    r = np.unique(r.ravel())
    vocab = [tuple(t) for t in inter.vocab]
    ia, ib = np.triu_indices(len(vocab))
    r0 = np.array(
        [np.nan if (x := _r0(hard_core, vocab[i], vocab[j])) is None else x for i, j in zip(ia, ib)]
    )
    extra = r0[np.isfinite(r0) & (r0 >= r.min()) & (r0 <= r.max())]
    r_all = np.unique(np.concatenate([r, extra]))
    phi = np.asarray(inter.profile(r_all), dtype=np.float64)[:, ia, ib]  # (n, P)
    on_grid = np.isin(r_all, r)
    keep = np.where(
        np.isfinite(r0)[None, :],
        (r_all[:, None] >= r0[None, :]) & (on_grid[:, None] | (r_all[:, None] == r0[None, :])),
        on_grid[:, None],
    )
    rows, cols = np.nonzero(keep.T)  # pair-major
    blocks = np.array([t[0] for t in vocab], dtype=object)
    marks = np.array([t[1] for t in vocab], dtype=object)
    return pd.DataFrame(
        {
            "block_a": blocks[ia[rows]],
            "mark_a": marks[ia[rows]],
            "block_b": blocks[ib[rows]],
            "mark_b": marks[ib[rows]],
            "r": r_all[cols],
            "phi": phi[cols, rows],
        }
    )


def _normalise(table: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"the table lacks the columns {missing}; expected {COLUMNS}")
    t = table[COLUMNS].copy()
    for c in ("block_a", "mark_a", "block_b", "mark_b"):
        t[c] = t[c].astype(str).astype(object)
    t["r"] = t["r"].astype(np.float64)
    t["phi"] = t["phi"].astype(np.float64)
    if not np.isfinite(t[["r", "phi"]].to_numpy()).all():
        raise ValueError("the table has non-finite r or phi")
    a = list(zip(t.block_a, t.mark_a))
    b = list(zip(t.block_b, t.mark_b))
    flip = np.array([x > y for x, y in zip(a, b)], dtype=bool)
    if flip.any():
        t.loc[flip, ["block_a", "mark_a", "block_b", "mark_b"]] = t.loc[
            flip, ["block_b", "mark_b", "block_a", "mark_a"]
        ].to_numpy()
    key = ["block_a", "mark_a", "block_b", "mark_b", "r"]
    g = t.groupby(key, sort=True).phi
    lo, hi = g.min(), g.max()
    bad = ~np.isclose(lo.to_numpy(), hi.to_numpy(), rtol=_RTOL, atol=_ATOL)
    if bad.any():
        ex = lo.index[np.flatnonzero(bad)[0]]
        raise ValueError(
            f"{int(bad.sum())} (pair, r) have different phi in the two orders of the pair, "
            f"e.g. {ex}"
        )
    return g.first().reset_index()[COLUMNS]


def _apply_hard_core(t: pd.DataFrame, hard_core: HardCore | None) -> pd.DataFrame:
    if hard_core is None:
        return t
    parts = []
    for (ba, ma, bb, mb), g in t.groupby(["block_a", "mark_a", "block_b", "mark_b"], sort=False):
        r0 = _r0(hard_core, (ba, ma), (bb, mb))
        if r0 is None:
            parts.append(g)
            continue
        kept = g[g.r >= r0]
        if g.r.min() < r0 < g.r.max() and not (g.r == r0).any():
            at = float(np.interp(r0, g.r.to_numpy(), g.phi.to_numpy()))
            row = pd.DataFrame([[ba, ma, bb, mb, r0, at]], columns=COLUMNS)
            kept = pd.concat([row, kept])
        parts.append(kept)
    out = pd.concat(parts, ignore_index=True) if parts else t.iloc[:0]
    return out.sort_values(["block_a", "mark_a", "block_b", "mark_b", "r"], ignore_index=True)


# ----------------------------------------------------------------------
# comparison


def _key(a: Type, b: Type) -> tuple[Type, Type]:
    """The unordered pair, ordered by (block, mark)."""
    return (a, b) if a <= b else (b, a)


def _prepare(models: Mapping[str, object], r, hard_core):
    """Per model: types, range, the pair -> r0 rule and the curves (on a grid with the r0s).

    Returns ``(names, common types, grid, per-model curves dict, per-model r0 function)``.
    """
    if not isinstance(models, Mapping) or len(models) < 2:
        raise ValueError("models must map at least two names to models or curves")
    names = list(models)
    src = {m: _source(obj, hard_core) for m, obj in models.items()}
    tables = {m: _normalise(t) if t is not None else None for m, (_, t, _) in src.items()}

    types = {m: set(_types_of(i, tables[m])) for m, (i, _, _) in src.items()}
    common = set.intersection(*types.values())
    missing = set.union(*types.values()) - common
    if missing:
        ex = ", ".join(f"{b}:{k}" for b, k in sorted(missing)[:5])
        warnings.warn(
            f"{len(missing)} types are not in every model and are left out, e.g. {ex}",
            UserWarning,
            stacklevel=3,
        )
    if not common:
        raise ValueError("the models have no type in common")

    ranges = [_r_range(i, tables[m]) for m, (i, _, _) in src.items()]
    lo, hi = max(x for x, _ in ranges), min(y for _, y in ranges)
    if not lo < hi:
        raise ValueError(f"the models have no common range of r (from {lo:g} to {hi:g} µm)")
    if r is None:
        grid = np.linspace(lo, hi, _N_R)
    else:
        grid = np.unique(np.asarray(r, float).ravel())
        grid = grid[(grid >= lo) & (grid <= hi)]
        if len(grid) < 2:
            raise ValueError(f"fewer than two of r lie in the common range [{lo:g}, {hi:g}] µm")

    hcs = {m: s[2] for m, s in src.items()}
    ctypes = sorted(common)
    pairs = [_key(a, b) for a, b in itertools.combinations_with_replacement(ctypes, 2)]
    pair_r0 = {}
    for p in pairs:
        vals = [x for m in names if (x := _r0(hcs[m], *p)) is not None]
        pair_r0[p] = max(vals) if vals else None
    r0s = np.array(sorted({x for x in pair_r0.values() if x is not None}))
    dense = np.unique(np.concatenate([grid, r0s[(r0s > lo) & (r0s < hi)]]))

    per_model = {}
    for m in names:
        inter, _, hc = src[m]
        c = curves(inter, dense, hard_core=hc) if inter is not None else tables[m]
        d = {}
        for (ba, ma, bb, mb), g in c.groupby(["block_a", "mark_a", "block_b", "mark_b"]):
            k = _key((ba, ma), (bb, mb))
            if k[0] in common and k[1] in common:
                d[k] = (g.r.to_numpy(), g.phi.to_numpy())
        per_model[m] = d
    return names, ctypes, grid, pairs, pair_r0, per_model


def _on(r_model: np.ndarray, phi: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``phi`` at ``x`` by linear interpolation (``x`` inside ``r_model``)."""
    return np.interp(x, r_model, phi)


def compare_curves(
    models: Mapping[str, object],
    *,
    r: np.ndarray | Sequence[float] | None = None,
    hard_core: HardCore | None = None,
    ref: str | None = None,
) -> pd.DataFrame:
    """How far apart the curves of two or more models are, per type pair.

    Parameters
    ----------
    models : mapping of str to model or curves
        At least two; each anything `curves` takes. Only the pairs of types
        that every model has are compared (the others are named once in a
        `UserWarning`).
    r : array of float, optional
        The common grid; default ``linspace(lo, hi, 241)`` over the common
        range of all models (from the largest smallest ``r`` to the smallest
        ``r_max``). Distances outside that range are dropped: a curve is never
        extrapolated. Table curves are interpolated linearly.
    hard_core : HardCore, optional
        Applies to every model (a `Smalti` uses its own without it). The valid
        range of a pair is ``r >= `` the largest ``r0`` of that pair over the
        models, with ``r0`` itself as the first distance.
    ref : str, optional
        Compare every model with this one only; default every pair of models.

    Returns
    -------
    pd.DataFrame
        One row per (type pair, model pair), columns ``block_a, mark_a,
        block_b, mark_b, model_1, model_2, distance, max_abs_diff, r_at_max,
        norm_1, norm_2, r0``, sorted by ``distance``, largest first. With ``d =
        phi_1 - phi_2`` on the valid range: ``distance = sqrt(trapezoid(d^2))``,
        ``max_abs_diff = max |d|`` at ``r_at_max``, ``norm_i =
        sqrt(trapezoid(phi_i^2))``, ``r0`` the start of the valid range (NaN
        without a hard core). The types of a pair are ordered by
        ``(block, mark)``.

    Raises
    ------
    ValueError
        For fewer than two models, an unknown ``ref``, no common types or no
        common range.

    Examples
    --------
    >>> smalti.compare.compare_curves({"linear": sm_lin, "embedding": sm_emb}).head(10)
    """
    if ref is not None and ref not in models:
        raise ValueError(f"ref {ref!r} is not one of the models {list(models)}")
    names, _, grid, pairs, pair_r0, per = _prepare(models, r, hard_core)
    combos = (
        [(ref, m) for m in names if m != ref]
        if ref is not None
        else list(itertools.combinations(names, 2))
    )
    rows = []
    for p in pairs:
        if any(p not in per[m] for m in names):
            continue
        r0 = pair_r0[p]
        x = grid if r0 is None else np.unique(np.concatenate([[r0], grid[grid > r0]]))
        x = x[(x >= grid[0]) & (x <= grid[-1])]
        on = {m: _on(*per[m][p], x) for m in names} if len(x) else {}
        for m1, m2 in combos:
            row = {
                "block_a": p[0][0],
                "mark_a": p[0][1],
                "block_b": p[1][0],
                "mark_b": p[1][1],
                "model_1": m1,
                "model_2": m2,
                "r0": np.nan if r0 is None else float(r0),
            }
            if len(x) < 2:
                row |= dict.fromkeys(["distance", "max_abs_diff", "r_at_max", "norm_1", "norm_2"],
                                     np.nan)  # fmt: skip
            else:
                d = on[m1] - on[m2]
                i = int(np.argmax(np.abs(d)))
                row |= {
                    "distance": float(np.sqrt(np.trapezoid(d**2, x))),
                    "max_abs_diff": float(abs(d[i])),
                    "r_at_max": float(x[i]),
                    "norm_1": float(np.sqrt(np.trapezoid(on[m1] ** 2, x))),
                    "norm_2": float(np.sqrt(np.trapezoid(on[m2] ** 2, x))),
                }
            rows.append(row)
    cols = ["block_a", "mark_a", "block_b", "mark_b", "model_1", "model_2", "distance",
            "max_abs_diff", "r_at_max", "norm_1", "norm_2", "r0"]  # fmt: skip
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values("distance", ascending=False, kind="stable", na_position="last",
                           ignore_index=True)  # fmt: skip


# ----------------------------------------------------------------------
# strength of the interaction in a window


def _size_of(types: Sequence[Type], sizes: Mapping) -> dict[Type, float]:
    """Radius per type from keys ``(block, mark)``, a unique mark name or a block name."""
    marks = [t[1] for t in types]
    blocks = {t[0] for t in types}
    by_type, by_block = {}, {}
    for k, v in sizes.items():
        if isinstance(k, tuple):
            t = tuple(k)
            if t not in types:
                raise ValueError(f"sizes: unknown type {t!r}")
            by_type[t] = float(v)
        elif marks.count(k) == 1:
            by_type[types[marks.index(k)]] = float(v)
        elif marks.count(k) > 1:
            hits = [t for t in types if t[1] == k]
            raise ValueError(f"sizes: mark {k!r} is in several blocks: {hits}; give (block, mark)")
        elif k in blocks:
            by_block[k] = float(v)
        else:
            raise ValueError(f"sizes: {k!r} is neither a type, a mark nor a block")
    out = {t: by_type.get(t, by_block.get(t[0])) for t in types}
    missing = [t for t, v in out.items() if v is None]
    if missing:
        raise ValueError(f"sizes has no radius for {len(missing)} types: {missing}")
    bad = {t: v for t, v in out.items() if not (np.isfinite(v) and v > 0)}
    if bad:
        raise ValueError(f"sizes must be finite and > 0, got {bad}")
    return out


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values of ``p`` (NaN stays NaN)."""
    q = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if not len(ok):
        return q
    pv = p[ok]
    o = np.argsort(pv, kind="stable")
    m = len(pv)
    adj = pv[o] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.clip(adj, 0.0, 1.0)
    q[ok] = out
    return q


def interaction_strength(
    models: Any,
    *,
    window: tuple[float, float] | None = None,
    sizes: Mapping | None = None,
    hard_core: HardCore | None = None,
    n_x: int = 400,
) -> pd.DataFrame:
    """The integral of ``phi`` over a window, per type pair, over replicate fits.

    Without ``sizes`` the window is in µm, ``I = int_lo^hi phi(r) dr``. With
    ``sizes`` (the size-relative ``I_rel``) it is in contact diameters: with
    ``s = rho_c + rho_c'``,

        I_rel = int_lo^hi phi(x * s) dx = (1 / s) * int_{lo s}^{hi s} phi(r) dr,

    so every pair is integrated over the same number of contact diameters (and
    the blocks over different physical distances).

    The spread is over the replicates (e.g. subsampling draws or refits of the
    same model on the same data): ``t = mean / sem`` and its p and q measure
    the reproducibility between the fits, not biological significance, and
    cannot see a bias that all fits share.

    Parameters
    ----------
    models : model or curves, or a sequence of them
        One object `curves` takes, or a list of replicate fits; all must have
        the same types.
    window : tuple of float, optional
        ``(lo, hi)``; required without ``sizes`` (in µm), default ``(1, 5)``
        with ``sizes`` (in contact diameters).
    sizes : mapping, optional
        Radius ``rho`` in µm per type; keys ``(block, mark)``, a mark name that
        is unique, or a block name (a type before its block). Every type needs
        one.
    hard_core : HardCore, optional
        The window of a pair must start at or after its ``r0`` (a `Smalti`
        uses its own without it).
    n_x : int
        Points of the trapezoidal rule across the window; ``phi`` of a model is
        evaluated there with ``profile``, a table is interpolated linearly.

    Returns
    -------
    pd.DataFrame
        One row per unordered pair (the diagonal included; ``a <= b`` in the
        order of the types of the first model), columns ``block_a, mark_a,
        block_b, mark_b, size_sum, r_lo, r_hi, mean, sd, sem, n, t, p, q,
        stars``: ``size_sum`` is ``s`` (NaN without ``sizes``), ``r_lo, r_hi``
        the window in µm, ``sd`` with ``ddof=1``, ``sem = sd / sqrt(n)``, ``p``
        two-sided with ``n - 1`` degrees of freedom, ``q`` Benjamini-Hochberg
        over all pairs, ``stars`` ``"***"``, ``"**"``, ``"*"`` for ``q <``
        0.001, 0.01, 0.05. With one fit ``sd`` to ``q`` are NaN and ``stars``
        empty. ``attrs["window"]`` and ``attrs["relative"]`` describe the
        window.

    Raises
    ------
    ValueError
        Without a window (and ``sizes``), for replicates with other types, a
        type without a size, or a window that reaches beyond ``r_max`` (or the
        distances of a table) or into the hard core.

    Examples
    --------
    >>> smalti.compare.interaction_strength(fits, sizes={"cell": 8.0, "microbe": 2.0})
    >>> smalti.compare.interaction_strength(sm, window=(20, 120))
    """
    from scipy import stats

    reps = list(models) if isinstance(models, (list, tuple)) else [models]
    if not reps:
        raise ValueError("models is empty")
    relative = sizes is not None
    if window is None:
        if not relative:
            raise ValueError("window is required without sizes, e.g. window=(20, 120) (µm)")
        window = (1.0, 5.0)
    lo, hi = (float(window[0]), float(window[1]))
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 <= lo < hi):
        raise ValueError(f"window must be (lo, hi) with 0 <= lo < hi, got {window!r}")
    if int(n_x) < 2:
        raise ValueError(f"n_x must be >= 2, got {n_x!r}")

    src = [_source(obj, hard_core) for obj in reps]
    tables = [None if t is None else _normalise(t) for _, t, _ in src]
    types = _types_of(src[0][0], tables[0])
    for k, (inter, _, _) in enumerate(src[1:], start=1):
        other = _types_of(inter, tables[k])
        if set(other) != set(types):
            diff = sorted(set(other) ^ set(types))[:5]
            raise ValueError(f"replicate {k} has other types than replicate 0, e.g. {diff}")
    rho = _size_of(types, sizes) if relative else None
    ia, ib = np.triu_indices(len(types))
    s = np.array([rho[types[i]] + rho[types[j]] for i, j in zip(ia, ib)]) if relative else (
        np.ones(len(ia)))  # fmt: skip
    xs = np.linspace(lo, hi, int(n_x))

    vals = np.empty((len(reps), len(ia)))
    for k, (inter, _, hc) in enumerate(src):
        r_max = None if inter is None else float(inter.basis.r_max)
        groups = None if tables[k] is None else dict(
            iter(tables[k].groupby(["block_a", "mark_a", "block_b", "mark_b"])))  # fmt: skip
        cache: dict[float, np.ndarray] = {}
        index = None if inter is None else {tuple(t): n for n, t in enumerate(inter.vocab)}
        for p, (i, j) in enumerate(zip(ia, ib)):
            a, b = types[i], types[j]
            r = xs * s[p]
            r0 = _r0(hc, a, b)
            if groups is not None:
                kk = _key(a, b)
                g = groups[(kk[0][0], kk[0][1], kk[1][0], kk[1][1])]
                r_min, r_top = float(g.r.min()), float(g.r.max())
            else:
                r_min, r_top = 0.0, r_max
            if r[-1] > r_top + 1e-9 or r[0] < r_min - 1e-9:
                raise ValueError(
                    f"{a} x {b}: the window {r[0]:.4g} to {r[-1]:.4g} µm is not inside "
                    f"{r_min:g} to {r_top:g} µm of replicate {k}"
                )
            if r0 is not None and r[0] < r0 - 1e-9:
                raise ValueError(
                    f"{a} x {b}: the window starts at {r[0]:.4g} µm, inside the hard core "
                    f"(r0 = {r0:g} µm); raise its lower end"
                )
            if groups is not None:
                y = np.interp(r, g.r.to_numpy(), g.phi.to_numpy())
            else:
                if s[p] not in cache:
                    cache[s[p]] = np.asarray(inter.profile(r), dtype=np.float64)
                y = cache[s[p]][:, index[a], index[b]]
            vals[k, p] = np.trapezoid(y, xs)

    n = len(reps)
    mean = vals.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        if n > 1:
            sd = vals.std(axis=0, ddof=1)
            sem = sd / np.sqrt(n)
            t = mean / sem
            p = 2.0 * stats.t.sf(np.abs(t), n - 1)
        else:
            sd = sem = t = p = np.full(len(ia), np.nan)
    q = _bh(p)
    stars = np.where(q < 0.001, "***", np.where(q < 0.01, "**", np.where(q < 0.05, "*", "")))
    out = pd.DataFrame(
        {
            "block_a": [types[i][0] for i in ia],
            "mark_a": [types[i][1] for i in ia],
            "block_b": [types[j][0] for j in ib],
            "mark_b": [types[j][1] for j in ib],
            "size_sum": s if relative else np.nan,
            "r_lo": lo * s,
            "r_hi": hi * s,
            "mean": mean,
            "sd": sd,
            "sem": sem,
            "n": n,
            "t": t,
            "p": p,
            "q": q,
            "stars": stars,
        }
    )
    out.attrs["window"] = (lo, hi)
    out.attrs["relative"] = relative
    return out


def _resolve(types: Sequence[Type], t) -> Type:
    """``(block, mark)`` of ``t`` among ``types`` (a type or a unique mark name)."""
    if isinstance(t, str):
        hits = [v for v in types if v[1] == t]
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise ValueError(f"unknown mark {t!r}; give a type as (block, mark)")
        raise ValueError(f"mark {t!r} is in several blocks: {hits}; give (block, mark)")
    t = tuple(t)
    if t not in types:
        raise ValueError(f"unknown type {t!r}; types are (block, mark) of every model")
    return t


# ----------------------------------------------------------------------
# two conditions


def _stars(q: np.ndarray) -> np.ndarray:
    return np.where(q < 0.001, "***", np.where(q < 0.01, "**", np.where(q < 0.05, "*", "")))


def _pair_keys(t: pd.DataFrame) -> list[tuple[Type, Type]]:
    return [_key((ba, ma), (bb, mb))
            for ba, ma, bb, mb in zip(t.block_a, t.mark_a, t.block_b, t.mark_b)]  # fmt: skip


def _types_in(t: pd.DataFrame) -> list[Type]:
    return list(dict.fromkeys([*zip(t.block_a, t.mark_a), *zip(t.block_b, t.mark_b)]))


def difference(
    a: pd.DataFrame, b: pd.DataFrame, *, labels: tuple[str, str] = ("a", "b")
) -> pd.DataFrame:
    r"""Pair by pair difference of two `interaction_strength` tables, with a Welch test.

    For every unordered type pair in both tables (matched by name, in any order
    of the pair and of the rows):

    .. math:: \Delta I = \bar I_a - \bar I_b, \qquad
              se = \sqrt{sem_a^2 + sem_b^2}, \qquad t = \Delta I / se,

    with the Welch-Satterthwaite degrees of freedom ``df = se^4 / (sem_a^4 /
    (n_a - 1) + sem_b^4 / (n_b - 1))``, ``p`` two-sided from the t
    distribution, ``q`` Benjamini-Hochberg over the common pairs and ``stars``
    ``"***"``, ``"**"``, ``"*"`` for ``q <`` 0.001, 0.01, 0.05.

    What the stars mean, and what not: they say that the difference is larger
    than the spread between the replicate fits of the two sections (refits or
    subsampling draws), a lower bound of the uncertainty. They are not
    biological significance: with one section per condition the condition is
    not separated from the section, and a bias that all fits of a section
    share is invisible. The interaction also depends on the density (``S`` is
    a sum over the neighbours); as a control, thin the denser side to the
    density of the other (the cells with `smalti.pp.subsample`, the hard core
    held fixed) and repeat the comparison.

    Parameters
    ----------
    a, b : pd.DataFrame
        Results of `interaction_strength`, with the same window
        (``attrs["window"]`` and ``attrs["relative"]``). With a relative
        window the sizes may differ (each section with its own cell sizes);
        both ``size_sum`` are kept.
    labels : (str, str)
        Names of the two sides, used in the column names and the heatmap.

    Returns
    -------
    pd.DataFrame
        One row per common pair, in the order of ``a``: ``block_a, mark_a,
        block_b, mark_b, mean_<a>, mean_<b>, delta, se, t, df, p, q, stars,
        n_<a>, n_<b>, size_sum_<a>, size_sum_<b>, r_lo_<a>, r_hi_<a>,
        r_lo_<b>, r_hi_<b>``. With fewer than two fits on a side, ``se`` to
        ``q`` are NaN and ``stars`` empty. ``attrs``: ``window``,
        ``relative``, ``labels``, ``only_a`` and ``only_b`` (the types in one
        table only).

    Raises
    ------
    ValueError
        For different windows, equal labels or missing columns.

    Warns
    -----
    UserWarning
        If some types are in one table only (their pairs are left out), or if
        ``sem`` is 0 on both sides of a pair (``t`` is NaN there).

    Examples
    --------
    >>> ta = smalti.compare.interaction_strength(fits_tumour, sizes=sizes_tumour)
    >>> tb = smalti.compare.interaction_strength(fits_healthy, sizes=sizes_healthy)
    >>> d = smalti.compare.difference(ta, tb, labels=("E514", "G511"))
    >>> smalti.compare.difference_summary(d)
    """
    from scipy import stats

    la, lb = (str(labels[0]), str(labels[1]))
    if la == lb:
        raise ValueError(f"labels must differ, got {labels!r}")
    need = ["block_a", "mark_a", "block_b", "mark_b", "mean", "sem", "n", "size_sum", "r_lo",
            "r_hi"]  # fmt: skip
    for name, t in ((la, a), (lb, b)):
        missing = [c for c in need if c not in t.columns]
        if missing:
            raise ValueError(
                f"table {name!r} lacks the columns {missing}; use interaction_strength"
            )
    wa, wb = a.attrs.get("window"), b.attrs.get("window")
    ra, rb = a.attrs.get("relative"), b.attrs.get("relative")
    if wa is None or wb is None or ra is None or rb is None:
        raise ValueError("both tables need attrs['window'] and attrs['relative'] "
                         "(results of interaction_strength)")  # fmt: skip
    if tuple(wa) != tuple(wb) or bool(ra) != bool(rb):
        kind = {True: "contact diameters", False: "µm"}
        raise ValueError(
            f"the tables have different windows: {tuple(wa)} {kind[bool(ra)]} ({la}) against "
            f"{tuple(wb)} {kind[bool(rb)]} ({lb}); compute both with the same window"
        )
    types_a, types_b = _types_in(a), _types_in(b)
    only_a = [t for t in types_a if t not in set(types_b)]
    only_b = [t for t in types_b if t not in set(types_a)]
    if only_a or only_b:
        warnings.warn(
            f"types in one table only are left out: {len(only_a)} only in {la!r} "
            f"(e.g. {only_a[:3]}), {len(only_b)} only in {lb!r} (e.g. {only_b[:3]})",
            stacklevel=2,
        )
    rows_b = {k: i for i, k in enumerate(_pair_keys(b))}
    keep_a, keep_b = [], []
    for i, k in enumerate(_pair_keys(a)):
        if k in rows_b:
            keep_a.append(i)
            keep_b.append(rows_b[k])
    A, B = a.iloc[keep_a].reset_index(drop=True), b.iloc[keep_b].reset_index(drop=True)
    mean_a, mean_b = A["mean"].to_numpy(float), B["mean"].to_numpy(float)
    sem_a, sem_b = A["sem"].to_numpy(float), B["sem"].to_numpy(float)
    n_a, n_b = A["n"].to_numpy(float), B["n"].to_numpy(float)
    delta = mean_a - mean_b
    ok = (n_a >= 2) & (n_b >= 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.where(ok, np.sqrt(sem_a**2 + sem_b**2), np.nan)
        zero = ok & (se == 0)
        t = np.where(ok & ~zero, delta / se, np.nan)
        df = np.where(ok & ~zero,
                      se**4 / (sem_a**4 / (n_a - 1) + sem_b**4 / (n_b - 1)), np.nan)  # fmt: skip
        p = np.where(np.isfinite(t), 2.0 * stats.t.sf(np.abs(t), df), np.nan)
    if zero.any():
        warnings.warn(
            f"{int(zero.sum())} pairs have sem = 0 on both sides (identical fits); their t is NaN",
            stacklevel=2,
        )
    q = _bh(p)
    out = pd.DataFrame(
        {
            "block_a": A.block_a, "mark_a": A.mark_a, "block_b": A.block_b, "mark_b": A.mark_b,
            f"mean_{la}": mean_a, f"mean_{lb}": mean_b,
            "delta": delta, "se": se, "t": t, "df": df, "p": p, "q": q, "stars": _stars(q),
            f"n_{la}": A["n"].to_numpy(), f"n_{lb}": B["n"].to_numpy(),
            f"size_sum_{la}": A.size_sum.to_numpy(), f"size_sum_{lb}": B.size_sum.to_numpy(),
            f"r_lo_{la}": A.r_lo.to_numpy(), f"r_hi_{la}": A.r_hi.to_numpy(),
            f"r_lo_{lb}": B.r_lo.to_numpy(), f"r_hi_{lb}": B.r_hi.to_numpy(),
        }
    )  # fmt: skip
    out.attrs = {"window": tuple(wa), "relative": bool(ra), "labels": (la, lb),
                 "only_a": only_a, "only_b": only_b}  # fmt: skip
    return out


def difference_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per block pair (cell x cell, cell x microbe, ...), a summary of `difference`.

    Columns: ``n_pairs``, ``mean_delta``, ``share_negative`` (delta < 0),
    ``n_q05`` (pairs with ``q < 0.05``), ``median_abs_t`` (median of ``|delta|
    / se``), ``spearman`` (rank correlation of the two means over the pairs)
    and ``share_same_sign`` (the two means have the same sign). One row per
    block pair, in the order of the table, and a row ``"all"``.

    Examples
    --------
    >>> smalti.compare.difference_summary(smalti.compare.difference(ta, tb, labels=("T", "H")))
    """
    from scipy import stats

    labels = table.attrs.get("labels")
    if labels is None:
        raise ValueError("table must come from difference (attrs['labels'])")
    ma, mb = f"mean_{labels[0]}", f"mean_{labels[1]}"
    blocks = list(dict.fromkeys([*table.block_a, *table.block_b]))
    order = {b: i for i, b in enumerate(blocks)}
    key = [" x ".join(sorted((x, y), key=order.get)) for x, y in zip(table.block_a, table.block_b)]
    groups = [(k, np.asarray(key) == k) for k in dict.fromkeys(key)]
    groups.append(("all", np.ones(len(table), dtype=bool)))
    rows = []
    for name, sel in groups:
        g = table[sel]
        a, b = g[ma].to_numpy(float), g[mb].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.abs(g.delta.to_numpy(float)) / g.se.to_numpy(float)
        ratio = ratio[np.isfinite(ratio)]
        rho = stats.spearmanr(a, b).statistic if len(g) >= 2 else np.nan
        rows.append({
            "block_pair": name,
            "n_pairs": len(g),
            "mean_delta": float(g.delta.mean()),
            "share_negative": float((g.delta < 0).mean()),
            "n_q05": int((g.q < 0.05).sum()),
            "median_abs_t": float(np.median(ratio)) if len(ratio) else np.nan,
            "spearman": float(rho),
            "share_same_sign": float((np.sign(a) == np.sign(b)).mean()),
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("block_pair")


def _scale(tables: Sequence[pd.DataFrame], value: str) -> tuple[float, float]:
    """``(vmax, linthresh)`` of `smalti.pl.interaction_heatmap` over all ``tables``.

    ``vmax`` the 99.5th percentile of ``|value|`` over all pairs (1 if 0);
    ``linthresh`` the 75th percentile of ``|value|`` in the block-diagonal part
    (pairs within one block) with the smallest median ``|value|`` (1e-3 if 0).
    """
    for t in tables:
        if value not in t.columns:
            raise ValueError(f"a table has no column {value!r}")
    allv = np.concatenate([np.abs(t[value].to_numpy(dtype=float)) for t in tables])
    allv = allv[np.isfinite(allv)]
    vmax = float(np.percentile(allv, 99.5)) or 1.0
    parts: dict[str, list[np.ndarray]] = {}
    for t in tables:
        same = (t.block_a == t.block_b).to_numpy()
        for blk in dict.fromkeys(t.block_a[same]):
            sel = same & (t.block_a == blk).to_numpy()
            parts.setdefault(blk, []).append(np.abs(t[value].to_numpy(dtype=float)[sel]))
    pooled = [np.concatenate(v) for v in parts.values()]
    pooled = [p[np.isfinite(p)] for p in pooled if np.isfinite(p).any()]
    quiet = min(pooled, key=np.median) if pooled else allv
    linthresh = float(np.percentile(quiet, 75)) or 1e-3
    return vmax, linthresh


def shared_scale(*tables: pd.DataFrame, value: str = "mean") -> dict[str, float]:
    """One colour scale for several heatmaps: ``vmax`` and ``linthresh`` over all tables.

    The same rule as `smalti.pl.interaction_heatmap` uses for one table, over
    the pairs of all ``tables`` together.

    Examples
    --------
    >>> scale = smalti.compare.shared_scale(ta, tb)
    >>> smalti.pl.interaction_heatmap(ta, **scale); smalti.pl.interaction_heatmap(tb, **scale)
    """
    if not tables:
        raise ValueError("give at least one table")
    vmax, linthresh = _scale(tables, value)
    return {"vmax": vmax, "linthresh": linthresh}
