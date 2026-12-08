"""Simulations of a fitted model and global envelopes of a summary statistic.

`simulate_many` draws independent patterns from a `Smalti` (birth-death
chains, optionally in parallel processes). `envelope` computes a statistic of
`smalti.evaluate.stats` on the observed pattern and on the simulations, and
gives per pair of types the pointwise and the global rank envelope with the
global rank envelope test (`rank_envelope_test`, Myllymäki et al. 2017),
adjusted over the pairs with Benjamini-Hochberg.

(The module is called ``envelopes`` so that ``smalti.evaluate.envelope`` stays
the function: importing a submodule of the same name would shadow it.)

References
----------
Myllymäki, M., Mrkvička, T., Grabarnik, P., Seijo, H. & Hahn, U. (2017).
Global envelope tests for spatial processes. *JRSS B* 79, 381-404.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from smalti.data.pattern import PointPattern

KEYS = ["statistic", "type_a", "type_b", "correction"]
#: relative change of the point count over the second half of a chain above
#: which `simulate_many` warns
TREND_TOL = 0.03

__all__ = ["envelope", "rank_envelope_test", "resolve_jobs", "simulate_many"]


# ----------------------------------------------------------------------
# simulation

_WORKER: dict = {}


def _init_worker(model, args) -> None:

    from smalti import set_threads

    set_threads(default=1)  # SMALTI_THREADS, if set
    hc = args.get("hard_core")
    if isinstance(hc, tuple):  # sent as (r0, penalty): HardCore holds a mapping proxy
        from smalti.model.hardcore import HardCore

        args = args | {"hard_core": HardCore(*hc)}
    _WORKER["model"], _WORKER["args"] = model, args


def _draw(seed_seq: np.random.SeedSequence, model=None, args=None):
    from smalti.model.simulate import birth_death

    model = _WORKER["model"] if model is None else model
    args = _WORKER["args"] if args is None else args
    return birth_death(model, rng=np.random.default_rng(seed_seq), **args)


def _trend(trace: pd.DataFrame) -> float:
    """Relative change of ``n`` over the second half of the chain (two quarter means)."""
    half = trace[trace.sweep >= trace.sweep.max() / 2].n.to_numpy(dtype=float)
    if len(half) < 4 or half.mean() <= 0:
        return 0.0
    q1, q2 = np.array_split(half, 2)
    return float((q2.mean() - q1.mean()) / half.mean())


def resolve_jobs(n_jobs: int | None, n_tasks: int) -> int:
    """Processes for ``n_tasks`` simulations.

    ``n_jobs`` if given; else the environment variable ``SMALTI_JOBS``, if
    set; else every available core (`smalti.available_cores`). Never more than
    ``n_tasks`` and at least 1.
    """
    import os

    if n_jobs is None:
        env = os.environ.get("SMALTI_JOBS")
        if env:
            n_jobs = int(env)
        else:
            from smalti import available_cores

            n_jobs = available_cores()
    return max(1, min(int(n_jobs), int(n_tasks)))


def simulate_many(
    sm: Any,
    n: int,
    *,
    seed: int = 0,
    n_jobs: int | None = None,
    return_traces: bool = False,
    **birth_death_kw: Any,
) -> list[PointPattern] | tuple[list[PointPattern], list[pd.DataFrame]]:
    """``n`` independent simulations of a fitted `Smalti`.

    Every chain is `Smalti.simulate` (`birth_death` with the model, the
    quadrature, the fit part as conditioning pattern and the hard core) with
    its own random stream, ``SeedSequence(seed).spawn(n)``; so the result does
    not depend on ``n_jobs``.

    Parameters
    ----------
    sm : Smalti
        The fitted analysis.
    n : int
        Number of simulations, > 0.
    seed : int
        Root seed of the streams.
    n_jobs : int, optional
        Processes; 1 runs in this process. None (default): the environment
        variable ``SMALTI_JOBS`` if set, else all available cores, at most
        ``n`` (`resolve_jobs`). Limit it with ``n_jobs`` or ``SMALTI_JOBS``,
        e.g. while fits run. Each worker uses ``SMALTI_THREADS`` (default 1)
        torch threads.
    return_traces : bool
        Also return the traces.
    **birth_death_kw
        Keywords of `birth_death` (``n_sweeps``, ``burn_in``, ...), over the
        defaults of `Smalti.simulate`.

    Returns
    -------
    list of PointPattern, or (list of PointPattern, list of pd.DataFrame)

    Warns
    -----
    UserWarning
        If a chain diverged, had hard-core violations, or does not look
        stationary: its point count changes by more than `TREND_TOL` (3 %)
        between the third and the fourth quarter of the sweeps (a trend
        left in the second half; run more sweeps).

    Examples
    --------
    >>> sims = simulate_many(sm, 199)  # all cores; 600 sweeps, burn-in 400 by default
    """
    n = int(n)
    if n < 1:
        raise ValueError(f"n must be > 0, got {n}")
    args = {"quad": sm.quad, "pattern": sm.split.fit, "hard_core": sm.hard_core} | birth_death_kw
    if "rng" in args:
        raise ValueError("pass seed, not rng; every chain gets its own stream")
    sm.model.eval()
    seeds = np.random.SeedSequence(seed).spawn(n)
    n_jobs = resolve_jobs(n_jobs, n)
    if n_jobs == 1:
        out = [_draw(s, sm.model, args) for s in seeds]
    else:
        sent = dict(args)
        hc = sent.get("hard_core")
        if hc is not None:
            sent["hard_core"] = (dict(hc.r0), hc.penalty)
        with ProcessPoolExecutor(n_jobs, initializer=_init_worker, initargs=(sm.model, sent)) as ex:
            out = list(ex.map(_draw, seeds))
    patterns, traces = [p for p, _ in out], [t for _, t in out]
    bad = []
    for k, tr in enumerate(traces):
        trend = _trend(tr)
        if bool(tr.diverged.iloc[-1]) or int(tr.n_violations.max()) > 0 or abs(trend) > TREND_TOL:
            bad.append(f"{k} ({trend:+.1%})")
    if bad:
        warnings.warn(
            f"{len(bad)} of {n} chains look not stationary, diverged or violated the hard "
            f"core (chain (relative change of n over the second half)): {', '.join(bad)}; "
            "consider more sweeps",
            stacklevel=2,
        )
    return (patterns, traces) if return_traces else patterns


# ----------------------------------------------------------------------
# global rank envelope test


def _pointwise_ranks(t: np.ndarray) -> np.ndarray:
    """Two-sided pointwise ranks ``min(#{j: T_j <= T_i}, #{j: T_j >= T_i})``, (s, m)."""
    s = t.shape[0]
    srt = np.sort(t, axis=0)
    up = np.empty_like(t, dtype=np.int64)
    down = np.empty_like(t, dtype=np.int64)
    for k in range(t.shape[1]):
        up[:, k] = np.searchsorted(srt[:, k], t[:, k], side="right")
        down[:, k] = s - np.searchsorted(srt[:, k], t[:, k], side="left")
    return np.minimum(up, down)


def rank_envelope_test(observed: np.ndarray, simulated: np.ndarray, alpha: float = 0.05) -> dict:
    r"""Global rank envelope test of Myllymäki et al. (2017), two-sided.

    The observed curve ``T_1`` and the simulated ``T_2..T_s`` (``s = n_sim +
    1``) are ranked at every ``r`` from both ends, ``R_i(r) = min(#{j : T_j(r)
    <= T_i(r)}, #{j : T_j(r) >= T_i(r)})``; the extreme rank of a curve is
    ``R_i = min_r R_i(r)`` (small = extreme). Under the null hypothesis the
    curves are exchangeable, and

    .. math:: p_- = \frac{\#\{i : R_i < R_1\}}{s}, \qquad
              p_+ = \frac{\#\{i : R_i \le R_1\}}{s}

    bound the p-value (liberal and conservative; ties in the extreme rank are
    common with few simulations). The reported ``p`` breaks the ties by the
    extreme rank length (ERL): the vectors of a curve's pointwise ranks,
    sorted increasingly, compared lexicographically, ``p = #{i : ERL_i
    as or more extreme than ERL_1} / s``; ``p_- <= p <= p_+``.

    The global envelope is the ERL central region: the hull, at every ``r``,
    of the curves (observed and simulated) whose ERL measure ``e_i = #{j :
    ERL_j as or more extreme than ERL_i} / s`` is above ``alpha`` (``e_1 =
    p``). The observed curve lies in it iff ``p > alpha``, and outside it at
    some ``r`` iff ``p <= alpha`` (up to ties): a curve less extreme than the
    observed one cannot be beyond it at the ``r`` where it is most extreme.
    (Myllymäki et al. define the rank envelope by the extreme rank alone; with
    a few dozen simulations nearly every curve has extreme rank 1 and that
    envelope degenerates, which the ERL ordering avoids.)

    Parameters
    ----------
    observed : np.ndarray
        (m,) the observed curve.
    simulated : np.ndarray
        (n_sim, m) the simulated curves.
    alpha : float
        Level of the global envelope.

    Returns
    -------
    dict
        ``p``, ``p_liberal``, ``p_conservative``, ``extreme_rank`` (``R_1``),
        ``n_central`` (curves in the central region), ``lo``, ``hi`` ((m,)
        global envelope; NaN where a curve is not finite) and ``used`` ((m,)
        bool, the ``r`` that entered the test: finite in every curve).

    Examples
    --------
    >>> res = rank_envelope_test(obs, sims)
    >>> res["p"], res["lo"], res["hi"]
    """
    observed = np.asarray(observed, dtype=np.float64)
    simulated = np.atleast_2d(np.asarray(simulated, dtype=np.float64))
    if simulated.shape[1] != observed.shape[0]:
        raise ValueError("observed and simulated curves must have the same length")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    t = np.vstack([observed, simulated])
    s = t.shape[0]
    used = np.isfinite(t).all(axis=0)
    lo = np.full(len(observed), np.nan)
    hi = np.full(len(observed), np.nan)
    if not used.any():
        return {"p": np.nan, "p_liberal": np.nan, "p_conservative": np.nan,
                "extreme_rank": np.nan, "n_central": 0, "lo": lo, "hi": hi, "used": used}  # fmt: skip
    ranks = _pointwise_ranks(t[:, used])
    extreme = ranks.min(axis=1)
    p_lib = float((extreme < extreme[0]).sum() / s)
    p_cons = float((extreme <= extreme[0]).sum() / s)
    erl = np.sort(ranks, axis=1)
    # lexicographic order of the sorted rank vectors: smaller is more extreme;
    # e_i = share of curves as or more extreme than curve i (ties share a value)
    order = np.lexsort(erl.T[::-1])
    srt = erl[order]
    new_group = np.r_[True, (srt[1:] != srt[:-1]).any(axis=1)]
    group = np.cumsum(new_group) - 1
    last = np.r_[np.flatnonzero(new_group)[1:], s]  # one past the end of each group
    e = np.empty(s)
    e[order] = last[group] / s
    p = float(e[0])
    central = e > alpha
    if central.any():
        lo[used] = t[central][:, used].min(axis=0)
        hi[used] = t[central][:, used].max(axis=0)
    return {
        "p": p,
        "p_liberal": p_lib,
        "p_conservative": p_cons,
        "extreme_rank": int(extreme[0]),
        "n_central": int(central.sum()),
        "lo": lo,
        "hi": hi,
        "used": used,
    }


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN stays NaN)."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    m = len(q)
    if m == 0:
        return out
    order = np.argsort(q)
    adj = q[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


# ----------------------------------------------------------------------
# envelope


def _warn_resolution(n_sim: int, n_pairs: int, alpha: float) -> None:
    """Warn if the smallest p, ``1 / (n_sim + 1)``, is above ``alpha / n_pairs``.

    Benjamini-Hochberg gives a pair that is the only extreme one ``p_bh = n_pairs
    * p``, so with ``1 / (n_sim + 1) > alpha / n_pairs`` a single deviating pair
    can never be significant; only several pairs at the smallest p together can.
    """
    if n_pairs < 1 or 1.0 / (n_sim + 1) <= alpha / n_pairs:
        return
    need = math.ceil(n_pairs / alpha) - 1
    warnings.warn(
        f"{n_sim} simulations for {n_pairs} pairs: the smallest p, 1/(n_sim+1) = "
        f"{1 / (n_sim + 1):.3g}, is above alpha/pairs = {alpha / n_pairs:.3g}, so after "
        f"Benjamini-Hochberg a single deviating pair cannot be significant; use at least "
        f"{need} simulations",
        stacklevel=3,
    )


def envelope(
    statistic: Callable[[PointPattern], pd.DataFrame],
    observed: PointPattern,
    simulated: Sequence[PointPattern],
    *,
    alpha: float = 0.05,
    r_range: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pointwise and global envelopes of a statistic from simulations.

    Parameters
    ----------
    statistic : callable
        ``statistic(pattern) -> DataFrame`` in the long format of
        `smalti.evaluate.stats` (e.g. ``functools.partial(pair_correlation,
        domain=domain, support=support, pairs=pairs)``, called with the
        pattern as first argument).
    observed : PointPattern
        The data, at the intensity the model simulates (for a `Smalti`, the
        fit part).
    simulated : sequence of PointPattern
        Patterns simulated from the model (`simulate_many`).
    alpha : float
        Level of the pointwise envelope (the ``alpha/2`` and ``1 - alpha/2``
        quantiles of the simulations), of the global envelope and of the test.
    r_range : (float, float), optional
        Distances that enter the global test and the global envelope (e.g.
        above the hard core); all by default. The curves keep every ``r``.

    Returns
    -------
    curves : pd.DataFrame
        One row per (pair, r): ``statistic, type_a, type_b, correction, r,
        observed, mean, lo, hi`` (pointwise), ``lo_global, hi_global`` (the
        ERL central region; see `rank_envelope_test`).
    tests : pd.DataFrame
        One row per pair: ``p`` (ERL), ``p_liberal``, ``p_conservative``,
        ``extreme_rank``, ``n_central``, ``n_sim``, ``p_bh`` (Benjamini-Hochberg
        over the pairs) and ``significant`` (``p_bh <= alpha``).

    Warns
    -----
    UserWarning
        If ``1 / (n_sim + 1) > alpha / (number of pairs)``: then a pair
        that deviates on its own cannot pass the Benjamini-Hochberg correction;
        the message names the number of simulations needed,
        ``ceil(pairs / alpha) - 1`` (199 for 10 pairs at 0.05).

    See Also
    --------
    rank_envelope_test : the test of every pair.

    Examples
    --------
    >>> from functools import partial
    >>> stat = partial(pair_correlation, domain=domain, support=support, pairs=pairs)
    >>> curves, tests = envelope(stat, sm.split.fit, simulate_many(sm, 39))
    """
    if not len(simulated):
        raise ValueError("no simulated patterns")
    obs = statistic(observed)
    _warn_resolution(len(simulated), obs.groupby(KEYS, sort=False).ngroups, alpha)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # NaN for tiny types in single draws
        sims = [statistic(p) for p in simulated]
    curve_rows, test_rows = [], []
    for key, o in obs.groupby(KEYS, sort=False):
        r = o.r.to_numpy()
        mats = []
        for s in sims:
            sel = s
            for col, v in zip(KEYS, key, strict=True):
                sel = sel[sel[col] == v]
            if len(sel) != len(r) or not np.allclose(sel.r.to_numpy(), r):
                raise ValueError(f"the simulations give other distances than the data for {key}")
            mats.append(sel.value.to_numpy())
        sim = np.vstack(mats)
        val = o.value.to_numpy()
        in_range = np.ones(len(r), bool)
        if r_range is not None:
            in_range = (r >= r_range[0]) & (r <= r_range[1])
        res = rank_envelope_test(val[in_range], sim[:, in_range], alpha)
        lo_g, hi_g = np.full(len(r), np.nan), np.full(len(r), np.nan)
        lo_g[in_range], hi_g[in_range] = res["lo"], res["hi"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # all-NaN columns (e.g. g at r = 0)
            curve_rows.append(
                pd.DataFrame(
                    dict(zip(KEYS, key, strict=True))
                    | {
                        "r": r,
                        "observed": val,
                        "mean": np.nanmean(sim, axis=0),
                        "lo": np.nanquantile(sim, alpha / 2, axis=0),
                        "hi": np.nanquantile(sim, 1 - alpha / 2, axis=0),
                        "lo_global": lo_g,
                        "hi_global": hi_g,
                    }
                )
            )
        test_rows.append(
            dict(zip(KEYS, key, strict=True))
            | {k: res[k] for k in ("p", "p_liberal", "p_conservative", "extreme_rank", "n_central")}
            | {"n_sim": len(sims)}
        )
    curves = pd.concat(curve_rows, ignore_index=True)
    tests = pd.DataFrame(test_rows)
    tests["p_bh"] = _bh(tests.p.to_numpy())
    tests["significant"] = tests.p_bh <= alpha
    return curves, tests
