"""`smalti.evaluate.envelopes`: rank envelope test, envelopes and simulations."""

from __future__ import annotations

import warnings
from functools import partial

import numpy as np
import pandas as pd
import pytest
from test_smalti import smalti

from smalti import Domain, PointPattern
from smalti.evaluate import envelope, rank_envelope_test, simulate_many
from smalti.evaluate.envelopes import _bh
from smalti.evaluate.stats import l_function, pair_correlation


def test_rank_test_by_hand():
    # s = 4 curves at two distances
    obs = np.array([4.0, 2.0])
    sims = np.array([[1.0, 1.0], [2.0, 3.0], [3.0, 4.0]])
    # pointwise two-sided ranks: column 0 -> 1, 1, 2, 2; column 1 -> 2, 1, 2, 1
    # extreme ranks: 1, 1, 2, 1; sorted rank vectors: [1,2], [1,1], [2,2], [1,2]
    res = rank_envelope_test(obs, sims, alpha=0.5)
    assert res["extreme_rank"] == 1
    assert res["p_liberal"] == 0.0  # no curve has extreme rank < 1
    assert res["p_conservative"] == 0.75  # three curves have extreme rank 1
    assert res["p"] == 0.75  # ERL: [1,1] and [1,2] (twice) are as or more extreme
    # ERL measures e = 0.75, 0.25, 1, 0.75: the central region (e > 0.5) is the
    # hull of curves 1, 3 and 4 -> [2, 4] at both r; the observed curve is inside
    assert res["n_central"] == 3
    np.testing.assert_array_equal(res["lo"], [2.0, 2.0])
    np.testing.assert_array_equal(res["hi"], [4.0, 4.0])


def test_erl_breaks_ties():
    obs = np.array([0.0, 5.0, 5.0])  # extreme at one r only
    sims = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [1.5, 6.0, 6.0]])
    res = rank_envelope_test(obs, sims)
    assert res["p_liberal"] <= res["p"] <= res["p_conservative"]
    assert res["p"] < res["p_conservative"]


def test_envelope_and_conservative_test_agree():
    rng = np.random.default_rng(5)
    for _ in range(200):
        sims = rng.normal(size=(19, 12))
        obs = rng.normal(size=12) * rng.choice([1.0, 2.5])
        res = rank_envelope_test(obs, sims, alpha=0.1)
        outside = ((obs < res["lo"]) | (obs > res["hi"])).any()
        assert outside == (res["p"] <= 0.1)
        assert res["p_liberal"] <= res["p"] <= res["p_conservative"]


def test_bh():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    # sorted 0.01, 0.03, 0.04, 0.5 -> 0.04, 0.0533, 0.0533, 0.5
    np.testing.assert_allclose(_bh(p), [0.04, 0.16 / 3, 0.16 / 3, np.nan, 0.5])


# ----------------------------------------------------------------------
# Poisson and clustered patterns

SQUARE = Domain(np.ones((60, 60), np.int8), 2.0, names={1: "tissue"})  # 120 µm side
VOCAB = (("cell", "A"),)


def _poisson(rng, lam=0.006) -> PointPattern:
    n = rng.poisson(lam * 120 * 120)
    return PointPattern(rng.uniform(0, 120, (n, 2)), np.zeros(n, int), VOCAB)


def _thomas(rng, parents=12, per=7, sd=3.0) -> PointPattern:
    centres = rng.uniform(0, 120, (rng.poisson(parents), 2))
    pts = np.vstack([c + rng.normal(0, sd, (rng.poisson(per), 2)) for c in centres])
    pts = pts[((pts >= 0) & (pts < 120)).all(axis=1)]
    return PointPattern(pts, np.zeros(len(pts), int), VOCAB)


STAT = partial(l_function, domain=SQUARE, support=None, pairs=[("A", "A")], r=np.arange(1, 31.0))


def test_poisson_against_poisson_rejects_at_about_alpha():
    """200 repetitions with 19 simulations: under the null P(p <= 0.05) = 0.05.

    10 rejections are expected, sd 3.1; the bounds [2, 20] are about 2.6 sd.
    """
    rng = np.random.default_rng(21)
    rejected = 0
    for _ in range(200):
        _, tests = envelope(STAT, _poisson(rng), [_poisson(rng) for _ in range(19)])
        rejected += int(tests.p.iloc[0] <= 0.05)
    assert 2 <= rejected <= 20


def test_clustered_pattern_is_significant():
    rng = np.random.default_rng(22)
    obs = _thomas(rng)
    lam = obs.n / SQUARE.area()
    curves, tests = envelope(STAT, obs, [_poisson(rng, lam) for _ in range(39)])
    assert tests.p.iloc[0] <= 0.025 and bool(tests.significant.iloc[0])
    assert (curves.observed > curves.hi_global).any()
    assert list(tests.columns) == [
        "statistic", "type_a", "type_b", "correction", "p", "p_liberal", "p_conservative",
        "extreme_rank", "n_central", "n_sim", "p_bh", "significant",
    ]  # fmt: skip


def test_warns_when_a_single_pair_cannot_be_significant():
    rng = np.random.default_rng(24)
    obs, sims = _poisson(rng), [_poisson(rng) for _ in range(9)]

    def two(p):  # the same curve under two pair names: two pairs
        one = STAT(p)
        return pd.concat([one, one.assign(type_b="A2")], ignore_index=True)

    # 1 pair: 1/10 > 0.05 -> 19 simulations needed
    with pytest.warns(UserWarning, match="at least 19 simulations"):
        envelope(STAT, obs, sims)
    # 19 simulations for one pair are enough; for two pairs 39 are needed
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        envelope(STAT, obs, [_poisson(rng) for _ in range(19)])
    with pytest.warns(UserWarning, match="at least 39 simulations"):
        envelope(two, obs, [_poisson(rng) for _ in range(19)])


def test_r_range_limits_the_test():
    rng = np.random.default_rng(23)
    obs, sims = _poisson(rng), [_poisson(rng) for _ in range(9)]
    stat = partial(pair_correlation, domain=SQUARE, support=None, pairs=[("A", "A")])
    curves, _ = envelope(stat, obs, sims, r_range=(5.0, 20.0))
    inside = (curves.r >= 5) & (curves.r <= 20)
    assert curves.lo_global[inside].notna().all() and curves.lo_global[~inside].isna().all()
    assert curves.observed.notna().sum() > inside.sum()


# ----------------------------------------------------------------------
# simulations of a Smalti


@pytest.fixture(scope="module")
def fitted():
    sm = smalti(interaction="linear")
    sm.fit(6, early_stopping=False)
    return sm


def test_simulate_many_is_reproducible_and_independent_of_n_jobs(fitted):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one = simulate_many(fitted, 3, seed=4, n_jobs=1, n_sweeps=6, burn_in=3)
        two = simulate_many(fitted, 3, seed=4, n_sweeps=6, burn_in=3)  # n_jobs=None: all cores
    assert len(one) == 3
    for a, b in zip(one, two):
        np.testing.assert_array_equal(a.xy, b.xy)
        np.testing.assert_array_equal(a.mark, b.mark)
    assert not np.array_equal(one[0].xy, one[1].xy)


def test_resolve_jobs(monkeypatch):
    from smalti import available_cores
    from smalti.evaluate.envelopes import resolve_jobs

    monkeypatch.delenv("SMALTI_JOBS", raising=False)
    assert resolve_jobs(None, 10_000) == available_cores()
    assert resolve_jobs(None, 3) == min(3, available_cores())  # at most one per simulation
    assert resolve_jobs(1, 50) == 1 and resolve_jobs(0, 50) == 1
    monkeypatch.setenv("SMALTI_JOBS", "2")
    assert resolve_jobs(None, 50) == 2
    assert resolve_jobs(5, 50) == 5  # an explicit n_jobs wins over SMALTI_JOBS


def test_simulate_many_uses_smalti_jobs(fitted, monkeypatch):
    from smalti.evaluate import envelopes

    used = []
    real = envelopes.ProcessPoolExecutor

    def spy(n, *args, **kwargs):
        used.append(n)
        return real(n, *args, **kwargs)

    monkeypatch.setattr(envelopes, "ProcessPoolExecutor", spy)
    monkeypatch.setenv("SMALTI_JOBS", "2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sims = simulate_many(fitted, 4, seed=1, n_sweeps=4, burn_in=2)
    assert used == [2] and len(sims) == 4
    monkeypatch.setenv("SMALTI_JOBS", "1")  # serial: no pool
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        serial = simulate_many(fitted, 4, seed=1, n_sweeps=4, burn_in=2)
    assert used == [2]
    for a, b in zip(sims, serial):
        np.testing.assert_array_equal(a.xy, b.xy)


def test_workers_use_one_thread_unless_smalti_threads(fitted, monkeypatch):
    import torch

    from smalti.evaluate import envelopes

    before = torch.get_num_threads()
    try:
        monkeypatch.delenv("SMALTI_THREADS", raising=False)
        envelopes._init_worker(fitted.model, {})
        assert torch.get_num_threads() == 1
        monkeypatch.setenv("SMALTI_THREADS", "2")
        envelopes._init_worker(fitted.model, {})
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)
        envelopes._WORKER.clear()


def test_simulate_many_warns_on_a_trend(fitted, monkeypatch):
    from smalti.evaluate import envelopes

    monkeypatch.setattr(envelopes, "TREND_TOL", -1.0)  # every chain "has a trend"
    with pytest.warns(UserWarning, match="not stationary"):
        simulate_many(fitted, 2, n_sweeps=6, burn_in=3)
    with pytest.raises(ValueError, match="pass seed"):
        simulate_many(fitted, 2, rng=np.random.default_rng(0))


def test_smalti_envelope(fitted):
    pairs = [("block:cell", "block:cell"), ("T", "x")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sims = simulate_many(fitted, 4, n_sweeps=6, burn_in=3)
        curves, tests = fitted.envelope("G", pairs, simulated=sims, r=np.arange(0, 10.5, 0.5))
        c2, _ = fitted.envelope("pcf", pairs, n_sim=2, r=np.arange(1, 10.5), n_sweeps=4, burn_in=2)
    assert len(tests) == 2 and (tests.n_sim == 4).all()
    assert set(curves.statistic) == {"G"} and set(c2.statistic) == {"g"}
    assert len(curves) == 2 * 21
    with pytest.raises(ValueError, match="statistic"):
        fitted.envelope("H", pairs)


def test_smalti_envelope_options(fitted):
    import matplotlib

    matplotlib.use("Agg")
    pairs = [("block:cell", "block:cell")]
    r = np.arange(1, 10.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sims = simulate_many(fitted, 4, n_sweeps=6, burn_in=3)
        c_g, t_g = fitted.envelope("g", pairs, simulated=sims, r=r)
        c_pcf, t_pcf = fitted.envelope("pcf", pairs, simulated=sims, r=r)
    assert c_g.equals(c_pcf) and t_g.equals(t_pcf)  # the same function
    with pytest.warns(UserWarning, match="part='test'.*biased"):
        fitted.envelope("pcf", pairs, simulated=sims, r=r, part="test")
    fig = fitted.pl.envelope(c_g, t_g)
    assert fig.axes
    import inspect

    from smalti import Smalti

    assert inspect.signature(Smalti.envelope).parameters["n_sim"].default == 199
