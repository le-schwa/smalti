"""The numba engine of `birth_death` against the Python reference engine.

1. ``S*`` at birth and death locations agrees between the engines (directly,
   not through chains) for random configurations: several types and blocks,
   with and without saturation, with and without a hard core, with frozen
   blocks.
2. Poisson case: theta = 0 and no hard core give n ~ Poisson(Z) after burn-in;
   a sweep has a fixed number of steps (a state-dependent number is biased).
3. Distribution: a model with attraction, repulsion and a hard core, 200
   chains per engine; counts per type (KS test) and the mean K of a pair.
4. The same for a conditional chain (``resample`` one block).
5. No hard-core violations.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from numba import njit
from scipy import stats

from smalti import Domain, PointPattern
from smalti.model import (
    HardCore,
    HomogeneousIntensity,
    LinearInteraction,
    RadialBasis,
    Saturation,
    birth_death,
    quadrature,
)
from smalti.model.simulate import _Chain, _NumbaChain

BASIS = RadialBasis.quadratic(30.0, 5)
SIDE = 150.0
DOMAIN = Domain.rectangle(SIDE, SIDE, px_um=2.5)


def _vocab(blocks: dict[str, list[str]]):
    return tuple((b, m) for b, marks in blocks.items() for m in marks)


SOFT = Saturation(3.0, "soft")


def _interaction(vocab, rng, scale=0.6, sat=SOFT):
    inter = LinearInteraction(vocab, BASIS, saturation=sat)
    with torch.no_grad():
        inter.A.copy_(torch.as_tensor(rng.normal(0.0, scale, tuple(inter.A.shape))))
    return inter


def _random_pattern(vocab, n, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    xy = rng.uniform(0.0, SIDE, (n, 2))
    return PointPattern(xy, rng.integers(0, len(vocab), n), vocab)


def _chains(inter, vocab, pattern, *, resample, hard_core, separately=False):
    support = {b: "window" for b in dict.fromkeys(b for b, _ in vocab)}
    quad = quadrature(DOMAIN, pattern, support, spacing_um=5.0)
    lam = HomogeneousIntensity(vocab, np.full(len(vocab), np.log(60.0 / SIDE**2)))
    kw = {"resample": resample, "hard_core": hard_core, "saturate_frozen_separately": separately}
    return (_Chain(inter, lam, quad, pattern, **kw),
            _NumbaChain(inter, lam, quad, pattern, table_points=None, **kw),
            _NumbaChain(inter, lam, quad, pattern, **kw))  # fmt: skip


SAT = {"none": None, "soft": Saturation(3.0, "soft"), "hard": Saturation(1.0, "hard")}


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("sat", ["none", "soft", "hard"])
def test_s_star_agrees_between_the_engines(seed, sat):
    rng = np.random.default_rng(seed)
    vocab = _vocab({"cell": ["A", "B", "C"], "microbe": ["x", "y"]})
    inter = _interaction(vocab, rng, sat=SAT[sat])
    hard_core = [None, HardCore({"cell": 4.0}), HardCore({"cell": 4.0, "microbe": 2.0})][seed % 3]
    frozen_cells = seed % 2 == 1  # every other seed: the cells are frozen
    pattern = _random_pattern(vocab, 60, rng)
    resample = ["microbe"] if frozen_cells else None
    py, exact, table = _chains(inter, vocab, pattern, resample=resample, hard_core=hard_core,
                               separately=seed == 5)  # fmt: skip
    if frozen_cells:
        assert np.abs(py.frozen).max() > 0  # the frozen field is in play
    sim = np.flatnonzero(py.sim_type)
    # the same live points in all three chains (the hard core is not enforced here:
    # S* must count every pair closer than r0)
    nodes = rng.integers(0, len(py.node_xy), 80)
    xy = py.node_xy[nodes] + rng.uniform(-py.half, py.half, (80, 2))
    cs = rng.choice(sim, 80)
    slots = [[ch.add(*p, c, nd) for p, c, nd in zip(xy, cs, nodes)] for ch in (py, exact, table)]
    # births: new locations, any simulated type
    q_nodes = rng.integers(0, len(py.node_xy), 200)
    q = py.node_xy[q_nodes] + rng.uniform(-py.half, py.half, (200, 2))
    qc = rng.choice(sim, 200)
    want = np.array([py.s_at(*p, c, nd) for p, c, nd in zip(q, qc, q_nodes)])
    for ch, atol in ((exact, 1e-11), (table, 1e-8)):
        got = np.array([ch.s_at(*p, c, nd) for p, c, nd in zip(q, qc, q_nodes)])
        np.testing.assert_allclose(got, want, rtol=0, atol=atol)
    # deaths: every live point, itself excluded
    for k in range(80):
        args = (*xy[k], cs[k], nodes[k])
        w = py.s_at(*args, slots[0][k])
        assert exact.s_at(*args, slots[1][k]) == pytest.approx(w, abs=1e-11)
        assert table.s_at(*args, slots[2][k]) == pytest.approx(w, abs=1e-8)
    assert np.isfinite(want).all() and np.ptp(want) > 0


def test_remove_and_add_keep_the_hash_consistent():
    rng = np.random.default_rng(3)
    vocab = _vocab({"cell": ["A", "B"]})
    _, _, ch = _chains(_interaction(vocab, rng), vocab, _random_pattern(vocab, 5, rng),
                       resample=None, hard_core=None)  # fmt: skip
    slots = [ch.add(*rng.uniform(0, SIDE, 2), int(rng.integers(2)), 0) for _ in range(300)]
    for i in rng.permutation(slots)[:200]:
        ch.remove(int(i))
    for _ in range(50):
        ch.add(*rng.uniform(0, SIDE, 2), 0, 0)
    live = set(ch.live[: ch.n].tolist())
    in_hash = set()
    for cell in range(len(ch.head)):
        j = int(ch.head[cell])
        while j >= 0:
            assert j not in in_hash
            in_hash.add(j)
            assert ch.cell_of[j] == cell
            j = int(ch.nxt[j])
    assert live == in_hash and ch.n == 150
    assert ch.n_block.sum() == 150


# ----------------------------------------------------------------------
# chains


def _model(kind: str):
    """A small model: one block (A, B) or a cell block frozen under microbes."""
    if kind == "joint":
        vocab = _vocab({"cell": ["A", "B"]})
        inter = LinearInteraction(vocab, BASIS, saturation=Saturation(3.0, "soft"))
        with torch.no_grad():
            inter.A.zero_()
            inter.A[:3, 0, 0] = -1.5  # A x A repulsion
            inter.A[2:4, 0, 1] = inter.A[2:4, 1, 0] = 0.8  # A x B attraction
        return vocab, inter, HardCore({"cell": 3.0}), None, _random_pattern(vocab, 0, None)
    vocab = _vocab({"cell": ["A"], "microbe": ["x", "y"]})
    inter = LinearInteraction(vocab, BASIS, saturation=Saturation(3.0, "soft"))
    with torch.no_grad():
        inter.A.zero_()
        inter.A[1:4, 0, 1] = inter.A[1:4, 1, 0] = 1.0  # cell x microbe x attraction
        inter.A[:3, 2, 2] = -1.0  # y x y repulsion
    rng = np.random.default_rng(11)
    cells = PointPattern(rng.uniform(0, SIDE, (40, 2)), np.zeros(40, dtype=np.int64), vocab)
    return vocab, inter, HardCore({"microbe": 2.0}), ["microbe"], cells


def _run(kind: str, engine: str, n_chains: int, n_sweeps: int = 60):
    # independent seeds per engine: the engines consume the generator in the same
    # order, so equal seeds would give (nearly) the same chains and test nothing
    vocab, inter, hc, resample, pattern = _model(kind)
    support = {b: "window" for b in dict.fromkeys(b for b, _ in vocab)}
    quad = quadrature(DOMAIN, pattern, support, spacing_um=5.0)
    lam = HomogeneousIntensity(vocab, np.full(len(vocab), np.log(50.0 / SIDE**2)))
    out = []
    for k in range(n_chains):
        pp, trace = birth_death(inter, quad, pattern, intensity=lam, hard_core=hc,
                                resample=resample, n_sweeps=n_sweeps, burn_in=n_sweeps // 2,
                                record_every=10, rng=np.random.default_rng([k, 7, int(engine == "numba")]),
                                engine=engine)  # fmt: skip
        assert trace.n_violations.max() == 0 and not trace.diverged.any()
        out.append(pp)
    return out


def _k_curve(pp: PointPattern, a: int, b: int, r: np.ndarray) -> np.ndarray:
    """``K_ab`` without edge correction (the same estimator for both engines)."""
    xa, xb = pp.xy[pp.mark == a], pp.xy[pp.mark == b]
    if len(xa) == 0 or len(xb) == 0:
        return np.zeros(len(r))
    d = np.sqrt(((xa[:, None, :] - xb[None, :, :]) ** 2).sum(-1))
    if a == b:
        d = d[~np.eye(len(xa), dtype=bool)]
    counts = (d.ravel()[:, None] <= r[None, :]).sum(0)
    return counts * SIDE**2 / (len(xa) * len(xb))


@pytest.mark.parametrize("kind", ["joint", "conditional"])
@pytest.mark.parametrize("table", [None, 0])
def test_same_seed_gives_the_same_chain_in_both_engines(kind, table):
    """Both engines consume the generator in the same order: with one seed they run
    the same chain, up to the rounding of a coordinate (and of the bump table),
    as long as no acceptance decision flips."""
    vocab, inter, hc, resample, pattern = _model(kind)
    support = {b: "window" for b in dict.fromkeys(b for b, _ in vocab)}
    quad = quadrature(DOMAIN, pattern, support, spacing_um=5.0)
    lam = HomogeneousIntensity(vocab, np.full(len(vocab), np.log(50.0 / SIDE**2)))
    kw = {"resample": resample, "hard_core": hc, "saturate_frozen_separately": False}
    for k in range(5):
        a = _Chain(inter, lam, quad, pattern, **kw)
        b = _NumbaChain(inter, lam, quad, pattern, table_points=table, **kw)
        pa, ta = a.run(60, 10, None, np.random.default_rng(k))
        pb, tb = b.run(60, 10, None, np.random.default_rng(k))
        assert pa.n == pb.n > 50
        np.testing.assert_array_equal(pa.mark, pb.mark)
        np.testing.assert_allclose(pa.xy, pb.xy, rtol=0, atol=1e-9)
        assert ta.drop(columns=["birth_rate", "death_rate"]).equals(
            tb.drop(columns=["birth_rate", "death_rate"])
        )


def compare_engines(kind: str, n_chains: int = 200):
    """Counts per type and mean K curves of both engines (also used for the report figure)."""
    vocab = _model(kind)[0]
    sims = {e: _run(kind, e, n_chains) for e in ("python", "numba")}
    sim_types = [i for i, (b, _) in enumerate(vocab) if kind == "joint" or b == "microbe"]
    counts = {e: np.array([[np.sum(p.mark == t) for t in sim_types] for p in ps])
              for e, ps in sims.items()}  # fmt: skip
    r = np.linspace(2.0, 30.0, 15)
    pair = (0, 1) if kind == "joint" else (2, 2)
    k = {e: np.array([_k_curve(p, *pair, r) for p in ps]) for e, ps in sims.items()}
    return vocab, sim_types, counts, r, pair, k


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["joint", "conditional"])
def test_engines_sample_the_same_distribution(kind):
    _, sim_types, counts, _, _, k = compare_engines(kind)
    for j in range(len(sim_types)):
        p = stats.ks_2samp(counts["python"][:, j], counts["numba"][:, j]).pvalue
        assert p > 0.01, (kind, j, p)
    # mean K: within 4 standard errors at every distance
    a, b = k["python"], k["numba"]
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    z = np.abs(a.mean(0) - b.mean(0)) / np.maximum(se, 1e-12)
    assert z.max() < 4.0, z


def _poisson_counts(engine: str, n_chains: int) -> tuple[np.ndarray, float]:
    """Counts at the end of chains with theta = 0 and no hard core, and Z (= 40)."""
    vocab = _vocab({"cell": ["A", "B"]})
    inter = LinearInteraction(vocab, BASIS, saturation=Saturation(3.0, "soft"))  # zero init
    pattern = _random_pattern(vocab, 0)
    quad = quadrature(DOMAIN, pattern, {"cell": "window"}, spacing_um=5.0)
    lam = HomogeneousIntensity(vocab, np.log(np.array([25.0, 15.0]) / SIDE**2))
    n = []
    for k in range(n_chains):
        _, trace = birth_death(inter, quad, pattern, intensity=lam, n_sweeps=60, burn_in=30,
                               record_every=60, engine=engine,
                               rng=np.random.default_rng([k, 9]))  # fmt: skip
        n.append(trace.n.iloc[-1])
    assert trace.attrs["proposals_per_sweep"] == 40  # ceil(Z)
    return np.array(n), trace.attrs["Z"]


def _check_poisson(n: np.ndarray, z: float) -> None:
    assert z == pytest.approx(40.0, rel=1e-9)
    assert abs(n.mean() - z) < 2 * np.sqrt(z / len(n))  # within 2 standard errors
    assert 0.9 < n.var(ddof=1) / z < 1.1


def test_poisson_case_has_poisson_counts_numba():
    """theta = 0, no hard core: the count is Poisson(Z) (3000 chains)."""
    _check_poisson(*_poisson_counts("numba", 3000))


@pytest.mark.slow
def test_poisson_case_has_poisson_counts_python():
    _check_poisson(*_poisson_counts("python", 3000))


@njit(cache=False)
def _count_chain(rng, z, n_sweeps, fixed):
    """The count of a Poisson birth-death chain (theta = 0): positions do not matter.

    ``fixed > 0``: sweeps of ``fixed`` steps; 0: sweeps of ``max(n, 1)`` steps,
    the definition before the fix, with the empty pattern proposing a birth.
    """
    n = 0
    for _ in range(n_sweeps):
        m = fixed if fixed > 0 else max(n, 1)
        for _ in range(m):
            u = rng.random()
            if fixed > 0 and u >= 0.5 and n == 0:
                continue
            if u < 0.5 or n == 0:
                if rng.random() < min(1.0, z / (n + 1)):
                    n += 1
            elif rng.random() < min(1.0, n / z):
                n -= 1
    return n


def test_state_dependent_sweeps_are_biased_and_fixed_ones_are_not():
    """Why a sweep has a fixed number of steps: read after ``max(n, 1)`` steps
    the count of a Poisson(40) chain is ~2 % low, after a fixed 40 it is right."""
    rng = np.random.default_rng(0)
    z, chains, se = 40.0, 20000, np.sqrt(40.0 / 20000)
    fixed = np.array([_count_chain(rng, z, 100, 40) for _ in range(chains)])
    varying = np.array([_count_chain(rng, z, 100, 0) for _ in range(chains)])
    assert abs(fixed.mean() - z) < 3 * se
    assert varying.mean() < z - 10 * se  # 39.2: the bias of the old definition


def test_proposals_per_sweep_option():
    vocab, inter, hc, _, pattern = _model("joint")
    quad = quadrature(DOMAIN, pattern, {"cell": "window"}, spacing_um=5.0)
    lam = HomogeneousIntensity(vocab, np.full(2, np.log(50.0 / SIDE**2)))
    kw = {"intensity": lam, "hard_core": hc, "n_sweeps": 4, "burn_in": 2}
    for engine in ("numba", "python"):
        _, tr = birth_death(inter, quad, pattern, rng=np.random.default_rng(0), engine=engine, **kw)
        assert tr.attrs["proposals_per_sweep"] == int(np.ceil(tr.attrs["Z"]))
        _, tr = birth_death(inter, quad, pattern, rng=np.random.default_rng(0), engine=engine,
                            proposals_per_sweep=7, **kw)  # fmt: skip
        assert tr.attrs["proposals_per_sweep"] == 7
        assert tr.n.iloc[0] <= 7  # at most 7 births in the first sweep
    with pytest.raises(ValueError, match="proposals_per_sweep"):
        birth_death(inter, quad, pattern, rng=np.random.default_rng(0), proposals_per_sweep=0, **kw)


def test_same_rng_same_pattern_and_the_engine_option():
    vocab, inter, hc, _, pattern = _model("joint")
    quad = quadrature(DOMAIN, pattern, {"cell": "window"}, spacing_um=5.0)
    lam = HomogeneousIntensity(vocab, np.full(2, np.log(50.0 / SIDE**2)))
    kw = {"intensity": lam, "hard_core": hc, "n_sweeps": 20, "burn_in": 10}
    a, ta = birth_death(inter, quad, pattern, rng=np.random.default_rng(5), **kw)
    b, tb = birth_death(inter, quad, pattern, rng=np.random.default_rng(5), **kw)
    np.testing.assert_array_equal(a.xy, b.xy)
    np.testing.assert_array_equal(a.mark, b.mark)
    assert ta.equals(tb) and ta.n_violations.max() == 0
    assert list(ta.columns) == ["sweep", "n", "n_cell", "birth_rate", "death_rate",
                                "n_violations", "diverged"]  # fmt: skip
    _, tp = birth_death(inter, quad, pattern, rng=np.random.default_rng(5), engine="python", **kw)
    assert list(tp.columns) == list(ta.columns) and tp.attrs["Z"] == ta.attrs["Z"]
    with pytest.raises(ValueError, match="engine"):
        birth_death(inter, quad, pattern, rng=np.random.default_rng(5), engine="c", **kw)


def test_strong_hard_core_is_never_violated():
    vocab = _vocab({"cell": ["A"], "microbe": ["x"]})
    inter = LinearInteraction(vocab, BASIS, saturation=Saturation(3.0, "soft"))
    with torch.no_grad():
        inter.A.zero_()
        inter.A[:4, 0, 0] = 2.0  # strong attraction pushes points together
    pattern = _random_pattern(vocab, 0, None)
    quad = quadrature(DOMAIN, pattern, {"cell": "window", "microbe": "window"}, spacing_um=5.0)
    lam = HomogeneousIntensity(vocab, np.full(2, np.log(150.0 / SIDE**2)))
    for k in range(5):
        pp, trace = birth_death(inter, quad, pattern, intensity=lam,
                                hard_core=HardCore({"cell": 6.0, "microbe": 3.0}), n_sweeps=40,
                                burn_in=20, rng=np.random.default_rng(k))  # fmt: skip
        assert (trace.n_violations == 0).all()
        cells = pp.xy[pp.mark == 0]
        d = np.sqrt(((cells[:, None] - cells[None]) ** 2).sum(-1))
        assert d[~np.eye(len(cells), dtype=bool)].min() >= 6.0
