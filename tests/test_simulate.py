from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model import (
    HardCore,
    HomogeneousIntensity,
    LinearInteraction,
    RadialBasis,
    Saturation,
    birth_death,
    neighbour_sums,
    quadrature,
    saturate,
)
from smalti.model.simulate import _SAT_HARD, _SAT_NONE, _SAT_SOFT, _Chain, _saturate_scalar

# The raster of test_likelihood: tissue x, y in [0, 40) (cells), plus lumen for microbes.
LABELS = np.array([[1, 1, 0, 0], [1, 1, 2, 2], [0, 0, 2, 2], [-1, -1, -1, -1]])
NAMES = {1: "tissue", 2: "lumen"}
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
VOCAB = (
    ("cell", "enterocyte"),
    ("cell", "goblet"),
    ("microbe", "Bacteroides"),
    ("microbe", "Lactobacillus"),
)
FIT_XY = [(5, 5), (25, 15), (35, 35), (15, 30), (55, 30), (70, 50), (65, 25)]
FIT_MARK = [0, 1, 1, 2, 2, 2, 3]
BASIS = RadialBasis.quadratic(r_max=25.0, n=3)
HC = HardCore({"cell": 6.0})


def make(xy, mark) -> PointPattern:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern(np.asarray(xy, dtype=float).reshape(-1, 2), np.asarray(mark), VOCAB)


@pytest.fixture
def fit() -> PointPattern:
    return make(FIT_XY, FIT_MARK)


@pytest.fixture
def quad(fit):
    domain = Domain.from_labels(LABELS, px_um=20.0, names=NAMES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 10 µm nodes on a 20 µm raster
        return quadrature(domain, fit, SUPPORT, spacing_um=10.0)


def intensity(per_um2) -> HomogeneousIntensity:
    """Homogeneous intensity with the given density per µm² for every type."""
    return HomogeneousIntensity(VOCAB, np.log(np.broadcast_to(per_um2, (4,)).astype(float)))


def model(scale=1.0, seed=0, saturation=None, fill=None) -> LinearInteraction:
    m = LinearInteraction(VOCAB, BASIS, saturation=saturation)
    with torch.no_grad():
        if fill is not None:
            m.A.fill_(fill)
        else:
            g = torch.Generator().manual_seed(seed)
            m.A.copy_(scale * torch.randn(m.A.shape, generator=g))
    return m


def random_state(chain, quad, rng, n=40):
    """Fill the chain with n points of simulated types, uniform in the node squares."""
    types = np.flatnonzero(chain.sim_type)
    for _ in range(n):
        node = int(rng.integers(quad.n_nodes))
        x, y = quad.xy[node] + rng.uniform(-5, 5, size=2)
        chain.add(float(x), float(y), int(rng.choice(types)), node)
    return chain.pattern()


def raw_s(m, where, pattern):
    nb = neighbour_sums(where, pattern, BASIS)
    out = torch.zeros(len(where), 4, dtype=torch.float64)
    if nb.n_active:
        out[nb.active.copy()] = (
            m.raw(torch.from_numpy(np.array(nb.values, copy=True))).double().detach()
        )
    return out


def hc_counts(where, current):
    return torch.as_tensor(HC.counts(where, current)[:, list(current.blocks).index("cell")])


# 1. S agrees with the likelihood


@pytest.mark.parametrize("resample", [None, ["cell"]])
def test_s_agrees_with_likelihood(fit, quad, resample):
    sat = Saturation(1.0)
    m = model(scale=2.0, saturation=sat)
    chain = _Chain(
        m,
        intensity(0.01),
        quad,
        fit,
        resample=resample,
        hard_core=HC,
        saturate_frozen_separately=False,
    )
    current = random_state(chain, quad, np.random.default_rng(1))
    frozen = fit.subset(~chain.sim_type[fit.mark])
    assert (frozen.n > 0) == (resample is not None)
    both = make(np.vstack([current.xy, frozen.xy]), np.concatenate([current.mark, frozen.mark]))
    where = quad.xy
    expected = sat(raw_s(m, where, both))
    h = hc_counts(where, current).double()
    expected[:, :2] -= 30 * h[:, None]
    assert (h > 0).any() and (expected.abs() > 0.99).any()
    for node in range(quad.n_nodes):
        for c in np.flatnonzero(chain.sim_type):
            got = chain.s_at(float(where[node, 0]), float(where[node, 1]), int(c), node)
            assert got == pytest.approx(expected[node, c].item(), abs=1e-5)


def test_s_at_death_excludes_the_point(fit, quad):
    m = model(scale=2.0, saturation=Saturation(1.0))
    chain = _Chain(
        m, intensity(0.01), quad, fit, resample=None, hard_core=HC, saturate_frozen_separately=False
    )
    random_state(chain, quad, np.random.default_rng(2))
    for i in chain.live[: chain.n][:10]:
        i = int(i)
        others = chain.live[: chain.n][chain.live[: chain.n] != i]
        rest = make(chain.xs[others], chain.cs[others])
        where, c = chain.xs[i : i + 1], int(chain.cs[i])
        s = saturate(raw_s(m, where, rest), 1.0)[0, c]
        if c < 2:
            s = s - 30 * hc_counts(where, rest)[0]
        got = chain.s_at(float(where[0, 0]), float(where[0, 1]), c, int(chain.nodes[i]), i)
        assert got == pytest.approx(s.item(), abs=1e-5)


@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_scalar_saturation_matches_saturate(mode):
    code = _SAT_SOFT if mode == "soft" else _SAT_HARD
    s = np.array([-5.0, -3.0, -1e-9, 0.0, 1e-9, 0.5, 3.0, 30.0, 1e6])
    expected = saturate(torch.as_tensor(s), 3.0, mode).numpy()
    np.testing.assert_allclose([_saturate_scalar(v, 3.0, code) for v in s], expected, rtol=1e-15)
    assert _saturate_scalar(7.0, np.inf, _SAT_NONE) == 7.0


# 2. Poisson limit


def test_poisson_limit(fit, quad):
    m = model(fill=0.0)
    means = []
    for seed in range(8):
        _, trace = birth_death(
            m,
            quad,
            fit,
            intensity=intensity(0.01),
            n_sweeps=80,
            burn_in=20,
            rng=np.random.default_rng(seed),
        )
        means.append(trace.n[trace.sweep >= 20].mean())
    z = trace.attrs["Z"]
    assert z == pytest.approx(0.01 * (2 * 1600 + 2 * 3200))  # each type over its support
    assert abs(np.mean(means) - z) < 3 * np.sqrt(z / len(means))
    assert not trace.diverged.any() and (trace.n_violations == 0).all()


# 3. Hard core only


def test_hard_core_only(fit, quad):
    out, trace = birth_death(
        model(fill=0.0),
        quad,
        fit,
        intensity=intensity(0.05),
        hard_core=HardCore({"cell": 8.0}),
        n_sweeps=40,
        burn_in=20,
        rng=np.random.default_rng(0),
    )
    assert (trace.n_violations == 0).all()
    assert list(trace.columns) == [
        "sweep",
        "n",
        "n_cell",
        "n_microbe",
        "birth_rate",
        "death_rate",
        "n_violations",
        "diverged",
    ]
    z_cell = 0.05 * 2 * 1600
    assert trace.n_cell.iloc[-1] < 0.5 * z_cell  # the hard core thins the cells
    assert out.vocab == fit.vocab and out.n == trace.n.iloc[-1]
    cells, microbes = out.xy[out.point_block == 0], out.xy[out.point_block == 1]
    assert out.min_distance("cell") >= 8.0
    d = np.linalg.norm(cells[:, None] - microbes[None], axis=2)
    assert (d < 8.0).any()  # no exclusion between blocks
    assert out.min_distance("microbe") < 8.0  # nor within a block without r0


# 4. Divergence and saturation


def test_attraction_diverges_without_saturation(fit, quad):
    # a sweep is ceil(Z) steps (Z is small here), so a diverging chain grows by at
    # most ceil(Z) points per sweep: 200 sweeps leave room to cross 600 early
    kwargs = {"n_sweeps": 200, "burn_in": 0, "stop_if_n_exceeds": 600}
    _, trace = birth_death(
        model(fill=1.0),
        quad,
        fit,
        intensity=intensity(0.002),
        rng=np.random.default_rng(0),
        **kwargs,
    )
    assert trace.diverged.all() and trace.n.iloc[-1] > 600 and trace.sweep.iloc[-1] < 199
    _, trace = birth_death(
        model(fill=1.0, saturation=Saturation(3.0)),
        quad,
        fit,
        intensity=intensity(0.002),
        rng=np.random.default_rng(0),
        **kwargs,
    )
    assert not trace.diverged.any() and trace.sweep.iloc[-1] == 199


# 5. Reproducible


def test_reproducible(fit, quad):
    kwargs = {"hard_core": HC, "n_sweeps": 15, "burn_in": 5}
    m = model(scale=0.5, saturation=Saturation(3.0))
    a, ta = birth_death(
        m, quad, fit, intensity=intensity(0.01), rng=np.random.default_rng(7), **kwargs
    )
    b, tb = birth_death(
        m, quad, fit, intensity=intensity(0.01), rng=np.random.default_rng(7), **kwargs
    )
    np.testing.assert_array_equal(a.xy, b.xy)
    np.testing.assert_array_equal(a.mark, b.mark)
    assert ta.equals(tb)


# 6. The switch


def test_switch_separate_saturation(fit, quad):
    sat = Saturation(1.0)
    m = model(scale=2.0, saturation=sat)
    chain = _Chain(
        m,
        intensity(0.01),
        quad,
        fit,
        resample=["cell"],
        hard_core=HC,
        saturate_frozen_separately=True,
    )
    current = random_state(chain, quad, np.random.default_rng(3))
    frozen = fit.subset(~chain.sim_type[fit.mark])
    where = quad.xy
    s_live, s_frozen = raw_s(m, where, current), raw_s(m, where, frozen)
    expected = sat(s_live) + sat(s_frozen) - 30 * hc_counts(where, current).double()[:, None]
    both = sat(s_live + s_frozen)
    assert not torch.allclose(
        expected[:, :2] + 30 * hc_counts(where, current).double()[:, None], both[:, :2]
    )
    for node in range(quad.n_nodes):
        for c in (0, 1):
            got = chain.s_at(float(where[node, 0]), float(where[node, 1]), c, node)
            assert got == pytest.approx(expected[node, c].item(), abs=1e-5)


@pytest.mark.parametrize(("resample", "saturation"), [(None, Saturation(1.0)), (["cell"], None)])
def test_switch_without_effect(fit, quad, resample, saturation):
    m = model(scale=1.0, saturation=saturation)
    runs = [
        birth_death(
            m,
            quad,
            fit,
            intensity=intensity(0.01),
            resample=resample,
            hard_core=HC,
            saturate_frozen_separately=flag,
            n_sweeps=15,
            burn_in=5,
            rng=np.random.default_rng(11),
        )
        for flag in (False, True)
    ]
    np.testing.assert_array_equal(runs[0][0].xy, runs[1][0].xy)
    assert runs[0][1].equals(runs[1][1])


def test_conditional_chain_keeps_frozen_blocks_out(fit, quad):
    out, trace = birth_death(
        model(fill=0.0),
        quad,
        fit,
        intensity=intensity(0.01),
        resample=["cell"],
        n_sweeps=10,
        burn_in=0,
        rng=np.random.default_rng(0),
    )
    assert set(out.point_block) <= {0} and "n_microbe" not in trace
    assert trace.attrs["Z"] == pytest.approx(0.01 * 2 * 1600)


# errors


def test_errors(fit, quad):
    m, lam, rng = model(), intensity(0.01), np.random.default_rng(0)
    with pytest.raises(ValueError, match="same vocab"):
        other = HomogeneousIntensity(VOCAB[:3], np.zeros(3))
        birth_death(m, quad, fit, intensity=other, rng=rng)
    with pytest.raises(ValueError, match="unknown blocks"):
        birth_death(m, quad, fit, intensity=lam, resample=["host"], rng=rng)
    with pytest.raises(ValueError, match="selects no blocks"):
        birth_death(m, quad, fit, intensity=lam, resample=[], rng=rng)
    with pytest.raises(ValueError, match="burn_in"):
        birth_death(m, quad, fit, intensity=lam, n_sweeps=10, burn_in=10, rng=rng)
    with pytest.raises(ValueError, match="below r_max"):
        birth_death(m, quad, fit, intensity=lam, hard_core=HardCore({"cell": 25.0}), rng=rng)
    with pytest.raises(ValueError, match="Z must be"):
        birth_death(m, quad, fit, intensity=_NoIntensity(), rng=rng)


class _NoIntensity:
    vocab = VOCAB

    def log_lambda(self, xy):
        return np.full((len(xy), 4), -np.inf)
