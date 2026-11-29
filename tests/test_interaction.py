from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

import smalti
from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model import (
    EmbeddingInteraction,
    GibbsModel,
    HardCore,
    HomogeneousIntensity,
    LinearInteraction,
    PinnedInteraction,
    RadialBasis,
    Saturation,
    birth_death,
    gibbs_design,
    pseudo_nll,
    quadrature,
    saturate,
    saturation_report,
)

VOCAB2 = (("cell", "enterocyte"), ("microbe", "Bacteroides"))


def make(t: int = 3, k: int = 4, seed: int | None = 0) -> LinearInteraction:
    vocab = [("b", f"m{i}") for i in range(t)]
    model = LinearInteraction(vocab, RadialBasis.quadratic(r_max=120.0, n=k))
    if seed is not None:
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            model.A.copy_(torch.randn(model.A.shape, generator=g))
    return model


def loop_s(n: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """S[u, c] = sum_k sum_t theta[k, c, t] * n[u, k, t], with explicit loops."""
    m, k_basis, t_types = n.shape
    out = np.zeros((m, t_types))
    for u in range(m):
        for c in range(t_types):
            for k in range(k_basis):
                for t in range(t_types):
                    out[u, c] += theta[k, c, t] * n[u, k, t]
    return out


def test_starts_at_zero():
    model = make(seed=None)
    assert model.A.dtype == torch.float32
    assert torch.count_nonzero(model.theta()) == 0
    n = torch.rand(5, 4, 3)
    s = model(n)
    assert s.shape == (5, 3)
    assert torch.count_nonzero(s) == 0


def test_theta_symmetric():
    theta = make().theta()
    assert theta.shape == (4, 3, 3)
    assert torch.equal(theta, theta.transpose(1, 2))


def test_by_hand():
    model = LinearInteraction(VOCAB2, RadialBasis.quadratic(r_max=120.0, n=2))
    with torch.no_grad():
        model.A[0] = torch.tensor([[1.0, -1.0], [-1.0, 2.0]])
        model.A[1] = 0.0
    n = torch.tensor([[[1.00, 0.00], [0.14, 0.14]]])  # rows: bumps, columns: types
    torch.testing.assert_close(model(n), torch.tensor([[1.0, -1.0]]))


def test_against_loop():
    model = make()
    g = torch.Generator().manual_seed(1)
    for m in (1, 5):
        n = torch.rand(m, 4, 3, generator=g)
        expected = loop_s(n.double().numpy(), model.theta().detach().double().numpy())
        np.testing.assert_allclose(model(n).detach().numpy(), expected, rtol=1e-5, atol=1e-6)


def test_empty_input():
    s = make()(torch.zeros(0, 4, 3))
    assert s.shape == (0, 3)


def test_profile():
    model = make()
    r = np.array([0.0, 5.0, 30.0, 119.0, 120.0, 120.5, 500.0])
    phi = model.profile(r)
    assert isinstance(phi, np.ndarray) and phi.shape == (len(r), 3, 3)
    b = model.basis(r)
    theta = model.theta().detach().numpy()
    expected = np.zeros_like(phi)
    for k in range(model.n_basis):
        expected += b[:, k, None, None] * theta[k][None]
    np.testing.assert_allclose(phi, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(phi, phi.transpose(0, 2, 1))
    assert (phi[r > model.basis.r_max] == 0).all()
    assert np.abs(phi[r <= model.basis.r_max]).max() > 0
    assert model.profile(30.0).shape == (1, 3, 3)


def test_gradient_only_on_A():
    model = make()
    n = torch.rand(6, 4, 3)
    model(n).sum().backward()
    grads = {name: p.grad for name, p in model.named_parameters()}
    assert set(grads) == {"A"} and grads["A"] is not None
    assert n.grad is None


def test_gradcheck():
    model = make().double()
    a = model.A.detach().clone().requires_grad_(True)
    n = torch.rand(5, 4, 3, dtype=torch.float64, requires_grad=True)

    def f(a, n):
        return torch.func.functional_call(model, {"A": a}, (n,))

    assert torch.autograd.gradcheck(f, (a, n))


def test_n_free_and_repr():
    vocab = [("b", f"m{i}") for i in range(34)]
    model = LinearInteraction(vocab, RadialBasis.quadratic())
    assert model.n_free == 4760
    assert repr(model) == "LinearInteraction(T=34, K=8, 4,760 free parameters)"
    assert model.vocab == tuple(vocab) and model.n_types == 34 and model.n_basis == 8
    # the free parameters are the distinct entries of theta
    assert model.n_free == len(np.unique(make(t=34, k=8).theta().detach().numpy()))


def test_errors():
    model = make()
    with pytest.raises(ValueError, match=r"\(m, K, T\)"):
        model(torch.zeros(4, 3))
    with pytest.raises(ValueError, match="K = 4"):
        model(torch.zeros(2, 5, 3))
    with pytest.raises(ValueError, match="T = 3"):
        model(torch.zeros(2, 4, 2))
    with pytest.raises(ValueError, match="dtype"):
        model(torch.zeros(2, 4, 3, dtype=torch.float64))
    with pytest.raises(ValueError, match="unique"):
        LinearInteraction([("b", "x"), ("b", "x")], RadialBasis.quadratic())
    with pytest.raises(TypeError, match="RadialBasis"):
        LinearInteraction(VOCAB2, None)


def test_neighbour_sums_values_fit():
    # NeighbourSums.values is float32 (n_active, K, T): it goes straight into forward
    basis = RadialBasis.quadratic(r_max=120.0, n=4)
    vocab = [("b", "m0"), ("b", "m1"), ("b", "m2")]
    pattern = smalti.PointPattern(
        np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 50.0]]), np.array([0, 1, 2]), vocab
    )
    ns = smalti.model.neighbour_sums(np.array([[5.0, 5.0], [500.0, 500.0]]), pattern, basis)
    model = LinearInteraction(vocab, basis)
    s = model(torch.from_numpy(np.array(ns.values)))
    assert s.shape == (ns.n_active, 3)


def test_top_level_import():
    assert smalti.model.LinearInteraction is LinearInteraction


def test_without_saturation_forward_is_raw():
    model = make()
    assert model.saturation is None
    n = torch.rand(6, 4, 3) * 5
    assert torch.equal(model(n), model.raw(n))  # bitwise


def test_with_saturation():
    sat = Saturation(1.0, "soft")
    model = make()
    sat_model = LinearInteraction(model.vocab, model.basis, saturation=sat)
    with torch.no_grad():
        sat_model.A.copy_(model.A)
    n = torch.rand(6, 4, 3, generator=torch.Generator().manual_seed(0)) * 5  # S > 1 and S < 0
    raw = sat_model.raw(n)
    assert (raw > 1.0).any() and (raw < 0).any()
    assert torch.equal(raw, model(n))
    assert torch.equal(sat_model(n), saturate(raw, 1.0, "soft"))
    assert (sat_model(n) < 1.0).all()
    r = np.linspace(0, 130, 27)
    np.testing.assert_array_equal(sat_model.profile(r), model.profile(r))  # phi is unbounded
    assert repr(sat_model).endswith("free parameters, Saturation(soft, bound 1))")
    with pytest.raises(ValueError, match="K = 4"):
        sat_model.raw(torch.zeros(2, 5, 3))
    with pytest.raises(TypeError, match="Saturation"):
        LinearInteraction(VOCAB2, model.basis, saturation=3.0)


# ----------------------------------------------------------------------
# EmbeddingInteraction (the reference's interaction)

E_LABELS = np.array([[1, 1, 0, 0], [1, 1, 2, 2], [0, 0, 2, 2], [-1, -1, -1, -1]])
E_NAMES = {1: "tissue", 2: "lumen"}
E_SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
E_VOCAB = (("cell", "a"), ("cell", "b"), ("microbe", "m"), ("microbe", "n"))
E_BASIS = RadialBasis.quadratic(r_max=25.0, n=3)
E_XY = [(5, 5), (25, 15), (35, 35), (15, 30), (55, 30), (70, 50), (65, 25), (50, 45)]
E_MARK = [0, 1, 1, 0, 2, 2, 3, 3]


def embedding(seed=None, saturation=None, **kw) -> EmbeddingInteraction:
    model = EmbeddingInteraction(E_VOCAB, E_BASIS, saturation=saturation, **kw)
    if seed is not None:  # every parameter random, the head included
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
    return model


@pytest.fixture
def scene():
    domain = Domain.from_labels(E_LABELS, px_um=20.0, names=E_NAMES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = PointPattern(np.asarray(E_XY, dtype=float), np.asarray(E_MARK), E_VOCAB)
        quad = quadrature(domain, pp, E_SUPPORT, spacing_um=10.0)
    lam = HomogeneousIntensity.from_pattern(pp, quad)
    hc = HardCore({"cell": 6.0})
    d = gibbs_design(pp, pp, quad, E_BASIS, lam, hard_core=hc)
    return {"pp": pp, "quad": quad, "lam": lam, "hc": hc, "d": d}


def test_embedding_symmetric():
    model = embedding(seed=0)
    theta = model.theta()
    assert theta.shape == (3, 4, 4)
    assert torch.equal(theta, theta.transpose(1, 2))
    assert torch.count_nonzero(theta) > 0
    prof = model.profile(np.linspace(0, 30, 31))
    np.testing.assert_array_equal(prof, prof.transpose(0, 2, 1))


def test_embedding_starts_at_zero(scene):
    d = scene["d"]
    model = embedding()
    assert model.embed.weight.dtype == torch.float32
    assert torch.count_nonzero(model.theta()) == 0
    assert torch.count_nonzero(model.embed.weight) > 0  # only the head is zero
    assert torch.count_nonzero(model(torch.rand(5, 3, 4))) == 0
    with torch.no_grad():  # the Poisson model with the fixed intensity
        got = pseudo_nll(model, d)
        want = pseudo_nll(LinearInteraction(E_VOCAB, E_BASIS), d)
    assert got.item() == want.item()


def test_embedding_matches_the_reference_initialisation():
    state = torch.random.get_rng_state()
    model = EmbeddingInteraction(E_VOCAB, E_BASIS)  # seed 2
    assert torch.equal(torch.random.get_rng_state(), state)  # global RNG untouched
    torch.manual_seed(2)  # neural_gibbs.Interaction.__init__, verbatim order
    embed = torch.nn.Embedding(4, 8)
    torch.nn.init.normal_(embed.weight, std=0.5)
    first = torch.nn.Linear(16, 32)
    torch.random.set_rng_state(state)
    assert torch.equal(model.embed.weight, embed.weight)
    assert torch.equal(model.pair_net[0].weight, first.weight)
    assert torch.equal(model.pair_net[0].bias, first.bias)
    assert model.n_free == 4 * 8 + (16 * 32 + 32) + (32 * 3 + 3)


def test_embedding_gradients_reach_every_layer(scene):
    d = scene["d"]
    model = embedding()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(2):  # the zero head blocks the gradient upstream on the first step only
        opt.zero_grad()
        pseudo_nll(model, d).backward()
        opt.step()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_embedding_by_hand():
    model = EmbeddingInteraction(E_VOCAB, E_BASIS, embed_dim=2, hidden_pair=(3,))
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(0.3 * torch.randn(p.shape, generator=g))
    e = model.embed.weight.detach().numpy().astype(np.float64)
    w1 = model.pair_net[0].weight.detach().numpy().astype(np.float64)
    b1 = model.pair_net[0].bias.detach().numpy().astype(np.float64)
    w2 = model.pair_net[2].weight.detach().numpy().astype(np.float64)
    b2 = model.pair_net[2].bias.detach().numpy().astype(np.float64)
    want = np.zeros((3, 4, 4))
    for c in range(4):
        for t in range(4):
            x = np.concatenate([e[c] + e[t], e[c] * e[t]])
            want[:, c, t] = w2 @ np.tanh(w1 @ x + b1) + b2
    np.testing.assert_allclose(model.theta().detach().numpy(), want, rtol=1e-5, atol=1e-6)


def test_to_linear_is_the_same_interaction():
    model = embedding(seed=1, saturation=Saturation(1.0, "soft"))
    lin = model.to_linear()
    assert isinstance(lin, LinearInteraction)
    assert lin.saturation is model.saturation and lin.basis is model.basis
    assert torch.equal(lin.theta(), model.theta())
    n = torch.rand(7, 3, 4)
    assert torch.equal(lin(n), model(n))
    assert torch.equal(lin.raw(n), model.raw(n))
    r = np.linspace(0, 30, 61)
    np.testing.assert_array_equal(lin.profile(r), model.profile(r))
    with torch.no_grad():  # independent copy
        model.embed.weight.add_(1.0)
    assert not torch.equal(lin.theta(), model.theta())


def test_embedding_with_saturation_hard_core_and_sampler(scene, tmp_path):
    pp, quad, lam, hc, d = (scene[k] for k in ("pp", "quad", "lam", "hc", "d"))
    model = embedding(seed=2, saturation=Saturation(0.5, "soft"))
    lin = model.to_linear()
    with torch.no_grad():  # saturation and hard core act as for LinearInteraction
        assert pseudo_nll(model, d).item() == pseudo_nll(lin, d).item()
    rep, rep_lin = saturation_report(model, d), saturation_report(lin, d)
    pd_testing = pytest.importorskip("pandas.testing")
    pd_testing.assert_frame_equal(rep, rep_lin)
    kw = {"intensity": lam, "hard_core": hc, "n_sweeps": 6, "burn_in": 3}
    a, ta = birth_death(model, quad, pp, rng=np.random.default_rng(0), **kw)
    b, _ = birth_death(lin, quad, pp, rng=np.random.default_rng(0), **kw)
    np.testing.assert_array_equal(a.xy, b.xy)
    assert int(ta.n_violations.max()) == 0

    torch.save(model, tmp_path / "model.pt")
    back = torch.load(tmp_path / "model.pt", weights_only=False)
    torch.save(model.state_dict(), tmp_path / "state.pt")
    fresh = embedding(saturation=Saturation(0.5, "soft"))
    fresh.load_state_dict(torch.load(tmp_path / "state.pt"))
    for m in (back, fresh):
        assert torch.equal(m.theta(), model.theta())
        assert repr(m.saturation) == repr(model.saturation)


def test_embedding_errors():
    with pytest.raises(ValueError, match="embed_dim"):
        EmbeddingInteraction(E_VOCAB, E_BASIS, embed_dim=0)
    with pytest.raises(ValueError, match="hidden_pair"):
        EmbeddingInteraction(E_VOCAB, E_BASIS, hidden_pair=(0,))
    with pytest.raises(ValueError, match="dtype"):
        embedding()(torch.rand(2, 3, 4, dtype=torch.float64))


# ----------------------------------------------------------------------
# PinnedInteraction

A, B, M, N = E_VOCAB
PINS = [  # a pair with two pins, a pair with K = 3 pins, a diagonal pair
    (A, M, 4.0, 0.0),
    (M, A, 12.0, -0.3),  # the order of the types does not matter
    (B, A, 0.0, 1.5),
    (A, B, 9.0, 0.0),
    (A, B, 20.0, 0.2),
    (N, N, 15.0, -0.1),
]


def base_of(kind: str, seed: int = 3, saturation=None):
    """A float64 interaction with random parameters."""
    if kind == "linear":
        model = LinearInteraction(E_VOCAB, E_BASIS, saturation=saturation)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            model.A.copy_(0.5 * torch.randn(model.A.shape, generator=g))
        return model.double()
    return embedding(seed=seed, saturation=saturation).double()


def pair_index(a, b) -> tuple[int, int]:
    return E_VOCAB.index(a), E_VOCAB.index(b)


def gram(basis, n=4001) -> np.ndarray:
    r = np.linspace(0.0, basis.r_max, n)
    b = basis(r)
    return np.trapezoid(b[:, :, None] * b[:, None, :], r, axis=0)


KINDS = pytest.mark.parametrize("kind", ["linear", "embedding"])


@KINDS
def test_pins_hold_exactly(kind):
    model = PinnedInteraction(base_of(kind), PINS)
    for a, b, r, v in PINS:
        c, t = pair_index(a, b)
        phi = model.profile(r)
        assert abs(phi[0, c, t] - v) < 1e-10 and abs(phi[0, t, c] - v) < 1e-10
    assert model.n_pins == 6 and model.n_pairs == 3
    assert model.pins[1] == (M, A, 12.0, -0.3)


@KINDS
def test_pinned_symmetric_and_other_pairs_unchanged(kind):
    base = base_of(kind)
    model = PinnedInteraction(base, PINS)
    theta, ref = model.theta(), base.theta()
    assert theta.is_contiguous() and theta.shape == ref.shape
    assert torch.equal(theta, theta.transpose(1, 2))
    pinned = {frozenset(pair_index(a, b)) for a, b, _, _ in PINS}
    for c in range(4):
        for t in range(4):
            same = torch.equal(theta[:, c, t], ref[:, c, t])
            assert same is (frozenset((c, t)) not in pinned), (c, t)


@KINDS
def test_pinned_is_the_closest_curve(kind):
    base = base_of(kind)
    model = PinnedInteraction(base, PINS)
    g = gram(E_BASIS)
    r = np.linspace(0.0, E_BASIS.r_max, 20001)  # an independent quadrature
    b_r = E_BASIS(r)
    rng = np.random.default_rng(0)
    for a, b in ((A, M), (A, B), (N, N)):
        c, t = pair_index(a, b)
        pins = [(pr, pv) for pa, pb, pr, pv in PINS if {pa, pb} == {a, b}]
        a_mat = E_BASIS(np.array([p[0] for p in pins]))
        v = np.array([p[1] for p in pins])
        m = base.theta()[:, c, t].detach().numpy()
        got = model.theta()[:, c, t].detach().numpy()
        # min (m' - m)^T G (m' - m) s.t. A m' = v, by the KKT system
        p, k = a_mat.shape
        kkt = np.block([[g, a_mat.T], [a_mat, np.zeros((p, p))]])
        want = np.linalg.solve(kkt, np.concatenate([g @ m, v]))[:k]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)

        def cost(m2, m=m):
            return np.trapezoid((b_r @ (m2 - m)) ** 2, r)

        null = np.linalg.svd(a_mat)[2][p:]  # rows span {n : A n = 0}
        for _ in range(5):
            if len(null) == 0:
                break
            n = rng.normal(size=len(null)) @ null
            for eps in (1e-3, 1.0):
                assert cost(got + eps * n) > cost(got)


@KINDS
def test_pins_on_the_curve_change_nothing(kind):
    base = base_of(kind)
    c, t = pair_index(A, M)
    phi = base.profile([5.0, 18.0])
    pins = [(A, M, 5.0, phi[0, c, t]), (A, M, 18.0, phi[1, c, t])]
    model = PinnedInteraction(base, pins)
    torch.testing.assert_close(model.theta(), base.theta(), rtol=0, atol=1e-12)


@KINDS
def test_pinned_gradients_and_training(kind):
    base = base_of(kind)
    model = PinnedInteraction(base, PINS)
    assert {n for n, _ in model.named_parameters()} == {
        f"base.{n}" for n, _ in base.named_parameters()
    }
    target = torch.randn(model.theta().shape, generator=torch.Generator().manual_seed(9))
    target = target.double()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(5):
        opt.zero_grad()
        ((model.theta() - target) ** 2).sum().backward()
        opt.step()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    for a, b, r, v in PINS:
        c, t = pair_index(a, b)
        assert abs(model.profile(r)[0, c, t] - v) < 1e-10


def test_pinned_linear_closed_form():
    base = base_of("linear")
    model = PinnedInteraction(base, PINS[:2])
    c, t = pair_index(A, M)
    a_mat = E_BASIS(np.array([4.0, 12.0]))
    v = np.array([0.0, -0.3])
    m = base.theta()[:, c, t].detach().numpy()
    gi = np.linalg.inv(gram(E_BASIS))
    dm = gi @ a_mat.T @ np.linalg.inv(a_mat @ gi @ a_mat.T) @ (v - a_mat @ m)
    np.testing.assert_allclose(model.theta()[:, c, t].detach().numpy(), m + dm, atol=1e-10)


@KINDS
def test_pinned_in_gibbs_model(kind, scene, tmp_path):
    pp, quad, lam, hc, d = (scene[k] for k in ("pp", "quad", "lam", "hc", "d"))
    sat = Saturation(0.5, "soft")
    base = base_of(kind, saturation=sat).float()
    pinned = PinnedInteraction(base, PINS)
    assert pinned.saturation is sat and pinned.basis is base.basis and pinned.vocab == base.vocab
    model = GibbsModel(pinned, lam)
    with torch.no_grad():
        val = pseudo_nll(model, d)
    assert torch.isfinite(val)
    assert model.penalty().item() == 0.0
    kw = {"intensity": lam, "hard_core": hc, "n_sweeps": 4, "burn_in": 2}
    _, trace = birth_death(model, quad, pp, rng=np.random.default_rng(0), **kw)
    assert int(trace.n_violations.max()) == 0
    torch.save(model, tmp_path / "model.pt")
    back = torch.load(tmp_path / "model.pt", weights_only=False)
    assert torch.equal(back.interaction.theta(), pinned.theta())
    assert back.interaction.pins == pinned.pins
    assert "base" in repr(pinned) and "6 pins on 3 pairs" in repr(pinned)
    assert pinned.n_free == base.n_free


def test_pinned_errors():
    base = base_of("linear")
    cases = [
        ([(("cell", "x"), A, 5.0, 0.0)], "unknown type"),
        ([(A, B, -1.0, 0.0)], "radius"),
        ([(A, B, 25.5, 0.0)], "radius"),
        ([(A, B, float("nan"), 0.0)], "radius"),
        ([(A, B, 5.0, float("inf"))], "value"),
        ([(A, B, 5.0, 0.0), (B, A, 5.0, 1.0)], "same radius"),
        ([(A, B, r, 0.0) for r in (0.0, 5.0, 10.0, 20.0)], "at most K"),
        ([(A, B, 10.0, 0.0), (A, B, 10.0 + 1e-6, 0.0)], "too close"),
        ([(A, B, 5.0)], "a pin is"),
    ]
    for pins, msg in cases:
        with pytest.raises(ValueError, match=msg):
            PinnedInteraction(base, pins)
    with pytest.raises(TypeError, match="BasisInteraction"):
        PinnedInteraction(torch.nn.Linear(2, 2), [])
