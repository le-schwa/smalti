from __future__ import annotations

import numpy as np
import pytest
import torch

import smalti
from smalti.model import LinearInteraction, RadialBasis, Saturation, saturate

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
    n = torch.rand(6, 4, 3) * 5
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
