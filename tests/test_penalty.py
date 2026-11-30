"""Penalties on the interaction curves: ridge, group, smoothness and the curve norm."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch
from test_smalti import BASIS, EPOCHS, PP, smalti

from smalti import Smalti
from smalti.model import (
    EmbeddingInteraction,
    LinearInteraction,
    PinnedInteraction,
    RadialBasis,
    fit,
    loss_terms,
    pseudo_nll,
)
from smalti.model.interaction import _GROUP_EPS, PENALTIES, _gram, _roughness

VOCAB = [("b", f"m{i}") for i in range(3)]
KINDS = [LinearInteraction, EmbeddingInteraction]


def make(cls, seed: int = 0, **kw):
    """An interaction with non-zero, random theta."""
    model = cls(VOCAB, RadialBasis.quadratic(120.0, 5), **kw)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g))
    return model


def by_hand(model, ridge=0.0, group=0.0, smooth=0.0, ridge_curve=0.0, group_curve=0.0) -> float:
    """The penalty from loops over the pairs, in float64 numpy.

    ``int phi^2 dr`` from the basis on its own grid (``np.trapezoid``), not from
    the Gram matrix of the package.
    """
    theta = model.theta().detach().double().numpy()
    omega = _roughness(model.basis)
    r = np.linspace(0.0, model.basis.r_max, 8001)
    b = model.basis(r)
    t = model.n_types
    total = 0.0
    for c in range(t):
        for u in range(c, t):
            m = theta[:, c, u]
            l2 = float(np.trapezoid((b @ m) ** 2, r))
            total += ridge * float(m @ m)
            total += group * math.sqrt(float(m @ m) + _GROUP_EPS)
            total += smooth * float(m @ omega @ m)
            total += ridge_curve * l2
            total += group_curve * math.sqrt(l2 + _GROUP_EPS)
    return total


@pytest.mark.parametrize("cls", KINDS)
@pytest.mark.parametrize(
    "strengths",
    [
        {"ridge": 0.7},
        {"group": 1.3},
        {"smooth": 50.0},
        {"ridge_curve": 0.4},
        {"group_curve": 2.0},
        {"ridge": 0.2, "group": 0.5, "smooth": 3.0, "ridge_curve": 0.1, "group_curve": 0.3},
    ],
)
def test_penalty_by_hand(cls, strengths):
    model = make(cls, **strengths)
    p = model.penalty()
    assert p.dtype == torch.float64 and p.ndim == 0 and p.requires_grad
    # the curve norm by hand uses another grid: agreement to the trapezoidal error
    rtol = 1e-6 if {"ridge_curve", "group_curve"} & set(strengths) else 1e-10
    np.testing.assert_allclose(p.item(), by_hand(model, **strengths), rtol=rtol)


@pytest.mark.parametrize("cls", KINDS)
def test_no_penalty_is_a_constant_zero(cls):
    model = make(cls)
    p = model.penalty()
    assert p.item() == 0.0 and not p.requires_grad
    assert not model.has_penalty
    assert "ridge" not in repr(model)
    assert "ridge=0.5" in repr(make(cls, ridge=0.5))


def test_strength_errors():
    for name in PENALTIES:
        with pytest.raises(ValueError, match=name):
            LinearInteraction(VOCAB, RadialBasis.quadratic(120.0, 5), **{name: -1.0})
        with pytest.raises(ValueError, match=name):
            LinearInteraction(VOCAB, RadialBasis.quadratic(120.0, 5), **{name: math.inf})


def test_omega_of_one_bump_is_the_analytic_integral():
    # one bump in the middle of a long range: int_R B''^2 dr = 3 sqrt(pi) / (4 w^3)
    w = 6.0
    basis = RadialBasis(np.array([100.0]), np.array([w]), 200.0)
    omega = _roughness(basis)
    np.testing.assert_allclose(omega[0, 0], 3 * math.sqrt(math.pi) / (4 * w**3), rtol=1e-6)


def test_gram_of_one_bump_is_the_analytic_integral():
    # one bump in the middle of a long range: int_R B^2 dr = w sqrt(pi)
    # (B = exp(-0.5 ((r - c) / w)^2), so B^2 is a Gaussian of sd w / sqrt(2))
    w = 6.0
    basis = RadialBasis(np.array([100.0]), np.array([w]), 200.0)
    np.testing.assert_allclose(_gram(basis)[0, 0], w * math.sqrt(math.pi), rtol=1e-9)


@pytest.mark.parametrize("cls", KINDS)
def test_curve_terms_are_the_integral_of_phi_squared(cls):
    model = make(cls, ridge_curve=1.0).double()
    r = np.linspace(0.0, model.basis.r_max, 24_001)
    phi = model.profile(r)
    integral = np.trapezoid(phi**2, r, axis=0)
    pairs = [(c, u) for c in range(3) for u in range(c, 3)]
    np.testing.assert_allclose(
        model.penalty().item(), sum(integral[c, u] for c, u in pairs), rtol=1e-6
    )
    group = make(cls, group_curve=1.0).double()
    expected = sum(math.sqrt(integral[c, u] + _GROUP_EPS) for c, u in pairs)
    np.testing.assert_allclose(group.penalty().item(), expected, rtol=1e-6)


def test_overlapping_bumps_of_opposite_sign_are_small_in_the_curve_norm():
    """Two nearly equal bumps with coefficients +a and -a: large coefficients, tiny curve."""
    basis = RadialBasis(np.array([60.0, 61.0]), np.array([20.0, 20.0]), 120.0)
    vocab = [("b", "x")]
    kw = {"ridge": 1.0}
    ridge = LinearInteraction(vocab, basis, **kw)
    curve = LinearInteraction(vocab, basis, ridge_curve=1.0)
    for model in (ridge, curve):
        with torch.no_grad():
            model.A[:, 0, 0] = torch.tensor([5.0, -5.0])
    assert ridge.penalty().item() == pytest.approx(50.0)
    assert curve.penalty().item() < 0.05 * ridge.penalty().item()


@pytest.mark.parametrize("cls", KINDS)
def test_smooth_term_is_the_integral_of_phi_second_derivative_squared(cls):
    model = make(cls, smooth=1.0).double()  # float64, so that the differences are exact
    r = np.linspace(0.0, model.basis.r_max, 24_001)
    phi = model.profile(r)  # (n, T, T)
    d2 = np.gradient(np.gradient(phi, r, axis=0), r, axis=0)
    integral = np.trapezoid(d2**2, r, axis=0)  # (T, T)
    expected = sum(integral[c, u] for c in range(3) for u in range(c, 3))
    np.testing.assert_allclose(model.penalty().item(), expected, rtol=2e-3)


@pytest.mark.parametrize("cls", KINDS)
def test_gradient_flows(cls):
    model = make(cls, ridge=0.1, group=0.1, smooth=0.1, ridge_curve=0.1, group_curve=0.1)
    model.penalty().backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads)


@pytest.mark.parametrize("name", ["group", "group_curve"])
def test_group_gradient_is_finite_at_zero(name):
    model = LinearInteraction(VOCAB, RadialBasis.quadratic(120.0, 5), **{name: 1.0})
    model.penalty().backward()
    assert torch.isfinite(model.A.grad).all() and float(model.A.grad.abs().sum()) == 0.0


def test_to_linear_keeps_the_strengths():
    emb = make(EmbeddingInteraction, ridge=0.3, smooth=2.0, group_curve=0.7)
    lin = emb.to_linear()
    assert lin.penalty_strengths == emb.penalty_strengths
    assert (lin.ridge, lin.group, lin.smooth, lin.ridge_curve, lin.group_curve) == (
        0.3, 0.0, 2.0, 0.0, 0.7
    )  # fmt: skip
    np.testing.assert_allclose(lin.penalty().item(), emb.penalty().item(), rtol=1e-6)


@pytest.mark.parametrize("cls", KINDS)
def test_pinned_takes_the_penalty_of_base(cls):
    base = make(cls, ridge=0.4, smooth=1.0, ridge_curve=0.2, group_curve=0.3)
    t0, t1 = VOCAB[0], VOCAB[1]
    pinned = PinnedInteraction(base, [(t0, t1, 30.0, 0.25)])
    assert pinned.penalty().item() == base.penalty().item()
    assert pinned.penalty_strengths == base.penalty_strengths
    # one step on the penalty alone: the pin still holds
    opt = torch.optim.SGD(base.parameters(), lr=0.01)
    pinned.penalty().backward()
    opt.step()
    np.testing.assert_allclose(pinned.profile(30.0)[0, 0, 1], 0.25, atol=1e-5)


# ----------------------------------------------------------------------
# in the loss


def test_zero_strengths_give_the_same_fit_bit_for_bit():
    """All strengths 0: the same fit as with the plain data term."""
    sm = smalti(interaction="linear", ridge=0.0, group=0.0, smooth=0.0)
    sm.fit(EPOCHS)
    ref = smalti(interaction="linear")
    model, d_fit, d_val = ref.model, ref.design("fit"), ref.design("val")
    torch.manual_seed(ref.seed)
    fit(model, lambda: pseudo_nll(model, d_fit), lambda: pseudo_nll(model, d_val), epochs=EPOCHS)
    assert torch.equal(sm.model.interaction.theta(), model.interaction.theta())
    assert sm.pnll() == ref.pnll()


def test_loss_terms_divide_the_penalty_by_the_points():
    sm = smalti(interaction="linear", ridge=2.0)
    with torch.no_grad():
        sm.model.interaction.A.fill_(0.3)
    d = sm.design("fit")
    terms = loss_terms(sm.model, d)
    np.testing.assert_allclose(
        terms["penalty"].item(), sm.model.penalty().item() / d.n_points, rtol=1e-12
    )
    assert "penalty" not in loss_terms(smalti(interaction="linear").model, d)


def test_smalti_region_loss_is_pnll_plus_penalty_over_n_fit():
    sm = smalti(interaction="linear", ridge=50.0, smooth=10.0, ridge_curve=2.0, group_curve=3.0)
    assert sm.model.interaction.ridge == 50.0
    sm.fit(EPOCHS)
    ref = smalti(interaction="linear", ridge=50.0, smooth=10.0, ridge_curve=2.0, group_curve=3.0)
    model, d_fit, d_val = ref.model, ref.design("fit"), ref.design("val")
    torch.manual_seed(ref.seed)
    fit(model, lambda: pseudo_nll(model, d_fit) + model.penalty() / d_fit.n_points,
        lambda: pseudo_nll(model, d_val), epochs=EPOCHS)  # fmt: skip
    assert torch.equal(sm.model.interaction.theta(), model.interaction.theta())


def norm(s):
    return float(s.model.interaction.theta().detach().norm())


@pytest.mark.parametrize("intensity", ["region", "latent"])
def test_a_strong_ridge_shrinks_the_curves(intensity):
    # no PNLL ramp, so that the interaction trains from the first epoch on
    kw = {"pp_weight": None, "select_from": 0} if intensity == "latent" else {}
    free = smalti(intensity=intensity, interaction="linear")
    strong = smalti(intensity=intensity, interaction="linear", ridge=1e4)
    free.fit(20, early_stopping=False, **kw)
    strong.fit(20, early_stopping=False, **kw)
    assert norm(free) > 0
    assert norm(strong) < norm(free)


def test_early_stopping_false_keeps_the_last_epoch():
    sm = smalti(interaction="linear")
    trace = sm.fit(EPOCHS, early_stopping=False)
    assert trace.best.sum() == 1 and trace.epoch[trace.best].item() == EPOCHS
    # the kept parameters are those after EPOCHS steps: refitting by hand without restoring
    ref = smalti(interaction="linear")
    model, d_fit, d_val = ref.model, ref.design("fit"), ref.design("val")
    torch.manual_seed(ref.seed)
    fit(model, lambda: pseudo_nll(model, d_fit), lambda: pseudo_nll(model, d_val),
        epochs=EPOCHS, restore_best=False)  # fmt: skip
    assert torch.equal(sm.model.interaction.theta(), model.interaction.theta())


def test_object_interaction_with_strengths_is_an_error():
    obj = LinearInteraction(PP.vocab, BASIS)
    with pytest.raises(ValueError, match="set them on the interaction object"):
        smalti(interaction=obj, ridge=1.0)
    with pytest.raises(ValueError, match="set them on the interaction object"):
        smalti(interaction=obj, group_curve=1.0)


@pytest.mark.parametrize("kind", ["linear", "embedding"])
def test_save_and_load_keep_the_strengths(kind, tmp_path):
    sm = smalti(interaction=kind, ridge=0.5, group=0.25, smooth=3.0, ridge_curve=0.125,
                group_curve=4.0)  # fmt: skip
    sm.fit(EPOCHS)
    sm.save(tmp_path / "sm.pt")
    back = Smalti.load(tmp_path / "sm.pt")
    b = back.model.interaction
    assert tuple(b.penalty_strengths.values()) == (0.5, 0.25, 3.0, 0.125, 4.0)
    assert back.model.penalty().item() == sm.model.penalty().item()
    assert "ridge=0.5" in repr(back)


def test_old_files_without_strengths_load(tmp_path):
    sm = smalti(interaction="linear")
    sm.save(tmp_path / "sm.pt")
    state = torch.load(tmp_path / "sm.pt", weights_only=True)
    for k in PENALTIES:
        del state["settings"]["interaction"][k]
    torch.save(state, tmp_path / "old.pt")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        back = Smalti.load(tmp_path / "old.pt")
    assert not back.model.interaction.has_penalty
