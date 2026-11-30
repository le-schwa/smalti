"""Coefficients fixed at 0: `hard_core_mask` and ``coef_mask`` of the interactions."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from test_smalti import BASIS, EPOCHS, HC, PP, smalti

from smalti import Smalti
from smalti.model import (
    EmbeddingInteraction,
    HardCore,
    LinearInteraction,
    PinnedInteraction,
    RadialBasis,
    hard_core_mask,
)

KINDS = [LinearInteraction, EmbeddingInteraction]
B8 = RadialBasis.quadratic(120.0, 8)  # centres 0, 2.45, 9.8, ...; widths 7.5 at the start
VOCAB = [("cell", "A"), ("cell", "B"), ("microbe", "x")]


def test_mask_by_pair_and_rule():
    m = hard_core_mask(VOCAB, B8, HardCore({"cell": 6.0}))
    assert m.shape == (8, 3, 3) and m.dtype == bool
    np.testing.assert_array_equal(m, m.transpose(0, 2, 1))
    # cell x cell: centres 0 and 2.45 are below 6 µm
    for i, j in [(0, 0), (0, 1), (1, 1)]:
        np.testing.assert_array_equal(m[:, i, j], [False, False] + [True] * 6)
    # pairs with the microbe have no hard core
    assert m[:, :, 2].all() and m[:, 2, :].all()
    # half_width: c + w/2 < r0, so only the bump at 0 (0 + 3.75 < 6); 2.45 + 3.75 >= 6
    h = hard_core_mask(VOCAB, B8, HardCore({"cell": 6.0}), rule="half_width")
    np.testing.assert_array_equal(h[:, 0, 0], [False] + [True] * 7)
    assert hard_core_mask(VOCAB, B8, None).all()
    assert hard_core_mask(VOCAB, B8, HardCore({"microbe": 50.0}))[:, 2, 2].sum() == 3  # 61, 88, 120


def test_mask_errors():
    with pytest.raises(ValueError, match="rule"):
        hard_core_mask(VOCAB, B8, HardCore({"cell": 6.0}), rule="edge")
    small = RadialBasis(np.array([0.0, 2.0]), np.array([3.0, 3.0]), 20.0)
    with pytest.raises(ValueError, match="every bump"):
        hard_core_mask(VOCAB, small, HardCore({"cell": 6.0}))


@pytest.mark.parametrize("cls", KINDS)
def test_coef_mask_errors(cls):
    good = hard_core_mask(VOCAB, B8, HardCore({"cell": 6.0}))
    with pytest.raises(ValueError, match="bool array of shape"):
        cls(VOCAB, B8, coef_mask=good.astype(float))
    with pytest.raises(ValueError, match="bool array of shape"):
        cls(VOCAB, B8, coef_mask=good[:4])
    bad = good.copy()
    bad[5, 0, 2] = False
    with pytest.raises(ValueError, match="symmetric"):
        cls(VOCAB, B8, coef_mask=bad)


def randomised(cls, **kw):
    model = cls(VOCAB, B8, **kw)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g))
    return model


@pytest.mark.parametrize("cls", KINDS)
def test_theta_is_zero_where_fixed_and_gets_no_gradient(cls):
    mask = hard_core_mask(VOCAB, B8, HardCore({"cell": 6.0}))
    model = randomised(cls, coef_mask=mask)
    free = randomised(cls)
    th = model.theta()
    assert (th.detach().numpy()[~mask] == 0).all()
    # where free, the same weights as without a mask, bit for bit
    np.testing.assert_array_equal(th.detach().numpy()[mask], free.theta().detach().numpy()[mask])
    # a loss on the fixed entries alone has no gradient in any parameter
    fixed = torch.as_tensor(~mask, dtype=th.dtype)
    grads = torch.autograd.grad((th * fixed).sum() + (th**2 * fixed).sum(),
                                list(model.parameters()), allow_unused=True, retain_graph=True)  # fmt: skip
    assert all(g is None or float(g.abs().sum()) == 0.0 for g in grads)
    # and a loss on the free entries has one
    grads = torch.autograd.grad((th**2).sum(), list(model.parameters()))
    assert any(float(g.abs().sum()) > 0 for g in grads)


def test_all_true_mask_is_the_unmasked_model():
    model = randomised(LinearInteraction)
    masked = randomised(LinearInteraction, coef_mask=np.ones((8, 3, 3), dtype=bool))
    assert torch.equal(model.theta(), masked.theta())


@pytest.mark.parametrize("kind", ["linear", "embedding"])
def test_fixed_coefficients_stay_zero_after_training(kind):
    sm = smalti(interaction=kind, mask_hard_core=True)
    sm.fit(EPOCHS, early_stopping=False)
    mask = hard_core_mask(sm.split.fit.vocab, BASIS, sm.hard_core)
    assert not mask.all()
    th = sm.model.interaction.theta().detach().numpy()
    assert (th[~mask] == 0).all() and np.abs(th[mask]).max() > 0
    if kind == "linear":  # the parameters behind a fixed coefficient never move
        a = sm.model.interaction.A.detach().numpy()
        assert ((a + a.transpose(0, 2, 1))[~mask] == 0).all()


@pytest.mark.parametrize("cls", KINDS)
def test_pins_respect_the_mask(cls):
    mask = hard_core_mask(VOCAB, B8, HardCore({"cell": 6.0}))
    base = randomised(cls, coef_mask=mask)
    a, b = VOCAB[0], VOCAB[1]
    pinned = PinnedInteraction(base, [(a, b, 20.0, 0.3), (b, a, 50.0, -0.1)])
    th = pinned.theta().detach().numpy()
    assert (th[~mask] == 0).all()
    np.testing.assert_allclose(pinned.profile([20.0, 50.0])[:, 0, 1], [0.3, -0.1], atol=1e-5)
    # the other pairs: base.theta() unchanged
    np.testing.assert_array_equal(th[:, 2, 2], base.theta().detach().numpy()[:, 2, 2])
    # one step of training: the pins and the zeros hold
    opt = torch.optim.SGD(base.parameters(), lr=0.01)
    (pinned.theta() ** 2).sum().backward()
    opt.step()
    th = pinned.theta().detach().numpy()
    assert (th[~mask] == 0).all()
    np.testing.assert_allclose(pinned.profile([20.0, 50.0])[:, 0, 1], [0.3, -0.1], atol=1e-5)
    # cell x cell has 6 free coefficients: 7 pins are too many
    pins = [(a, b, float(r), 0.0) for r in (10, 25, 40, 55, 70, 85, 100)]
    with pytest.raises(ValueError, match="at most 6"):
        PinnedInteraction(base, pins)


def test_penalty_on_the_masked_theta():
    mask = hard_core_mask(VOCAB, B8, HardCore({"cell": 6.0}))
    model = randomised(LinearInteraction, coef_mask=mask, ridge=1.0)
    th = model.theta().detach().double().numpy()
    expected = sum(float(th[:, c, u] @ th[:, c, u]) for c in range(3) for u in range(c, 3))
    np.testing.assert_allclose(model.penalty().item(), expected, rtol=1e-10)


def test_to_linear_keeps_the_mask():
    mask = hard_core_mask(VOCAB, B8, HardCore({"cell": 6.0}))
    emb = randomised(EmbeddingInteraction, coef_mask=mask)
    lin = emb.to_linear()
    np.testing.assert_array_equal(lin.coef_mask.numpy(), mask)
    assert torch.equal(lin.theta(), emb.theta())


# ----------------------------------------------------------------------
# Smalti


def test_smalti_mask_argument():
    sm = smalti(interaction="linear", mask_hard_core=True)
    assert sm.mask_hard_core == "centre"
    expected = hard_core_mask(sm.split.fit.vocab, BASIS, HardCore(HC))
    np.testing.assert_array_equal(sm.model.interaction.coef_mask.numpy(), expected)
    assert "hard-core mask (centre)" in repr(sm)
    half = smalti(interaction="linear", mask_hard_core="half_width")
    np.testing.assert_array_equal(
        half.model.interaction.coef_mask.numpy(),
        hard_core_mask(sm.split.fit.vocab, BASIS, HardCore(HC), rule="half_width"),
    )
    assert smalti(interaction="linear").model.interaction.coef_mask is None


def test_smalti_mask_errors():
    with pytest.raises(ValueError, match="needs a hard_core"):
        smalti(hard_core=None, mask_hard_core=True)
    with pytest.raises(ValueError, match="mask_hard_core must be"):
        smalti(mask_hard_core="edge")
    obj = LinearInteraction(PP.vocab, BASIS)
    with pytest.raises(ValueError, match="set coef_mask on the interaction object"):
        smalti(interaction=obj, mask_hard_core=True)


@pytest.mark.parametrize("kind", ["linear", "embedding"])
def test_save_and_load_keep_the_mask(kind, tmp_path):
    sm = smalti(interaction=kind, mask_hard_core=True)
    sm.fit(EPOCHS)
    t = ("cell", "B")
    sm.pin([(t, t, 10.0, -0.2)])
    sm.save(tmp_path / "sm.pt")
    back = Smalti.load(tmp_path / "sm.pt")
    assert back.mask_hard_core == "centre"
    np.testing.assert_array_equal(back._base.coef_mask.numpy(), sm._base.coef_mask.numpy())
    assert torch.equal(back.model.interaction.theta(), sm.model.interaction.theta())
    assert back.pnll() == sm.pnll()


def test_old_files_without_a_mask_load(tmp_path):
    sm = smalti(interaction="linear")
    sm.save(tmp_path / "sm.pt")
    state = torch.load(tmp_path / "sm.pt", weights_only=True)
    del state["settings"]["interaction"]["coef_mask"]
    del state["settings"]["mask_hard_core"]
    torch.save(state, tmp_path / "old.pt")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        back = Smalti.load(tmp_path / "old.pt")
    assert back.mask_hard_core is False and back._base.coef_mask is None
