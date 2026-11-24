from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch

from smalti.model import (
    GibbsDesign,
    LinearInteraction,
    RadialBasis,
    Saturation,
    saturate,
    saturation_report,
)

S = [-5.0, -3.0, 0.0, 1.0, 3.0, 30.0]


def test_soft_values():
    out = saturate(torch.tensor(S, dtype=torch.float64), 3.0)
    np.testing.assert_allclose(out.numpy(), [-5, -3, 0, 0.75, 1.5, 30 * 3 / 33], rtol=1e-15)
    big = saturate(torch.logspace(-3, 8, 50, dtype=torch.float64), 3.0)
    assert (big < 3.0).all()


def test_soft_gradient():
    s = torch.tensor([1e-8, 1.0, 3.0, 30.0], dtype=torch.float64, requires_grad=True)
    saturate(s, 3.0).sum().backward()
    np.testing.assert_allclose(s.grad.numpy(), (3 / (3 + s.detach().numpy())) ** 2, rtol=1e-12)
    assert s.grad[0].item() == pytest.approx(1.0)  # unit slope at 0+
    neg = torch.tensor([-3.0, -1.0], dtype=torch.float64, requires_grad=True)
    out = saturate(neg, 3.0)
    out.sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(neg.grad).all()  # no NaN at s == -bound
    np.testing.assert_array_equal(neg.grad.numpy(), [1.0, 1.0])


def test_hard():
    s = torch.tensor(S, dtype=torch.float64, requires_grad=True)
    out = saturate(s, 3.0, "hard")
    np.testing.assert_array_equal(out.detach().numpy(), [-5, -3, 0, 1, 3, 3])
    out.sum().backward()
    np.testing.assert_array_equal(s.grad.numpy()[-1], 0.0)  # flat above the bound
    np.testing.assert_array_equal(s.grad.numpy()[:4], 1.0)


def test_zero_unchanged():
    zeros = torch.zeros(4, 3)
    for mode in ("soft", "hard"):
        assert torch.equal(saturate(zeros, 3.0, mode), zeros)  # inactive rows stay at S = 0


@pytest.mark.parametrize("bound", [0.0, -1.0, math.inf, math.nan])
def test_invalid_bound(bound):
    with pytest.raises(ValueError, match="bound"):
        saturate(torch.zeros(2), bound)
    with pytest.raises(ValueError, match="bound"):
        Saturation(bound)


def test_invalid_mode():
    with pytest.raises(ValueError, match="mode"):
        saturate(torch.zeros(2), 3.0, "tanh")
    with pytest.raises(ValueError, match="mode"):
        Saturation(3.0, "tanh")


def test_saturation_class():
    sat = Saturation()
    assert sat.bound == 3.0 and sat.mode == "soft"
    assert repr(sat) == "Saturation(soft, bound 3)"
    assert repr(Saturation(2.5, "hard")) == "Saturation(hard, bound 2.5)"
    s = torch.tensor(S)
    assert torch.equal(sat(s), saturate(s, 3.0, "soft"))
    with pytest.raises(AttributeError):
        sat.bound = 1.0


# saturation_report on a hand-built design: T = 2, K = 1

VOCAB = (("cell", "a"), ("microbe", "x"))


def tiny_design() -> GibbsDesign:
    return GibbsDesign(
        vocab=VOCAB,
        mark=[0, 1, 0],
        log_lam_pts=np.zeros(3),
        log_lam_quad=np.zeros((2, 2)),
        nb_pts_active=[0, 2],  # point 1 has no neighbours: S = 0
        nb_pts_values=np.array([[[2.0, 0.0]], [[5.0, 0.0]]]),
        nb_quad_active=[1],
        nb_quad_values=np.array([[[0.0, 4.0]]]),
        support=np.array([[True, True], [True, False]]),
        weight=1.0,
        offset=0.0,
    )


def tiny_model(saturation=None) -> LinearInteraction:
    model = LinearInteraction(VOCAB, RadialBasis.quadratic(r_max=10.0, n=1), saturation=saturation)
    with torch.no_grad():
        model.A.copy_(torch.tensor([[[1.0, 0.5], [0.5, -1.0]]]))
    return model


def test_report_by_hand():
    # raw S at the points (observed type): [2, 0, 5]; at the supported node entries:
    # node 0 (no neighbours) types a, x: 0, 0; node 1 type a: 0.5 * 4 = 2 (x is outside)
    table = saturation_report(tiny_model(Saturation(3.0)), tiny_design(), tol=0.4)
    assert list(table.index) == ["points", "nodes"] and table.index.name == "where"
    assert list(table.columns) == [
        "n",
        "frac_pos",
        "frac_near_bound",
        "raw_max",
        "raw_q99",
        "sat_max",
    ]
    pts, nodes = table.loc["points"], table.loc["nodes"]
    assert pts.n == 3 and nodes.n == 3
    assert pts.frac_pos == pytest.approx(2 / 3) and nodes.frac_pos == pytest.approx(1 / 3)
    assert pts.raw_max == 5 and nodes.raw_max == 2
    assert pts.raw_q99 == pytest.approx(2 + 0.98 * 3) and nodes.raw_q99 == pytest.approx(0.98 * 2)
    assert pts.sat_max == pytest.approx(15 / 8) and nodes.sat_max == pytest.approx(6 / 5)
    # near the bound: saturated S >= 3 * 0.6 = 1.8; only 15/8 at the points
    assert pts.frac_near_bound == pytest.approx(1 / 3) and nodes.frac_near_bound == 0


def test_report_hard_and_none():
    hard = saturation_report(tiny_model(Saturation(2.0, "hard")), tiny_design())
    assert hard.loc["points", "sat_max"] == 2 and hard.loc["nodes", "sat_max"] == 2
    assert hard.loc["points", "frac_near_bound"] == pytest.approx(2 / 3)
    plain = saturation_report(tiny_model(), tiny_design())
    assert plain.frac_near_bound.isna().all() and plain.sat_max.isna().all()
    assert plain.loc["points", "raw_max"] == 5


def test_report_errors():
    with pytest.raises(TypeError, match="no raw method"):
        saturation_report(torch.nn.Linear(2, 2), tiny_design())
    with pytest.raises(ValueError, match="tol"):
        saturation_report(tiny_model(), tiny_design(), tol=1.0)


def test_report_no_grad():
    model = tiny_model(Saturation())
    saturation_report(model, tiny_design())
    assert model.A.grad is None
    assert isinstance(saturation_report(model, tiny_design()), pd.DataFrame)
