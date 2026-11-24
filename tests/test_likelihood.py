from __future__ import annotations

import dataclasses
import subprocess
import sys
import warnings

import numpy as np
import pytest
import torch
from torch import nn

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model import (
    GibbsDesign,
    HardCore,
    HomogeneousIntensity,
    LinearInteraction,
    RadialBasis,
    Saturation,
    gibbs_design,
    neighbour_sums,
    pseudo_nll,
    quadrature,
)

# Same 4x4 raster at 20 µm as in test_quadrature: tissue x, y in [0, 40); lumen
# x in [40, 80), y in [20, 60). |W_cell| = 1600 µm², |W_microbe| = 3200 µm².
LABELS = np.array(
    [
        [1, 1, 0, 0],
        [1, 1, 2, 2],
        [0, 0, 2, 2],
        [-1, -1, -1, -1],
    ]
)
NAMES = {1: "tissue", 2: "lumen"}
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
VOCAB = (
    ("cell", "enterocyte"),
    ("cell", "goblet"),
    ("microbe", "Bacteroides"),
    ("microbe", "Lactobacillus"),
)
FIT_XY = [(5, 5), (25, 15), (35, 35), (15, 30), (55, 30), (70, 50), (65, 25)]
FIT_MARK = [0, 1, 1, 2, 2, 2, 3]  # n_c = 1, 2, 3, 1
VAL_XY = [(25, 15), (12, 8), (45, 45)]  # (25, 15) coincides with a fit point
VAL_MARK = [1, 0, 3]


def make(xy, mark, vocab=VOCAB) -> PointPattern:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern(np.asarray(xy, dtype=float), np.asarray(mark), vocab)


@pytest.fixture
def domain() -> Domain:
    return Domain.from_labels(LABELS, px_um=20.0, names=NAMES)


@pytest.fixture
def fit() -> PointPattern:
    return make(FIT_XY, FIT_MARK)


@pytest.fixture
def val() -> PointPattern:
    return make(VAL_XY, VAL_MARK)


@pytest.fixture
def quad(domain, fit):
    return quadrature(domain, fit, SUPPORT, spacing_um=20.0)


@pytest.fixture
def basis() -> RadialBasis:
    return RadialBasis.quadratic(r_max=25.0, n=3)


@pytest.fixture
def intensity(fit, quad) -> HomogeneousIntensity:
    return HomogeneousIntensity.from_pattern(fit, quad)


def random_model(basis, seed=0, scale=0.5) -> LinearInteraction:
    model = LinearInteraction(VOCAB, basis)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.A.copy_(scale * torch.randn(model.A.shape, generator=g))
    return model


def loop_pnll(points, conditioning, quad, basis, intensity, theta, offset, exclude_zero):
    """The PNLL with explicit loops over points, nodes and types, float64."""
    n_pts = neighbour_sums(points.xy, conditioning, basis, exclude_zero=exclude_zero).dense()
    n_quad = neighbour_sums(quad.xy, conditioning, basis).dense()
    support = quad.type_support(points)
    t_types = len(VOCAB)

    def s(n_row, c):
        return sum(
            theta[k, c, t] * float(n_row[k, t])
            for k in range(basis.n_basis)
            for t in range(t_types)
        )

    point_term = 0.0
    for i in range(points.n):
        c = points.mark[i]
        point_term += intensity.log_lam[c] + offset + s(n_pts[i], c)
    integral = 0.0
    for j in range(quad.n_nodes):
        for c in range(t_types):
            if support[j, c]:
                integral += np.exp(min(intensity.log_lam[c] + offset + s(n_quad[j], c), 30.0))
    return -(point_term - quad.weight * integral) / points.n


def test_poisson_limit_by_hand(fit, quad, basis, intensity, domain):
    design = gibbs_design(fit, fit, quad, basis, intensity, domain=domain, support=SUPPORT)
    model = LinearInteraction(VOCAB, basis)
    n_c, area = np.array([1, 2, 3, 1]), np.array([1600, 1600, 3200, 3200])
    expected = -(np.sum(n_c * np.log(n_c / area)) - 7) / 7
    value = pseudo_nll(model, design)
    assert value.dtype == torch.float64 and value.ndim == 0
    assert value.item() == pytest.approx(expected, rel=1e-6)


def test_offset(fit, val, quad, basis, intensity):
    delta = np.log(0.2 / 0.5)
    design = gibbs_design(val, fit, quad, basis, intensity, offset=delta)
    lam = np.array([1 / 1600, 2 / 1600, 3 / 3200, 1 / 3200])
    # integral: e^delta * sum_c lambda_c |W_c| = e^delta * n_fit
    expected = -(np.sum(np.log(lam[VAL_MARK]) + delta) - np.exp(delta) * 7) / 3
    value = pseudo_nll(LinearInteraction(VOCAB, basis), design)
    assert value.item() == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("part", ["fit", "val"])
def test_against_loop(part, fit, val, quad, basis, intensity):
    points = fit if part == "fit" else val
    offset = 0.0 if part == "fit" else np.log(0.2 / 0.5)
    model = random_model(basis)
    design = gibbs_design(points, fit, quad, basis, intensity, offset=offset)
    theta = model.theta().detach().double().numpy()
    expected = loop_pnll(points, fit, quad, basis, intensity, theta, offset, part == "fit")
    assert pseudo_nll(model, design).item() == pytest.approx(expected, rel=1e-5)


def test_inactive_locations_have_zero_s(fit, quad, intensity):
    basis = RadialBasis.quadratic(r_max=12.0, n=3)  # short range: node (50, 50) has no neighbour
    design = gibbs_design(fit, fit, quad, basis, intensity)
    assert 0 < design.nb_quad_active.numel() < design.n_nodes
    assert 0 < design.nb_pts_active.numel() < design.n_points
    nb_quad = neighbour_sums(quad.xy, fit, basis)
    nb_pts = neighbour_sums(fit.xy, fit, basis, exclude_zero=True)
    dense = dataclasses.replace(
        design,
        nb_pts_active=np.arange(fit.n),
        nb_pts_values=nb_pts.dense(),
        nb_quad_active=np.arange(quad.n_nodes),
        nb_quad_values=nb_quad.dense(),
    )
    model = random_model(basis, seed=3)
    torch.testing.assert_close(pseudo_nll(model, design), pseudo_nll(model, dense))


def test_support_masks_integral(fit, quad, basis, intensity):
    design = gibbs_design(fit, fit, quad, basis, intensity)
    lumen = torch.from_numpy(~quad.in_support[:, quad.blocks.index("cell")])
    assert lumen.any()
    support = design.support.numpy()
    assert not support[lumen.numpy()][:, :2].any()  # no cell type on lumen nodes
    assert support[lumen.numpy()][:, 2:].all()  # microbes everywhere
    # cell log lambda on lumen nodes does not matter, even if non-finite
    llq = design.log_lam_quad.clone()
    llq[lumen, :2] = torch.nan
    masked = dataclasses.replace(design, log_lam_quad=llq)
    model = random_model(basis)
    torch.testing.assert_close(pseudo_nll(model, design), pseudo_nll(model, masked))
    pseudo_nll(model, masked).backward()
    assert torch.isfinite(model.A.grad).all()


def test_exclude_zero_default(fit, val, quad, basis, intensity):
    d_fit = gibbs_design(fit, fit, quad, basis, intensity)
    excluded = neighbour_sums(fit.xy, fit, basis, exclude_zero=True)
    np.testing.assert_array_equal(d_fit.nb_pts_values.numpy(), excluded.values)
    # an equal pattern that is not the same object counts its own location
    copy = make(FIT_XY, FIT_MARK)
    d_copy = gibbs_design(copy, fit, quad, basis, intensity)
    assert d_copy.nb_pts_values.sum() > d_fit.nb_pts_values.sum()
    # val against fit keeps pairs at r = 0: val point 0 sits on a fit point
    d_val = gibbs_design(val, fit, quad, basis, intensity)
    kept = neighbour_sums(val.xy, fit, basis, exclude_zero=False)
    np.testing.assert_array_equal(d_val.nb_pts_values.numpy(), kept.values)
    dropped = neighbour_sums(val.xy, fit, basis, exclude_zero=True).dense()
    np.testing.assert_allclose(
        kept.dense()[0, :, 1] - dropped[0, :, 1], basis(0.0)[0], rtol=1e-6, atol=1e-6
    )
    # explicit argument wins
    d_val_ex = gibbs_design(val, fit, quad, basis, intensity, exclude_zero=True)
    assert d_val_ex.nb_pts_values.sum() < d_val.nb_pts_values.sum()


def test_points_outside_support(fit, quad, basis, intensity, domain):
    bad = make([(55, 30), (65, 45), (15, 15)], [0, 1, 2])  # two cells in the lumen
    with pytest.raises(ValueError, match=r"2 scored points .*cell: 2"):
        gibbs_design(bad, fit, quad, basis, intensity, domain=domain, support=SUPPORT)
    gibbs_design(bad, fit, quad, basis, intensity)  # not checked without domain


def test_gradient(fit, quad, basis, intensity):
    design = gibbs_design(fit, fit, quad, basis, intensity)
    model = LinearInteraction(VOCAB, basis)
    pseudo_nll(model, design).backward()
    assert model.A.grad is not None and model.A.grad.abs().sum() > 0


def test_gradcheck(fit, quad, basis, intensity):
    design = gibbs_design(fit, fit, quad, basis, intensity)
    base = random_model(basis).double()

    class WithA(nn.Module):
        def __init__(self, a):
            super().__init__()
            self.base, self.a, self.vocab = base, a, base.vocab

        def forward(self, n):
            return torch.func.functional_call(self.base, {"A": self.a}, (n,))

    a = base.A.detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda a: pseudo_nll(WithA(a), design), (a,))


def test_lazy_torch_import():
    code = (
        "import sys, smalti, smalti.model\n"
        "assert 'torch' not in sys.modules\n"
        "from smalti.model import LinearInteraction\n"
        "assert 'torch' in sys.modules\n"
        "import smalti.model as m\n"
        "assert set(m.__all__) <= set(dir(m))\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_design_shapes_and_repr(fit, quad, basis, intensity):
    design = gibbs_design(fit, fit, quad, basis, intensity)
    assert (design.n_points, design.n_nodes, design.n_types, design.n_basis) == (7, 8, 4, 3)
    assert design.mark.dtype == torch.int64 and design.log_lam_quad.dtype == torch.float32
    assert design.support.dtype == torch.bool and design.weight == 400.0
    assert repr(design).startswith("GibbsDesign(7 points (")
    assert "8 nodes" in repr(design) and "MB)" in repr(design)


def test_errors(fit, quad, basis, intensity):
    other_vocab = (*VOCAB, ("microbe", "Prevotella"))
    other = make(FIT_XY, FIT_MARK, other_vocab)
    with pytest.raises(ValueError, match="same vocab"):
        gibbs_design(other, fit, quad, basis, intensity)
    with pytest.raises(ValueError, match="same vocab"):
        gibbs_design(fit, other, quad, basis, intensity)

    design = gibbs_design(fit, fit, quad, basis, intensity)
    model = LinearInteraction(other_vocab, basis)
    with pytest.raises(ValueError, match="same vocab"):
        pseudo_nll(model, design)

    with pytest.raises(ValueError, match="non-finite"):
        dataclasses.replace(design, log_lam_pts=torch.full((7,), torch.nan))
    llq = design.log_lam_quad.clone()
    llq[0, 2] = torch.inf  # microbe support covers every node
    with pytest.raises(ValueError, match="in the support"):
        dataclasses.replace(design, log_lam_quad=llq)
    with pytest.raises(ValueError, match="log_lam_pts must have shape"):
        dataclasses.replace(design, log_lam_pts=torch.zeros(6))
    with pytest.raises(ValueError, match="log_lam_quad must have shape"):
        dataclasses.replace(design, log_lam_quad=torch.zeros(8, 3))
    with pytest.raises(ValueError, match="nb_quad_values must have shape"):
        dataclasses.replace(design, nb_quad_values=design.nb_quad_values[:, :, :3])
    with pytest.raises(ValueError, match="differ in K"):
        dataclasses.replace(design, nb_quad_values=design.nb_quad_values[:, :2])
    with pytest.raises(ValueError, match="strictly increasing"):
        dataclasses.replace(design, nb_quad_active=design.nb_quad_active.flip(0))
    with pytest.raises(ValueError, match="mark indices"):
        dataclasses.replace(design, mark=torch.full((7,), 9))
    with pytest.raises(ValueError, match="bool"):
        dataclasses.replace(design, support=design.support.int())
    with pytest.raises(ValueError, match="weight"):
        dataclasses.replace(design, weight=0.0)
    with pytest.raises(ValueError, match="offset"):
        dataclasses.replace(design, offset=np.nan)
    assert isinstance(design, GibbsDesign)


# ----------------------------------------------------------------------
# Hard core

# fit cells are >= 22 µm apart; r0 = 15 < r_max = 25
HC = HardCore({"cell": 15.0})


def loop_pnll_hard_core(
    points, conditioning, quad, basis, intensity, theta, r0, penalty, sat=lambda s: s
):
    """The fit-against-fit PNLL with a cell hard core, with explicit loops and distances.

    ``sat`` bounds the interaction sum before the hard-core penalty.
    """
    n_pts = neighbour_sums(points.xy, conditioning, basis, exclude_zero=True).dense()
    n_quad = neighbour_sums(quad.xy, conditioning, basis).dense()
    support = quad.type_support(points)
    cells = conditioning.xy[conditioning.point_block == conditioning.blocks.index("cell")]

    def h(u, self_point):
        d = np.linalg.norm(cells - u, axis=1)
        return int(np.sum((d < r0) & ~(self_point & (d <= 1e-9))))

    def s(n_row, c, u, self_point):
        out = sum(
            theta[k, c, t] * float(n_row[k, t])
            for k in range(basis.n_basis)
            for t in range(len(VOCAB))
        )
        out = sat(out)
        if VOCAB[c][0] == "cell":
            out -= penalty * h(u, self_point)
        return out

    point_term = sum(
        intensity.log_lam[points.mark[i]] + s(n_pts[i], points.mark[i], points.xy[i], True)
        for i in range(points.n)
    )
    integral = 0.0
    for j in range(quad.n_nodes):
        for c in range(len(VOCAB)):
            if support[j, c]:
                e = intensity.log_lam[c] + s(n_quad[j], c, quad.xy[j], False)
                integral += np.exp(min(e, 30.0))
    return -(point_term - quad.weight * integral) / points.n


def test_hard_core_against_loop(fit, quad, basis, intensity):
    model = random_model(basis)
    design = gibbs_design(fit, fit, quad, basis, intensity, hard_core=HC)
    assert design.has_hard_core and "hard core (penalty 30)" in repr(design)
    theta = model.theta().detach().double().numpy()
    expected = loop_pnll_hard_core(fit, fit, quad, basis, intensity, theta, 15.0, 30.0)
    assert pseudo_nll(model, design).item() == pytest.approx(expected, rel=1e-5)


def test_hard_core_acts_on_cell_types_only(fit, quad, basis, intensity):
    design = gibbs_design(fit, fit, quad, basis, intensity, hard_core=HC)
    plain = gibbs_design(fit, fit, quad, basis, intensity)
    assert not plain.has_hard_core and "no hard core" in repr(plain)
    hc_quad = design.hc_quad.numpy()
    j = int(np.flatnonzero((quad.xy == [10.0, 10.0]).all(axis=1))[0])  # 7.1 µm from cell (5, 5)
    np.testing.assert_array_equal(hc_quad[j], [1, 0])
    assert (hc_quad[:, 1] == 0).all()
    np.testing.assert_array_equal(design.type_block.numpy(), [0, 0, 1, 1])
    # theta = 0: removing the cell-type mass of the excluded nodes is the whole effect
    model = LinearInteraction(VOCAB, basis)
    excluded = hc_quad[:, 0] > 0
    assert excluded.any() and not excluded.all()
    lam = np.exp(intensity.log_lam)
    removed = quad.weight * excluded @ design.support.numpy()[:, :2] @ lam[:2] * (1 - np.exp(-30))
    diff = pseudo_nll(model, plain).item() - pseudo_nll(model, design).item()
    assert diff == pytest.approx(removed / fit.n, rel=1e-5)


def test_hard_core_scored_point_too_close(fit, val, quad, basis, intensity):
    # val cells: (25, 15) sits on a fit cell, (12, 8) is 7.6 µm from the fit cell (5, 5)
    with pytest.raises(ValueError, match=r"2 scored points .*cell: 2.*HardCore.check"):
        gibbs_design(val, fit, quad, basis, intensity, hard_core=HC)
    ok = make(VAL_XY[1:], VAL_MARK[1:])  # without the coincident cell
    with pytest.raises(ValueError, match="cell: 1"):
        gibbs_design(ok, fit, quad, basis, intensity, hard_core=HC)
    gibbs_design(ok, fit, quad, basis, intensity, hard_core=HardCore({"cell": 7.0}))


def test_hard_core_radius_below_r_max(fit, quad, basis, intensity):
    with pytest.raises(ValueError, match="below r_max"):
        gibbs_design(fit, fit, quad, basis, intensity, hard_core=HardCore({"cell": 25.0}))


def test_hard_core_gradient_only_on_A(fit, quad, basis, intensity):
    design = gibbs_design(fit, fit, quad, basis, intensity, hard_core=HC)
    model = random_model(basis)
    pseudo_nll(model, design).backward()
    assert model.A.grad is not None and torch.isfinite(model.A.grad).all()
    assert [name for name, p in model.named_parameters() if p.grad is not None] == ["A"]
    assert not design.hc_quad.requires_grad


def test_hard_core_fields_all_or_none(fit, quad, basis, intensity):
    design = gibbs_design(fit, fit, quad, basis, intensity, hard_core=HC)
    with pytest.raises(ValueError, match="all given or all None"):
        dataclasses.replace(design, hc_penalty=None)
    with pytest.raises(ValueError, match="hc_quad must have shape"):
        dataclasses.replace(design, hc_quad=design.hc_quad[:, :1])
    with pytest.raises(ValueError, match="type_block must lie"):
        dataclasses.replace(design, type_block=torch.tensor([0, 0, 2, 2]))
    with pytest.raises(ValueError, match="hc_penalty"):
        dataclasses.replace(design, hc_penalty=-1.0)


# Saturation


def soft3(s):
    return 3 * s / (3 + s) if s > 0 else s


def test_saturation_against_loop(fit, quad, basis, intensity):
    model = random_model(basis, scale=3.0)
    sat_model = LinearInteraction(VOCAB, basis, saturation=Saturation(3.0))
    with torch.no_grad():
        sat_model.A.copy_(model.A)
    design = gibbs_design(fit, fit, quad, basis, intensity)
    theta = model.theta().detach().double().numpy()
    expected = loop_pnll_hard_core(fit, fit, quad, basis, intensity, theta, 1e-6, 30.0, soft3)
    assert pseudo_nll(sat_model, design).item() == pytest.approx(expected, rel=1e-5)
    assert pseudo_nll(sat_model, design).item() != pytest.approx(pseudo_nll(model, design).item())


def test_saturation_does_not_cap_hard_core(fit, quad, basis, intensity):
    # attraction everywhere: every active node has S > 0, many beyond the bound
    sat_model = LinearInteraction(VOCAB, basis, saturation=Saturation(3.0))
    with torch.no_grad():
        sat_model.A.fill_(2.0)
    design = gibbs_design(fit, fit, quad, basis, intensity, hard_core=HC)
    raw = torch.zeros(quad.n_nodes, len(VOCAB))
    raw[design.nb_quad_active] = sat_model.raw(design.nb_quad_values).detach()
    inside = (design.hc_quad[:, 0] > 0)[:, None] & design.support[:, :2] & (raw[:, :2] > 3.0)
    assert inside.any()  # cell-type entries inside r0 whose raw S exceeds the bound
    theta = sat_model.theta().detach().double().numpy()
    expected = loop_pnll_hard_core(fit, fit, quad, basis, intensity, theta, 15.0, 30.0, soft3)
    assert pseudo_nll(sat_model, design).item() == pytest.approx(expected, rel=1e-5)
    # the exponent there is log lam + S_sat - 30: the exclusion survives the bound
    j, c = (int(v) for v in inside.nonzero()[0])
    assert intensity.log_lam[c] + soft3(raw[j, c].item()) - 30 < -20
