from __future__ import annotations

import math
import pickle
import warnings

import numpy as np
import pytest
import torch

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model import (
    Const,
    GibbsDesign,
    GibbsModel,
    GroundMarkIntensity,
    HardCore,
    HomogeneousIntensity,
    LinearInteraction,
    RadialBasis,
    Region,
    Saturation,
    Term,
    birth_death,
    fit,
    gibbs_design,
    pseudo_nll,
    quadrature,
    saturation_report,
)

# 8 x 8 raster at 10 µm: tissue (label 1) in columns 0-3, lumen (label 2) in
# columns 4-7, row 7 empty. Nodes at 10 µm coincide with the pixels.
LABELS = np.ones((8, 8), dtype=np.int64)
LABELS[:, 4:] = 2
LABELS[7, :] = 0
NAMES = {1: "tissue", 2: "lumen"}
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
VOCAB = (
    ("cell", "enterocyte"),
    ("cell", "goblet"),
    ("microbe", "Bacteroides"),
    ("microbe", "Lactobacillus"),
)
BASIS = RadialBasis.quadratic(r_max=25.0, n=3)


def domain() -> Domain:
    return Domain.from_labels(LABELS, px_um=10.0, names=NAMES)


def make(xy, mark, vocab=VOCAB) -> PointPattern:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern(np.asarray(xy, dtype=float).reshape(-1, 2), np.asarray(mark), vocab)


def synthetic(seed=0) -> PointPattern:
    """Every allowed (type, region) has points, at different densities."""
    rng = np.random.default_rng(seed)
    per = {  # (type, region x-range) -> count
        (0, (0, 40)): 30,
        (1, (0, 40)): 12,
        (2, (0, 40)): 6,
        (2, (40, 80)): 25,
        (3, (0, 40)): 3,
        (3, (40, 80)): 9,
    }
    xy, mark = [], []
    for (c, (lo, hi)), n in per.items():
        xy.append(np.column_stack([rng.uniform(lo, hi, n), rng.uniform(0, 70, n)]))
        mark += [c] * n
    return make(np.concatenate(xy), mark)


@pytest.fixture
def pp() -> PointPattern:
    return synthetic()


@pytest.fixture
def quad(pp):
    return quadrature(domain(), pp, SUPPORT, spacing_um=10.0)


def ground_mark(pp, quad, terms=None) -> GroundMarkIntensity:
    return GroundMarkIntensity.from_pattern(pp, domain(), SUPPORT, quad=quad, terms=terms)


def by_region(gm, r) -> torch.Tensor:
    """``log lambda`` at region indices ``r``, for terms that read nothing else."""
    return gm.log_lambda_inputs({"region": torch.as_tensor(r)})


def design(pp, quad, intensity, **kw):
    return gibbs_design(pp, pp, quad, BASIS, intensity, domain=domain(), support=SUPPORT, **kw)


def region_area(quad, intensity) -> np.ndarray:
    r = intensity.region_index(quad.xy)
    return np.bincount(r, minlength=len(intensity.regions)) * quad.weight


def counts_by_region(pp, intensity) -> np.ndarray:
    """(R, T) number of points per region and type."""
    out = np.zeros((len(intensity.regions), len(pp.vocab)))
    np.add.at(out, (intensity.region_index(pp.xy), pp.mark), 1)
    return out


# 1. start = homogeneous


TERM_SETS = {
    "const": lambda: [Const()],
    "region": lambda: [Region()],
    "both": lambda: [Const(), Region()],
}


@pytest.mark.parametrize("terms", list(TERM_SETS))
def test_start_is_homogeneous(pp, quad, terms):
    gm = ground_mark(pp, quad, TERM_SETS[terms]())
    hom = HomogeneousIntensity.from_pattern(pp, quad)
    assert gm.regions == ("tissue", "lumen")
    np.testing.assert_array_equal(
        gm.allowed, [[True, True, True, True], [False, False, True, True]]
    )
    xy = np.concatenate([quad.xy, pp.xy])
    got = gm.log_lambda(xy)
    allowed = gm.allowed[gm.region_index(xy)]
    np.testing.assert_allclose(got[allowed], hom.log_lambda(xy)[allowed], rtol=0, atol=1e-12)
    assert np.isneginf(got[~allowed]).all()

    inter = LinearInteraction(VOCAB, BASIS)
    a = pseudo_nll(GibbsModel(inter, gm), design(pp, quad, gm))
    b = pseudo_nll(inter, design(pp, quad, hom))
    np.testing.assert_allclose(a.item(), b.item(), rtol=1e-6)


def test_bare_interaction_ignores_regions(pp, quad):
    """A bare interaction on a ground-mark design uses the stored log lambda."""
    gm = ground_mark(pp, quad)
    hom = HomogeneousIntensity.from_pattern(pp, quad)
    d_gm, d_hom = design(pp, quad, gm), design(pp, quad, hom)
    assert d_gm.has_intensity_inputs and not d_hom.has_intensity_inputs
    inter = LinearInteraction(VOCAB, BASIS)
    with torch.no_grad():
        inter.A.copy_(0.1 * torch.randn(inter.A.shape, generator=torch.Generator().manual_seed(1)))
    assert pseudo_nll(inter, d_gm).item() == pseudo_nll(inter, d_hom).item()


def test_gibbs_model_with_fixed_intensity(pp, quad):
    hom = HomogeneousIntensity.from_pattern(pp, quad)
    inter = LinearInteraction(VOCAB, BASIS)
    d = design(pp, quad, hom)
    assert pseudo_nll(GibbsModel(inter, hom), d).item() == pseudo_nll(inter, d).item()


# 2. closed form, Poisson


def test_poisson_region_fit_closed_form(pp, quad):
    gm = ground_mark(pp, quad)
    inter = LinearInteraction(VOCAB, BASIS).requires_grad_(False)
    model = GibbsModel(inter, gm)
    d = design(pp, quad, gm)
    fit(model, lambda: pseudo_nll(model, d), lr=0.05, epochs=3000, restore_best=False)
    # polish: the optimum is smooth and convex in (a, b)
    opt = torch.optim.LBFGS(gm.parameters(), max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = pseudo_nll(model, d)
        loss.backward()
        return loss

    opt.step(closure)
    area = region_area(quad, gm)
    n_cr = counts_by_region(pp, gm)
    with torch.no_grad():
        lam = torch.exp(by_region(gm, torch.arange(2))).numpy()
    keep = gm.allowed & (n_cr > 0)
    closed = n_cr / area[:, None]
    np.testing.assert_allclose(lam[keep], closed[keep], rtol=1e-3)


# 3. masking


def test_masking_no_nan_single_type_rows():
    vocab = (("cell", "a"), ("microbe", "b"))
    pp = make([(5, 5), (15, 25), (55, 15), (65, 45)], [0, 0, 1, 1], vocab)
    support = {"cell": "tissue", "microbe": "lumen"}  # one type per region
    q = quadrature(domain(), pp, support, spacing_um=10.0)
    gm = GroundMarkIntensity.from_pattern(pp, domain(), support, quad=q)
    np.testing.assert_array_equal(gm.allowed, [[True, False], [False, True]])
    with torch.no_grad():
        for p in gm.parameters():
            p.copy_(torch.randn(p.shape, generator=torch.Generator().manual_seed(2)))
    out = by_region(gm, torch.tensor([0, 1, 0, 1]))
    assert np.isneginf(out[~gm.allowed_rt[[0, 1, 0, 1]]].detach().numpy()).all()

    model = GibbsModel(LinearInteraction(vocab, BASIS), gm)
    d = gibbs_design(pp, pp, q, BASIS, gm, domain=domain(), support=support)
    loss = pseudo_nll(model, d)
    loss.backward()
    assert torch.isfinite(loss)
    for p in model.parameters():
        assert torch.isfinite(p.grad).all()
    # no mass where not allowed: lumen nodes give cells -inf
    r = gm.region_index(q.xy)
    assert np.isneginf(gm.log_lambda(q.xy)[r == 1, 0]).all()


def test_fully_masked_region_has_zero_gradient():
    names = {1: "tissue", 2: "lumen", 3: "muscle"}
    labels = LABELS.copy()
    labels[0, :] = 3
    dom = Domain.from_labels(labels, px_um=10.0, names=names)
    pp = synthetic()
    gm = GroundMarkIntensity.from_pattern(pp, dom, SUPPORT)
    assert not gm.allowed[2].any()
    out = by_region(gm, torch.tensor([0, 1, 2]))
    assert np.isneginf(out[2].detach().numpy()).all()
    out[gm.allowed_rt[[0, 1, 2]]].sum().backward()
    assert torch.isfinite(gm.terms[0].a.grad).all() and gm.terms[0].a.grad[2] == 0
    assert torch.isfinite(gm.terms[0].b.grad).all() and (gm.terms[0].b.grad[2] == 0).all()


# 4. two-stage fitting


def test_frozen_intensity_unchanged_by_fit(pp, quad):
    gm = ground_mark(pp, quad)
    with torch.no_grad():
        gm.terms[0].a.copy_(torch.tensor([0.3, -0.2]))
    before = {k: v.clone() for k, v in gm.state_dict().items()}
    model = GibbsModel(LinearInteraction(VOCAB, BASIS), gm, train_intensity=False)
    assert all(not p.requires_grad for p in gm.parameters())
    d = design(pp, quad, gm)
    fit(model, lambda: pseudo_nll(model, d), lambda: pseudo_nll(model, d), lr=0.05, epochs=20)
    for k, v in gm.state_dict().items():
        assert torch.equal(v, before[k]), k
    assert model.interaction.A.abs().sum() > 0


def test_joint_fit_moves_both(pp, quad):
    gm = ground_mark(pp, quad)
    model = GibbsModel(LinearInteraction(VOCAB, BASIS), gm)
    d = design(pp, quad, gm)
    start = pseudo_nll(model, d).item()
    fit(model, lambda: pseudo_nll(model, d), lr=0.05, epochs=30, restore_best=False)
    assert pseudo_nll(model, d).item() < start
    assert gm.terms[0].a.abs().sum() > 0 and model.interaction.A.abs().sum() > 0


# 6. numpy and torch agree


def test_log_lambda_numpy_matches_torch(pp, quad):
    gm = ground_mark(pp, quad, [Region()])
    with torch.no_grad():
        for p in gm.parameters():
            p.copy_(0.5 * torch.randn(p.shape, generator=torch.Generator().manual_seed(3)))
    r = gm.region_index(quad.xy)
    with torch.no_grad():
        via_torch = by_region(gm, torch.from_numpy(r)).numpy()
    np.testing.assert_array_equal(gm.log_lambda(quad.xy), via_torch)
    # off every compartment: -inf row
    assert np.isneginf(gm.log_lambda(np.array([[5.0, 75.0], [-10.0, 0.0]]))).all()


# design and API checks


def test_design_needs_domain_and_matching_support(pp, quad):
    gm = ground_mark(pp, quad)
    with pytest.raises(ValueError, match="domain is required"):
        gibbs_design(pp, pp, quad, BASIS, gm)
    other = GroundMarkIntensity.from_pattern(pp, domain(), None)  # microbes and cells everywhere
    with pytest.raises(ValueError, match="allowed types"):
        design(pp, quad, other)
    d = design(pp, quad, gm)
    assert set(d.inputs_pts) == {"region"}
    assert d.inputs_pts["region"].dtype == torch.int64
    assert d.inputs_pts["region"].shape == (pp.n,)
    assert d.inputs_quad["region"].shape == (quad.n_nodes,)


def test_trainable_model_needs_inputs(pp, quad):
    gm = ground_mark(pp, quad)
    d = design(pp, quad, HomogeneousIntensity.from_pattern(pp, quad))
    with pytest.raises(ValueError, match="intensity inputs"):
        pseudo_nll(GibbsModel(LinearInteraction(VOCAB, BASIS), gm), d)


def test_errors(pp, quad):
    with pytest.raises(TypeError, match="Term"):
        GroundMarkIntensity.from_pattern(pp, domain(), SUPPORT, terms=[torch.nn.Linear(2, 2)])
    gm = ground_mark(pp, quad)
    with pytest.raises(ValueError, match="already bound"):
        ground_mark(pp, quad, list(gm.terms))
    with pytest.raises(RuntimeError, match="not bound"):
        _ = Region().shape
    with pytest.raises(ValueError, match="vocab"):
        GibbsModel(LinearInteraction(VOCAB[:3], BASIS), gm)
    with pytest.raises(ValueError, match="region indices"):
        by_region(gm, torch.tensor([0, 2]))


def test_saturation_report_accepts_gibbs_model(pp, quad):
    gm = ground_mark(pp, quad)
    inter = LinearInteraction(VOCAB, BASIS, saturation=Saturation(1.0))
    d = design(pp, quad, gm)
    a = saturation_report(GibbsModel(inter, gm), d)
    b = saturation_report(inter, d)
    assert a.equals(b)


def test_hard_core_with_ground_mark(pp, quad):
    """The hard core enters exactly as with a fixed intensity at the start."""
    hc = HardCore({"cell": 0.9 * pp.min_distance("cell")})
    gm = ground_mark(pp, quad)
    hom = HomogeneousIntensity.from_pattern(pp, quad)
    inter = LinearInteraction(VOCAB, BASIS)
    a = pseudo_nll(GibbsModel(inter, gm), design(pp, quad, gm, hard_core=hc))
    b = pseudo_nll(inter, design(pp, quad, hom, hard_core=hc))
    np.testing.assert_allclose(a.item(), b.item(), rtol=1e-6)


# 7. birth-death with a GibbsModel


def test_birth_death_poisson_with_ground_mark(pp, quad):
    gm = ground_mark(pp, quad)
    with torch.no_grad():  # tissue twice, lumen half the homogeneous ground intensity
        gm.terms[0].a.copy_(torch.tensor([math.log(2.0), math.log(0.5)]))
        gm.terms[0].b[1, 2] = 1.0
    model = GibbsModel(LinearInteraction(VOCAB, BASIS), gm)
    area = region_area(quad, gm)
    with torch.no_grad():
        lam = torch.exp(by_region(gm, torch.arange(2))).numpy()  # (R, T)
    expected = lam * area[:, None]
    z = expected.sum()

    observed = np.zeros_like(expected)
    seeds = range(6)
    for seed in seeds:
        draw, trace = birth_death(
            model, quad, pp, n_sweeps=150, burn_in=50, rng=np.random.default_rng(seed)
        )
        np.testing.assert_allclose(trace.attrs["Z"], z, rtol=1e-9)
        post = trace[trace.sweep >= 50]
        assert abs(post.n.mean() - z) < 3 * math.sqrt(z)
        observed += counts_by_region(draw, gm)
    assert observed[~gm.allowed].sum() == 0
    # each (region, type) count over the six final draws is Poisson(6 * expected)
    mean = len(seeds) * expected[gm.allowed]
    assert (np.abs(observed[gm.allowed] - mean) < 4 * np.sqrt(mean)).all()
    # the split between regions follows lambda_{c, r} * area_r
    frac_obs = observed.sum(axis=1) / observed.sum()
    frac_exp = expected.sum(axis=1) / z
    np.testing.assert_allclose(frac_obs, frac_exp, atol=0.05)


def test_birth_death_needs_intensity(pp, quad):
    with pytest.raises(TypeError, match="intensity"):
        birth_death(LinearInteraction(VOCAB, BASIS), quad, pp, rng=np.random.default_rng(0))


def test_deepcopy_shares_the_domain(pp, quad):
    import copy

    gm = ground_mark(pp, quad)
    clone = copy.deepcopy(gm)
    assert clone.domain is gm.domain
    with torch.no_grad():
        clone.terms[0].a.fill_(1.0)
    assert (gm.terms[0].a == 0).all()
    np.testing.assert_array_equal(clone.region_index(quad.xy), gm.region_index(quad.xy))


# terms, inputs, penalties


class Foo(Term):
    """Test term: ``g = w * foo`` and ``m_c = v_c * foo`` with ``foo = x / 100``."""

    inputs = ("region", "foo")

    def build(self, shape):
        self.w = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.v = torch.nn.Parameter(torch.zeros(shape.n_types, dtype=torch.float64))

    def provide(self, intensity, xy):
        return {"foo": xy[:, 0] / 100.0}

    def forward(self, inputs):
        foo = inputs["foo"]
        return self.w * foo, foo[:, None] * self.v


class Ridge(Region):
    """Region term with an L2 penalty on its parameters."""

    def penalty(self):
        return 0.5 * (self.a**2).sum() + 0.5 * (self.b**2).sum()


def test_terms_combine_additively(pp, quad):
    gm = ground_mark(pp, quad, [Const(), Region()])
    const, region = gm.terms
    with torch.no_grad():
        const.a.fill_(0.3)
        const.b.copy_(torch.tensor([0.1, -0.2, 0.0, 0.4]))
        region.a.copy_(torch.tensor([-0.5, 0.2]))
        region.b.copy_(torch.randn(2, 4, generator=torch.Generator().manual_seed(4)))
    # the same function with the summed parameters in a single Region term
    single = ground_mark(pp, quad, [Region()])
    with torch.no_grad():
        single.terms[0].a.copy_(region.a + const.a)
        single.terms[0].b.copy_(region.b + const.b)
    np.testing.assert_allclose(gm.log_lambda(quad.xy), single.log_lambda(quad.xy), atol=1e-12)


def test_extra_input_end_to_end(pp, quad):
    gm = ground_mark(pp, quad, [Region(), Foo()])
    assert gm.input_names == ("region", "foo")
    inputs = gm.inputs(pp.xy)
    np.testing.assert_array_equal(inputs["foo"], pp.xy[:, 0] / 100.0)
    d = design(pp, quad, gm)
    assert d.inputs_quad["foo"].dtype == torch.float64
    np.testing.assert_array_equal(d.inputs_quad["foo"].numpy(), quad.xy[:, 0] / 100.0)

    model = GibbsModel(LinearInteraction(VOCAB, BASIS), gm)
    hom = HomogeneousIntensity.from_pattern(pp, quad)
    start = pseudo_nll(LinearInteraction(VOCAB, BASIS), design(pp, quad, hom)).item()
    np.testing.assert_allclose(pseudo_nll(model, d).item(), start, rtol=1e-6)
    loss = pseudo_nll(model, d)
    loss.backward()
    foo = gm.terms[1]
    assert foo.w.grad is not None and foo.w.grad != 0 and torch.isfinite(foo.v.grad).all()
    # the trainable foo term changes the fit, and log_lambda agrees with the design
    fit(model, lambda: pseudo_nll(model, d), lr=0.05, epochs=20, restore_best=False)
    assert foo.w.item() != 0
    with torch.no_grad():
        via_design = gm.log_lambda_inputs(d.inputs_quad).numpy()
    np.testing.assert_allclose(gm.log_lambda(quad.xy), via_design, atol=1e-12)


def test_missing_input_is_an_error(pp, quad):
    class NeedsBar(Term):
        inputs = ("bar",)

        def forward(self, inputs):
            raise AssertionError

    with pytest.raises(ValueError, match="bar"):
        ground_mark(pp, quad, [NeedsBar()]).inputs(quad.xy)


def test_design_input_validation(pp, quad):
    gm = ground_mark(pp, quad, [Region(), Foo()])
    d = design(pp, quad, gm)
    fields = {f: getattr(d, f) for f in d.__dataclass_fields__}
    bad = dict(d.inputs_quad, foo=torch.full((quad.n_nodes,), float("nan")))
    with pytest.raises(ValueError, match="non-finite"):
        GibbsDesign(**{**fields, "inputs_quad": bad})
    with pytest.raises(ValueError, match="first axis"):
        GibbsDesign(**{**fields, "inputs_quad": dict(d.inputs_quad, foo=torch.zeros(3))})
    with pytest.raises(ValueError, match="same names"):
        GibbsDesign(**{**fields, "inputs_quad": {"region": d.inputs_quad["region"]}})
    with pytest.raises(ValueError, match="both given"):
        GibbsDesign(**{**fields, "inputs_quad": None})
    neg = dict(d.inputs_pts, region=-torch.ones(pp.n, dtype=torch.int64))
    with pytest.raises(ValueError, match=">= 0"):
        GibbsDesign(**{**fields, "inputs_pts": neg})


def test_penalties(pp, quad):
    inter = LinearInteraction(VOCAB, BASIS)
    gm = ground_mark(pp, quad)
    for p in (inter.penalty(), gm.penalty(), GibbsModel(inter, gm).penalty()):
        assert p.ndim == 0 and p.dtype == torch.float64 and p.item() == 0.0
    hom = HomogeneousIntensity.from_pattern(pp, quad)
    assert GibbsModel(inter, hom).penalty().item() == 0.0

    ridge = ground_mark(pp, quad, [Ridge(), Const()])
    with torch.no_grad():
        ridge.terms[0].a.copy_(torch.tensor([1.0, 2.0]))
    model = GibbsModel(LinearInteraction(VOCAB, BASIS), ridge)
    assert model.penalty().item() == pytest.approx(2.5)
    # added to the loss, the penalty adds its gradient (here a) to the data term's
    d = design(pp, quad, ridge)
    pseudo_nll(model, d).backward()
    data_grad = ridge.terms[0].a.grad.clone()
    model.zero_grad()
    (pseudo_nll(model, d) + model.penalty()).backward()
    np.testing.assert_allclose((ridge.terms[0].a.grad - data_grad).numpy(), [1.0, 2.0], rtol=1e-12)


def test_pickle_domain():
    dom = domain()
    back = pickle.loads(pickle.dumps(dom))
    np.testing.assert_array_equal(back.labels, dom.labels)
    assert dict(back.names) == dict(dom.names) and back.px_um == dom.px_um
    assert back.origin == dom.origin and back.name == dom.name
    with pytest.raises(TypeError):
        back.names[3] = "x"  # still read-only


def test_torch_save_gibbs_model(pp, quad, tmp_path):
    gm = ground_mark(pp, quad, [Const(), Region()])
    with torch.no_grad():
        for p in gm.parameters():
            p.copy_(0.3 * torch.randn(p.shape, generator=torch.Generator().manual_seed(5)))
    model = GibbsModel(LinearInteraction(VOCAB, BASIS, saturation=Saturation(3.0)), gm)
    path = tmp_path / "model.pt"
    torch.save(model, path)
    back = torch.load(path, weights_only=False)
    np.testing.assert_array_equal(back.intensity.log_lambda(quad.xy), gm.log_lambda(quad.xy))
    assert torch.equal(back.interaction.A, model.interaction.A)
