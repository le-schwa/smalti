"""Tests of the latent-field term, the named loss terms and the ramped fit."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from torch import nn

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model import (
    GibbsModel,
    GroundMarkIntensity,
    Latent,
    LinearInteraction,
    RadialBasis,
    Ramp,
    Region,
    fit,
    gibbs_design,
    loss_terms,
    pseudo_nll,
    quadrature,
)
from smalti.model.latent import SineLayer, dirichlet_energy, grid_adjacency
from smalti.pp import Covariates

# 10 x 12 raster at 10 µm: tissue (label 1) in columns 0-5, lumen (label 2) in
# columns 6-11. Nodes at 10 µm coincide with the pixels.
LABELS = np.ones((10, 12), dtype=np.int64)
LABELS[:, 6:] = 2
NAMES = {1: "tissue", 2: "lumen"}
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
VOCAB = (("cell", "a"), ("cell", "b"), ("microbe", "m"), ("microbe", "n"))
BASIS = RadialBasis.quadratic(r_max=25.0, n=3)
SMALL = {"latent_dim": 3, "hidden": (8,), "ground_hidden": (8,), "mark_hidden": (8,)}


def domain(labels=LABELS, names=NAMES) -> Domain:
    return Domain.from_labels(labels, px_um=10.0, names=names)


def pattern(seed=0, n=80, width=120.0, cells_left=60.0) -> PointPattern:
    rng = np.random.default_rng(seed)
    n_cell = n // 2
    xy = np.concatenate(
        [
            np.column_stack([rng.uniform(0, cells_left, n_cell), rng.uniform(0, 100, n_cell)]),
            np.column_stack([rng.uniform(0, width, n - n_cell), rng.uniform(0, 100, n - n_cell)]),
        ]
    )
    mark = np.concatenate([rng.integers(0, 2, n_cell), rng.integers(2, 4, n - n_cell)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern(xy, mark, VOCAB)


def covariates(quad, seed=0, n_features=5) -> Covariates:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(len(quad.xy), n_features))
    names = tuple(f"x{i}" for i in range(n_features))
    return Covariates(x, names, quad).standardise()


@pytest.fixture
def setup():
    dom = domain()
    pp = pattern()
    quad = quadrature(dom, pp, SUPPORT, spacing_um=10.0)
    return dom, pp, quad, covariates(quad)


def make_model(dom, pp, quad, cov, terms=None, **kw) -> GibbsModel:
    terms = [Region(), Latent(cov, **{**SMALL, **kw})] if terms is None else terms
    gm = GroundMarkIntensity.from_pattern(pp, dom, SUPPORT, quad=quad, terms=terms)
    return GibbsModel(LinearInteraction(pp.vocab, BASIS), gm)


def design(pp, quad, intensity, dom):
    return gibbs_design(pp, pp, quad, BASIS, intensity, domain=dom, support=SUPPORT)


def latent_of(model) -> Latent:
    return next(t for t in model.intensity.terms if isinstance(t, Latent))


def randomise(module: nn.Module, seed: int, scale=0.5) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * scale)


# 1. start identity


@pytest.mark.parametrize("mark_siren_w0", [None, 5.0])
@pytest.mark.parametrize("training", [False, True])
def test_start_identity_for_any_encoder(setup, training, mark_siren_w0):
    dom, pp, quad, cov = setup
    model = make_model(dom, pp, quad, cov, mark_siren_w0=mark_siren_w0)
    lat = latent_of(model)
    for part in (lat.trunk, lat.mu_head, lat.logvar_head, lat.decoder):
        randomise(part, 3)
    # hidden layers of the nets random too; only the heads stay at zero
    randomise(lat.ground[:-1], 4)
    randomise(lat.marks[:-1], 5)
    reference = make_model(dom, pp, quad, cov, terms=[Region()])
    d = design(pp, quad, model.intensity, dom)
    d_ref = design(pp, quad, reference.intensity, dom)
    model.train(training)
    torch.manual_seed(0)
    with torch.no_grad():
        got = pseudo_nll(model, d)
        want = pseudo_nll(reference, d_ref)
    assert got.item() == want.item()


def sine_layers(net: nn.Module) -> int:
    return sum(isinstance(m, SineLayer) for m in net.modules())


def test_default_nets_use_tanh(setup):
    lat = latent_of(make_model(*setup))
    assert lat.mark_siren_w0 is None
    assert sine_layers(lat.ground) == 0
    assert sine_layers(lat.marks) == 0
    assert any(isinstance(m, nn.Tanh) for m in lat.marks.modules())
    assert "marks=(8,) (tanh)" in lat.extra_repr()


def test_siren_only_in_the_mark_net(setup):
    lat = latent_of(make_model(*setup, mark_siren_w0=5.0))
    assert sine_layers(lat.ground) == 0
    assert sine_layers(lat.marks) == len(SMALL["mark_hidden"])
    assert all(m.w0 == 5.0 for m in lat.marks.modules() if isinstance(m, SineLayer))
    assert "SIREN w0=5" in lat.extra_repr()


# 2. same draw for points and nodes


def test_points_and_nodes_see_the_same_draw(monkeypatch):
    labels = np.ones((10, 12), dtype=np.int64)  # one region: log lambda depends on z only
    dom = domain(labels, {1: "tissue"})
    support = {"cell": "tissue", "microbe": "tissue"}
    pp = pattern(width=120.0, cells_left=120.0)
    quad = quadrature(dom, pp, support, spacing_um=10.0)
    lat = Latent(covariates(quad), **SMALL)
    gm = GroundMarkIntensity.from_pattern(pp, dom, support, quad=quad, terms=[Region(), lat])
    model = GibbsModel(LinearInteraction(pp.vocab, BASIS), gm)
    randomise(lat.ground, 1)
    randomise(lat.marks, 2)
    d = gibbs_design(pp, pp, quad, BASIS, gm, domain=dom, support=support)

    calls = []
    forward = Latent.forward
    monkeypatch.setattr(Latent, "forward", lambda self, x: calls.append(1) or forward(self, x))
    captured = {}
    log_lambda_inputs = GroundMarkIntensity.log_lambda_inputs

    def spy(self, inputs):
        out = log_lambda_inputs(self, inputs)
        captured["out"], captured["node"] = out, inputs["node"]
        return out

    monkeypatch.setattr(GroundMarkIntensity, "log_lambda_inputs", spy)
    model.train()
    torch.manual_seed(0)
    terms = loss_terms(model, d)
    assert len(calls) == 1  # one forward, so one draw, per loss evaluation
    out, node = captured["out"], captured["node"]
    n = pp.n
    node_pts = node[:n]
    np.testing.assert_array_equal(node[n:].numpy(), np.arange(len(quad.xy)))
    # the point rows are the rows of their nodes, exactly
    assert torch.equal(out[:n], out[n:][node_pts])
    assert set(terms) == {"pnll", "recon", "kl", "smooth_z", "smooth_lambda"}
    # a second draw differs, so the equality above is not trivial
    torch.manual_seed(1)
    with torch.no_grad():
        other = log_lambda_inputs(gm, {k: d.inputs_quad[k] for k in d.inputs_quad})
    assert not torch.allclose(other, out[n:])


# 3. posterior mean and seeded draws


def test_posterior_mean_is_deterministic_and_draws_are_seeded(setup):
    dom, pp, quad, cov = setup
    model = make_model(dom, pp, quad, cov)
    lat = latent_of(model)
    randomise(lat.ground, 1)
    inputs = model.intensity.inputs(quad.xy)
    model.eval()
    with torch.no_grad():
        a = model.intensity.log_lambda_inputs(inputs)
        torch.manual_seed(5)
        b = model.intensity.log_lambda_inputs(inputs)
    assert torch.equal(a, b)
    np.testing.assert_array_equal(lat.last_draw.numpy(), lat.posterior_mean())
    model.train()
    draws = []
    for seed in (7, 7, 8):
        torch.manual_seed(seed)
        with torch.no_grad():
            draws.append(model.intensity.log_lambda_inputs(inputs))
    assert torch.equal(draws[0], draws[1])
    assert not torch.equal(draws[0], draws[2])
    assert not torch.equal(draws[0], a)
    # log_lambda (the Intensity protocol) is the posterior mean in any mode
    np.testing.assert_array_equal(model.intensity.log_lambda(quad.xy), a.numpy())
    assert model.intensity.training


# 4. KL and reconstruction


class _Echo(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.x = x

    def forward(self, z):
        return self.x


def test_kl_and_recon_vanish(setup):
    dom, pp, quad, cov = setup
    lat = latent_of(make_model(dom, pp, quad, cov, mc_samples=16))
    m, d = lat.n_nodes, lat.latent_dim
    mu = torch.zeros(m, d, dtype=torch.float64)
    logvar = torch.full((m, d), np.log(16.0), dtype=torch.float64)  # effective variance 1
    assert lat.kl_divergence(mu, logvar).item() == 0.0
    assert lat.kl_divergence(mu + 0.5, logvar).item() == pytest.approx(0.5 * 0.25 * d)
    lat.decoder = _Echo(lat.x)
    assert lat.reconstruction(mu).item() == 0.0


# 5. masked Dirichlet energy


def test_dirichlet_energy_masked():
    values = torch.tensor([[0.0, 1.0], [2.0, -np.inf], [4.0, 3.0]], dtype=torch.float64)
    values.requires_grad_(True)
    i0, i1 = torch.tensor([0, 1]), torch.tensor([1, 2])
    mask = torch.isfinite(values.detach())
    e = dirichlet_energy(values, i0, i1, mask)
    # pairs with the type allowed at both ends: (0-1, c0), (1-2, c0)
    assert e.item() == pytest.approx((4.0 + 4.0) / 2)
    e.backward()
    assert torch.isfinite(values.grad).all() and values.grad[1, 1] == 0
    finite = torch.tensor([[0.0, 1.0], [2.0, 5.0], [4.0, 3.0]], dtype=torch.float64)
    full = torch.ones_like(finite, dtype=torch.bool)
    plain = ((finite[i0] - finite[i1]) ** 2).mean()
    assert dirichlet_energy(finite, i0, i1, full).item() == pytest.approx(plain.item())
    assert dirichlet_energy(finite, i0, i1).item() == pytest.approx(plain.item())


def test_smooth_lambda_ignores_masked_types(setup):
    dom, pp, quad, cov = setup
    model = make_model(dom, pp, quad, cov)
    randomise(latent_of(model).marks, 1)
    d = design(pp, quad, model.intensity, dom)
    assert not d.support.all()  # cells are not allowed in the lumen
    terms = loss_terms(model, d)
    assert all(torch.isfinite(v) for v in terms.values())
    terms["smooth_lambda"].backward()
    for p in model.parameters():
        assert p.grad is None or torch.isfinite(p.grad).all()


def test_grid_adjacency_counts():
    dom = domain()
    quad = quadrature(dom, pattern(), {"cell": ["tissue", "lumen"], "microbe": "tissue"}, 10.0)
    i0, i1 = grid_adjacency(quad)
    assert len(i0) == 12 * 9 + 11 * 10
    dist = np.linalg.norm(quad.xy[i0] - quad.xy[i1], axis=1)
    np.testing.assert_allclose(dist, 10.0)
    assert len({tuple(sorted(e)) for e in zip(i0, i1)}) == len(i0)


# 6. the ramp


def test_ramp_values():
    ramp = Ramp(150, 150, 1.0)
    assert [ramp(e) for e in (0, 149, 150, 225, 300, 400)] == [0.0, 0.0, 0.0, 0.5, 1.0, 1.0]
    assert ramp.ready == 300
    assert Ramp(10, 0, 2.0)(9) == 0.0 and Ramp(10, 0, 2.0)(10) == 2.0
    with pytest.raises(ValueError):
        Ramp(-1, 5)


# 7. early stopping only after the ramp


def test_early_stopping_waits_for_select_from():
    model = nn.Linear(1, 1).double()
    state = {"epoch": 0}

    def loss_fit():
        state["epoch"] += 1
        return {"pnll": (model.weight**2).sum(), "other": (model.bias**2).sum()}

    calls = iter(range(10_000))
    trace = fit(
        model,
        loss_fit,
        lambda: torch.tensor(float(next(calls))),  # strictly increasing: best is the earliest
        epochs=200,
        pp_weight=Ramp(50, 50),
        select_from=100,
        weights={"other": 2.0},
    )
    best = int(trace.epoch[trace.best].item())
    assert best == 100
    assert {"alpha", "loss", "pnll", "other", "nll_val"} <= set(trace.columns)
    row = trace[trace.epoch == 60].iloc[0]
    assert row.alpha == pytest.approx(0.2)
    assert row.loss == pytest.approx(0.2 * row.pnll + 2.0 * row.other)
    with pytest.raises(TypeError, match="named loss terms"):
        fit(model, lambda: (model.weight**2).sum(), epochs=1, pp_weight=Ramp(1, 1))


def test_fit_latent_model_runs(setup):
    dom, pp, quad, cov = setup
    model = make_model(dom, pp, quad, cov)
    d = design(pp, quad, model.intensity, dom)
    ramp = Ramp(3, 3)
    trace = fit(
        model,
        lambda: loss_terms(model, d),
        lambda: pseudo_nll(model, d),
        epochs=10,
        weights=model.loss_weights,
        pp_weight=ramp,
        select_from=ramp.ready,
    )
    assert int(trace.epoch[trace.best].item()) >= ramp.ready
    assert {"pnll", "recon", "kl", "smooth_z", "smooth_lambda"} <= set(trace.columns)
    assert not model.training


# 8. wrong quadrature


def test_wrong_quadrature_is_an_error(setup):
    dom, pp, quad, _ = setup
    other = quadrature(dom, pp, SUPPORT, spacing_um=20.0)
    lat = Latent(covariates(other), **SMALL)
    gm = GroundMarkIntensity.from_pattern(pp, dom, SUPPORT, quad=quad, terms=[Region(), lat])
    with pytest.raises(ValueError, match="another quadrature"):
        design(pp, quad, gm, dom)


# 9. save and load


def test_torch_save_round_trip(setup, tmp_path):
    dom, pp, quad, cov = setup
    model = make_model(dom, pp, quad, cov)
    d = design(pp, quad, model.intensity, dom)
    fit(model, lambda: loss_terms(model, d), epochs=5, weights=model.loss_weights)
    loss_terms(model, d)  # leaves no live graph behind for pickling
    model.train()
    pseudo_nll(model, d)  # a cached draw with a graph
    path = tmp_path / "model.pt"
    torch.save(model, path)
    back = torch.load(path, weights_only=False)
    torch.save(model.state_dict(), tmp_path / "state.pt")
    fresh = make_model(dom, pp, quad, cov)
    fresh.load_state_dict(torch.load(tmp_path / "state.pt"))
    want = model.intensity.log_lambda(pp.xy)
    np.testing.assert_array_equal(back.intensity.log_lambda(pp.xy), want)
    np.testing.assert_array_equal(fresh.intensity.log_lambda(pp.xy), want)
    assert np.isfinite(want[pp.point_block == pp.blocks.index("cell")]).any()
