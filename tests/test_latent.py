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
from smalti.model.latent import (
    SineLayer,
    class_weights,
    dirichlet_energy,
    grid_adjacency,
    mark_cross_entropy,
)
from smalti.model.likelihood import block_counts, block_mass, mass_calibration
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


# 10. step 3: private latent columns, mark cross-entropy, mass calibration

FULL = {
    "private_dims": {"microbe": 2},
    "private_hidden": (4,),
    "mark_ce_weight": 20.0,
}


def full_model(dom, pp, quad, cov, *, region=True, calib_weight=1.0, **kw) -> GibbsModel:
    lat = Latent(cov, **{**SMALL, **FULL, **kw})
    terms = [Region(), lat] if region else [lat]
    gm = GroundMarkIntensity.from_pattern(
        pp, dom, SUPPORT, quad=quad, terms=terms, calib_weight=calib_weight
    )
    return GibbsModel(LinearInteraction(pp.vocab, BASIS), gm)


def reference_class_weights(y, n_types, block):
    """``sivae.class_weights`` of the reference, verbatim in numpy."""
    counts = np.bincount(y, minlength=n_types).astype(float)
    w = np.zeros(n_types)
    for b in [block, ~block]:
        idx = np.flatnonzero(b)
        c = counts[idx]
        if not (c > 0).any():
            continue
        inv = np.where(c > 0, 1.0 / np.maximum(c, 1.0), 0.0)
        mean_w = (inv * c).sum() / max(c.sum(), 1.0)
        w[idx] = inv / max(mean_w, 1e-12)
    return w


@pytest.mark.parametrize("training", [False, True])
def test_start_identity_with_private_columns_mark_ce_and_calibration(setup, training):
    dom, pp, quad, cov = setup
    model = full_model(dom, pp, quad, cov)
    lat = latent_of(model)
    for part in (lat.trunk, lat.mu_head, lat.logvar_head, lat.decoder, lat.private_trunks):
        randomise(part, 3)
    randomise(lat.mu_heads_priv, 6)
    randomise(lat.logvar_heads_priv, 7)
    randomise(lat.ground[:-1], 4)
    randomise(lat.marks[:-1], 5)
    randomise(lat.marks_private["microbe"][:-1], 8)
    reference = make_model(dom, pp, quad, cov, terms=[Region()])
    d = design(pp, quad, model.intensity, dom)
    d_ref = design(pp, quad, reference.intensity, dom)
    model.train(training)
    torch.manual_seed(0)
    with torch.no_grad():
        terms = loss_terms(model, d)
        want = pseudo_nll(reference, d_ref)
    assert terms["pnll"].item() == want.item()
    assert {"mark_ce", "calib"} <= set(terms)
    assert model.loss_weights["mark_ce"] == 20.0
    assert model.loss_weights["calib"] == 1.0


def test_class_weights_balance_each_block():
    # types 0, 1 (block 0) and 2, 3, 4 (block 1); type 4 has no points
    type_block = torch.tensor([0, 0, 1, 1, 1])
    mark = torch.tensor([0] * 9 + [1] * 1 + [2] * 6 + [3] * 2)
    w = class_weights(mark, type_block, 5)
    want = reference_class_weights(mark.numpy(), 5, np.array([True, True, False, False, False]))
    np.testing.assert_allclose(w.numpy(), want, rtol=1e-12)
    for b in (0, 1):  # mean 1 over the points of each block
        in_b = type_block[mark] == b
        assert w[mark[in_b]].mean().item() == pytest.approx(1.0)
    assert w[1] > w[0] and w[3] > w[2]  # rare types weigh more
    assert w[4] == 0
    # every type of a block carries the same total weight
    assert (w[0] * 9).item() == pytest.approx((w[1] * 1).item())


def test_mark_cross_entropy_by_hand():
    inf = float("inf")
    log_lam = torch.tensor(
        [[0.0, 1.0, -inf], [2.0, 0.5, 1.0], [-inf, -inf, 0.3]], dtype=torch.float64
    )
    mark = torch.tensor([1, 2, 2])
    # by hand: -log softmax over the allowed (finite) entries
    ce = [
        -(1.0 - np.log(np.exp(0.0) + np.exp(1.0))),
        -(1.0 - np.log(np.exp(2.0) + np.exp(0.5) + np.exp(1.0))),
        0.0,  # the only allowed type
    ]
    got = mark_cross_entropy(log_lam, mark)
    assert got.item() == pytest.approx(np.mean(ce), rel=1e-12)
    w = torch.tensor([0.5, 2.0, 3.0], dtype=torch.float64)
    got_w = mark_cross_entropy(log_lam, mark, w)
    assert got_w.item() == pytest.approx(np.mean(np.array(ce) * [2.0, 3.0, 3.0]), rel=1e-12)
    log_lam.requires_grad_(True)
    mark_cross_entropy(log_lam, mark).backward()
    assert torch.isfinite(log_lam.grad).all()


@pytest.mark.parametrize("balanced", [True, False])
def test_mark_ce_of_the_model_by_hand(setup, balanced):
    dom, pp, quad, cov = setup
    model = full_model(dom, pp, quad, cov, class_balanced=balanced)
    lat = latent_of(model)
    randomise(lat.marks, 1)
    randomise(lat.marks_private, 2)
    d = design(pp, quad, model.intensity, dom)
    model.eval()  # the posterior mean, so log_lambda below sees the same z
    with torch.no_grad():
        got = loss_terms(model, d)["mark_ce"].item()
    log_lam = model.intensity.log_lambda(pp.xy)
    finite = np.isfinite(log_lam)
    shifted = np.where(finite, log_lam, -np.inf)
    lse = np.log(np.exp(shifted).sum(axis=1))
    ce = -(log_lam[np.arange(pp.n), pp.mark] - lse)
    if balanced:
        is_cell = np.array([b == "cell" for b, _ in pp.vocab])
        ce = ce * reference_class_weights(pp.mark, len(pp.vocab), is_cell)[pp.mark]
    assert got == pytest.approx(ce.mean(), rel=1e-10)
    assert got > 0


def test_private_columns_are_private(setup):
    dom, pp, quad, cov = setup
    model = full_model(dom, pp, quad, cov)
    lat = latent_of(model)
    for net in (lat.ground, lat.marks, lat.marks_private, lat.mu_heads_priv):
        randomise(net, 9)
    cell = [c for c, (b, _) in enumerate(pp.vocab) if b == "cell"]
    microbe = [c for c, (b, _) in enumerate(pp.vocab) if b == "microbe"]
    private = [lat.private_trunks, lat.mu_heads_priv, lat.logvar_heads_priv]

    def grads_of(cols):
        lat.zero_grad()
        mu, _ = lat.encode()
        lat.mark_logits(mu)[:, cols].pow(2).sum().backward()
        return [p.grad for net in private for p in net.parameters()]

    assert all(g is None or not g.any() for g in grads_of(cell))
    assert any(g is not None and g.any() for g in grads_of(microbe))

    # ground and decoder read the shared columns only
    inputs = model.intensity.inputs(quad.xy)
    model.eval()
    node = torch.as_tensor(inputs["node"])
    with torch.no_grad():
        g0, m0 = lat({"node": node})
        z = lat.encode()[0]
        recon0 = lat.reconstruction(z)
        randomise(lat.mu_heads_priv, 10)
        g1, m1 = lat({"node": node})
        z1 = lat.encode()[0]
        recon1 = lat.reconstruction(z1)
    assert lat.posterior_mean().shape[1] == SMALL["latent_dim"] + 2
    assert not torch.equal(z, z1)
    assert torch.equal(g0, g1)
    assert torch.equal(recon0, recon1)
    assert torch.equal(m0[:, cell], m1[:, cell])
    assert not torch.equal(m0[:, microbe], m1[:, microbe])


def test_private_columns_need_a_known_block(setup):
    dom, pp, quad, cov = setup
    with pytest.raises(ValueError, match="integer >= 1"):
        Latent(cov, private_dims={"microbe": 0})
    with pytest.raises(ValueError, match=r"blocks \['fungus'\]"):
        full_model(dom, pp, quad, cov, private_dims={"microbe": 2, "fungus": 1})


def test_one_private_block_is_the_reference_split(setup):
    """One block: SplitMarkNet's layout and seeds (other types seed + 1, block seed + 2)."""
    dom, pp, quad, cov = setup
    kw = {**SMALL, "private_dims": {"microbe": 2}, "private_hidden": (4,), "seed": 3}
    lat = latent_of(make_model(dom, pp, quad, cov, terms=[Latent(cov, **kw)]))
    microbe = torch.tensor([c for c, (b, _) in enumerate(pp.vocab) if b == "microbe"])
    width = SMALL["hidden"][-1]
    n_features = cov.n_channels
    # the reference: latent_seed, then trunk, mu and logvar heads, private trunk, decoder
    torch.manual_seed(3)
    trunk = nn.Sequential(nn.Linear(n_features, width), nn.Tanh(), nn.Linear(width, width))
    nn.Linear(width, 3), nn.Linear(width, 3)
    priv = nn.Sequential(nn.Linear(n_features, 4), nn.Tanh(), nn.Linear(4, 4))
    torch.testing.assert_close(lat.trunk[0].weight, trunk[0].weight.double())
    torch.testing.assert_close(lat.private_trunks["microbe"][0].weight, priv[0].weight.double())
    torch.manual_seed(3 + 1)
    shared = nn.Linear(3, SMALL["mark_hidden"][0])
    torch.testing.assert_close(lat.marks[0].weight, shared.weight.double())
    torch.manual_seed(3 + 2)
    own = nn.Linear(3 + 2, SMALL["mark_hidden"][0])
    torch.testing.assert_close(lat.marks_private["microbe"][0].weight, own.weight.double())
    torch.testing.assert_close(lat.private_types_0, microbe)
    assert lat.marks_private["microbe"][-1].out_features == len(microbe)
    assert lat.marks[-1].out_features == len(pp.vocab) - len(microbe)


def test_several_private_blocks_stay_apart(setup):
    dom, pp, quad, cov = setup
    model = full_model(dom, pp, quad, cov, private_dims={"cell": 3, "microbe": 2})
    lat = latent_of(model)
    assert lat.posterior_mean().shape[1] == SMALL["latent_dim"] + 5
    assert lat.shared_types.numel() == 0 and lat.marks is None  # every block has its own net
    assert lat.marks_private["cell"][0].in_features == SMALL["latent_dim"] + 3
    assert lat.marks_private["microbe"][0].in_features == SMALL["latent_dim"] + 2
    randomise(lat.marks_private, 1)
    randomise(lat.mu_heads_priv, 2)
    cell = [c for c, (b, _) in enumerate(pp.vocab) if b == "cell"]

    def grads(block):
        lat.zero_grad()
        mu, _ = lat.encode()
        lat.mark_logits(mu)[:, cell].pow(2).sum().backward()
        nets = (lat.private_trunks[block], lat.mu_heads_priv[block])
        return [p.grad for net in nets for p in net.parameters()]

    assert any(g is not None and g.any() for g in grads("cell"))
    assert all(g is None or not g.any() for g in grads("microbe"))
    d = design(pp, quad, model.intensity, dom)
    model.train()
    terms = loss_terms(model, d)
    assert all(torch.isfinite(v) for v in terms.values())


def test_mass_calibration_by_hand(setup):
    dom, pp, quad, cov = setup
    model = full_model(dom, pp, quad, cov)
    offset = float(np.log(0.4))
    d = gibbs_design(
        pp, pp, quad, BASIS, model.intensity, offset=offset, domain=dom, support=SUPPORT
    )
    support = d.support.numpy()
    is_cell = np.array([b == "cell" for b, _ in pp.vocab])
    counts = np.array([(is_cell[pp.mark]).sum(), (~is_cell[pp.mark]).sum()], dtype=float)
    np.testing.assert_array_equal(block_counts(d).numpy(), counts)

    # calibrated: a constant lambda per block with mass = count
    log_lam = np.full(support.shape, -np.inf)
    for b, in_b in enumerate((is_cell, ~is_cell)):
        area = d.weight * support[:, in_b].sum()
        log_lam[:, in_b] = np.log(counts[b] / area) - offset
    log_lam = np.where(support, log_lam, -np.inf)
    t = torch.from_numpy(log_lam)
    np.testing.assert_allclose(block_mass(d, t).numpy(), counts, rtol=1e-12)
    assert mass_calibration(d, t).item() == pytest.approx(0.0, abs=1e-20)

    # by hand on random values
    rng = np.random.default_rng(0)
    log_lam = np.where(support, rng.normal(-5.0, 1.0, support.shape), -np.inf)
    lam = np.where(support, np.exp(log_lam + offset), 0.0)
    mass = d.weight * np.array([lam[:, is_cell].sum(), lam[:, ~is_cell].sum()])
    want = ((np.log(mass) - np.log(counts)) ** 2).sum()
    got = mass_calibration(d, torch.from_numpy(log_lam))
    assert got.item() == pytest.approx(want, rel=1e-12)

    # the loss term is the calibration of the same evaluation, at the design's offset
    model.eval()
    with torch.no_grad():
        terms = loss_terms(model, d)
    lam_model = torch.from_numpy(model.intensity.log_lambda(quad.xy))
    assert terms["calib"].item() == pytest.approx(mass_calibration(d, lam_model).item(), rel=1e-12)


def test_step3_parts_are_off_by_default(setup):
    dom, pp, quad, cov = setup
    model = make_model(dom, pp, quad, cov)
    d = design(pp, quad, model.intensity, dom)
    assert set(loss_terms(model, d)) == {"pnll", "recon", "kl", "smooth_z", "smooth_lambda"}
    assert set(model.loss_weights) == {"recon", "kl", "smooth_z", "smooth_lambda"}
    lat = latent_of(model)
    assert len(lat.private_trunks) == 0 and len(lat.marks_private) == 0


def test_torch_save_round_trip_with_step3_parts(setup, tmp_path):
    dom, pp, quad, cov = setup
    model = full_model(dom, pp, quad, cov)
    d = design(pp, quad, model.intensity, dom)
    trace = fit(model, lambda: loss_terms(model, d), epochs=5, weights=model.loss_weights)
    assert {"mark_ce", "calib"} <= set(trace.columns)
    model.train()
    pseudo_nll(model, d)  # a cached draw with a graph
    torch.save(model, tmp_path / "model.pt")
    back = torch.load(tmp_path / "model.pt", weights_only=False)
    torch.save(model.state_dict(), tmp_path / "state.pt")
    fresh = full_model(dom, pp, quad, cov)
    fresh.load_state_dict(torch.load(tmp_path / "state.pt"))
    want = model.intensity.log_lambda(pp.xy)
    np.testing.assert_array_equal(back.intensity.log_lambda(pp.xy), want)
    np.testing.assert_array_equal(fresh.intensity.log_lambda(pp.xy), want)
    assert back.loss_weights == model.loss_weights
