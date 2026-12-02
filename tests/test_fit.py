from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model import (
    HomogeneousIntensity,
    LinearInteraction,
    RadialBasis,
    fit,
    gibbs_design,
    pseudo_nll,
    quadrature,
)

VOCAB = (("cell", "a"), ("cell", "b"))


def lattice_pattern(seed: int = 0) -> PointPattern:
    """Type a on a regular 20 µm lattice (strong repulsion), type b uniform."""
    k = (np.arange(10) + 0.5) * 20.0
    gx, gy = np.meshgrid(k, k)
    a = np.column_stack([gx.ravel(), gy.ravel()])
    b = np.random.default_rng(seed).uniform(0, 200, size=(60, 2))
    xy = np.vstack([a, b])
    mark = np.repeat([0, 1], [len(a), len(b)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern(xy, mark, VOCAB)


@pytest.fixture(scope="module")
def setup():
    # 200 x 200 µm, all observed: the 4x4 raster of test_quadrature holds too few points
    domain = Domain.from_labels(np.ones((20, 20), dtype=bool), px_um=10.0)
    pattern = lattice_pattern()
    quad = quadrature(domain, pattern, None, spacing_um=10.0)
    basis = RadialBasis.quadratic(r_max=30.0, n=3)
    intensity = HomogeneousIntensity.from_pattern(pattern, quad)
    design = gibbs_design(pattern, pattern, quad, basis, intensity)
    return basis, design


def new_model(basis) -> LinearInteraction:
    return LinearInteraction(VOCAB, basis)


def theta(model) -> np.ndarray:
    return model.theta().detach().numpy().copy()


def test_fit_lowers_loss_and_finds_repulsion(setup):
    basis, design = setup
    model = new_model(basis)
    trace = fit(model, lambda: pseudo_nll(model, design), lr=0.05, epochs=200)
    assert list(trace.columns) == ["epoch", "nll_fit"]
    assert trace.epoch.iloc[0] == 0 and trace.epoch.iloc[-1] == 200
    assert trace.nll_fit.iloc[-1] < trace.nll_fit.iloc[0] - 0.1
    assert trace.nll_fit.is_monotonic_decreasing or trace.nll_fit.diff().max() < 1e-3
    th = theta(model)
    assert th[0, 0, 0] < -0.5  # a-a at short range: repulsion
    assert th[0, 0, 0] < th[0, 1, 1]  # stronger than for the uniform type b
    assert not model.training


def test_restore_best(setup):
    basis, design = setup
    model = new_model(basis)
    vals = iter([5.0, 4.0, 3.0, 1.0] + [2.0] * 17)  # minimum at epoch 3
    trace = fit(
        model, lambda: pseudo_nll(model, design), lambda: torch.tensor(next(vals)), epochs=20
    )
    assert list(trace.columns) == ["epoch", "nll_fit", "nll_val", "best"]
    assert trace.epoch.tolist() == list(range(21))
    assert trace.best.sum() == 1 and trace.epoch[trace.best].item() == 3
    # the restored parameters are those after 3 steps
    ref = new_model(basis)
    fit(ref, lambda: pseudo_nll(ref, design), epochs=3, restore_best=False)
    np.testing.assert_array_equal(theta(model), theta(ref))

    last = new_model(basis)
    vals = iter([5.0, 4.0, 3.0, 1.0] + [2.0] * 17)
    fit(
        last,
        lambda: pseudo_nll(last, design),
        lambda: torch.tensor(next(vals)),
        epochs=20,
        restore_best=False,
    )
    ref20 = new_model(basis)
    fit(ref20, lambda: pseudo_nll(ref20, design), epochs=20)
    np.testing.assert_array_equal(theta(last), theta(ref20))


def test_zero_epochs(setup):
    basis, design = setup
    model = new_model(basis)
    trace = fit(
        model, lambda: pseudo_nll(model, design), lambda: pseudo_nll(model, design), epochs=0
    )
    assert len(trace) == 1 and trace.epoch.item() == 0 and trace.best.item()
    assert trace.nll_fit.item() == pytest.approx(trace.nll_val.item())
    assert (theta(model) == 0).all()


def test_grad_clip(setup):
    basis, design = setup
    model = new_model(basis)
    fit(model, lambda: pseudo_nll(model, design), epochs=3, grad_clip=1e-3)
    norm = torch.linalg.vector_norm(model.A.grad)  # the clipped gradient of the last step
    assert norm <= 1e-3 * (1 + 1e-5)
    # Adam is scale-invariant, so the clip only limits a step once the gradient
    # is comparable to Adam's eps (1e-8)
    free, tiny = new_model(basis), new_model(basis)
    fit(free, lambda: pseudo_nll(free, design), epochs=1, grad_clip=None, lr=0.1)
    fit(tiny, lambda: pseudo_nll(tiny, design), epochs=1, grad_clip=1e-12, lr=0.1)
    assert np.abs(theta(free)).max() == pytest.approx(0.1, rel=1e-3)
    assert np.abs(theta(tiny)).max() < 1e-3


def test_weight_decay_shrinks(setup):
    basis, design = setup
    norms = {}
    for wd in (0.0, 1.0):
        model = new_model(basis)
        fit(model, lambda m=model: pseudo_nll(m, design), lr=0.05, epochs=150, weight_decay=wd)
        norms[wd] = np.linalg.norm(theta(model))
    assert norms[1.0] < 0.9 * norms[0.0]


def test_log_every(setup, capsys):
    basis, design = setup
    model = new_model(basis)
    fit(model, lambda: pseudo_nll(model, design), epochs=4, log_every=2)
    lines = capsys.readouterr().out.strip().splitlines()
    assert [ln.split()[1] for ln in lines] == ["0", "2", "4"]
    assert "nll_fit=" in lines[0]


def test_record_every_hundredth(setup):
    basis, design = setup
    model = new_model(basis)
    trace = fit(model, lambda: pseudo_nll(model, design), epochs=250)
    assert trace.epoch.tolist() == list(range(0, 250, 2)) + [250]


def test_errors(setup):
    basis, design = setup
    model = new_model(basis)

    def loss():
        return pseudo_nll(model, design)

    for kwargs, match in [
        ({"epochs": -1}, "epochs"),
        ({"epochs": 1.5}, "epochs"),
        ({"lr": 0.0}, "lr"),
        ({"lr": np.nan}, "lr"),
        ({"weight_decay": -0.1}, "weight_decay"),
        ({"grad_clip": 0.0}, "grad_clip"),
        ({"log_every": -1}, "log_every"),
    ]:
        with pytest.raises(ValueError, match=match):
            fit(model, loss, **kwargs)
    with pytest.raises(ValueError, match="no trainable parameters"):
        fit(torch.nn.Identity(), loss)


# ----------------------------------------------------------------------
# weight decay on the latent field only


def test_parameter_groups_split_latent_from_the_rest():
    from test_smalti import smalti

    from smalti.model.training import parameter_groups

    sm = smalti(intensity="latent")
    latent, rest = parameter_groups(sm.model)
    term = sm.model.intensity.terms[0]
    all_params = [p for p in sm.model.parameters() if p.requires_grad]
    ids = [id(p) for p in latent + rest]
    assert len(ids) == len(set(ids)) == len(all_params)  # none twice, none forgotten
    assert {id(p) for p in latent} == {id(p) for p in term.parameters()}
    inter = {id(p) for p in sm.model.interaction.parameters()}
    assert inter <= {id(p) for p in rest} and not inter & {id(p) for p in latent}
    assert latent and rest
    # a Region model has no latent parameters
    assert parameter_groups(smalti().model)[0] == []


def test_weight_decay_latent():
    from test_smalti import EPOCHS, smalti

    a, b = smalti(intensity="latent"), smalti(intensity="latent")
    a.fit(EPOCHS, early_stopping=False)
    b.fit(EPOCHS, early_stopping=False, weight_decay_latent=0.0)
    for (k, va), vb in zip(a.model.state_dict().items(), b.model.state_dict().values()):
        assert torch.equal(va, vb), k  # 0 is the old behaviour, bit for bit
    c = smalti(intensity="latent")
    c.fit(EPOCHS, early_stopping=False, weight_decay_latent=0.5)
    sa, sc = a.model.state_dict(), c.model.state_dict()
    changed = {k for k in sa if not torch.equal(sa[k], sc[k])}
    assert any(k.startswith("intensity.terms.0.") for k in changed)
    with pytest.raises(ValueError, match="Latent term"):
        smalti().fit(EPOCHS, weight_decay_latent=1e-3)
    with pytest.raises(ValueError, match="weight_decay_latent"):
        c.fit(EPOCHS, weight_decay_latent=-1.0)
