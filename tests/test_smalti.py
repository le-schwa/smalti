from __future__ import annotations

import subprocess
import sys
import warnings

import numpy as np
import pytest
import torch

from smalti import LATENT_DEFAULTS, LATENT_NB68, Domain, PointPattern, Smalti
from smalti.model import (
    EmbeddingInteraction,
    GibbsModel,
    GroundMarkIntensity,
    HardCore,
    Latent,
    LinearInteraction,
    RadialBasis,
    Ramp,
    Region,
    Saturation,
    fit,
    gibbs_design,
    loss_terms,
    pseudo_nll,
    quadrature,
)
from smalti.pp import Covariates, signed_distance, thin

SUPPORT = {"cell": "a", "microbe": ["a", "b"]}
BASIS = RadialBasis.quadratic(20.0, 4)
SPACING = 5.0
LATENT_KW = {
    "latent_dim": 2,
    "hidden": (8,),
    "ground_hidden": (8,),
    "mark_hidden": (8,),
    "mc_samples": 2,
}
EPOCHS = 6


def make_data():
    labels = np.ones((16, 20), dtype=np.int8)  # 80 x 100 µm at 5 µm
    labels[:, 12:] = 2
    domain = Domain.from_labels(labels, px_um=5.0, names={1: "a", 2: "b"})
    rng = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(4.0, 58.0, 6.0), np.arange(4.0, 78.0, 6.0))
    cell_xy = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(-1, 1, (gx.size, 2))
    mic_xy = rng.uniform([1, 1], [99, 79], (160, 2))
    xy = np.vstack([cell_xy, mic_xy])
    block = np.array(["cell"] * len(cell_xy) + ["microbe"] * len(mic_xy))
    mark = np.concatenate(
        [rng.choice(["T", "B"], len(cell_xy)), rng.choice(["x", "y", "z"], len(mic_xy))]
    )
    pp = PointPattern.from_arrays(xy, mark, block)
    return pp, domain


PP, DOMAIN = make_data()
HC = {"cell": 1.0}


def covs(quad, split):
    """Covariates that do not come from the points: a fixed function of the
    coordinates and the depth relative to compartment "b"."""
    return Covariates.concat(
        Covariates(np.sin(quad.xy / 40.0), ("sin_x", "sin_y"), quad),
        signed_distance(DOMAIN, quad, "b"),
    ).standardise()


def smalti(**kw):
    args = {"hard_core": HC, "basis": BASIS, "spacing_um": SPACING} | kw
    if args.get("intensity") == "latent":
        args.setdefault("covariates", covs)
        args.setdefault("latent_kw", LATENT_KW)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # alignment / quality warnings of a tiny pattern
        return Smalti(PP, DOMAIN, SUPPORT, **args)


def by_hand(intensity: str, kind: str, epochs: int = EPOCHS):
    """The same analysis from the building blocks, as fit_latent.py."""
    hc = HardCore(HC)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        split = thin(PP, {"fit": 0.5, "val": 0.2, "test": 0.3}, seed=0)
    quad = quadrature(DOMAIN, split.fit, SUPPORT, spacing_um=SPACING)
    sat = Saturation(3.0, "soft")
    torch.manual_seed(0)
    terms = [Region()]
    calib = 0.0
    if intensity == "latent":
        # Smalti's defaults: private columns for the block "microbe", recon 9 / F (Latent)
        kw = LATENT_DEFAULTS | LATENT_KW | {"private_dims": {"microbe": 16}}
        terms = [Latent(covs(quad, split), seed=0, **kw)]
        calib = 1.0
    cls = EmbeddingInteraction if kind == "embedding" else LinearInteraction
    model = GibbsModel(
        cls(split.fit.vocab, BASIS, saturation=sat),
        GroundMarkIntensity.from_pattern(
            split.fit, DOMAIN, SUPPORT, quad=quad, terms=terms, calib_weight=calib
        ),
    )
    d = {
        s: gibbs_design(
            split[s], split.fit, quad, BASIS, model.intensity,
            offset=float(np.log(split.fracs[s] / split.fracs["fit"])),
            domain=DOMAIN, support=SUPPORT, hard_core=hc,
        )
        for s in split.names
    }  # fmt: skip
    torch.manual_seed(0)
    if intensity == "latent":
        ramp = Ramp(150, 150, 1.0)
        fit(
            model, lambda: loss_terms(model, d["fit"]), lambda: pseudo_nll(model, d["val"]),
            lr=0.01, epochs=epochs, weights=model.loss_weights, pp_weight=ramp,
            select_from=ramp.ready,
        )  # fmt: skip
    else:
        fit(
            model, lambda: pseudo_nll(model, d["fit"]) + model.penalty(),
            lambda: pseudo_nll(model, d["val"]), lr=0.01, epochs=epochs,
        )  # fmt: skip
    model.eval()
    with torch.no_grad():
        pn = {s: pseudo_nll(model, d[s]).item() for s in split.names}
    return model, pn


@pytest.mark.parametrize(
    ("intensity", "kind"), [("region", "linear"), ("region", "embedding"), ("latent", "embedding")]
)
def test_same_numbers_as_by_hand(intensity, kind):
    sm = smalti(intensity=intensity, interaction=kind)
    sm.fit(EPOCHS)
    model, pn = by_hand(intensity, kind)
    assert sm.pnll() == pn
    assert torch.equal(sm.model.interaction.theta(), model.interaction.theta())


def test_offsets_are_those_of_fit_latent():
    sm = smalti()
    for s in sm.split.names:
        assert sm.split.offset(s) == float(np.log(sm.split.fracs[s] / sm.split.fracs["fit"]))


def test_interaction_object_and_errors():
    vocab = make_data()[0].vocab
    obj = LinearInteraction(vocab, BASIS, saturation=None)
    sm = smalti(interaction=obj)
    assert sm.model.interaction is obj and sm.basis is BASIS
    assert type(smalti(interaction="embedding").model.interaction) is EmbeddingInteraction
    with pytest.raises(ValueError, match="basis differs"):
        smalti(interaction=obj, basis=RadialBasis.quadratic(30.0, 4))
    other = LinearInteraction([("cell", "T")], BASIS)
    with pytest.raises(ValueError, match="vocab differs"):
        smalti(interaction=other)


def test_split_options():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        split = thin(PP, {"fit": 0.6, "val": 0.4}, seed=3)
    sm = smalti(split=split)
    assert sm.split is split and sm.pnll().keys() == {"fit", "val"}
    m = smalti(split={"fit": 0.6, "val": 0.4}, seed=3)
    np.testing.assert_array_equal(m.split.assignment, split.assignment)
    d = smalti()
    assert d.split.names == ("fit", "val", "test")
    with pytest.raises(ValueError, match="'val' part"):
        smalti(split={"fit": 0.6, "test": 0.4})


def test_pnll_before_and_after_fit():
    sm = smalti(interaction="linear")
    assert sm.trace_ is None and "not fitted" in repr(sm)
    before = sm.pnll()
    trace = sm.fit(EPOCHS)
    assert trace is sm.trace_ and "nll_val" in trace and trace.best.sum() == 1
    after = sm.pnll()
    assert after["fit"] < before["fit"]
    assert sm.pnll(["val"]) == {"val": after["val"]}
    assert "fitted" in repr(sm) and "PNLL" in repr(sm)


def test_pin_and_unpin():
    sm = smalti()
    sm.fit(EPOCHS)
    theta = sm.model.interaction.theta().detach().clone()
    t, m = ("cell", "T"), ("microbe", "x")
    designs = dict(sm._designs)
    sm.pin([(t, m, 5.0, 0.3)])
    sm.pin([(m, t, 12.0, -0.2)])  # adds
    assert len(sm.pins) == 2 and sm.model.interaction.n_pins == 2
    np.testing.assert_allclose(sm.profile(t, m, [5.0, 12.0]), [0.3, -0.2], atol=1e-6)
    assert sm._designs == designs  # the designs do not depend on the interaction
    sm.pnll()
    sm.unpin()
    assert sm.pins == [] and torch.equal(sm.model.interaction.theta(), theta)


@pytest.mark.parametrize("intensity", ["region", "latent"])
def test_save_and_load(intensity, tmp_path):
    sm = smalti(intensity=intensity)
    sm.fit(EPOCHS)
    t, m = ("cell", "B"), ("microbe", "y")
    sm.pin([(t, m, 8.0, 0.1)])
    sm.save(tmp_path / "sm.pt")
    back = Smalti.load(tmp_path / "sm.pt")
    assert back.pnll() == sm.pnll()
    assert torch.equal(back.model.interaction.theta(), sm.model.interaction.theta())
    assert back.pins == sm.pins
    assert back.trace_.equals(sm.trace_)
    np.testing.assert_array_equal(back.split.assignment, sm.split.assignment)
    np.testing.assert_array_equal(back.pattern.point_id, sm.pattern.point_id)
    back.fit(2)  # further fitting works, the pins hold
    np.testing.assert_allclose(back.profile(t, m, 8.0), [0.1], atol=1e-6)


def test_latent_defaults_and_the_previous_ones():
    term = smalti(intensity="latent").model.intensity.terms[0]
    assert (term.mark_ce_weight, term.class_balanced) == (5.0, False)
    assert term.mark_siren_w0 is None  # tanh mark net
    old = smalti(intensity="latent", latent_kw=LATENT_NB68 | LATENT_KW).model.intensity.terms[0]
    assert (old.mark_ce_weight, old.class_balanced) == (20.0, True)


def test_a_file_from_before_the_new_latent_defaults_loads_with_the_old_ones(tmp_path):
    # files of that time have a SIREN mark net (mark_siren_w0=5, as in LATENT_NB68)
    sm = smalti(intensity="latent", latent_kw=LATENT_KW | {"mark_siren_w0": 5.0})
    sm.fit(2)
    sm.save(tmp_path / "new.pt")
    state = torch.load(tmp_path / "new.pt", weights_only=True)
    assert dict(state["settings"]["latent_defaults"]) == LATENT_DEFAULTS
    del state["settings"]["latent_defaults"]  # as written before the change
    torch.save(state, tmp_path / "old.pt")
    term = Smalti.load(tmp_path / "old.pt").model.intensity.terms[0]
    assert (term.mark_ce_weight, term.class_balanced) == (20.0, True)
    term = Smalti.load(tmp_path / "new.pt").model.intensity.terms[0]
    assert (term.mark_ce_weight, term.class_balanced) == (5.0, False)


def test_the_seed_reaches_the_interaction(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        split = thin(PP, seed=0)
    fits = {}
    for name, seed in (("a", 0), ("b", 1), ("c", 0)):
        sm = smalti(split=split, seed=seed)  # Region, embedding interaction
        sm.fit(EPOCHS, early_stopping=False)
        fits[name] = sm
    a, b, c = fits["a"], fits["b"], fits["c"]
    assert a.model.interaction.seed == 2 and b.model.interaction.seed == 3  # seed + 2
    assert torch.equal(a.model.interaction.theta(), c.model.interaction.theta())
    assert not torch.allclose(a.model.interaction.theta(), b.model.interaction.theta())
    assert a.pnll() == c.pnll() and a.pnll() != b.pnll()
    # a saved fit keeps its interaction seed and loads as it was
    b.save(tmp_path / "b.pt")
    back = Smalti.load(tmp_path / "b.pt")
    assert back.model.interaction.seed == 3 and back.pnll() == b.pnll()
    # an interaction object keeps its own seed
    inter = EmbeddingInteraction(split.fit.vocab, BASIS, seed=7)
    assert smalti(split=split, seed=1, interaction=inter).model.interaction.seed == 7


def test_simulate():
    sm = smalti(interaction="linear")
    sm.fit(EPOCHS)
    pp, trace = sm.simulate(n_sweeps=2, burn_in=1)
    assert isinstance(pp, PointPattern) and pp.vocab == sm.split.fit.vocab
    assert len(trace) >= 1


def test_errors():
    with pytest.raises(ValueError, match="needs covariates"):
        smalti(intensity="latent", covariates=None)
    with pytest.raises(ValueError, match="covariates are for"):
        smalti(intensity="region", covariates=covs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        split = thin(PP, seed=0)
    coarse = quadrature(DOMAIN, split.fit, SUPPORT, spacing_um=10.0)
    with pytest.raises(ValueError, match="other nodes"):
        smalti(intensity="latent", covariates=covs(coarse, split))
    with pytest.raises(ValueError, match="intensity must be"):
        smalti(intensity="poisson")
    with pytest.raises(ValueError, match="interaction must be"):
        smalti(interaction="free")
    with pytest.raises(TypeError, match="interaction must be"):
        smalti(interaction=3)
    with pytest.raises(ValueError, match="saturation must be"):
        smalti(saturation="hard")


def test_import_smalti_loads_no_torch():
    code = (
        "import sys, smalti\n"
        "assert 'torch' not in sys.modules\n"
        "smalti.Smalti\n"
        "assert 'torch' in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_version_matches_pyproject_and_citation():
    import tomllib
    from pathlib import Path

    import smalti as package

    root = Path(__file__).resolve().parents[1]
    with open(root / "pyproject.toml", "rb") as f:
        assert package.__version__ == tomllib.load(f)["project"]["version"]
    assert f"version: {package.__version__}" in (root / "CITATION.cff").read_text()
