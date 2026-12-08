"""Smoothing of the trend (``trend_scale_um``): `TrendSmoother` in `GroundMarkIntensity`."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from scipy.stats import norm
from test_smalti import smalti

from smalti import Domain, PointPattern
from smalti.model import GroundMarkIntensity, Region, Term, quadrature
from smalti.model.simulate import _Chain

SPACING = 5.0
WIDTH, HEIGHT = 400.0, 100.0


def _domain() -> Domain:
    """Two compartments side by side: "a" for x < 200 µm, "b" for x >= 200 µm."""
    nx, ny = int(WIDTH / SPACING), int(HEIGHT / SPACING)
    labels = np.where(np.arange(nx)[None, :] < nx // 2, 1, 2) * np.ones((ny, 1), dtype=np.int64)
    return Domain.from_labels(labels, px_um=SPACING, names={1: "a", 2: "b"})


VOCAB = (("cell", "A"), ("cell", "B"), ("microbe", "x"), ("microbe", "y"))
SUPPORT = {"cell": "a", "microbe": ["a", "b"]}


def _pattern(n=200, seed=0) -> PointPattern:
    rng = np.random.default_rng(seed)
    xy = rng.uniform([0, 0], [WIDTH, HEIGHT], (n, 2))
    mark = np.where(xy[:, 0] < 200, rng.integers(0, 4, n), rng.integers(2, 4, n))
    return PointPattern(xy, mark, VOCAB)


def _intensity(terms, scale=None):
    pp = _pattern()
    dom = _domain()
    quad = quadrature(dom, pp, SUPPORT, spacing_um=SPACING)
    gm = GroundMarkIntensity.from_pattern(pp, dom, SUPPORT, quad=quad, terms=terms,
                                          trend_scale_um=scale)  # fmt: skip
    return gm, quad


def test_no_scale_is_the_old_model():
    for intensity in ("region", "latent"):
        a, b = smalti(intensity=intensity), smalti(intensity=intensity, trend_scale_um=None)
        a.fit(3)
        b.fit(3)
        assert a.pnll() == b.pnll()
        np.testing.assert_array_equal(a.model.intensity.log_lambda(a.quad.xy),
                                      b.model.intensity.log_lambda(b.quad.xy))  # fmt: skip
        assert set(a.design("fit").inputs_pts) == set(a.model.intensity.input_names)
        assert "trend_cell" not in a.model.intensity.input_names


def test_constant_trend_stays_constant_up_to_the_edge():
    """A fresh model is homogeneous per type over its support: smoothing changes nothing,
    also next to the edge of the cells' support at x = 200 µm."""
    raw, quad = _intensity([Region()])
    smooth, _ = _intensity([Region()], scale=30.0)
    for xy in (quad.xy, _pattern(300, 1).xy):
        a, b = raw.log_lambda(xy), smooth.log_lambda(xy)
        np.testing.assert_array_equal(np.isinf(a), np.isinf(b))
        np.testing.assert_allclose(b[np.isfinite(a)], a[np.isfinite(a)], rtol=0, atol=1e-12)


class _Steps(Term):
    """``m_c`` = ``level[c]`` for x < ``step`` µm, 0 beyond (a step inside a support)."""

    inputs = ("x",)

    def __init__(self, step: float, level) -> None:
        super().__init__()
        self.step, self.level = step, torch.as_tensor(level, dtype=torch.float64)

    def provide(self, intensity, xy):
        return {"x": np.asarray(xy, dtype=np.float64)[:, 0]}

    def forward(self, inputs):
        x = torch.as_tensor(inputs["x"])
        m = (x < self.step).double()[:, None] * self.level[None, :]
        return torch.zeros(len(x), dtype=torch.float64), m


def test_a_step_is_smeared_by_the_scale_and_the_support_edge_stays_sharp():
    # the region boundary at x = 200 µm is a second step for the microbes (other
    # allowed types and base there); the step at 300 µm is checked within 3 sd of
    # itself, more than 6 sd from the other
    scale = 15.0
    level = [0.0, 0.0, 2.0, 0.0]  # microbe x steps at x = 300 µm, inside its support
    raw, quad = _intensity([_Steps(300.0, level)])
    smooth, _ = _intensity([_Steps(300.0, level)], scale=scale)
    row = np.abs(quad.xy[:, 1] - quad.xy[:, 1].min()) < 1e-9 + HEIGHT / 2
    xs = quad.xy[row, 0]
    a, b = raw.log_lambda(quad.xy[row]), smooth.log_lambda(quad.xy[row])
    c = 2  # microbe x
    left, right = a[(xs > 210) & (xs < 280), c].mean(), a[xs > 320, c].mean()
    assert left - right > 0.5  # a real step (2 in m_c, less after the softmax)
    near = (xs > 300 - 3 * scale) & (xs < 300 + 3 * scale)
    frac = (b[near, c] - right) / (left - right)
    np.testing.assert_allclose(frac, norm.cdf((300 - xs[near]) / scale), atol=0.02)
    assert np.allclose(a[near, c], np.where(xs[near] < 300, left, right))  # raw: sharp
    # the cells live in "a" only: -inf beyond x = 200 µm, nothing mixed in from "b",
    # and their own (constant) level reaches the edge unchanged
    cell = 0
    assert np.isneginf(b[xs >= 200, cell]).all()
    edge = (xs > 200 - 3 * scale) & (xs < 200)
    np.testing.assert_allclose(b[edge, cell], a[edge, cell], atol=1e-12)


def test_locations_read_the_smoothed_raster_bilinearly():
    smooth, quad = _intensity([_Steps(300.0, [0.0, 0.0, 2.0, 0.0])], scale=20.0)
    j = np.argmin(np.abs(quad.xy[:, 0] - 302.5) + np.abs(quad.xy[:, 1] - 52.5))
    k = np.argmin(np.abs(quad.xy[:, 0] - 307.5) + np.abs(quad.xy[:, 1] - 52.5))
    mid = (quad.xy[j] + quad.xy[k]) / 2
    vals = smooth.log_lambda(np.vstack([quad.xy[j], quad.xy[k], mid]))
    np.testing.assert_allclose(vals[2, 2], vals[:2, 2].mean(), rtol=0, atol=1e-12)
    inp = smooth.inputs(quad.xy[[j]])
    assert inp["trend_w"][0].max() == pytest.approx(1.0)  # a node reads its own cell


class _Noise(Term):
    """``m_c`` = independent N(0, 1) per node of a 5 µm grid (a field with no scale)."""

    inputs = ("noise",)

    def __init__(self, seed=0) -> None:
        super().__init__()
        self.values = np.random.default_rng(seed).normal(size=(int(HEIGHT / SPACING),
                                                               int(WIDTH / SPACING), 4))  # fmt: skip

    def provide(self, intensity, xy):
        ij = np.floor(np.asarray(xy) / SPACING).astype(int)
        return {"noise": self.values[ij[:, 1].clip(0, self.values.shape[0] - 1),
                                     ij[:, 0].clip(0, self.values.shape[1] - 1)]}  # fmt: skip

    def forward(self, inputs):
        m = torch.as_tensor(inputs["noise"]).double()
        return torch.zeros(len(m), dtype=torch.float64), m


def test_the_correlation_length_of_a_smoothed_trend_is_at_least_the_scale():
    scale = 20.0
    smooth, quad = _intensity([_Noise()], scale=scale)
    raw, _ = _intensity([_Noise()])
    rows = np.unique(np.round(quad.xy[:, 1], 6))
    for gm, want_short in ((raw, True), (smooth, False)):
        ll = gm.log_lambda(quad.xy)[:, 2]  # microbe x: support over the whole window
        lags = np.arange(1, 30)
        rho = []
        for lag in lags:
            a, b = [], []
            for y in rows:
                on = np.abs(quad.xy[:, 1] - y) < 1e-6
                v = ll[on][np.argsort(quad.xy[on, 0])]
                a.append(v[:-lag])
                b.append(v[lag:])
            rho.append(np.corrcoef(np.concatenate(a), np.concatenate(b))[0, 1])
        first = lags[np.argmax(np.array(rho) < 1 / np.e)] * SPACING
        if want_short:
            assert first <= SPACING  # white noise: no correlation beyond one node
        else:
            assert first >= scale  # ~2 x scale for smoothed white noise


def test_gradients_flow_and_a_small_fit_converges():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = smalti(intensity="latent", trend_scale_um=15.0)
    gm = sm.model.intensity
    assert gm.trend_scale_um == 15.0 and "trend_cell" in gm.input_names
    from smalti.model.likelihood import pseudo_nll

    loss = pseudo_nll(sm.model, sm.design("fit"))
    loss.backward()
    grads = [p.grad for p in gm.parameters() if p.requires_grad and p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)
    sm.model.zero_grad()
    region = smalti(trend_scale_um=15.0)
    trace = region.fit(60, early_stopping=False)
    assert trace.nll_val.iloc[-1] < trace.nll_val.iloc[0]
    assert np.isfinite(trace.nll_val).all()


def test_save_load_and_simulation_use_the_smoothed_trend(tmp_path):
    sm = smalti(trend_scale_um=15.0)
    sm.fit(5)
    sm.save(tmp_path / "s.pt")
    from smalti import Smalti

    back = Smalti.load(tmp_path / "s.pt")
    assert back.trend_scale_um == 15.0 and back.pnll() == sm.pnll()
    # birth_death reads the intensity at the nodes: the smoothed one
    gm = sm.model.intensity
    chain = _Chain(sm.model.interaction, gm, sm.quad, sm.split.fit, resample=None,
                   hard_core=sm.hard_core, saturate_frozen_separately=False)  # fmt: skip
    ll = gm.log_lambda(sm.quad.xy)
    support = sm.quad.type_support(sm.split.fit)
    z = float((np.where(support, np.exp(np.where(support, ll, 0.0)), 0.0)).sum() * sm.quad.weight)
    assert chain.Z == pytest.approx(z, rel=1e-12)


class _RegionStep(Term):
    """``m_c`` = ``level[c]`` in compartment "b" (x >= 200 µm), 0 in "a": a step at the boundary."""

    inputs = ("x",)

    def __init__(self, level) -> None:
        super().__init__()
        self.level = torch.as_tensor(level, dtype=torch.float64)

    def provide(self, intensity, xy):
        return {"x": np.asarray(xy, dtype=np.float64)[:, 0]}

    def forward(self, inputs):
        x = torch.as_tensor(inputs["x"])
        m = (x >= 200.0).double()[:, None] * self.level[None, :]
        return torch.zeros(len(x), dtype=torch.float64), m


def test_a_step_at_a_region_boundary_stays_sharp():
    """The microbes are allowed in "a" and "b"; their trend jumps at the boundary
    (x = 200 µm) and is constant on either side: smoothing within the regions
    keeps both levels exactly, at the nodes and at points next to the boundary."""
    level = [0.0, 0.0, 3.0, -1.0]
    raw, quad = _intensity([_RegionStep(level)])
    smooth, _ = _intensity([_RegionStep(level)], scale=30.0)
    rng = np.random.default_rng(3)
    near = np.column_stack([200.0 + rng.uniform(-6, 6, 400), rng.uniform(0, HEIGHT, 400)])
    near = near[np.abs(near[:, 0] - 200.0) > 1e-6]
    for xy in (quad.xy, near):
        a, b = raw.log_lambda(xy), smooth.log_lambda(xy)
        np.testing.assert_array_equal(np.isinf(a), np.isinf(b))
        ok = np.isfinite(a)
        np.testing.assert_allclose(b[ok], a[ok], rtol=0, atol=1e-10)
    for c in (2, 3):  # a real step for both microbe types
        left = raw.log_lambda(np.array([[190.0, 50.0]]))[0, c]
        right = raw.log_lambda(np.array([[210.0, 50.0]]))[0, c]
        assert abs(left - right) > 0.5


def test_points_near_a_boundary_read_their_own_region_only():
    """A smoother over one region (the old behaviour) mixes the levels of both
    sides at the boundary, in the convolution and in the bilinear read; with
    the regions every location reads only channels of its own region."""
    from smalti.model.smoothing import TrendSmoother

    smooth, quad = _intensity([_RegionStep([0.0, 0.0, 3.0, 0.0])], scale=30.0)
    gm = smooth
    nodes = gm._raw_log_lambda(gm._grid_inputs)
    allowed = np.isfinite(nodes.numpy())
    xy = np.array([[199.0, 50.0], [201.0, 50.0]])  # between the nodes at 197.5 and 202.5
    inp = gm.inputs(xy)
    assert list(inp["region"]) == [0, 1]
    c = 2
    raw = gm._raw_log_lambda({k: torch.as_tensor(v) for k, v in gm._raw_inputs(xy).items()})
    old = TrendSmoother(quad, 30.0, allowed)  # one region: across the boundary
    one = torch.zeros(len(xy), dtype=torch.int64)
    got_old = old.read(old.smooth(nodes), inp["trend_cell"], inp["trend_w"], one)[:, c]
    step = float(abs(raw[1, c] - raw[0, c]))
    assert step > 0.5
    assert (torch.abs(got_old - raw[:, c]) > 0.4 * step).all()  # both pulled to the middle
    new = gm._smoother
    got = new.read(new.smooth(nodes), inp["trend_cell"], inp["trend_w"], inp["region"])[:, c]
    torch.testing.assert_close(got, raw[:, c], rtol=0, atol=1e-10)


@pytest.mark.parametrize("scale", [5.0, 12.5, 40.0])
def test_fft_convolution_equals_the_direct_reference(scale):
    from smalti.model.smoothing import TrendSmoother

    pp = _pattern()
    quad = quadrature(_domain(), pp, SUPPORT, spacing_um=SPACING)
    allowed = np.ones((len(quad.xy), len(VOCAB)), dtype=bool)
    sm = TrendSmoother(quad, scale, allowed)
    x = torch.as_tensor(np.random.default_rng(0).normal(size=(3, *sm.shape)))
    np.testing.assert_allclose(sm._convolve(x).numpy(), sm._convolve_direct(x).numpy(),
                               rtol=0, atol=1e-10)  # fmt: skip
