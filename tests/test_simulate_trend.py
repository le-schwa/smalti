"""The birth-death sampler uses the trend at the point itself, as the pseudolikelihood.

A node square of the quadrature can straddle a compartment boundary; the
sampler proposes in the square with the trend of the node and corrects with
``delta = log lambda_c(point) - log lambda_c(node)`` (see
`smalti.model.simulate`). Here the boundary lies at x = 67 µm, inside the
square [60, 70] of a node at spacing 10 µm whose centre (65 µm) is in the
tissue: cells are proposed in the whole square, also in its lumen part.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from smalti import Domain, PointPattern, Smalti
from smalti.model import RadialBasis, birth_death, gibbs_design
from smalti.model.likelihood import _scatter
from smalti.model.simulate import _Chain, _NumbaChain, _region_at, _trend_args
from smalti.pp import Covariates

SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
NAMES = {1: "tissue", 2: "lumen"}
BOUNDARY = 67.0  # µm, inside the node square [60, 70], whose centre 65 is tissue


def data():
    labels = np.ones((80, 120), dtype=np.int8)  # 120 x 80 µm at 1 µm
    labels[:, int(BOUNDARY):] = 2
    domain = Domain.from_labels(labels, px_um=1.0, names=NAMES)
    rng = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(3.0, 66.0, 5.0), np.arange(3.0, 78.0, 5.0))
    cell_xy = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(-1, 1, (gx.size, 2))
    mic_xy = rng.uniform([1, 1], [119, 79], (300, 2))
    xy = np.vstack([cell_xy, mic_xy])
    block = np.array(["cell"] * len(cell_xy) + ["microbe"] * len(mic_xy))
    mark = np.concatenate([rng.choice(["T", "B"], len(cell_xy)), rng.choice(["x", "y"], len(mic_xy))])
    return PointPattern.from_arrays(xy, mark, block), domain


LATENT_KW = {"latent_dim": 2, "hidden": (8,), "ground_hidden": (8,), "mark_hidden": (8,),
             "mc_samples": 2, "private_dims": {}}  # fmt: skip


def covs(quad, split):
    """A trend that varies within every compartment (a fixed function of the coordinates)."""
    return Covariates(np.sin(quad.xy / 15.0), ("sin_x", "sin_y"), quad).standardise()


def model(trend_scale_um):
    """A latent trend (varies in space) and, with ``trend_scale_um``, its smoothing."""
    pp, domain = data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti(pp, domain, SUPPORT, covariates=covs, latent_kw=LATENT_KW, hard_core={"cell": 3.0},
                    basis=RadialBasis.quadratic(20.0, 4), spacing_um=10.0, seed=0,
                    trend_scale_um=trend_scale_um)  # fmt: skip
    torch.manual_seed(0)
    with torch.no_grad():  # a non-trivial interaction and trend
        for p in sm.model.parameters():
            p.add_(0.4 * torch.randn_like(p))
    sm.model.double().eval()
    return sm


def random_points(sm, n=1000, seed=0):
    """``n`` (u, c, node): a random node with the support, u uniform in its square, c allowed at u."""
    fit, quad = sm.split.fit, sm.quad
    support = quad.type_support(fit)
    rng = np.random.default_rng(seed)
    nodes = rng.choice(np.flatnonzero(support.any(axis=1)), 4 * n)
    half = quad.spacing_um / 2
    u = quad.xy[nodes] + rng.uniform(-half, half, (len(nodes), 2))
    c = np.array([rng.choice(np.flatnonzero(support[k])) for k in nodes])
    region = np.array([NAMES.get(int(k), "") for k in sm.domain.label_at(u)])
    allowed = {b: {v} if isinstance(v, str) else set(v) for b, v in SUPPORT.items()}
    ok = np.array([region[i] in allowed[fit.vocab[c[i]][0]] for i in range(len(c))])
    keep = np.flatnonzero(ok)[:n]
    return u[keep], c[keep], nodes[keep]


@torch.no_grad()
def training_log_lambda(sm, u, c):
    """``log lambda*`` of the pseudolikelihood at (u, c), the fit part as configuration."""
    fit, inter, intensity = sm.split.fit, sm.model.interaction, sm.model.intensity
    pts = PointPattern(u, c, fit.vocab)
    d = gibbs_design(pts, fit, sm.quad, sm.basis, intensity, offset=0.0, domain=sm.domain,
                     support=SUPPORT, hard_core=None)  # fmt: skip
    s = _scatter(inter(d.nb_pts_values.to(torch.float64)), d.nb_pts_active, d.n_points, d.n_types)
    h = torch.as_tensor(np.array(sm.hard_core.counts(pts.xy, fit), dtype=np.float64))
    pen = sm.hard_core.penalty * h[:, torch.as_tensor(np.array(pts.type_block))]
    log_lam = intensity.log_lambda_inputs(d.inputs_pts)
    idx = torch.as_tensor(c)[:, None]
    return (log_lam.gather(1, idx) + (s - pen).gather(1, idx)).squeeze(1).numpy()


def chain(sm, engine):
    kw = {"table_points": None} if engine == "numba" else {}  # exact bumps in both engines
    cls = _NumbaChain if engine == "numba" else _Chain
    ch = cls(sm.model.interaction, sm.model.intensity, sm.quad, sm.split.fit, resample=None,
             hard_core=sm.hard_core, saturate_frozen_separately=False, **kw)  # fmt: skip
    fit = sm.split.fit
    node = cKDTree(sm.quad.xy).query(fit.xy)[1]
    for (x, y), k, nd in zip(fit.xy, fit.mark, node):
        ch.add(float(x), float(y), int(k), int(nd))
    return ch


@pytest.mark.parametrize("trend_scale_um", [None, 25.0])
@pytest.mark.parametrize("engine", ["numba", "python"])
def test_sampler_and_training_give_the_same_conditional_intensity(trend_scale_um, engine):
    from smalti.model import _simulate_numba as nb

    sm = model(trend_scale_um)
    u, c, node = random_points(sm)
    assert len(c) == 1000
    ch = chain(sm, engine)
    t = ch.trend
    # the test covers the fix: some points lie in a square whose node is in the other region
    straddle = sum(_region_at(x, y, t) != _region_at(*sm.quad.xy[k], t) for (x, y), k in zip(u, node))
    assert straddle > 0
    if engine == "numba":
        args = _trend_args(t)
        delta = np.array([nb.trend_delta(float(x), float(y), int(k), int(nd), ch.node_log_lam, *args)
                          for (x, y), k, nd in zip(u, c, node)])  # fmt: skip
    else:
        delta = np.array([ch.trend_delta(float(x), float(y), int(k), int(nd)) for (x, y), k, nd in zip(u, c, node)])
    s = np.array([ch.s_at(float(x), float(y), int(k), int(nd)) for (x, y), k, nd in zip(u, c, node)])
    sampler = ch.node_log_lam[node, c] + delta + s
    train = training_log_lambda(sm, u, c)
    assert np.isfinite(train).all() and np.isfinite(sampler).all()
    np.testing.assert_allclose(sampler, train, rtol=0, atol=1e-5)


@pytest.mark.parametrize("engine", ["numba", "python"])
def test_no_cell_is_born_in_the_lumen_part_of_a_boundary_square(engine):
    sm = model(None)
    ch = chain(sm, engine)
    # a cell type proposed in the lumen part of the boundary square is rejected
    cell = sm.split.fit.vocab.index(("cell", "T"))
    node = int(np.argmin(np.linalg.norm(sm.quad.xy - [65.0, 40.0], axis=1)))
    assert np.isfinite(ch.node_log_lam[node, cell])  # the node (tissue part) allows cells
    assert ch.trend_delta(BOUNDARY + 1.0, 40.0, cell, node) == -np.inf
    assert np.isfinite(ch.trend_delta(BOUNDARY - 1.0, 40.0, cell, node))
    # and a whole chain never puts a cell into the lumen
    sim, _ = birth_death(sm.model, sm.quad, sm.split.fit, hard_core=sm.hard_core, n_sweeps=60,
                         burn_in=40, engine=engine, rng=np.random.default_rng(1))  # fmt: skip
    is_cell = sim.point_block == sim.blocks.index("cell")
    labels = sm.domain.label_at(sim.xy[is_cell])
    assert is_cell.sum() > 0
    assert (labels == 1).all(), f"{int((labels != 1).sum())} cells in the lumen"
    near = (sim.xy[is_cell, 0] > 60.0).sum()
    assert near > 0  # cells were born in the boundary squares, on their tissue side
