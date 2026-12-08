"""Tests of the covariate channels (synthetic data only)."""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pytest

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model import quadrature
from smalti.pp import Covariates, expression_pcs, log_density, signed_distance
from smalti.pp.covariates import _kernel_smooth

VOCAB = (("cell", "a"), ("cell", "b"), ("microbe", "m"))


def rectangle(width=200, height=100, px=1.0) -> Domain:
    """Lumen (label 2) in x < width / 2, tissue (label 1) in x >= width / 2."""
    labels = np.ones((int(height / px), int(width / px)), dtype=np.int64)
    labels[:, : labels.shape[1] // 2] = 2
    return Domain.from_labels(labels, px_um=px, names={1: "tissue", 2: "lumen"})


def make(xy, mark, point_id=None) -> PointPattern:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern(
            np.asarray(xy, dtype=float).reshape(-1, 2), np.asarray(mark), VOCAB, point_id=point_id
        )


def nodes(domain, pattern, spacing=10.0):
    return quadrature(domain, pattern, {"cell": ["tissue", "lumen"]}, spacing_um=spacing)


@pytest.fixture
def quad():
    return nodes(rectangle(), make([(5.0, 5.0)], [0]))


def test_standardise(quad):
    rng = np.random.default_rng(0)
    raw = np.column_stack([rng.normal(3.0, 2.0, len(quad.xy)), np.full(len(quad.xy), 7.0)])
    cov = Covariates(raw, ("x", "const"), quad).standardise()
    np.testing.assert_allclose(cov.values[:, 0].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(cov.values[:, 0].std(), 1.0, rtol=1e-12)
    assert (cov.values[:, 1] == 0).all()  # sd floored, no NaN
    assert cov.names == ("x", "const") and cov.quad is quad


def test_at_picks_the_nearest_node(quad):
    cov = Covariates(np.arange(len(quad.xy), dtype=float), ("i",), quad)
    xy = np.array([[3.0, 4.0], [104.9, 55.2], [199.0, 99.0], [-30.0, 50.0]])
    expected = [np.argmin(np.linalg.norm(quad.xy - p, axis=1)) for p in xy]
    np.testing.assert_array_equal(cov.at(xy)[:, 0], expected)
    assert cov.at(np.array([[104.9, 55.2]]))[0, 0] == 5 * 20 + 10  # node (105, 55)


def test_concat_and_errors(quad):
    a = Covariates(np.zeros(len(quad.xy)), ("a",), quad)
    b = Covariates(np.ones((len(quad.xy), 2)), ("b", "c"), quad)
    ab = Covariates.concat(a, b)
    assert ab.names == ("a", "b", "c") and ab.values.shape == (len(quad.xy), 3)
    with pytest.raises(ValueError, match="distinct"):
        Covariates.concat(a, a)
    other = nodes(rectangle(width=100), make([(5.0, 5.0)], [0]))
    with pytest.raises(ValueError, match="same quadrature"):
        Covariates.concat(a, Covariates(np.zeros(len(other.xy)), ("x",), other))
    with pytest.raises(ValueError, match="non-finite"):
        Covariates(np.full(len(quad.xy), np.nan), ("n",), quad)


def test_log_density_of_one_point_is_the_kernel(quad):
    centre = np.array([105.0, 55.0])  # a node
    pp = make([centre, (150.0, 20.0)], [0, 2])
    bandwidth = 30.0
    with pytest.warns(UserWarning, match="self-signal"):
        cov = log_density(pp, quad, block="cell", bandwidth_um=bandwidth)
    assert cov.names == ("cell:logdens",)
    dens = np.expm1(cov.values[:, 0])
    i0 = np.argmin(np.linalg.norm(quad.xy - centre, axis=1))
    d2 = ((quad.xy - centre) ** 2).sum(axis=1)
    near = d2 <= (3 * bandwidth) ** 2
    np.testing.assert_allclose(
        dens[near] / dens[i0], np.exp(-d2[near] / (2 * bandwidth**2)), rtol=1e-6
    )
    # mode="constant": the mass that falls off the raster (5.5 cells to the y edges) is lost
    assert 0.8 < dens.sum() < 1.0
    mic = log_density(pp, quad, block="microbe", name="mic:logdens", warn=False)
    assert mic.names == ("mic:logdens",)
    with pytest.raises(ValueError, match="unknown block"):
        log_density(pp, quad, block="host", warn=False)


def test_log_density_warns_once_per_call_unless_told_not_to(quad):
    pp = make([(105.0, 55.0)], [0])
    with pytest.warns(UserWarning, match="diagnostics only") as record:
        log_density(pp, quad, block="cell")
    assert len(record) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        log_density(pp, quad, block="cell", warn=False)


def test_log_density_does_not_clip_points_outside_the_nodes(quad):
    """A point beyond the nodes' bounding box keeps its cell (the raster extends to it)."""
    from smalti.model import Quadrature

    keep = quad.xy[:, 0] < 150  # nodes up to x = 145
    q = Quadrature(quad.xy[keep], quad.spacing_um, quad.blocks, quad.in_support[keep])
    point = np.array([175.0, 55.0])  # 3 cells beyond the last node column
    dens = np.expm1(log_density(make([point], [0]), q, block="cell", warn=False).values[:, 0])
    d2 = ((q.xy - point) ** 2).sum(axis=1)
    i0 = np.argmin(d2)
    near = d2 <= (3 * 30.0) ** 2  # the filter truncates at 4 sd
    np.testing.assert_allclose(
        dens[near] / dens[i0], np.exp(-(d2[near] - d2[i0]) / (2 * 30.0**2)), rtol=1e-6
    )


def test_signed_distance_sign_and_values():
    dom = rectangle(px=1.0)
    quad = nodes(dom, make([(5.0, 5.0)], [0]), spacing=10.0)
    cov = signed_distance(dom, quad, "lumen")
    t = cov.values[:, 0]
    expected = 100.0 - quad.xy[:, 0]  # boundary at x = 100, > 0 in the lumen
    np.testing.assert_allclose(t, expected, atol=1.0)
    assert (t[quad.xy[:, 0] < 100] > 0).all() and (t[quad.xy[:, 0] > 100] < 0).all()
    assert cov.names == ("depth_t",)
    with pytest.raises(ValueError, match="unknown compartment"):
        signed_distance(dom, quad, "muscle")


def test_signed_distance_rejects_nodes_off_the_body():
    labels = np.zeros((100, 300), dtype=np.int64)
    labels[:, :100] = 2
    labels[:, 100:150] = 1  # body x < 150; columns >= 150 unlabelled
    dom = Domain.from_labels(labels, px_um=1.0, names={1: "tissue", 2: "lumen"})
    quad = quadrature(dom, make([(5.0, 5.0)], [0]), {"cell": ["tissue", "lumen"]}, spacing_um=10.0)
    assert signed_distance(dom, quad, "lumen").values.shape == (len(quad.xy), 1)
    from smalti.model import Quadrature

    extra = np.array(
        [[295.0, 55.0], [205.0, 5.0], [-30.0, 50.0]]
    )  # 2 off the body, 1 off the raster
    q = Quadrature(
        np.concatenate([quad.xy, extra]), 10.0, quad.blocks, np.ones((len(quad.xy) + 3, 2), bool)
    )
    with pytest.raises(ValueError, match="1 quadrature nodes lie off the domain raster and 2 on"):
        signed_distance(dom, q, "lumen")


def test_kernel_smooth_constant_and_fallback():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 50, (40, 2))
    where = np.array([[25.0, 25.0], [10.0, 40.0], [500.0, 500.0]])
    const = np.full((40, 2), [3.0, -1.0])
    np.testing.assert_allclose(_kernel_smooth(where, x, const, 10.0), np.tile([3.0, -1.0], (3, 1)))
    values = rng.normal(size=(40, 3))
    out = _kernel_smooth(where, x, values, 10.0)
    np.testing.assert_allclose(out[2], values.mean(axis=0))  # nothing within 3 sd
    assert not np.allclose(out[0], values.mean(axis=0))


def test_expression_pcs_runs_and_smooths():
    anndata = pytest.importorskip("anndata")
    pytest.importorskip("scanpy")
    rng = np.random.default_rng(2)
    n_cells, n_genes = 60, 40
    xy = np.column_stack([rng.uniform(0, 80, n_cells), rng.uniform(0, 100, n_cells)])
    ids = np.array([f"c{i}" for i in range(n_cells)])
    counts = rng.poisson(rng.gamma(2.0, 2.0, (1, n_genes)), (n_cells, n_genes)).astype(np.float32)
    counts[:, 0] += 1  # no empty cells
    order = rng.permutation(n_cells)  # adata rows in another order than the pattern
    ad = anndata.AnnData(counts[order])
    ad.obs_names = ids[order]
    cells = make(xy, np.zeros(n_cells, int), point_id=ids)
    quad = nodes(rectangle(width=200), cells)
    with pytest.warns(DeprecationWarning, match="expression_field"):
        cov = expression_pcs(ad, cells, quad, n_components=3, bandwidth_um=10.0, n_top_genes=20)
    assert cov.names == ("expr_pc1", "expr_pc2", "expr_pc3")
    assert np.isfinite(cov.values).all() and cov.values.std(axis=0).min() > 0
    # nodes more than 3 sd from every cell carry the mean score (PCA scores: ~0)
    far = quad.xy[:, 0] > 80 + 30
    assert far.any()
    np.testing.assert_allclose(cov.values[far], cov.values[far][:1].repeat(far.sum(), 0))
    np.testing.assert_allclose(cov.values[far][0], 0.0, atol=1e-5)

    with pytest.raises(ValueError, match="point_id"), pytest.warns(DeprecationWarning):
        expression_pcs(ad, make(xy, np.zeros(n_cells, int)), quad)
    with pytest.raises(ValueError, match="no row in adata"), pytest.warns(DeprecationWarning):
        expression_pcs(ad, make(xy, np.zeros(n_cells, int), point_id=ids + "x"), quad)


def test_missing_scanpy_gives_a_clear_error(monkeypatch, quad):
    monkeypatch.setitem(sys.modules, "scanpy", None)  # import scanpy now raises ImportError
    cells = make([(5.0, 5.0)], [0], point_id=np.array(["c0"]))
    with pytest.raises(ImportError, match="'expression' extra"), pytest.warns(DeprecationWarning):
        expression_pcs(None, cells, quad)
