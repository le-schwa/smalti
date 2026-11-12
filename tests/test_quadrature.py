from __future__ import annotations

import warnings

import numpy as np
import pytest

import smalti
from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model import Quadrature, quadrature

# 4x4 raster at 20 µm, origin 0; rows follow y. Pixel [i, j] has centre (20j + 10, 20i + 10).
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
VOCAB = (("cell", "T"), ("cell", "U"), ("microbe", "a"))


def make(xy, types, vocab=VOCAB) -> PointPattern:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern(np.asarray(xy, dtype=float).reshape(-1, 2), np.asarray(types), vocab)


@pytest.fixture
def domain() -> Domain:
    return Domain.from_labels(LABELS, px_um=20.0, names=NAMES)


@pytest.fixture
def pattern() -> PointPattern:
    return make([[10.0, 10.0], [30.0, 30.0], [50.0, 50.0]], [0, 1, 2])


def test_nodes_at_pixel_centres(domain, pattern):
    q = quadrature(domain, pattern, SUPPORT, 20.0)
    assert q.n_nodes == 8
    expected = [(10, 10), (30, 10), (10, 30), (30, 30), (50, 30), (70, 30), (50, 50), (70, 50)]
    np.testing.assert_array_equal(q.xy, expected)  # exact, row-major (y outer)
    assert q.blocks == ("cell", "microbe")
    np.testing.assert_array_equal(q.in_support[:, 0], [1, 1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(q.in_support[:, 1], True)
    assert q.weight == 400.0
    assert q.area("cell") == 4 * 400.0
    assert q.area("microbe") == 8 * 400.0
    assert q.area() == q.weight * q.n_nodes


def test_support_none_uses_all_compartments(domain, pattern):
    q = quadrature(domain, pattern, None, 20.0)
    assert q.n_nodes == 8
    assert q.in_support.all()


def test_coarser_grid(domain, pattern):
    q = quadrature(domain, pattern, SUPPORT, 40.0)
    # centres (20, 20) tissue, (60, 20) lumen; (20, 60) and (60, 60) on label -1
    np.testing.assert_array_equal(q.xy, [(20, 20), (60, 20)])
    np.testing.assert_array_equal(q.in_support, [[True, True], [False, True]])
    assert q.area("cell") == 1600.0 and q.area() == 3200.0


def test_grid_aligned_to_absolute_multiples(pattern):
    # origin (5, 5): node centres stay at (k + 0.5) * px_um, not at origin-based centres
    d = Domain.from_labels(np.ones((4, 4), dtype=bool), px_um=10.0, origin=(5.0, 5.0))
    q = quadrature(d, make([[20.0, 20.0]], [0]), None, 20.0)
    np.testing.assert_array_equal(np.unique(q.xy[:, 0]), [10.0, 30.0])
    np.testing.assert_array_equal(np.unique(q.xy[:, 1]), [10.0, 30.0])
    # extent [5, 45): cells [0, 20), [20, 40), [40, 60); the centre 50 is off the raster
    assert q.n_nodes == 4


def test_type_support_matches_blocks_by_name(domain, pattern):
    q = quadrature(domain, pattern, SUPPORT, 20.0)
    swapped = make(
        [[10.0, 10.0], [30.0, 30.0]], [0, 1], (("microbe", "a"), ("cell", "T"), ("cell", "U"))
    )
    assert swapped.blocks == ("microbe", "cell")
    ts = q.type_support(swapped)
    assert ts.shape == (8, 3)
    np.testing.assert_array_equal(ts[:, 0], q.in_support[:, 1])
    np.testing.assert_array_equal(ts[:, 1], q.in_support[:, 0])
    np.testing.assert_array_equal(ts[:, 2], q.in_support[:, 0])
    np.testing.assert_array_equal(q.type_support(pattern)[:, [0, 1, 2]], q.in_support[:, [0, 0, 1]])


def test_type_support_missing_block(domain, pattern):
    q = quadrature(domain, pattern, SUPPORT, 20.0)
    other = make([[0.0, 0.0]], [0], (("host", "x"),))
    with pytest.raises(ValueError, match="unknown block 'host'"):
        q.type_support(other)
    with pytest.raises(ValueError, match="unknown block"):
        q.area("host")


@pytest.mark.parametrize(
    ("support", "match"),
    [
        ({"host": "tissue"}, "unknown blocks"),
        ({"cell": "mucus"}, "unknown compartments"),
        ({"cell": []}, "empty support"),
    ],
)
def test_bad_support(domain, pattern, support, match):
    with pytest.raises(ValueError, match=match):
        quadrature(domain, pattern, support, 20.0)


@pytest.mark.parametrize("px", [0.0, -20.0, np.nan, np.inf])
def test_bad_px(domain, pattern, px):
    with pytest.raises(ValueError, match="spacing_um"):
        quadrature(domain, pattern, SUPPORT, px)


def test_empty_result(pattern):
    empty = Domain.from_labels(np.zeros((3, 3), dtype=int), px_um=20.0, names={1: "tissue"})
    with pytest.raises(ValueError, match="no quadrature node"):
        quadrature(empty, pattern, None, 20.0)


def test_warns_when_finer_than_raster(domain, pattern):
    with pytest.warns(UserWarning, match="finer than the domain raster"):
        q = quadrature(domain, pattern, SUPPORT, 10.0)
    assert q.n_nodes == 4 * 8  # every 20 µm pixel holds four 10 µm nodes
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quadrature(domain, pattern, SUPPORT, 20.0)


def test_quadrature_validation():
    xy = np.array([[10.0, 10.0], [30.0, 10.0]])
    ok = np.array([[True, False], [False, True]])
    with pytest.raises(ValueError, match="spacing_um"):
        Quadrature(xy, 0.0, ("a", "b"), ok)
    with pytest.raises(ValueError, match="unique"):
        Quadrature(xy, 20.0, ("a", "a"), ok)
    with pytest.raises(ValueError, match="shape"):
        Quadrature(xy, 20.0, ("a",), ok)
    with pytest.raises(ValueError, match=r"\(M, 2\)"):
        Quadrature(np.zeros((2, 3)), 20.0, ("a", "b"), ok)
    with pytest.raises(ValueError, match="bool"):
        Quadrature(xy, 20.0, ("a", "b"), ok.astype(int))
    with pytest.raises(ValueError, match="at least one block"):
        Quadrature(xy, 20.0, ("a", "b"), np.array([[True, False], [False, False]]))


def test_read_only_and_repr(domain, pattern):
    q = quadrature(domain, pattern, SUPPORT, 20.0)
    for arr in (q.xy, q.in_support):
        with pytest.raises(ValueError):
            arr[0] = 0
    assert repr(q) == "Quadrature(8 nodes at 20 µm, cell: 0.0 mm², microbe: 0.0 mm²)"


def test_top_level_import():
    assert smalti.model.Quadrature is Quadrature
