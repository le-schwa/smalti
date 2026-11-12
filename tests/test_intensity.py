from __future__ import annotations

import warnings

import numpy as np
import pytest

import smalti
from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model import HomogeneousIntensity, Intensity, quadrature

# Same 4x4 raster at 20 µm as in test_quadrature: |W_cell| = 1600 µm², |W_microbe| = 3200 µm².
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
COUNTS = [1, 2, 3, 1]


def make(counts, vocab=VOCAB) -> PointPattern:
    mark = np.repeat(np.arange(len(vocab)), counts)
    xy = np.column_stack([np.arange(len(mark)) * 1.0, np.zeros(len(mark))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern(xy, mark, vocab)


@pytest.fixture
def domain() -> Domain:
    return Domain.from_labels(LABELS, px_um=20.0, names=NAMES)


@pytest.fixture
def pattern() -> PointPattern:
    return make(COUNTS)


@pytest.fixture
def quad(domain, pattern):
    return quadrature(domain, pattern, SUPPORT, spacing_um=20.0)


def test_by_hand(pattern, quad):
    assert quad.area("cell") == 1600.0 and quad.area("microbe") == 3200.0
    inten = HomogeneousIntensity.from_pattern(pattern, quad)
    expected = np.log([1 / 1600, 2 / 1600, 3 / 3200, 1 / 3200])
    np.testing.assert_allclose(inten.log_lam, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(inten.lam, np.exp(expected))
    assert inten.vocab == VOCAB


def test_expected_count_equals_observed(pattern, quad):
    inten = HomogeneousIntensity.from_pattern(pattern, quad)
    area_c = np.array([quad.area(b) for b, _ in inten.vocab])
    assert np.sum(inten.lam * area_c) == pytest.approx(pattern.n)


def test_type_without_points_uses_min_count(quad):
    vocab = (*VOCAB[:2], ("cell", "paneth"), *VOCAB[2:])
    pattern = make([1, 2, 0, 3, 1], vocab)
    default = HomogeneousIntensity.from_pattern(pattern, quad)
    assert default.log_lam[2] == pytest.approx(np.log(0.5 / 1600))
    floored = HomogeneousIntensity.from_pattern(pattern, quad, min_count=0.1)
    assert floored.log_lam[2] == pytest.approx(np.log(0.1 / 1600))
    # types with points are unaffected by the floor
    np.testing.assert_array_equal(np.delete(default.log_lam, 2), np.delete(floored.log_lam, 2))


def test_blocks_matched_by_name(domain, pattern, quad):
    swapped = make([1], (("microbe", "Bacteroides"), ("cell", "enterocyte")))
    quad_swapped = quadrature(domain, swapped, SUPPORT, spacing_um=20.0)
    assert quad_swapped.blocks == ("microbe", "cell")
    a = HomogeneousIntensity.from_pattern(pattern, quad)
    b = HomogeneousIntensity.from_pattern(pattern, quad_swapped)
    np.testing.assert_array_equal(a.log_lam, b.log_lam)


def test_log_lambda(pattern, quad):
    inten = HomogeneousIntensity.from_pattern(pattern, quad)
    out = inten.log_lambda(quad.xy)
    assert out.shape == (quad.n_nodes, 4) and out.dtype == np.float64
    np.testing.assert_array_equal(out, np.tile(inten.log_lam, (quad.n_nodes, 1)))
    with pytest.raises(ValueError):
        out[0, 0] = 0.0
    assert inten.log_lambda(np.zeros((0, 2))).shape == (0, 4)
    with pytest.raises(ValueError, match=r"\(n, 2\)"):
        inten.log_lambda(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="non-finite"):
        inten.log_lambda(np.array([[0.0, np.nan]]))


def test_protocol(pattern, quad):
    inten = HomogeneousIntensity.from_pattern(pattern, quad)
    assert isinstance(inten, Intensity)
    assert not isinstance(object(), Intensity)


def test_validation():
    with pytest.raises(ValueError, match="shape"):
        HomogeneousIntensity(VOCAB, np.zeros(3))
    with pytest.raises(ValueError, match="non-finite"):
        HomogeneousIntensity(VOCAB, [0.0, 0.0, -np.inf, 0.0])
    with pytest.raises(ValueError, match="unique"):
        HomogeneousIntensity((VOCAB[0], VOCAB[0]), np.zeros(2))
    inten = HomogeneousIntensity([list(t) for t in VOCAB], [0, 1, 2, 3])
    assert inten.vocab == VOCAB and inten.log_lam.dtype == np.float64
    with pytest.raises(ValueError):
        inten.log_lam[0] = 1.0


def test_from_pattern_errors(domain, pattern, quad):
    for bad in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="min_count"):
            HomogeneousIntensity.from_pattern(pattern, quad, min_count=bad)
    cells_only = make([1, 2], VOCAB[:2])
    quad_cells = quadrature(domain, cells_only, {"cell": "tissue"}, spacing_um=20.0)
    with pytest.raises(ValueError, match="unknown block 'microbe'"):
        HomogeneousIntensity.from_pattern(pattern, quad_cells)


def test_zero_area_block():
    # a hand-made quadrature where no node is in the cell support
    quad = smalti.model.Quadrature(
        np.array([[10.0, 10.0]]), 20.0, ("cell", "microbe"), np.array([[False, True]])
    )
    with pytest.raises(ValueError, match="area 0"):
        HomogeneousIntensity.from_pattern(make(COUNTS), quad)


def test_repr(pattern, quad):
    inten = HomogeneousIntensity.from_pattern(pattern, quad)
    # cell: (1 + 2) / 1600 µm² = 1875 /mm²; microbe: (3 + 1) / 3200 µm² = 1250 /mm²
    assert repr(inten) == "HomogeneousIntensity(4 types; cell: 1,875 /mm², microbe: 1,250 /mm²)"


def test_top_level_import():
    assert smalti.model.HomogeneousIntensity is HomogeneousIntensity
