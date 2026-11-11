from __future__ import annotations

import warnings

import numpy as np
import pytest

import smalti
from smalti.data.pattern import PointPattern
from smalti.model import NeighbourSums, RadialBasis, neighbour_sums

DEFAULT_CENTRES = [0.0, 2.449, 9.796, 22.041, 39.184, 61.224, 88.163, 120.0]
DEFAULT_WIDTHS = [7.5, 7.5, 7.5, 12.245, 17.143, 22.041, 26.939, 7.5]
VOCAB = (("cell", "A"), ("cell", "B"), ("microbe", "m"), ("microbe", "unused"))


def make(xy: np.ndarray, types: list[int], vocab=VOCAB) -> PointPattern:
    """Pattern from coordinates and type indices into ``vocab``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern(np.asarray(xy, dtype=float).reshape(-1, 2), np.asarray(types), vocab)


def brute_force(where: np.ndarray, pattern: PointPattern, basis: RadialBasis, exclude_zero: bool):
    out = np.zeros((len(where), basis.n_basis, pattern.n_types))
    for u, loc in enumerate(where):
        for x, t in zip(pattern.xy, pattern.mark):
            r = float(np.hypot(*(loc - x)))
            if r > basis.r_max or (exclude_zero and r <= 1e-9):
                continue
            out[u, :, t] += basis(r)[0]
    return out


# ----------------------------------------------------------------------
# RadialBasis


def test_default_basis():
    b = RadialBasis.quadratic()
    assert b.n_basis == 8
    assert b.r_max == 120.0
    assert np.allclose(b.centres, DEFAULT_CENTRES, atol=1e-3)
    assert np.allclose(b.widths, DEFAULT_WIDTHS, atol=1e-3)
    assert b.centres.dtype == np.float64 and b.widths.dtype == np.float64
    assert "8 bumps" in repr(b)


def test_from_centres_sorts_and_applies_rule():
    b = RadialBasis.from_centres([50.0, 0.0, 10.0], r_max=100.0)
    np.testing.assert_array_equal(b.centres, [0.0, 10.0, 50.0])
    # gaps: next [10, 40, 50], prev [0 -> next, 10, 40] -> local [10, 10, 40]; floor 100/6
    np.testing.assert_allclose(b.widths, [100 / 6, 100 / 6, 40.0])
    q = RadialBasis.quadratic()
    same = RadialBasis.from_centres(q.centres[::-1], 120.0)
    np.testing.assert_allclose(same.widths, q.widths)


def test_width_scale_and_min_width():
    b = RadialBasis.from_centres([0.0, 10.0, 50.0], 100.0, width_scale=0.5, min_width=1.0)
    np.testing.assert_allclose(b.widths, [5.0, 5.0, 20.0])


@pytest.mark.parametrize(
    ("centres", "widths", "r_max", "match"),
    [
        ([0.0, 1.0], [1.0], 10.0, "same length"),
        ([[0.0]], [[1.0]], 10.0, "1-D"),
        ([], [], 10.0, "non-empty"),
        ([0.0, np.nan], [1.0, 1.0], 10.0, "non-finite"),
        ([0.0, 1.0], [1.0, 0.0], 10.0, "widths must be > 0"),
        ([1.0, 0.0], [1.0, 1.0], 10.0, "sorted"),
        ([0.0, 11.0], [1.0, 1.0], 10.0, r"\[0, r_max\]"),
        ([-1.0, 1.0], [1.0, 1.0], 10.0, r"\[0, r_max\]"),
        ([0.0], [1.0], 0.0, "r_max"),
    ],
)
def test_basis_validation(centres, widths, r_max, match):
    with pytest.raises(ValueError, match=match):
        RadialBasis(np.array(centres), np.array(widths), r_max)


def test_constructor_validation():
    with pytest.raises(ValueError, match="n must be"):
        RadialBasis.quadratic(n=0)
    with pytest.raises(ValueError, match="width_scale"):
        RadialBasis.quadratic(width_scale=0.0)
    with pytest.raises(ValueError, match="min_width"):
        RadialBasis.quadratic(min_width=-1.0)


def test_basis_call():
    b = RadialBasis.quadratic()
    vals = b(b.centres)
    assert vals.shape == (8, 8) and vals.dtype == np.float64
    np.testing.assert_allclose(np.diag(vals), 1.0)
    np.testing.assert_array_equal(b([120.0 + 1e-9, 500.0]), 0.0)
    assert b(120.0)[0, -1] == 1.0  # kept at r == r_max
    assert b(3.0).shape == (1, 8)
    assert b(np.zeros((2, 3))).shape == (6, 8)


def test_basis_read_only():
    b = RadialBasis.quadratic()
    for arr in (b.centres, b.widths):
        with pytest.raises(ValueError):
            arr[0] = 1.0
    src = np.array([0.0, 5.0])
    b2 = RadialBasis(src, np.array([1.0, 1.0]), 10.0)
    src[0] = 3.0
    assert b2.centres[0] == 0.0


# ----------------------------------------------------------------------
# neighbour_sums


def test_matches_brute_force():
    rng = np.random.default_rng(0)
    pattern = make(rng.uniform(0, 100, (60, 2)), rng.integers(0, 3, 60))
    where = rng.uniform(0, 100, (40, 2))
    basis = RadialBasis.quadratic(r_max=30.0)
    nb = neighbour_sums(where, pattern, basis)
    assert isinstance(nb, NeighbourSums)
    assert nb.values.dtype == np.float32
    assert nb.dense().shape == (40, 8, 4)
    np.testing.assert_allclose(nb.dense(), brute_force(where, pattern, basis, False), atol=1e-5)


def test_matches_brute_force_at_data_points_with_duplicates():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 100, (50, 2))
    xy = np.concatenate([xy, xy[:10]])  # 10 locations carry two points
    pattern = make(xy, rng.integers(0, 3, 60))
    basis = RadialBasis.quadratic(r_max=30.0)
    for exclude in (False, True):
        nb = neighbour_sums(pattern.xy, pattern, basis, exclude_zero=exclude)
        np.testing.assert_allclose(
            nb.dense(), brute_force(pattern.xy, pattern, basis, exclude), atol=1e-5
        )


def test_exclude_zero_location_on_point():
    pattern = make([[0.0, 0.0], [10.0, 0.0]], [0, 2])
    basis = RadialBasis.quadratic(r_max=30.0)
    nb = neighbour_sums([[0.0, 0.0]], pattern, basis, exclude_zero=True).dense()
    assert nb[0, :, 0].sum() == 0  # the point at the location is excluded
    np.testing.assert_allclose(nb[0, :, 2], basis(10.0)[0], rtol=1e-6)


def test_coincident_points_of_different_types():
    pattern = make([[5.0, 5.0], [5.0, 5.0]], [0, 2])
    basis = RadialBasis.quadratic(r_max=30.0)
    excl = neighbour_sums(pattern.xy, pattern, basis, exclude_zero=True)
    assert excl.n_active == 0  # each excludes the other, too
    np.testing.assert_array_equal(excl.dense(), 0.0)
    incl = neighbour_sums(pattern.xy, pattern, basis).dense()
    # self pair plus the other point, both at r = 0 where B_0(0) = 1
    assert incl[0, 0, 0] == 1.0 and incl[0, 0, 2] == 1.0
    assert incl[1, 0, 0] == 1.0 and incl[1, 0, 2] == 1.0


def test_zero_distance_pairs_are_found():
    # many exact duplicates, also across leaves of the trees
    rng = np.random.default_rng(2)
    xy = np.round(rng.uniform(0, 50, (500, 2)))
    pattern = make(np.concatenate([xy, xy]), np.zeros(1000, dtype=int))
    basis = RadialBasis.from_centres([0.0], r_max=1e-6)  # only r == 0 counts
    nb = neighbour_sums(xy, pattern, basis)
    counts = (xy[:, None, :] == pattern.xy[None, :, :]).all(axis=2).sum(axis=1)
    np.testing.assert_array_equal(nb.dense()[:, 0, 0], counts)


def test_empty_types_and_inactive_locations():
    pattern = make([[0.0, 0.0], [1.0, 0.0]], [0, 1])
    basis = RadialBasis.quadratic(r_max=10.0)
    where = np.array([[0.5, 0.0], [100.0, 100.0], [2.0, 0.0]])
    nb = neighbour_sums(where, pattern, basis)
    np.testing.assert_array_equal(nb.active, [0, 2])
    assert nb.n_locations == 3 and nb.n_types == 4
    dense = nb.dense()
    np.testing.assert_array_equal(dense[1], 0.0)
    np.testing.assert_array_equal(dense[:, :, 2:], 0.0)  # types without points
    assert "2 of 3 locations active" in repr(nb)


def test_no_pairs():
    pattern = make(np.zeros((0, 2)), [])
    nb = neighbour_sums([[0.0, 0.0]], pattern, RadialBasis.quadratic())
    assert nb.n_active == 0 and nb.values.shape == (0, 8, 4)
    nb = neighbour_sums(np.zeros((0, 2)), make([[0.0, 0.0]], [0]), RadialBasis.quadratic())
    assert nb.n_locations == 0 and nb.dense().shape == (0, 8, 4)


def test_neighbour_sums_read_only():
    pattern = make([[0.0, 0.0], [1.0, 0.0]], [0, 1])
    nb = neighbour_sums(pattern.xy, pattern, RadialBasis.quadratic())
    for arr in (nb.active, nb.values):
        with pytest.raises(ValueError):
            arr[0] = 0
    before = nb.values.copy()
    nb.dense()[:] = -1.0  # dense() is a fresh, writable copy
    np.testing.assert_array_equal(nb.values, before)


def test_neighbour_sums_validation():
    pattern = make([[0.0, 0.0]], [0])
    basis = RadialBasis.quadratic()
    with pytest.raises(ValueError, match=r"\(m, 2\)"):
        neighbour_sums(np.zeros((3, 3)), pattern, basis)
    with pytest.raises(ValueError, match="non-finite"):
        neighbour_sums([[np.nan, 0.0]], pattern, basis)
    with pytest.raises(ValueError, match="zero_tol"):
        neighbour_sums([[0.0, 0.0]], pattern, basis, zero_tol=-1.0)
    with pytest.raises(ValueError, match="values must have shape"):
        NeighbourSums(np.array([0]), np.zeros((1, 8, 2)), 1, 4, basis)
    with pytest.raises(ValueError, match="strictly increasing"):
        NeighbourSums(np.array([1, 0]), np.zeros((2, 8, 4)), 2, 4, basis)


def test_top_level_import():
    assert smalti.model.RadialBasis is RadialBasis
