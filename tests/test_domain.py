from __future__ import annotations

import numpy as np
import pytest

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern

# Row 0 covers y in [0, 10), row 1 covers y in [10, 20); columns step x by 10.
LABELS = np.array([[-1, 0, 1], [1, 2, 2]])
NAMES = {1: "tissue", 2: "lumen"}

# Points with their expected label on the raster above (origin 0).
POINTS = np.array(
    [
        [5.0, 5.0],  # pixel [0, 0]
        [10.0, 0.0],  # on the edge between [0, 0] and [0, 1] -> [0, 1]
        [20.0, 10.0],  # corner shared by four pixels -> [1, 2]
        [0.0, 10.0],  # on the edge between [0, 0] and [1, 0] -> [1, 0]
        [29.999, 19.999],  # last pixel
        [30.0, 5.0],  # right edge of the raster: outside
        [-0.001, 5.0],  # left of the raster
        [5.0, 20.0],  # top edge of the raster: outside
    ]
)
EXPECTED = np.array([-1, 0, 2, 1, 2, -1, -1, -1])


@pytest.fixture
def domain() -> Domain:
    return Domain.from_labels(LABELS, px_um=10.0, names=NAMES, name="s1")


# 1
def test_from_labels_properties(domain):
    assert domain.shape == (2, 3)
    assert domain.extent == (0.0, 0.0, 30.0, 20.0)
    assert domain.compartments == ("tissue", "lumen")
    assert domain.pixel_area == 100.0
    assert domain.has_unobserved
    assert not Domain.from_labels(np.zeros((2, 2), dtype=int), 1.0).has_unobserved


def test_repr(domain):
    assert repr(domain) == "Domain('s1': 3x2 px at 10 µm, compartments: tissue, lumen)"


# 2
def test_to_pixels_and_label_at(domain):
    row, col, inside = domain.to_pixels(POINTS)
    np.testing.assert_array_equal(inside, [True] * 5 + [False] * 3)
    np.testing.assert_array_equal(row[inside], [0, 0, 1, 1, 1])
    np.testing.assert_array_equal(col[inside], [0, 1, 2, 0, 2])
    np.testing.assert_array_equal(domain.label_at(POINTS), EXPECTED)


def test_non_finite_points_are_outside(domain):
    xy = np.array([[np.nan, 5.0], [np.inf, 5.0], [5.0, -np.inf]])
    _, _, inside = domain.to_pixels(xy)
    assert not inside.any()
    np.testing.assert_array_equal(domain.label_at(xy), [-1, -1, -1])


# 3
@pytest.mark.parametrize("origin", [(1000.5, -250.25), (-3.0, 7.0)])
def test_origin_shift(origin):
    d = Domain.from_labels(LABELS, px_um=10.0, origin=origin, names=NAMES)
    np.testing.assert_array_equal(d.label_at(POINTS + np.array(origin)), EXPECTED)
    x0, y0 = origin
    assert d.extent == (x0, y0, x0 + 30.0, y0 + 20.0)


# 4
def test_mask(domain):
    np.testing.assert_array_equal(domain.mask("lumen"), LABELS == 2)
    np.testing.assert_array_equal(domain.mask(["tissue", "lumen"]), LABELS >= 1)
    np.testing.assert_array_equal(domain.mask(), LABELS >= 1)
    with pytest.raises(KeyError, match="tissue"):
        domain.mask("stroma")


# 5
def test_area(domain):
    assert domain.area() == 4 * domain.pixel_area
    assert domain.area("tissue") == 2 * domain.pixel_area
    assert domain.area(["tissue", "lumen"]) == domain.area()


def test_named_label_without_pixels_has_zero_area():
    d = Domain(LABELS, 10.0, names={**NAMES, 7: "absent"})
    assert d.area("absent") == 0.0


# 6
@pytest.mark.parametrize("origin", [(0.0, 0.0), (1000.5, -250.25)])
def test_pixel_centres_round_trip(origin):
    d = Domain.from_labels(LABELS, px_um=10.0, origin=origin, names=NAMES)
    for mask in (d.mask(), d.mask("lumen"), d.labels == -1):
        centres = d.pixel_centres(mask)
        assert centres.shape == (mask.sum(), 2)
        np.testing.assert_array_equal(d.label_at(centres), d.labels[mask])
    np.testing.assert_array_equal(
        d.pixel_centres(d.mask("lumen")), np.array([[15.0, 15.0], [25.0, 15.0]]) + origin
    )
    with pytest.raises(ValueError):
        d.pixel_centres(np.ones((3, 2), dtype=bool))


# 7
def test_boolean_raster():
    d = Domain.from_labels(np.array([[True, False], [True, True]]), px_um=2.0)
    assert dict(d.names) == {1: "window"}
    np.testing.assert_array_equal(d.labels, [[1, 0], [1, 1]])
    assert d.area() == 12.0


# 8
@pytest.mark.parametrize(
    "kwargs",
    [
        {"labels": np.zeros((2, 2, 2), dtype=int), "px_um": 1.0},
        {"labels": np.array([[0, -2]]), "px_um": 1.0},
        {"labels": np.array([[0, 1]]), "px_um": 1.0, "names": {}},
        {"labels": np.array([[1, 2]]), "px_um": 1.0, "names": {1: "a", 2: "a"}},
        {"labels": np.array([[0, 1]]), "px_um": 0.0, "names": {1: "a"}},
        {"labels": np.array([[0, 1]]), "px_um": -1.0, "names": {1: "a"}},
        {"labels": np.array([[0, 1]]), "px_um": 1.0, "names": {1: "a"}, "origin": (np.nan, 0)},
        {"labels": np.array([[0.0, 1.0]]), "px_um": 1.0, "names": {1: "a"}},
        {"labels": np.array([[0, 1]]), "px_um": 1.0, "names": {1: ""}},
        {"labels": np.array([[0, 1]]), "px_um": 1.0, "names": {1: "a", 0: "b"}},
    ],
    ids=[
        "3d",
        "label-2",
        "unnamed",
        "duplicate-names",
        "zero-px",
        "negative-px",
        "nan-origin",
        "float-labels",
        "empty-name",
        "key-0",
    ],
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        Domain(**kwargs)


def test_from_labels_requires_names_for_int_labels():
    with pytest.raises(ValueError, match=r"\[1, 2\]"):
        Domain.from_labels(np.array([[0, 1, 2]]), px_um=1.0)


# 9
def test_rectangle():
    r = Domain.rectangle(100, 50, 10)
    assert r.shape == (5, 10)
    assert r.area() == 5000.0
    assert dict(r.names) == {1: "window"}
    assert Domain.rectangle(105, 50, 10).shape == (5, 11)
    # Float round-off in width / px_um must not add a pixel.
    assert Domain.rectangle(0.3, 0.7, 0.1).shape == (7, 3)
    with pytest.raises(ValueError):
        Domain.rectangle(0, 50, 10)


# 10
def test_read_only_and_copied():
    labels = LABELS.copy()
    d = Domain(labels, 10.0, names=NAMES)
    with pytest.raises(ValueError):
        d.labels[0, 0] = 1
    labels[0, 0] = 2
    assert d.labels[0, 0] == -1
    with pytest.raises(TypeError):
        d.names[3] = "x"


# 11
def test_with_point_pattern(domain):
    xy = np.array([[5.0, 5.0], [15.0, 5.0], [25.0, 5.0], [5.0, 15.0], [25.0, 15.0], [40.0, 0.0]])
    pattern = PointPattern(xy, np.zeros(len(xy), dtype=int), (("points", "a"),))
    np.testing.assert_array_equal(domain.label_at(pattern.xy), [-1, 0, 1, 1, 2, -1])


# 12
def test_top_level_import():
    import smalti

    assert smalti.Domain is Domain


# 13
def test_compact_label_dtype():
    d = Domain(LABELS, 10.0, names=NAMES)
    assert d.labels.dtype == np.int8
    np.testing.assert_array_equal(d.labels, LABELS)
    big = Domain(np.array([[-1, 0], [1, 200]]), 10.0, names={1: "a", 200: "b"})
    assert big.labels.dtype == np.int16
    assert big.labels[1, 1] == 200
    assert not big.labels.flags.writeable
    assert Domain.from_labels(np.array([[True, False]]), 1.0).labels.dtype == np.int8
