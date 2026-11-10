from __future__ import annotations

import warnings

import numpy as np
import pytest

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.pp import check_alignment, support_mask

# 4x4 raster at 10 µm, origin 0; rows follow y. Pixel [i, j] has centre (10j + 5, 10i + 5).
LABELS = np.array(
    [
        [-1, 0, 0, 0],
        [0, 1, 1, 0],
        [0, 1, 2, 0],
        [0, 2, 2, 0],
    ]
)
NAMES = {1: "tissue", 2: "lumen"}
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}


def centre(i: int, j: int) -> list[float]:
    return [10.0 * j + 5, 10.0 * i + 5]


@pytest.fixture
def domain() -> Domain:
    return Domain.from_labels(LABELS, px_um=10.0, names=NAMES, name="s1")


def make(points: list[tuple[list[float], str, str]], name: str = "s1") -> PointPattern:
    """Pattern from (xy, block, mark) triples; always has both blocks in the vocab."""
    xy = np.array([p[0] for p in points], dtype=float).reshape(-1, 2)
    vocab = (("cell", "T"), ("microbe", "a"), ("microbe", "b"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern.from_arrays(
            xy,
            [p[2] for p in points],
            [p[1] for p in points],
            point_id=np.array([f"p{i}" for i in range(len(points))]),
            name=name,
            vocab=vocab,
        )


@pytest.fixture
def pattern() -> PointPattern:
    """Cells: 3 on tissue, 1 on lumen. Microbes: 2 on lumen, 1 on tissue, 1 on empty."""
    return make(
        [
            (centre(1, 1), "cell", "T"),
            (centre(1, 2), "cell", "T"),
            (centre(2, 1), "cell", "T"),
            (centre(2, 2), "cell", "T"),
            (centre(3, 1), "microbe", "a"),
            (centre(3, 2), "microbe", "b"),
            (centre(1, 1), "microbe", "a"),
            (centre(0, 2), "microbe", "b"),
        ]
    )


def no_warnings(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn(*args, **kwargs)


# -- support_mask -------------------------------------------------------------


def test_support_mask_per_block(pattern, domain):
    mask = support_mask(pattern, domain, SUPPORT)
    np.testing.assert_array_equal(mask, [True, True, True, False, True, True, True, False])
    assert mask.shape == (pattern.n,)
    assert mask.dtype == bool
    with pytest.raises(ValueError):
        mask[0] = False


def test_support_mask_default_is_any_compartment(pattern, domain):
    expected = [True, True, True, True, True, True, True, False]
    np.testing.assert_array_equal(support_mask(pattern, domain), expected)
    np.testing.assert_array_equal(
        support_mask(pattern, domain, {"cell": "tissue"})[4:], expected[4:]
    )


def test_support_mask_string_and_list_forms(pattern, domain):
    a = support_mask(pattern, domain, {"cell": "tissue"})
    b = support_mask(pattern, domain, {"cell": ["tissue"]})
    c = support_mask(pattern, domain, {"cell": ("tissue",)})
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)


@pytest.mark.parametrize(
    ("support", "match"),
    [
        ({"host": "tissue"}, r"unknown blocks \['host'\]; blocks are \['cell', 'microbe'\]"),
        ({"cell": "mucus"}, r"unknown compartments \['mucus'\].*\['tissue', 'lumen'\]"),
        ({"cell": ["tissue", "mucus"]}, "unknown compartments"),
    ],
)
def test_unknown_names(pattern, domain, support, match):
    with pytest.raises(ValueError, match=match):
        support_mask(pattern, domain, support)
    with pytest.raises(ValueError, match=match):
        check_alignment(pattern, domain, support)


def test_subset_keeps_points_in_support_and_vocab(pattern, domain):
    mask = support_mask(pattern, domain, SUPPORT)
    inside = pattern.subset(mask)
    assert inside.vocab == pattern.vocab
    assert list(inside.point_id) == list(pattern.point_id[mask])
    assert support_mask(inside, domain, SUPPORT).all()


# -- check_alignment ----------------------------------------------------------


def test_shares(pattern, domain):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = check_alignment(pattern, domain, SUPPORT)
    assert list(report.index) == ["cell", "microbe"]
    assert list(report.columns) == [
        "n",
        "unobserved",
        "empty",
        "tissue",
        "lumen",
        "in_support",
        "outside_support",
    ]
    assert list(report["n"]) == [4, 4]
    np.testing.assert_allclose(
        report.loc["cell", ["unobserved", "empty", "tissue", "lumen"]], [0, 0, 0.75, 0.25]
    )
    np.testing.assert_allclose(
        report.loc["microbe", ["unobserved", "empty", "tissue", "lumen"]], [0, 0.25, 0.25, 0.5]
    )
    np.testing.assert_allclose(report[["unobserved", "empty", "tissue", "lumen"]].sum(axis=1), 1.0)
    np.testing.assert_allclose(report["in_support"], [0.75, 0.75])
    np.testing.assert_allclose(report["in_support"] + report["outside_support"], 1.0)


def test_shares_agree_with_support_mask(pattern, domain):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = check_alignment(pattern, domain, SUPPORT)
    mask = support_mask(pattern, domain, SUPPORT)
    for b, block in enumerate(pattern.blocks):
        assert report.loc[block, "in_support"] == pytest.approx(
            mask[pattern.point_block == b].mean()
        )


def test_empty_block_gives_nan(domain):
    pp = make([(centre(1, 1), "cell", "T")])
    report = no_warnings(check_alignment, pp, domain, SUPPORT)
    assert report.loc["microbe", "n"] == 0
    assert report.loc["microbe"].drop("n").isna().all()
    assert report.loc["cell", "in_support"] == 1.0


def test_does_not_modify_pattern(pattern, domain):
    xy = pattern.xy.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_alignment(pattern, domain, SUPPORT)
    np.testing.assert_array_equal(pattern.xy, xy)


def test_no_warning_when_aligned(domain):
    pp = make(
        [
            (centre(1, 1), "cell", "T"),
            (centre(1, 2), "cell", "T"),
            (centre(2, 2), "microbe", "a"),
            (centre(1, 1), "microbe", "b"),
        ]
    )
    report = no_warnings(check_alignment, pp, domain, SUPPORT)
    assert (report["in_support"] == 1.0).all()


@pytest.mark.parametrize(
    "xy",
    [centre(0, 0), [55.0, 15.0], [15.0, -0.5]],
    ids=["unobserved pixel", "right of raster", "below raster"],
)
def test_warning_unobserved(domain, xy):
    pp = make([(centre(1, 1), "cell", "T"), (xy, "microbe", "a"), (centre(2, 2), "microbe", "b")])
    with pytest.warns(UserWarning, match="lie outside the observed area") as rec:
        report = check_alignment(pp, domain, SUPPORT, max_outside_share=1.0)
    assert len(rec) == 1
    msg = str(rec[0].message)
    assert "50.00% of microbe points (1)" in msg
    assert "cell" not in msg
    assert "cropped too tightly" in msg
    assert report.loc["microbe", "unobserved"] == 0.5


def test_warning_unobserved_lists_all_blocks_once(domain):
    pp = make(
        [(centre(0, 0), "cell", "T"), (centre(1, 1), "cell", "T"), ([99.0, 99.0], "microbe", "a")]
    )
    with pytest.warns(UserWarning) as rec:
        check_alignment(pp, domain, SUPPORT)
    unobserved = [w for w in rec if "observed area" in str(w.message)]
    assert len(unobserved) == 1
    msg = str(unobserved[0].message)
    assert "50.00% of cell points (1)" in msg
    assert "100.00% of microbe points (1)" in msg


def test_warning_outside_support_threshold(pattern, domain):
    # cells: 25 % on lumen; microbes: 25 % on empty
    with pytest.warns(UserWarning, match="outside their support") as rec:
        check_alignment(pattern, domain, SUPPORT, max_outside_share=0.2)
    assert len(rec) == 1
    msg = str(rec[0].message)
    assert "25.0% of cell points lie outside their support tissue: lumen 25.0 %." in msg
    assert "25.0% of microbe points lie outside their support tissue, lumen: empty 25.0 %." in msg
    no_warnings(check_alignment, pattern, domain, SUPPORT, max_outside_share=0.25)


def test_unobserved_not_counted_twice(domain):
    # microbes: 1 on -1, 1 on empty, 2 in lumen -> outside on observed pixels = 25 %
    pp = make(
        [
            (centre(1, 1), "cell", "T"),
            (centre(0, 0), "microbe", "a"),
            (centre(0, 2), "microbe", "a"),
            (centre(3, 1), "microbe", "b"),
            (centre(3, 2), "microbe", "b"),
        ]
    )
    with pytest.warns(UserWarning) as rec:
        report = check_alignment(pp, domain, SUPPORT, max_outside_share=0.3)
    assert [("observed area" in str(w.message)) for w in rec] == [True]
    assert report.loc["microbe", "outside_support"] == 0.5
    with pytest.warns(UserWarning) as rec:
        check_alignment(pp, domain, SUPPORT, max_outside_share=0.2)
    support_msgs = [str(w.message) for w in rec if "outside their support" in str(w.message)]
    assert support_msgs == [
        "25.0% of microbe points lie outside their support tissue, lumen: empty 25.0 %."
    ]


def test_invalid_max_outside_share(pattern, domain):
    with pytest.raises(ValueError, match="max_outside_share"):
        check_alignment(pattern, domain, SUPPORT, max_outside_share=1.5)


def test_warnings_point_at_caller(pattern, domain):
    pp = make([(centre(0, 0), "cell", "T"), (centre(3, 1), "cell", "T")])
    with pytest.warns(UserWarning) as rec:
        check_alignment(pp, domain, SUPPORT, max_outside_share=0.0)
    assert len(rec) == 2
    assert all(w.filename == __file__ for w in rec)


def many(n_inside: int, n_unobserved: int) -> PointPattern:
    """Microbes on the lumen pixel [2, 2], plus some on the unobserved pixel [0, 0]."""
    return make(
        [(centre(2, 2), "microbe", "a")] * n_inside
        + [(centre(0, 0), "microbe", "b")] * n_unobserved
    )


def test_few_unobserved_points_do_not_warn(domain):
    report = no_warnings(check_alignment, many(9_999, 1), domain, SUPPORT)
    assert report.loc["microbe", "unobserved"] == pytest.approx(1e-4)


def test_conspicuous_unobserved_share_warns(domain):
    with pytest.warns(
        UserWarning, match=r"2\.00% of microbe points \(200\) lie outside the observed"
    ):
        check_alignment(many(9_800, 200), domain, SUPPORT)


def test_unobserved_threshold_is_configurable(domain):
    pp = many(9_999, 1)
    with pytest.warns(UserWarning, match=r"0\.01% of microbe points \(1\)"):
        check_alignment(pp, domain, SUPPORT, max_unobserved_share=0.0)
    no_warnings(check_alignment, many(9_800, 200), domain, SUPPORT, max_unobserved_share=0.02)


def test_tiny_unobserved_share_is_never_printed_as_zero(domain):
    with pytest.warns(UserWarning, match=r"<0\.01% of microbe points \(1\)"):
        check_alignment(many(99_999, 1), domain, SUPPORT, max_unobserved_share=0.0)


@pytest.mark.parametrize("value", [-0.1, 1.5])
def test_invalid_max_unobserved_share(pattern, domain, value):
    with pytest.raises(ValueError, match="max_unobserved_share"):
        check_alignment(pattern, domain, SUPPORT, max_unobserved_share=value)


@pytest.mark.parametrize("empty", [[], ()])
def test_empty_support_raises(pattern, domain, empty):
    with pytest.raises(ValueError, match="block 'cell' has an empty support"):
        support_mask(pattern, domain, {"cell": empty})
    with pytest.raises(ValueError, match="block 'cell' has an empty support"):
        check_alignment(pattern, domain, {"cell": empty})
