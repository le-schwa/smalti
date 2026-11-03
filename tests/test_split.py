from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from smalti._xy import xy_codes
from smalti.data.pattern import PointPattern
from smalti.pp.split import Split, thin


def make_pattern(n: int = 1000, seed: int = 0, **kwargs) -> PointPattern:
    """Random pattern with two blocks and a few marks, on a 1 mm square."""
    rng = np.random.default_rng(seed)
    blocks = rng.choice(["host", "microbe"], size=n)
    marks = rng.choice(["a", "b", "c"], size=n)
    return PointPattern.from_arrays(
        rng.uniform(0, 1000, size=(n, 2)),
        marks,
        blocks,
        point_id=np.array([f"p{i}" for i in range(n)]),
        **kwargs,
    )


@pytest.fixture
def pattern() -> PointPattern:
    return make_pattern()


def test_seed_reproducible(pattern):
    a, b, c = thin(pattern, seed=1), thin(pattern, seed=1), thin(pattern, seed=2)
    np.testing.assert_array_equal(a.assignment, b.assignment)
    assert not np.array_equal(a.assignment, c.assignment)


def test_parts_partition_source(pattern):
    split = thin(pattern)
    ids = np.concatenate([split[nm].point_id for nm in split.names])
    assert len(ids) == pattern.n
    assert set(ids) == set(pattern.point_id)


def test_parts_keep_vocab():
    # One type has a single point, so it is absent from at least two parts.
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]])
    vocab = (("host", "a"), ("host", "single"), ("microbe", "unused"))
    pp = PointPattern.from_arrays(xy, ["a", "a", "a", "single"], ["host"] * 4, vocab=vocab)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        split = thin(pp, seed=3)
    for nm in split.names:
        assert split[nm].vocab == vocab
    assert (split.counts().loc[("host", "single")] == 0).sum() == 2


def test_realised_fractions():
    split = thin(make_pattern(100_000), seed=0)
    for nm, p in split.fracs.items():
        assert abs(split[nm].n / split.source.n - p) < 0.01


def test_offsets(pattern):
    split = thin(pattern)
    assert split.offset("fit") == 0.0
    assert split.offset("test") == pytest.approx(np.log(0.6))
    assert split.offset("val") == pytest.approx(np.log(0.4))
    assert split.offset("full") == pytest.approx(np.log(2.0))
    assert split.offset("test", ref="val") == pytest.approx(np.log(1.5))
    with pytest.raises(KeyError):
        split.offset("nope")
    with pytest.raises(KeyError):
        split.offset("test", ref="full")


def test_custom_fracs(pattern):
    split = thin(pattern, {"fit": 0.8, "test": 0.2})
    assert split.names == ("fit", "test")
    with pytest.raises(KeyError, match="fit"):
        _ = split.val
    assert split.offset("test") == pytest.approx(np.log(0.25))
    assert split.test.n + split.fit.n == pattern.n


@pytest.mark.parametrize(
    "fracs",
    [
        {"train": 0.5, "test": 0.5},
        {"fit": 0.5, "full": 0.5},
        {"fit": 1.0, "val": 0.0},
        {"fit": 1.2, "val": -0.2},
        {"fit": 0.5, "val": 0.4},
        {"fit": np.nan, "val": 0.5},
        {"fit": np.inf, "val": 0.5},
    ],
    ids=["no-fit", "full", "zero", "negative", "sum", "nan", "inf"],
)
def test_invalid_fracs(pattern, fracs):
    with pytest.raises(ValueError):
        thin(pattern, fracs)


def test_split_validation(pattern):
    fracs = {"fit": 0.5, "test": 0.5}
    with pytest.raises(ValueError, match="names"):
        Split(pattern, np.zeros(pattern.n, dtype=int), ("test", "fit"), fracs, 0)
    with pytest.raises(ValueError, match="assignment"):
        Split(pattern, np.full(pattern.n, 2), ("fit", "test"), fracs, 0)
    with pytest.raises(ValueError, match="assignment"):
        Split(pattern, np.zeros(3, dtype=int), ("fit", "test"), fracs, 0)
    with pytest.raises(ValueError, match="groups"):
        Split(pattern, np.zeros(pattern.n, dtype=int), ("fit", "test"), fracs, 0, np.zeros(3))


def test_groups(pattern):
    labels = np.array([f"cell{i // 10}" for i in range(pattern.n)])
    split = thin(pattern, groups=labels, seed=5)
    for g in np.unique(labels):
        assert len(set(split.assignment[labels == g])) == 1
    assert len(np.unique(split.groups)) == pattern.n // 10
    assert "groups=100" in repr(split)
    with pytest.raises(ValueError, match="missing"):
        thin(pattern, groups=np.where(labels == "cell0", None, labels))
    with pytest.raises(ValueError, match="shape"):
        thin(pattern, groups=labels[:-1])


def test_duplicate_coordinates_warning():
    xy = np.repeat(np.column_stack([np.arange(50) * 10.0, np.zeros(50)]), 2, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = PointPattern.from_arrays(xy, ["a"] * 100)
    with pytest.warns(UserWarning, match="100 points share identical coordinates"):
        thin(pp)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        thin(pp, groups=np.arange(100) // 2)
    assert not [w for w in caught if "identical" in str(w.message)]


def test_rare_type_warning():
    pp = make_pattern(vocab=None) + PointPattern.from_arrays(
        np.array([[2000.0, 0.0], [2010.0, 0.0]]),
        ["rare", "rare"],
        ["microbe", "microbe"],
        point_id=np.array(["r0", "r1"]),
    )
    with pytest.warns(UserWarning, match="microbe:rare"):
        thin(pp)


def test_no_warnings_on_clean_pattern(pattern):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        thin(pattern)


def test_read_only(pattern):
    split = thin(pattern, groups=np.arange(pattern.n) // 4)
    with pytest.raises(ValueError):
        split.assignment[0] = 1
    with pytest.raises(ValueError):
        split.groups[0] = 1
    with pytest.raises(TypeError):
        split.fracs["fit"] = 0.1
    assert split.assignment.dtype == np.int8


def test_counts(pattern):
    split = thin(pattern)
    c = split.counts()
    assert list(c.columns) == list(split.names)
    assert list(c.index) == list(pattern.vocab)
    np.testing.assert_array_equal(c.sum(axis=1), pattern.counts())
    np.testing.assert_array_equal(c["val"], split.val.counts())


def test_repr(pattern):
    split = thin(pattern, seed=1)
    lines = repr(split).splitlines()
    assert lines[0] == f"Split(seed=1, n={pattern.n})"
    assert lines[1].startswith("  fit   0.50   ")
    assert lines[1].endswith(f"{split.fit.n} points")
    assert len(lines) == 4


def test_import():
    from smalti import pp

    assert pp.thin is thin
    assert pp.Split is Split


# ----------------------------------------------------------------------
# Grouping by location


def test_xy_codes():
    xy = np.array([[0.0, 0.0], [5.0, 1.0], [0.0, 0.0], [5.0, 1.0], [0.0, 1.0]])
    np.testing.assert_array_equal(xy_codes(xy), [0, 1, 0, 1, 2])
    close = np.array([[10.0, 10.0], [10.0002, 10.0001], [10.002, 10.0]])
    codes = xy_codes(close, resolution=1e-3)
    assert codes[0] == codes[1] != codes[2]
    assert xy_codes(np.zeros((0, 2))).shape == (0,)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="non-finite"):
            xy_codes(np.array([[0.0, 0.0], [bad, 1.0]]))
    with pytest.raises(ValueError, match="resolution"):
        xy_codes(xy, resolution=0.0)


def test_xy_codes_overflow_fallback():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 10_000, size=(500, 2))
    xy = np.concatenate([xy, xy[:100]])  # 100 exact duplicates
    expected, _ = pd.factorize(pd.MultiIndex.from_arrays([xy[:, 0], xy[:, 1]]))
    # (1e4 / 1e-9)^2 = 1e26 grid cells do not fit in an int64 key.
    np.testing.assert_array_equal(xy_codes(xy, resolution=1e-9), expected)
    np.testing.assert_array_equal(xy_codes(xy), expected)


def test_groups_xy():
    xy = np.repeat(np.column_stack([np.arange(50) * 10.0, np.zeros(50)]), 3, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = PointPattern.from_arrays(xy, ["a", "b", "c"] * 50)
    split = thin(pp, seed=4, groups="xy")
    explicit = thin(pp, seed=4, groups=xy_codes(pp.xy))
    np.testing.assert_array_equal(split.assignment, explicit.assignment)
    np.testing.assert_array_equal(split.groups, np.arange(150) // 3)
    for g in range(50):
        assert len(set(split.assignment[split.groups == g])) == 1
    assert "groups=50" in repr(split)
    with pytest.raises(ValueError, match="'xy'"):
        thin(pp, groups="cell")


def test_groups_xy_single_location():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = PointPattern.from_arrays(np.full((20, 2), 7.0), ["a", "b"] * 10)
        split = thin(pp, seed=0, groups="xy")
    assert [split[nm].n for nm in split.names].count(20) == 1
    assert "groups=1" in repr(split)
