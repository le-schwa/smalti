from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from smalti.data.pattern import PointPattern


def make(xy, marks, blocks=None, **kwargs) -> PointPattern:
    """Construct without the data-quality warnings of the public constructors."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern.from_arrays(np.asarray(xy, dtype=float), marks, blocks, **kwargs)


def grid(n: int, spacing: float = 10.0) -> np.ndarray:
    """n points on a line with the given spacing (micrometre scale by default)."""
    return np.column_stack([np.arange(n) * spacing, np.zeros(n)])


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [0.0, 10.0, 20.0, 30.0, 40.0],
            "y": [0.0, 5.0, 10.0, 15.0, 20.0],
            "cell": ["T", "B", "T", "a", "z"],
            "kind": ["cells", "cells", "cells", "genes", "genes"],
            "w": [1.0, 2.0, 3.0, 4.0, 5.0],
            "id": ["p0", "p1", "p2", "p3", "p4"],
        }
    )


# 1
def test_dataframe_round_trip(df):
    pp = PointPattern.from_dataframe(
        df, "x", "y", "cell", block="kind", weight="w", point_id="id", name="s1"
    )
    out = pp.to_dataframe()
    expected = df.rename(columns={"cell": "mark", "kind": "block", "w": "weight", "id": "point_id"})
    pd.testing.assert_frame_equal(
        out, expected[["x", "y", "block", "mark", "weight", "point_id"]], check_dtype=False
    )


def test_default_block(df):
    pp = PointPattern.from_dataframe(df, "x", "y", "cell")
    assert pp.blocks == ("points",)
    assert list(pp.to_dataframe().columns) == ["x", "y", "block", "mark"]


# 2
def test_default_vocab_order():
    pp = make(grid(5), ["z", "b", "y", "a", "c"], ["g2", "g1", "g2", "g1", "g2"])
    assert pp.vocab == (("g2", "c"), ("g2", "y"), ("g2", "z"), ("g1", "a"), ("g1", "b"))
    assert pp.blocks == ("g2", "g1")
    np.testing.assert_array_equal(pp.type_block, [0, 0, 0, 1, 1])
    np.testing.assert_array_equal(pp.point_block, [0, 1, 0, 1, 0])


def test_same_mark_in_two_blocks():
    pp = make(grid(2), ["x", "x"], ["A", "B"])
    assert pp.vocab == (("A", "x"), ("B", "x"))
    np.testing.assert_array_equal(pp.mark, [0, 1])


# 3
def test_explicit_vocab():
    vocab = (("p", "b"), ("p", "a"), ("p", "unused"))
    pp = make(grid(3), ["a", "b", "a"], ["p", "p", "p"], vocab=vocab)
    assert pp.vocab == vocab
    np.testing.assert_array_equal(pp.mark, [1, 0, 1])
    with pytest.raises(ValueError, match="not in vocab"):
        make(grid(3), ["a", "b", "c"], ["p", "p", "p"], vocab=vocab)


# 4
def test_subset_keeps_vocab():
    pp = make(grid(4), ["a", "b", "c", "a"])
    sub = pp.subset(np.array([True, False, False, True]))
    assert sub.vocab == pp.vocab
    np.testing.assert_array_equal(sub.mark, [0, 0])
    sub = pp.subset([2, 1])
    assert sub.vocab == pp.vocab
    np.testing.assert_array_equal(sub.mark, [2, 1])
    np.testing.assert_array_equal(sub.xy, pp.xy[[2, 1]])


# 5
def test_block():
    pp = make(grid(4), ["a", "b", "c", "d"], ["X", "Y", "X", "Y"])
    x = pp.block("X")
    assert x.vocab == pp.vocab
    assert set(x.point_block) == {0}
    np.testing.assert_array_equal(x.xy, pp.xy[[0, 2]])
    with pytest.raises(KeyError):
        pp.block("Z")


# 6
def test_add_disjoint_blocks():
    a = make(grid(2), ["b", "a"], ["A", "A"], name="a")
    b = make(grid(2), ["d", "c"], ["B", "B"], name="b")
    ab = a + b
    assert ab.vocab == (("A", "a"), ("A", "b"), ("B", "c"), ("B", "d"))
    assert ab.name == "a"
    np.testing.assert_array_equal(ab.mark, [1, 0, 3, 2])
    assert list(ab.to_dataframe()["mark"]) == ["b", "a", "d", "c"]


# 7
@pytest.mark.filterwarnings("ignore:both patterns use only the default block")
def test_add_shared_block():
    a = make(grid(2), ["c", "a"])
    b = make(grid(2), ["b", "d"])
    ab = a + b
    assert ab.vocab == (("points", "a"), ("points", "b"), ("points", "c"), ("points", "d"))
    np.testing.assert_array_equal(ab.mark, [2, 0, 1, 3])


@pytest.mark.filterwarnings("ignore:both patterns use only the default block")
def test_add_optional_columns():
    a = make(grid(2), ["a", "b"], weight=[1, 2])
    b = make(grid(2), ["a", "b"], weight=[3, 4])
    np.testing.assert_array_equal((a + b).weight, [1, 2, 3, 4])
    assert (make(grid(1), ["a"]) + make(grid(1), ["a"])).weight is None
    with pytest.raises(ValueError, match="weight"):
        a + make(grid(2), ["a", "b"])


# 8
def test_with_vocab_modes():
    pp = make(grid(3), ["a", "b", "c"])
    target = (("points", "c"), ("points", "a"))
    with pytest.raises(ValueError, match="not in vocab"):
        pp.with_vocab(target)

    dropped = pp.with_vocab(target, unknown="drop")
    assert dropped.vocab == target
    assert list(dropped.to_dataframe()["mark"]) == ["a", "c"]

    with pytest.raises(ValueError, match="other"):
        pp.with_vocab(target, unknown="other")
    other = pp.with_vocab(target + (("points", "other"),), unknown="other")
    assert list(other.to_dataframe()["mark"]) == ["a", "other", "c"]

    # Types absent from the pattern do not need to be in the target vocab.
    assert pp.subset([0, 2]).with_vocab(target).n == 2


# 9
@pytest.mark.parametrize(
    "kwargs",
    [
        {"xy": [[0.0, np.nan]], "mark": [0], "vocab": [("p", "a")]},
        {"xy": [[0.0, 0.0]], "mark": [1], "vocab": [("p", "a")]},
        {"xy": [[0.0, 0.0]], "mark": [0], "vocab": [("p", "a")], "weight": [-1.0]},
        {"xy": [[0.0, 0.0]], "mark": [0], "vocab": [("A", "a"), ("B", "b"), ("A", "c")]},
        {"xy": [[0.0, 0.0]], "mark": [0], "vocab": [("A", "a"), ("A", "a")]},
    ],
    ids=["nan", "mark-range", "neg-weight", "non-contiguous", "duplicate-vocab"],
)
def test_invalid(kwargs):
    with pytest.raises(ValueError):
        PointPattern(**kwargs)


# 10
def test_unit_warning():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 1, size=(2000, 2))  # median NN distance ~0.01
    with pytest.warns(UserWarning, match="micrometres"):
        PointPattern.from_arrays(xy, ["a"] * len(xy))


def test_duplicate_warning():
    xy = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    with pytest.warns(UserWarning, match="2 points have exact duplicate"):
        pp = PointPattern.from_arrays(xy, ["a", "b", "a", "b", "a"])
    # The same coordinates in different blocks are not duplicates.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PointPattern.from_arrays(xy[:2], ["a", "b"], ["A", "B"])
        pp.subset([0, 1])


def test_clean_input_does_not_warn(df):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PointPattern.from_dataframe(df, "x", "y", "cell", block="kind")


# 11
def test_min_distance_brute_force():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 100, size=(40, 2))
    blocks = rng.choice(["A", "B"], size=40)
    pp = make(xy, ["m"] * 40, blocks)

    def brute(pts):
        d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        return d.min()

    assert pp.min_distance() == pytest.approx(brute(xy))
    assert pp.min_distance("A") == pytest.approx(brute(xy[blocks == "A"]))
    assert make(grid(1), ["a"]).min_distance() == np.inf


# 12
def test_read_only():
    pp = make(grid(2), ["a", "b"], weight=[1, 2], point_id=["x", "y"])
    for arr in (pp.xy, pp.mark, pp.weight, pp.point_id, pp.point_block):
        with pytest.raises(ValueError):
            arr[0] = arr[1]


def test_input_is_copied():
    xy = grid(2)
    pp = make(xy, ["a", "b"])
    xy[0, 0] = 99.0
    assert pp.xy[0, 0] == 0.0


# 13
def test_counts_include_zeros():
    vocab = (("B", "z"), ("B", "y"), ("A", "x"))
    pp = make(grid(3), ["y", "y", "x"], ["B", "B", "A"], vocab=vocab)
    c = pp.counts()
    assert list(c.index) == list(vocab)
    assert list(c) == [0, 2, 1]


def test_properties_and_repr():
    pp = make([[0, 1], [4, -2]], ["a", "b"], ["A", "B"], name="GSM1")
    assert pp.n == len(pp) == 2
    assert pp.n_types == 2
    assert pp.bbox == (0.0, -2.0, 4.0, 1.0)
    assert repr(pp) == "PointPattern('GSM1': 2 points, 2 blocks, 2 types)"


# 14
def test_top_level_import():
    import smalti

    assert smalti.PointPattern is PointPattern


def test_default_block_parameter(df):
    pp = PointPattern.from_dataframe(df, "x", "y", "cell", default_block="host")
    assert pp.blocks == ("host",)
    assert make(grid(2), ["a", "b"], default_block="host").blocks == ("host",)
    assert make(grid(2), ["a", "b"]).blocks == ("points",)
    assert PointPattern.from_dataframe(df, "x", "y", "cell").blocks == ("points",)


def test_default_block_invalid(df):
    with pytest.raises(ValueError, match="not both"):
        PointPattern.from_dataframe(df, "x", "y", "cell", block="kind", default_block="host")
    with pytest.raises(ValueError, match="not both"):
        make(grid(2), ["a", "b"], ["A", "A"], default_block="host")
    with pytest.raises(ValueError, match="non-empty"):
        make(grid(2), ["a", "b"], default_block="")


def test_add_default_blocks_warns():
    a = make(grid(2), ["a", "b"])
    b = make(grid(2), ["a", "c"])
    with pytest.warns(UserWarning, match="default_block"):
        ab = a + b
    assert ab.n == 4
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make(grid(2), ["a", "b"], default_block="host") + make(grid(1), ["a"], default_block="mic")
        make(grid(2), ["a", "b"], default_block="host") + b


# 15
def test_unit_check_bounding_box():
    rng = np.random.default_rng(0)
    um = rng.uniform(0, 1000, size=(40_000, 2))  # spacing ~5 µm
    with pytest.warns(UserWarning, match=r"spacing ≈ 0\.005.*micrometres"):
        PointPattern.from_arrays(um / 1000, ["a"] * len(um))  # the same points in mm
    degenerate = [
        [[3.0, 4.0]],  # one point
        [[3.0, 4.0], [3.0, 4.0]],  # two identical points (duplicates warn separately)
        np.column_stack([np.arange(100) * 1e-3, np.zeros(100)]),  # collinear
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PointPattern.from_arrays(um, ["a"] * len(um))
        for xy in degenerate:
            PointPattern.from_arrays(np.asarray(xy), ["a"] * len(xy), ["A"] * (len(xy) - 1) + ["B"])


# 16
def test_categorical_labels_match_strings(df):
    cat = df.astype({"cell": "category", "kind": "category"})
    a = PointPattern.from_dataframe(df, "x", "y", "cell", block="kind")
    b = PointPattern.from_dataframe(cat, "x", "y", "cell", block="kind")
    assert a.vocab == b.vocab
    np.testing.assert_array_equal(a.mark, b.mark)
    c = make(df[["x", "y"]], pd.Categorical(df["cell"]), pd.Categorical(df["kind"]))
    assert c.vocab == a.vocab
    np.testing.assert_array_equal(c.mark, a.mark)


def test_unused_categories_add_no_types():
    marks = pd.Categorical(["b", "a", "b"], categories=["unused", "b", "a"])
    blocks = pd.Categorical(["Y", "Y", "Y"], categories=["X", "Y"])
    pp = make(grid(3), marks, blocks)
    assert pp.vocab == (("Y", "a"), ("Y", "b"))
    np.testing.assert_array_equal(pp.mark, [1, 0, 1])


def test_labels_with_equal_str_are_merged():
    pp = make(grid(4), np.array([1, "1", 2, "a"], dtype=object), np.array([0, "0", 0, 0], object))
    assert pp.vocab == (("0", "1"), ("0", "2"), ("0", "a"))
    np.testing.assert_array_equal(pp.mark, [0, 0, 1, 2])


def test_missing_labels_raise():
    with pytest.raises(ValueError, match="marks contains missing values"):
        make(grid(2), np.array(["a", None], dtype=object))
    with pytest.raises(ValueError, match="marks contains missing values"):
        make(grid(2), pd.Categorical(["a", None]))
    with pytest.raises(ValueError, match="blocks contains missing values"):
        make(grid(2), ["a", "b"], pd.Series(["A", np.nan]))
    with pytest.raises(ValueError, match="blocks must have shape"):
        make(grid(2), ["a", "b"], ["A"])
    with pytest.raises(ValueError, match="must be 1-D"):
        make(grid(2), [["a", "b"]])


def test_explicit_vocab_unknown_type_categorical():
    vocab = (("p", "a"), ("p", "b"))
    marks = pd.Categorical(["a", "c", "d", "c"], categories=["a", "b", "c", "d", "e"])
    with pytest.raises(
        ValueError, match=r"2 input types are not in vocab: \('p', 'c'\), \('p', 'd'\)"
    ):
        make(grid(4), marks, ["p"] * 4, vocab=vocab)
    pp = make(grid(2), pd.Categorical(["b", "a"]), default_block="p", vocab=vocab)
    np.testing.assert_array_equal(pp.mark, [1, 0])
    assert make(grid(2), pd.Categorical(["b", "a"]), default_block="host").vocab == (
        ("host", "a"),
        ("host", "b"),
    )
