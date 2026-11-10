from __future__ import annotations

import warnings

import numpy as np
import pytest

from smalti._xy import xy_codes
from smalti.data.pattern import PointPattern
from smalti.pp import subsample


def make_pattern(n_host: int = 300, n_mic: int = 2000, seed: int = 0) -> PointPattern:
    """Host and microbe blocks on a 1 mm square; microbes binned, several genera per bin."""
    rng = np.random.default_rng(seed)
    host = rng.uniform(0, 1000, size=(n_host, 2))
    bins = rng.integers(0, 100, size=(n_mic, 2)) * 10.0
    marks = np.concatenate([rng.choice(["T", "B"], n_host), rng.choice(["a", "b", "c"], n_mic)])
    blocks = np.array(["host"] * n_host + ["microbe"] * n_mic)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern.from_arrays(
            np.concatenate([host, bins]),
            marks,
            blocks,
            weight=np.arange(n_host + n_mic, dtype=float),
            point_id=np.array([f"p{i}" for i in range(n_host + n_mic)]),
            name="s1",
        )


@pytest.fixture
def pattern() -> PointPattern:
    return make_pattern()


def n_block(pp: PointPattern, block: str) -> int:
    return int((pp.point_block == pp.blocks.index(block)).sum())


def ids(pp: PointPattern, block: str) -> list[str]:
    return list(pp.point_id[pp.point_block == pp.blocks.index(block)])


def test_scalar_and_mapping(pattern):
    both = subsample(pattern, n=100)
    assert n_block(both, "host") == n_block(both, "microbe") == 100
    mic = subsample(pattern, n={"microbe": 100})
    assert n_block(mic, "host") == 300  # unnamed blocks are kept completely
    assert n_block(mic, "microbe") == 100
    assert ids(mic, "microbe") == ids(both, "microbe")
    mixed = subsample(pattern, n={"host": 50}, frac={"microbe": 0.5, "host": None})
    assert n_block(mixed, "host") == 50
    assert 0 < n_block(mixed, "microbe") < 2000


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"n": {"virus": 10}},
        {"frac": {"virus": 0.5}},
        {"n": {"host": 10}, "frac": {"host": 0.5}},
        {"n": 10, "frac": 0.5},
        {"n": -1},
        {"n": 2.5},
        {"n": True},
        {"frac": 0.0},
        {"frac": 1.5},
        {"frac": np.nan},
        {"frac": "half"},
        {"n": 10, "groups": "cell"},
    ],
    ids=[
        "neither",
        "unknown-n",
        "unknown-frac",
        "both-block",
        "both-scalar",
        "neg-n",
        "float-n",
        "bool-n",
        "zero-frac",
        "big-frac",
        "nan-frac",
        "str-frac",
        "bad-groups",
    ],
)
def test_invalid(pattern, kwargs):
    with pytest.raises(ValueError):
        subsample(pattern, **kwargs)


def test_unknown_block_lists_blocks(pattern):
    with pytest.raises(ValueError, match=r"\['host', 'microbe'\]"):
        subsample(pattern, n={"virus": 1})


def test_n_modes(pattern):
    assert n_block(subsample(pattern, n={"microbe": 1234}), "microbe") == 1234
    full = subsample(pattern, n=10_000)
    np.testing.assert_array_equal(full.point_id, pattern.point_id)
    with pytest.warns(UserWarning, match="3 types lost all their points"):
        empty = subsample(pattern, n={"microbe": 0})
    assert n_block(empty, "microbe") == 0
    assert empty.vocab == pattern.vocab


def test_frac_share():
    pp = make_pattern(n_host=10, n_mic=200_000)
    small = subsample(pp, frac={"microbe": 0.3}, seed=2)
    assert abs(n_block(small, "microbe") / 200_000 - 0.3) < 0.01
    assert n_block(small, "host") == 10


def test_seed(pattern):
    a, b = subsample(pattern, n=100, seed=1), subsample(pattern, n=100, seed=1)
    c = subsample(pattern, n=100, seed=2)
    np.testing.assert_array_equal(a.point_id, b.point_id)
    assert not np.array_equal(a.point_id, c.point_id)


@pytest.mark.filterwarnings("ignore:.*types have fewer")
def test_blocks_independent(pattern):
    base = subsample(pattern, n={"host": 50, "microbe": 500}, seed=3)
    for other in (
        subsample(pattern, n={"host": 20, "microbe": 500}, seed=3),
        subsample(pattern, frac={"host": 0.5}, n={"microbe": 500}, seed=3),
        subsample(pattern, n={"microbe": 500}, seed=3),
    ):
        assert ids(other, "microbe") == ids(base, "microbe")
    grouped = subsample(pattern, frac={"host": 0.3, "microbe": 0.4}, seed=3, groups="xy")
    assert ids(subsample(pattern, frac={"microbe": 0.4}, seed=3, groups="xy"), "microbe") == ids(
        grouped, "microbe"
    )


@pytest.mark.filterwarnings("ignore:.*types (have fewer|lost all)")
def test_groups_xy(pattern):
    codes = xy_codes(pattern.xy)
    mic = pattern.point_block == pattern.blocks.index("microbe")
    for kwargs in ({"n": {"microbe": 700}}, {"frac": {"microbe": 0.4}}):
        small = subsample(pattern, seed=5, groups="xy", **kwargs)
        kept = np.isin(pattern.point_id, small.point_id)
        for g in np.unique(codes[mic]):
            assert len(set(kept[mic & (codes == g)])) == 1
    for n in (1, 7, 700, 1999):
        small = subsample(pattern, n={"microbe": n}, seed=n, groups="xy")
        assert n_block(small, "microbe") <= n
    assert n_block(subsample(pattern, n={"microbe": 700}, groups="xy"), "microbe") > 690


def test_groups_array_equals_xy(pattern):
    codes = xy_codes(pattern.xy)
    for kwargs in ({"n": 500}, {"frac": 0.3}):
        a = subsample(pattern, seed=4, groups="xy", **kwargs)
        b = subsample(pattern, seed=4, groups=codes, **kwargs)
        c = subsample(pattern, seed=4, groups=np.array([f"g{c}" for c in codes]), **kwargs)
        np.testing.assert_array_equal(a.point_id, b.point_id)
        np.testing.assert_array_equal(a.point_id, c.point_id)
    with pytest.raises(ValueError, match="shape"):
        subsample(pattern, n=10, groups=codes[:-1])
    with pytest.raises(ValueError, match="missing"):
        subsample(pattern, n=10, groups=np.where(codes == 0, None, codes))


def test_result_keeps_metadata(pattern):
    small = subsample(pattern, n={"microbe": 200}, seed=0)
    assert isinstance(small, PointPattern)
    assert small.vocab == pattern.vocab
    assert small.name == "s1"
    pos = np.flatnonzero(np.isin(pattern.point_id, small.point_id))
    np.testing.assert_array_equal(small.point_id, pattern.point_id[pos])  # original order
    np.testing.assert_array_equal(small.weight, pattern.weight[pos])
    np.testing.assert_array_equal(small.xy, pattern.xy[pos])


def test_warnings():
    xy = np.column_stack([np.arange(60) * 10.0, np.zeros(60)])
    marks = ["common"] * 50 + ["rare"] * 10
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = PointPattern.from_arrays(xy, marks, default_block="host")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        subsample(pp, frac=0.2, seed=0)
    messages = [str(w.message) for w in caught]
    assert any("fewer than 5 points left" in m and "host:rare" in m for m in messages)
    with pytest.warns(UserWarning, match=r"lost all their points.*host:rare \(10\)"):
        subsample(pp, n=1, groups=np.array(marks))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # host:rare has only 3 points, but subsampling does not touch it.
        two = PointPattern.from_arrays(xy, marks[:53] + ["m"] * 7, ["host"] * 53 + ["mic"] * 7)
        subsample(two, n={"mic": 6})
        subsample(pp, n=60)
        subsample(pp, frac=1.0)
