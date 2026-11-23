from __future__ import annotations

import sys
import warnings

import numpy as np
import pytest

from smalti.data.pattern import PointPattern
from smalti.model import HardCore

# cells A (0, 0), B (4, 0), C (10, 0); microbes at (1, 0) and twice at (0, 0)
XY = [(0, 0), (4, 0), (10, 0), (1, 0), (0, 0), (0, 0)]
MARK = [0, 0, 0, 1, 1, 1]
VOCAB = (("cell", "a"), ("microbe", "x"))


def make(xy=XY, mark=MARK, vocab=VOCAB) -> PointPattern:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern(np.asarray(xy, dtype=float), np.asarray(mark), vocab)


WHERE = np.array([(0, 0), (2, 0), (7, 0), (9, 0), (20, 0)], dtype=float)


def test_counts_by_hand():
    hc = HardCore({"cell": 5.0})
    counts = hc.counts(WHERE, make())
    assert counts.dtype == np.float32 and counts.shape == (5, 2)
    # (0,0): A, B; (2,0): A, B; (7,0): B, C; (9,0): C only (B at exactly 5 does not count)
    np.testing.assert_array_equal(counts[:, 0], [2, 2, 2, 1, 0])
    np.testing.assert_array_equal(counts[:, 1], 0)  # microbe has no r0


def test_counts_exclude_zero():
    hc = HardCore({"cell": 5.0})
    counts = hc.counts(WHERE, make(), exclude_zero=True)
    np.testing.assert_array_equal(counts[:, 0], [1, 2, 2, 1, 0])  # A no longer counts at (0, 0)


def test_counts_block_order_and_both_blocks():
    vocab = (("microbe", "x"), ("cell", "a"))
    pattern = make(mark=[1, 1, 1, 0, 0, 0], vocab=vocab)
    assert pattern.blocks == ("microbe", "cell")
    counts = HardCore({"cell": 5.0, "microbe": 0.5}).counts(WHERE, pattern)
    np.testing.assert_array_equal(counts[:, 1], [2, 2, 2, 1, 0])
    np.testing.assert_array_equal(counts[:, 0], [2, 0, 0, 0, 0])  # the two at (0, 0)


def test_counts_empty():
    hc = HardCore({"cell": 5.0})
    assert hc.counts(np.zeros((0, 2)), make()).shape == (0, 2)
    assert HardCore({}).counts(WHERE, make()).sum() == 0
    with pytest.raises(ValueError, match=r"\(m, 2\)"):
        hc.counts(np.zeros((3, 3)), make())
    with pytest.raises(ValueError, match="non-finite"):
        hc.counts(np.array([[np.nan, 0.0]]), make())


def test_check():
    HardCore({"cell": 3.9}).check(make())  # cell minimum is 4; microbes at distance 0 are fine
    for r0 in (4.0, 5.0):
        with pytest.raises(ValueError, match=r"block 'cell'.*4 µm.*r0 = .* µm.*~0"):
            HardCore({"cell": r0}).check(make())
    with pytest.raises(ValueError, match="block 'microbe'"):
        HardCore({"microbe": 0.5}).check(make())
    HardCore({"cell": 100.0}).check(make([(0, 0)], [0]))  # a single cell has no pair


def test_unknown_block():
    with pytest.raises(ValueError, match=r"unknown blocks \['host'\]"):
        HardCore({"host": 5.0}).counts(WHERE, make())
    with pytest.raises(ValueError, match="unknown blocks"):
        HardCore({"host": 5.0}).check(make())


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"r0": {"cell": 0.0}}, "r0"),
        ({"r0": {"cell": -1.0}}, "r0"),
        ({"r0": {"cell": np.nan}}, "r0"),
        ({"r0": {"cell": 5.0}, "penalty": 0.0}, "penalty"),
        ({"r0": {"cell": 5.0}, "penalty": np.inf}, "penalty"),
    ],
)
def test_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        HardCore(**kwargs)


def test_repr_and_frozen():
    hc = HardCore({"cell": 8.4})
    assert repr(hc) == "HardCore(cell: 8.4 µm, penalty 30)"
    with pytest.raises(TypeError):
        hc.r0["cell"] = 1.0
    with pytest.raises(AttributeError):
        hc.penalty = 1.0


def test_no_torch_needed():
    assert "smalti.model.hardcore" in sys.modules
    import smalti.model.hardcore as mod

    assert "torch" not in vars(mod)
