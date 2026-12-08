"""The examples in the docstrings of the data objects and building blocks run.

Most examples in smalti's docstrings show calls on a fitted model (``sm``) and are
illustrations. The examples of the objects below are self-contained given a few small
inputs (``pattern``, ``domain``, ...), defined here, and run as doctests.
"""

from __future__ import annotations

import doctest
import warnings

import numpy as np
import pandas as pd
import pytest

import smalti
from smalti import Domain, PointPattern
from smalti.model import HardCore, RadialBasis, hard_core_mask, neighbour_sums, quadrature
from smalti.pp import subsample, support_mask, thin


def _globs() -> dict:
    rng = np.random.default_rng(0)
    labels = np.ones((40, 60), dtype=np.int64)  # 200 x 300 µm at 5 µm
    labels[:, :30] = 2
    domain = Domain.from_labels(labels, px_um=5.0, names={1: "tissue", 2: "lumen"})
    host_xy = rng.uniform([155, 5], [295, 195], (120, 2))
    host_types = rng.choice(["B cells", "T cells"], 120)
    mic_xy = rng.uniform([5, 5], [295, 195], (200, 2))
    mic_taxa = rng.choice(["Lactobacillus", "Duncaniella"], 200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pattern = PointPattern.from_arrays(
            np.vstack([host_xy, mic_xy]),
            np.concatenate([host_types, mic_taxa]),
            np.array(["cell"] * 120 + ["microbe"] * 200),
        )
        binned_xy = np.repeat(rng.uniform([5, 5], [295, 195], (60, 2)).round(), 2, axis=0)
        binned = PointPattern.from_arrays(
            binned_xy, rng.choice(["a", "b"], 120), default_block="microbe"
        )
    return {
        "np": np,
        "pd": pd,
        "smalti": smalti,
        "PointPattern": PointPattern,
        "Domain": Domain,
        "RadialBasis": RadialBasis,
        "HardCore": HardCore,
        "hard_core_mask": hard_core_mask,
        "neighbour_sums": neighbour_sums,
        "quadrature": quadrature,
        "thin": thin,
        "subsample": subsample,
        "support_mask": support_mask,
        "domain": domain,
        "pattern": pattern,
        "pp": pattern,
        "binned": binned,
        "host_xy": host_xy,
        "host_types": host_types,
        "mic_xy": mic_xy,
        "mic_taxa": mic_taxa,
        "host_df": pd.DataFrame({"x": host_xy[:, 0], "y": host_xy[:, 1], "cell_type": host_types}),
        "microbe_df": pd.DataFrame({"x": mic_xy[:, 0], "y": mic_xy[:, 1], "taxon": mic_taxa}),
        "labels_umap": rng.integers(0, 4, 50),
        "labels_gmm": rng.integers(0, 4, 50),
    }


OBJECTS = {
    "PointPattern.from_arrays": PointPattern.from_arrays,
    "PointPattern.from_dataframe": PointPattern.from_dataframe,
    "HardCore.pair_r0": HardCore.pair_r0,
    "hard_core_mask": hard_core_mask,
    "neighbour_sums": neighbour_sums,
    "quadrature": quadrature,
    "thin": thin,
    "subsample": subsample,
    "support_mask": support_mask,
    "tl.cluster_agreement": smalti.tl.cluster_agreement,
}


@pytest.mark.parametrize("name", list(OBJECTS))
def test_docstring_example_runs(name):
    obj = OBJECTS[name]
    tests = doctest.DocTestFinder(recurse=False).find(obj, name, globs=_globs())
    assert tests and tests[0].examples, f"{name} has no example"
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # quality warnings of the small inputs
        for t in tests:
            runner.run(t)
    assert runner.failures == 0, f"{name}: {runner.failures} example(s) failed (see output)"
