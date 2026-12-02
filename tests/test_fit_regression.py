"""A faster fit must give the same fit: two short Ntekas fits against stored references.

The references are written by ``benchmarks/fit_regression.py --write``; the
test is skipped without them or without the Ntekas data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["latent", "region"])
def test_fit_reproduces_the_reference(kind):
    import fit_regression as F

    if not F.path(kind).exists():
        pytest.skip("no reference: run benchmarks/fit_regression.py --write")
    if not (ROOT / "data" / "ntekas").exists():
        pytest.skip("no Ntekas data")
    res = F.compare(kind)
    assert res["trace_rel"] < 1e-8, res  # the PNLL per epoch, relative
    assert res["other_terms_abs"] < 1e-6, res  # recon, kl, smooth_*, mark_ce, calib
    assert res["param_abs"] < 1e-6, res
