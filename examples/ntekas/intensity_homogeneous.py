"""Homogeneous intensity per type on GSM8516368, from the fit part.

``lambda_c = n_c / |W_c|`` with ``|W_c|`` the support area of the block of
``c`` (cells: tissue, microbes: tissue + lumen) on the 20 µm quadrature grid.
Needs the exports in ``data/ntekas``:

    uv run python examples/ntekas/intensity_homogeneous.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from smalti import Domain, PointPattern
from smalti.model import HomogeneousIntensity, quadrature

SECTION = "GSM8516368"
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
DATA = Path(__file__).resolve().parents[2] / "data" / "ntekas"

df = pd.read_parquet(DATA / f"{SECTION}_points_ref.parquet")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # duplicate coordinates are expected
    fit = PointPattern.from_dataframe(
        df[df.part_ref == "fit"], x="x_um", y="y_um", mark="mark", block="block", name=SECTION
    )
with np.load(DATA / f"{SECTION}_domain.npz") as z:
    domain = Domain.from_labels(
        z["labels"],
        px_um=float(z["px_um"]),
        origin=tuple(z["origin"]),
        names={int(k): v for k, v in json.loads(str(z["names"])).items()},
        name=SECTION,
    )

quad = quadrature(domain, fit, SUPPORT, spacing_um=20.0)
inten = HomogeneousIntensity.from_pattern(fit, quad)
print(fit)
print(quad)
print(inten)

area_c = np.array([quad.area(b) for b, _ in inten.vocab])  # µm²
table = pd.DataFrame(
    {
        "block": [b for b, _ in inten.vocab],
        "mark": [m for _, m in inten.vocab],
        "n_c": fit.counts().to_numpy(),
        "W_c [mm²]": area_c / 1e6,
        "lambda_c [/mm²]": inten.lam * 1e6,
    }
).sort_values("lambda_c [/mm²]", ascending=False)
with pd.option_context("display.max_rows", None, "display.width", 120):
    print()
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

expected = float(np.sum(inten.lam * area_c))
print(f"\nsum_c lambda_c * |W_c| = {expected:,.3f}, n = {fit.n:,}")
