"""PNLL of the Poisson baseline (theta = 0) on GSM8516368, for fit, val and test.

Homogeneous intensity from the fit part, 20 µm quadrature, quadratic basis
(r_max 120 µm, 8 bumps), a fresh `LinearInteraction`. Every part is scored
against the fit part, with the offset ``log(p_s / p_fit)`` of the reference
split (0.5 / 0.2 / 0.3). Needs the exports in ``data/ntekas``:

    uv run python examples/ntekas/pnll_baseline.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from smalti import Domain, PointPattern
from smalti.model import (
    HomogeneousIntensity,
    LinearInteraction,
    RadialBasis,
    gibbs_design,
    pseudo_nll,
    quadrature,
)

SECTION = "GSM8516368"
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
FRACTIONS = {"fit": 0.5, "val": 0.2, "test": 0.3}
DATA = Path(__file__).resolve().parents[2] / "data" / "ntekas"

df = pd.read_parquet(DATA / f"{SECTION}_points_ref.parquet")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # duplicate coordinates are expected
    full = PointPattern.from_dataframe(
        df, x="x_um", y="y_um", mark="mark", block="block", name=SECTION
    )
parts = {s: full.subset((df.part_ref == s).to_numpy()) for s in FRACTIONS}
with np.load(DATA / f"{SECTION}_domain.npz") as z:
    domain = Domain.from_labels(
        z["labels"],
        px_um=float(z["px_um"]),
        origin=tuple(z["origin"]),
        names={int(k): v for k, v in json.loads(str(z["names"])).items()},
        name=SECTION,
    )

fit = parts["fit"]
quad = quadrature(domain, fit, SUPPORT, spacing_um=20.0)
basis = RadialBasis.quadratic(120.0, 8)
intensity = HomogeneousIntensity.from_pattern(fit, quad)
model = LinearInteraction(fit.vocab, basis)
print(quad)
print(intensity)
print(model)

for name, points in parts.items():
    offset = float(np.log(FRACTIONS[name] / FRACTIONS["fit"]))
    t = time.perf_counter()
    design = gibbs_design(
        points, fit, quad, basis, intensity, offset=offset, domain=domain, support=SUPPORT
    )
    t_design = time.perf_counter() - t
    t = time.perf_counter()
    value = pseudo_nll(model, design).item()
    t_pnll = time.perf_counter() - t
    print(f"\n{name}: {design}")
    print(f"  PNLL(theta = 0) = {value:.6f}   (design {t_design:.2f} s, PNLL {t_pnll:.3f} s)")
    if name == "fit":
        n_c = fit.counts().to_numpy(dtype=float)
        area_c = np.array([quad.area(b) for b, _ in fit.vocab])
        keep = n_c > 0
        by_hand = -(np.sum(n_c[keep] * np.log(n_c[keep] / area_c[keep])) - fit.n) / fit.n
        print(f"  by hand -(sum_c n_c log(n_c / |W_c|) - n) / n = {by_hand:.6f}")
