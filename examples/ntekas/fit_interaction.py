"""First fit of the linear interaction on GSM8516368.

Same setup as ``pnll_baseline.py``: reference points, parts from ``part_ref``
with offsets ``log(p_s / 0.5)`` (0.5 / 0.2 / 0.3), domain and support, 20 µm
quadrature, quadratic basis (120 µm, 8 bumps), homogeneous intensity from the
fit part. `LinearInteraction` is fitted with Adam on the fit PNLL and stopped
early on val. Writes two figures to ``examples/ntekas/out/``:

    uv run python examples/ntekas/fit_interaction.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from smalti import Domain, PointPattern
from smalti.model import (
    HomogeneousIntensity,
    LinearInteraction,
    RadialBasis,
    fit,
    gibbs_design,
    pseudo_nll,
    quadrature,
)

SECTION = "GSM8516368"
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
FRACTIONS = {"fit": 0.5, "val": 0.2, "test": 0.3}
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3

torch.manual_seed(0)

# -- data ---------------------------------------------------------------------- #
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

fit_pp = parts["fit"]
quad = quadrature(domain, fit_pp, SUPPORT, spacing_um=20.0)
basis = RadialBasis.quadratic(120.0, 8)
intensity = HomogeneousIntensity.from_pattern(fit_pp, quad)

t = time.perf_counter()
designs = {
    name: gibbs_design(
        points,
        fit_pp,
        quad,
        basis,
        intensity,
        offset=float(np.log(FRACTIONS[name] / FRACTIONS["fit"])),
        domain=domain,
        support=SUPPORT,
    )
    for name, points in parts.items()
}
t_designs = time.perf_counter() - t

# -- fit ----------------------------------------------------------------------- #
model = LinearInteraction(fit_pp.vocab, basis)
with torch.no_grad():
    before = {name: pseudo_nll(model, d).item() for name, d in designs.items()}
t = time.perf_counter()
trace = fit(
    model,
    lambda: pseudo_nll(model, designs["fit"]),
    lambda: pseudo_nll(model, designs["val"]),
    lr=0.01,
    epochs=500,
    log_every=50,
)
t_fit = time.perf_counter() - t
with torch.no_grad():
    after = {name: pseudo_nll(model, d).item() for name, d in designs.items()}

best_epoch = int(trace.epoch[trace.best].item())
table = pd.DataFrame({"theta = 0": before, "fitted": after})
table["difference"] = table["fitted"] - table["theta = 0"]
print(f"\n{model}")
print(f"designs {t_designs:.1f} s, fit {t_fit:.1f} s (500 epochs), best epoch {best_epoch}\n")
print(table.to_string(float_format=lambda v: f"{v:.5f}"))
print(
    "\nNote: with a homogeneous intensity, phi also absorbs the spatial trend "
    "(tissue vs lumen, crypts);\nit is not a pure interaction effect. The nb68 "
    "values (~10.1) use a different intensity and are not directly comparable."
)

# -- figures ------------------------------------------------------------------- #
OUT.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#888888",
        "axes.labelcolor": "#333333",
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "font.size": 10,
    }
)

# 1. training trace
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(trace.epoch, trace.nll_fit, color=SERIES[0], lw=2, label="fit")
ax.plot(trace.epoch, trace.nll_val, color=SERIES[1], lw=2, label="val")
ax.axvline(best_epoch, color="#555555", lw=1, ls=":")
ax.annotate(
    f"best epoch {best_epoch}",
    (best_epoch, ax.get_ylim()[1]),
    xytext=(-4, -4),
    textcoords="offset points",
    ha="right",
    va="top",
    color="#333333",
)
ax.set_xlabel("epoch")
ax.set_ylabel("PNLL per point")
ax.set_title(f"{SECTION}: linear interaction, homogeneous intensity", loc="left")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fit_trace.png", dpi=150)
plt.close(fig)

# 2. pair potentials
counts = fit_pp.counts()
cells = counts.loc["cell"].sort_values(ascending=False).index.tolist()
microbes = counts.loc["microbe"].sort_values(ascending=False).index.tolist()
index = {t: i for i, t in enumerate(fit_pp.vocab)}
groups = {
    "same cell type": [(("cell", c), ("cell", c)) for c in cells[:3]],
    "cell – cell": [
        (("cell", cells[0]), ("cell", cells[1])),
        (("cell", cells[0]), ("cell", cells[2])),
    ],
    "cell – microbe": [
        (("cell", cells[0]), ("microbe", microbes[0])),
        (("cell", cells[0]), ("microbe", microbes[1])),
    ],
}
r = np.linspace(0.0, 120.0, 241)
phi = model.profile(r)
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, (title, pairs) in zip(axes, groups.items()):
    ax.axhline(0.0, color="#555555", lw=1, ls="--")
    for color, (a, b) in zip(SERIES, pairs):
        label = a[1] if a == b else f"{a[1]} – {b[1]}"
        ax.plot(r, phi[:, index[a], index[b]], color=color, lw=2, label=label)
    ax.set_title(title, loc="left")
    ax.set_xlabel("distance r (µm)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
axes[0].set_ylabel("pair potential φ(r)")
fig.suptitle(f"{SECTION}: fitted pair potentials (best epoch {best_epoch})", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "fit_profiles.png", dpi=150)
plt.close(fig)
print(f"\nfigures in {OUT}")
