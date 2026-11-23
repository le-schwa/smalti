"""Linear interaction with and without a cell hard core on GSM8516368.

Same setup as ``fit_interaction.py``; in addition a `HardCore` of 8.4 µm for
cells (just below the smallest cell-cell distance, checked on all reference
points before the split). Fits one model per variant with the same settings
and writes ``examples/ntekas/out/fit_hardcore_profiles.png``:

    uv run python examples/ntekas/fit_hardcore.py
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
    HardCore,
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
R0_CELL = 8.4
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3

# -- data ---------------------------------------------------------------------- #
df = pd.read_parquet(DATA / f"{SECTION}_points_ref.parquet")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # duplicate coordinates are expected
    full = PointPattern.from_dataframe(
        df, x="x_um", y="y_um", mark="mark", block="block", name=SECTION
    )
hard_core = HardCore({"cell": R0_CELL})
print(f"smallest cell-cell distance, all reference points: {full.min_distance('cell'):.3f} µm")
hard_core.check(full)  # on the whole pattern, before the split
print(f"{hard_core}: check passed")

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

variants = {"without hard core": None, "with hard core": hard_core}
designs = {}
for label, hc in variants.items():
    t = time.perf_counter()
    designs[label] = {
        name: gibbs_design(
            points,
            fit_pp,
            quad,
            basis,
            intensity,
            offset=float(np.log(FRACTIONS[name] / FRACTIONS["fit"])),
            domain=domain,
            support=SUPPORT,
            hard_core=hc,
        )
        for name, points in parts.items()
    }
    print(f"designs {label}: {time.perf_counter() - t:.1f} s")

d_hc = designs["with hard core"]["fit"]
cell = fit_pp.blocks.index("cell")
cell_nodes = quad.in_support[:, quad.blocks.index("cell")]
hit = d_hc.hc_quad[:, cell].numpy() > 0
print(
    f"hard core active for cell types at {hit.mean():.1%} of all nodes, "
    f"{hit[cell_nodes].mean():.1%} of the nodes in the cell support"
)

# -- fits ---------------------------------------------------------------------- #
rows, models, best = {}, {}, {}
for label, ds in designs.items():
    torch.manual_seed(0)
    model = LinearInteraction(fit_pp.vocab, basis)
    with torch.no_grad():
        before = {name: pseudo_nll(model, d).item() for name, d in ds.items()}
    print(f"\n{label}")
    t = time.perf_counter()
    trace = fit(
        model,
        lambda m=model, d=ds["fit"]: pseudo_nll(m, d),
        lambda m=model, d=ds["val"]: pseudo_nll(m, d),
        lr=0.01,
        epochs=500,
        log_every=100,
    )
    t_fit = time.perf_counter() - t
    with torch.no_grad():
        after = {name: pseudo_nll(model, d).item() for name, d in ds.items()}
    best[label] = int(trace.epoch[trace.best].item())
    print(f"fit {t_fit:.1f} s, best epoch {best[label]}")
    for name in FRACTIONS:
        rows[(label, name)] = {
            "theta = 0": before[name],
            "fitted": after[name],
            "difference": after[name] - before[name],
        }
    models[label] = model

table = pd.DataFrame(rows).T
table.index.names = ["variant", "part"]
print()
print(table.to_string(float_format=lambda v: f"{v:.5f}"))
print("best epoch: " + ", ".join(f"{k} {v}" for k, v in best.items()))
print(f"\n{models['with hard core']}")
print(
    "\nNote: PNLL with and without the hard core are not directly comparable: the "
    "hard core\nchanges the model itself (it removes cell intensity near cells from "
    "the integral).\nWhat carries meaning is mainly the shape of phi. With a "
    "homogeneous intensity, phi\nalso absorbs the spatial trend; it is not a pure "
    "interaction effect."
)

# -- figure -------------------------------------------------------------------- #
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
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True, sharey=True)
for row, (label, model) in enumerate(models.items()):
    phi = model.profile(r)
    for col, (title, pairs) in enumerate(groups.items()):
        ax = axes[row, col]
        ax.axhline(0.0, color="#555555", lw=1, ls="--")
        if label == "with hard core" and title != "cell – microbe":
            ax.axvline(R0_CELL, color="#555555", lw=1, ls=":")
            ax.annotate(
                f"r0 = {R0_CELL:g} µm",
                (R0_CELL, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(4, -4),
                textcoords="offset points",
                va="top",
                color="#333333",
                fontsize=8,
            )
        for color, (a, b) in zip(SERIES, pairs):
            name = a[1] if a == b else f"{a[1]} – {b[1]}"
            ax.plot(r, phi[:, index[a], index[b]], color=color, lw=2, label=name)
        ax.set_title(f"{title}, {label}", loc="left", fontsize=10)
        if row == 1:
            ax.set_xlabel("distance r (µm)")
            ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[row, 0].set_ylabel("pair potential φ(r)")
fig.suptitle(
    f"{SECTION}: fitted pair potentials without and with a cell hard core "
    f"(best epochs {best['without hard core']} / {best['with hard core']})",
    x=0.01,
    ha="left",
)
fig.tight_layout()
fig.savefig(OUT / "fit_hardcore_profiles.png", dpi=150)
plt.close(fig)
print(f"\nfigure in {OUT / 'fit_hardcore_profiles.png'}")
