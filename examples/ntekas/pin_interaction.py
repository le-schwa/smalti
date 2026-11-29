"""Pin one interaction curve of the fitted Region models at given radii.

Loads the joint Region fits of ``fit_latent.py``, ``out/model_region.pt``
(`LinearInteraction`) and ``out/model_region_emb.pt`` (`EmbeddingInteraction`,
from ``fit_latent.py --interaction embedding``), and replaces each model's
interaction by a `PinnedInteraction` that fixes ``phi`` of one type pair at the
given radii (the L2-closest curve that meets the pins; every other pair is
unchanged). Prints the PNLL on fit / val / test before and after, without
refitting, and writes ``out/pin_interaction.png``. The default pins
Duncaniella x Duncaniella (the pair-specific exception of nb68) at 30 µm to 0:

    uv run python examples/ntekas/pin_interaction.py
    uv run python examples/ntekas/pin_interaction.py \\
        --pair "cell:TA cells" "cell:Mesothelial cells" --pin 20 0 --pin 40 0

With ``--refit EPOCHS`` the pinned models are trained further with `fit`
(same loss, lr and early stopping on val as ``fit_latent.py``); the pins hold
during training.
"""

from __future__ import annotations

import argparse
import json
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
    EmbeddingInteraction,
    GibbsModel,
    GroundMarkIntensity,
    HardCore,
    LinearInteraction,
    PinnedInteraction,
    RadialBasis,
    Region,
    Saturation,
    fit,
    gibbs_design,
    pseudo_nll,
    quadrature,
)

SECTION = "GSM8516368"
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
FRACTIONS = {"fit": 0.5, "val": 0.2, "test": 0.3}
R0_CELL = 8.4
SATURATION = Saturation(3.0, "soft")
LR = 0.01
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
SERIES = ["#2a78d6", "#eb6834"]  # categorical slots 1-2
BLOCK = {"cell": "cell", "mic": "microbe", "microbe": "microbe"}
MODELS = {"linear": "model_region.pt", "embedding": "model_region_emb.pt"}

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "--pair",
    nargs=2,
    metavar=("TYPE_A", "TYPE_B"),
    default=["mic:Duncaniella", "mic:Duncaniella"],
    help="the two types as block:mark (block cell, mic or microbe)",
)
parser.add_argument(
    "--pin",
    nargs=2,
    type=float,
    action="append",
    metavar=("R_UM", "VALUE"),
    help="a pin phi(r) = value; repeatable (default: 30 0)",
)
parser.add_argument("--refit", type=int, metavar="EPOCHS", help="train the pinned models further")
args = parser.parse_args()
pins_rv = [tuple(p) for p in args.pin] if args.pin else [(30.0, 0.0)]


def parse_type(name: str) -> tuple[str, str]:
    prefix, mark = name.split(":", 1)
    if prefix not in BLOCK:
        parser.error(f"type {name!r}: block must be cell, mic or microbe")
    return BLOCK[prefix], mark


type_a, type_b = (parse_type(t) for t in args.pair)
pins = [(type_a, type_b, r, v) for r, v in pins_rv]

# -- data, as fit_latent.py ----------------------------------------------------- #
df = pd.read_parquet(DATA / f"{SECTION}_points_ref.parquet")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # duplicate coordinates are expected
    full = PointPattern.from_dataframe(
        df, x="x_um", y="y_um", mark="mark", block="block", name=SECTION
    )
hard_core = HardCore({"cell": R0_CELL})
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
for t in (type_a, type_b):
    if t not in fit_pp.vocab:
        parser.error(f"type {t} is not in the vocab")


def load(kind: str) -> GibbsModel:
    inter = (
        EmbeddingInteraction(fit_pp.vocab, basis, saturation=SATURATION, seed=2)
        if kind == "embedding"
        else LinearInteraction(fit_pp.vocab, basis, saturation=SATURATION)
    )
    intensity = GroundMarkIntensity.from_pattern(
        fit_pp, domain, SUPPORT, quad=quad, terms=[Region()]
    )
    model = GibbsModel(inter, intensity)
    path = OUT / MODELS[kind]
    if not path.exists():
        raise SystemExit(f"{path} is missing; run fit_latent.py (--interaction embedding)")
    model.load_state_dict(torch.load(path))
    return model


def pnll_all(model, designs) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        return {name: pseudo_nll(model, d).item() for name, d in designs.items()}


c, t = fit_pp.vocab.index(type_a), fit_pp.vocab.index(type_b)
r = np.linspace(0.0, basis.r_max, 481)
rows, curves = {}, {}
for kind in MODELS:
    model = load(kind)
    designs = {
        name: gibbs_design(
            points,
            fit_pp,
            quad,
            basis,
            model.intensity,
            offset=float(np.log(FRACTIONS[name] / FRACTIONS["fit"])),
            domain=domain,
            support=SUPPORT,
            hard_core=hard_core,
        )
        for name, points in parts.items()
    }
    before = model.interaction.profile(r)[:, c, t]
    rows[(kind, "before")] = pnll_all(model, designs)
    model.interaction = PinnedInteraction(model.interaction, pins)
    print(f"{kind}: {model.interaction}")
    rows[(kind, "pinned")] = pnll_all(model, designs)
    curves[kind] = {"before": before, "pinned": model.interaction.profile(r)[:, c, t]}
    if args.refit:
        fit(
            model,
            lambda m=model, d=designs: pseudo_nll(m, d["fit"]) + m.penalty(),
            lambda m=model, d=designs: pseudo_nll(m, d["val"]),
            lr=LR,
            epochs=args.refit,
        )
        rows[(kind, f"pinned, refit {args.refit} epochs")] = pnll_all(model, designs)
        curves[kind]["refit"] = model.interaction.profile(r)[:, c, t]
    for rr, v in pins_rv:
        got = model.interaction.profile(rr)[0, c, t]
        print(f"  phi({rr:g} µm) = {got:+.3e} (pin {v:+g})")

table = pd.DataFrame(rows).T
table.index.names = ["interaction", "model"]
print(f"\nPNLL (cell hard core, saturation), {type_a[1]} x {type_b[1]}, pins {pins_rv}")
print(table.to_string(float_format="{:.5f}".format))

# -- plot -------------------------------------------------------------------------- #
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#888888",
        "axes.labelcolor": "#333333",
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "font.size": 10,
    }
)
fig, ax = plt.subplots(figsize=(8, 5))
styles = {"before": "-", "pinned": "--", "refit": ":"}
for color, (kind, cv) in zip(SERIES, curves.items()):
    for key, y in cv.items():
        ax.plot(r, y, color=color, lw=1.5, ls=styles[key], label=f"{kind}, {key}")
pr = np.array(pins_rv)
ax.plot(pr[:, 0], pr[:, 1], "o", color="#333333", ms=6, label="pins", zorder=5)
ax.axhline(0.0, color="#bbbbbb", lw=0.8)
if type_a[0] == type_b[0] == "cell":
    ax.axvspan(0.0, R0_CELL, color="#eeeeee", lw=0, label="cell hard core")
sel = r >= 10
span = max(max(np.abs(y[sel]).max() for cv in curves.values() for y in cv.values()), 0.1)
ax.set_ylim(-1.3 * span, 1.3 * span)  # the curves at r < 10 µm can be far larger
ax.set_xlabel("distance r (µm)")
ax.set_ylabel("pair potential phi (unsaturated)")
ax.set_title(
    f"{SECTION}: Region fit, {type_a[1]} x {type_b[1]}, before and after pinning\n"
    "(y range set by r >= 10 µm)",
    loc="left",
    fontsize=10,
)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "pin_interaction.png", dpi=150)
plt.close(fig)
print(f"\nfigure {OUT / 'pin_interaction.png'}")
