"""The plots of `smalti.pl` on GSM8516368, through ``sm.pl``.

Region (embedding) as in ``fit_smalti.py``; the model saved by
``fit_latent.py --interaction embedding`` (``out/model_region_emb.pt``) is
loaded (the same numbers as ``sm.fit()``), else the model is fitted. Writes
``out/plots/``: ``pattern_block.png``, ``pattern_type_cell.png``,
``pattern_types.png``, ``domain.png``, ``interaction.png`` and ``trace.png``:

    uv run python examples/ntekas/plots.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from smalti import Domain, PointPattern, Smalti
from smalti.model import RadialBasis
from smalti.pp import Split

SECTION = "GSM8516368"
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
PLOTS = OUT / "plots"
FRACS = {"fit": 0.5, "val": 0.2, "test": 0.3}
# the four pairs of fit_latent.py's interaction_check
PAIRS = [
    ("Mesothelial cells", "TA cells"),
    ("Immature Enterocytes 1", "Duncaniella"),
    ("Barnesiella", "Barnesiella"),
    ("Duncaniella", "Duncaniella"),
]
MICROBES = ["Duncaniella", "Lactobacillus", "Staphylococcus"]

# -- data, as fit_smalti.py ------------------------------------------------------- #
df = pd.read_parquet(DATA / f"{SECTION}_points_ref.parquet")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # duplicate coordinates are expected
    pp = PointPattern.from_dataframe(df, "x_um", "y_um", "mark", block="block", name=SECTION)
with np.load(DATA / f"{SECTION}_domain.npz") as z:
    domain = Domain.from_labels(
        z["labels"],
        px_um=float(z["px_um"]),
        origin=tuple(z["origin"]),
        names={int(k): v for k, v in json.loads(str(z["names"])).items()},
        name=SECTION,
    )
split = Split(pp, df.part_ref.map({s: k for k, s in enumerate(FRACS)}).to_numpy(), tuple(FRACS),
              FRACS, seed=None)  # fmt: skip
sm = Smalti(pp, domain, support={"cell": "tissue", "microbe": ["tissue", "lumen"]},
            hard_core={"cell": 8.4}, split=split,
            basis=RadialBasis.quadratic(120.0, 8))  # smalti 0.1, as the saved model  # fmt: skip

# The trace is only kept by a fit, so fit (25 s); the saved model must give the
# same parameters.
sm.fit()
saved = OUT / "model_region_emb.pt"
if saved.exists():
    same = all(torch.equal(v, sm.model.state_dict()[k]) for k, v in torch.load(saved).items())
    print(f"fitted model equal to {saved.name}: {same}")
print(sm)

# -- plots -------------------------------------------------------------------------- #
PLOTS.mkdir(parents=True, exist_ok=True)


def save(ax, name: str) -> None:
    ax.figure.savefig(PLOTS / name, dpi=150)
    plt.close(ax.figure)
    print(f"wrote {PLOTS / name}")


save(sm.pl.pattern(), "pattern_block.png")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # 21 cell types: 7 coloured, the rest grey (warned)
    save(sm.pl.pattern(block="cell", color_by="type"), "pattern_type_cell.png")
save(sm.pl.pattern(types=MICROBES), "pattern_types.png")
save(sm.pl.domain(), "domain.png")
ax = sm.pl.interaction(PAIRS)  # hard_core=sm.hard_core: cell x cell from 8.4 µm on
ax.set_title("Region (embedding): pair potentials", loc="left", fontsize=10)
save(ax, "interaction.png")
save(sm.pl.trace(), "trace.png")
