"""The hard-core mask on GSM8516368: Region (embedding) without and with it.

``Smalti(..., mask_hard_core=True)`` fixes at 0 the coefficients of the bumps
inside the hard core of each pair with one (here the cell x cell pairs, r0 =
8.4 µm: the bumps at 0 and 2.4 µm); pairs with a microbe have no hard core and
keep all bumps. Both models are fitted as in ``fit_smalti.py`` (reference
split, all other settings at their defaults). Prints the PNLL of both and the
curve of Mesothelial cells x TA cells between 8.4 and 15 µm, and writes
``out/plots/mask_hard_core.png`` with the four pairs of ``fit_latent.py``'s
interaction_check:

    uv run python examples/ntekas/mask_hard_core.py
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

from smalti import Domain, PointPattern, Smalti, pl
from smalti.model import RadialBasis
from smalti.pp import Split

SECTION = "GSM8516368"
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
FRACS = {"fit": 0.5, "val": 0.2, "test": 0.3}
# the four pairs of fit_latent.py's interaction_check
PAIRS = [
    (("cell", "Mesothelial cells"), ("cell", "TA cells")),
    (("cell", "Immature Enterocytes 1"), ("microbe", "Duncaniella")),
    (("microbe", "Barnesiella"), ("microbe", "Barnesiella")),
    (("microbe", "Duncaniella"), ("microbe", "Duncaniella")),
]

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

# -- the two fits ------------------------------------------------------------------ #
models, rows = {}, []
for label, mask in (("no mask", False), ("hard-core mask", True)):
    t0 = time.perf_counter()
    sm = Smalti(pp, domain, support={"cell": "tissue", "microbe": ["tissue", "lumen"]},
                hard_core={"cell": 8.4}, split=split, mask_hard_core=mask,
                basis=RadialBasis.quadratic(120.0, 8))  # smalti 0.1  # fmt: skip
    trace = sm.fit()
    seconds = time.perf_counter() - t0
    models[label] = sm
    epoch = int(trace.epoch[trace.best].iloc[0])
    rows.append({"model": label, "selected epoch": epoch, "seconds": round(seconds)}
                | sm.pnll())  # fmt: skip
    print(sm)

print("\nPNLL per point (lower is better)")
print(pd.DataFrame(rows).set_index("model").to_string(float_format="{:.5f}".format))

meso, ta = PAIRS[0]
r = np.array([8.4, 10.0, 12.0, 15.0, 20.0, 30.0])
curves = pd.DataFrame({label: sm.profile(meso, ta, r) for label, sm in models.items()},
                      index=pd.Index(r, name="r (µm)"))  # fmt: skip
print("\nMesothelial cells x TA cells, phi(r):")
print(curves.round(3).to_string())
drop = {label: float(c.iloc[0] - c.loc[15.0]) for label, c in curves.items()}
print("phi(8.4) - phi(15): " + ", ".join(f"{k} {v:.3f}" for k, v in drop.items()))

fig = pl.compare_interaction(models, PAIRS, ncols=2, hard_core=models["no mask"].hard_core)
fig.legends[0].set_title(f"{SECTION}, Region (embedding): without and with the hard-core mask",
                         prop={"size": 10})  # fmt: skip
(OUT / "plots").mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "plots" / "mask_hard_core.png", dpi=150)
plt.close(fig)
print(f"\nwrote {OUT / 'plots' / 'mask_hard_core.png'}")
