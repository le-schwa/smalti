"""Compare the interaction curves of the smalti fits with nb68 (st-analysis).

Loads the three fits of ``fit_smalti.py`` from the models ``fit_latent.py``
saved (no new fit): Region (linear), Region (embedding) and Latent-rec
(embedding); and the nb68 curves of seed 0 from
``st-analysis/results/nb68/interaction_phi.parquet``. That file holds, per fit
(``label`` seed0..seed4), one row per unordered pair and distance (``r_um`` 2 to
120 µm in steps of 2, 595 pairs of 34 types; types as ``"cell:<mark>"`` and
``"mic:<mark>"``) with ``phi`` = ``Interaction.profile``: the learned part
``sum_k B_k(r) M_k`` only, before the hard core and before the saturation, as
smalti's ``profile``.

Prints the 10 largest differences to nb68 per model and the median distance
over all pairs, and writes ``out/plots/compare_interaction.png`` with the 6
pairs that differ most from nb68:

    uv run python examples/ntekas/compare_interactions.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import latent_covariates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from smalti import LATENT_NB68, Domain, PointPattern, Smalti, compare, pl
from smalti.model import HardCore, RadialBasis
from smalti.pp import Split

SECTION = "GSM8516368"
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
NB68_PHI = HERE.parents[2] / "st-analysis" / "results" / "nb68" / "interaction_phi.parquet"
FRACS = {"fit": 0.5, "val": 0.2, "test": 0.3}
HARD_CORE = HardCore({"cell": 8.4})
BLOCK = {"cell": "cell", "mic": "microbe"}

# -- data and the saved fits, as fit_smalti.py ---------------------------------- #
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


def covariates(quad, split):
    # the 11 nb68 channels, density included: the saved reference fits were fitted
    # on them (reproduction only; the default is without, see latent_covariates.py)
    return latent_covariates.covariates(quad, split, with_density=True)


# the basis of smalti 0.1, with which the saved models were fitted
common = {"support": {"cell": "tissue", "microbe": ["tissue", "lumen"]}, "basis": RadialBasis.quadratic(120.0, 8),
          "hard_core": {"cell": 8.4}, "split": split}  # fmt: skip
setups = {
    "Region (linear)": ({"interaction": "linear"}, "model_region.pt"),
    "Region (embedding)": ({}, "model_region_emb.pt"),
    "Latent-rec (embedding)": (
        {"intensity": "latent", "covariates": covariates,
         "latent_kw": LATENT_NB68 | {"private_dims": {"microbe": 16}, "private_hidden": (32,)}},
        "model_latent_rec_emb.pt",
    ),
}  # fmt: skip
models = {}
for label, (kw, saved) in setups.items():
    sm = Smalti(pp, domain, **common, **kw)
    sm.model.load_state_dict(torch.load(OUT / saved))
    models[label] = sm

# -- nb68, in the format of smalti.compare.curves -------------------------------- #
raw = pd.read_parquet(NB68_PHI)
raw = raw[raw.label == "seed0"]
split_a = raw.mark_a.str.split(":", n=1, expand=True)
split_b = raw.mark_b.str.split(":", n=1, expand=True)
nb68 = pd.DataFrame(
    {
        "block_a": split_a[0].map(BLOCK),
        "mark_a": split_a[1],
        "block_b": split_b[0].map(BLOCK),
        "mark_b": split_b[1],
        "r": raw.r_um.to_numpy(),
        "phi": raw.phi.to_numpy(),
    }
)
nb68 = compare.curves(nb68)
print(
    f"nb68 seed 0: {len(nb68):,} rows, {nb68.groupby(['mark_a', 'mark_b']).ngroups} pairs, "
    f"r {nb68.r.min():g} to {nb68.r.max():g} µm"
)
models = {"nb68": nb68, **models}

# -- the comparison --------------------------------------------------------------- #
cmp = compare.compare_curves(models, hard_core=HARD_CORE, ref="nb68")
show = ["mark_a", "mark_b", "distance", "max_abs_diff", "r_at_max", "norm_1", "norm_2", "r0"]
for m in setups:
    sub = cmp[cmp.model_2 == m]
    print(f"\n{m} vs nb68 (norm_1 = nb68, norm_2 = {m}), 10 largest of {len(sub)} pairs")
    print(sub.head(10)[show].to_string(index=False, float_format="{:.3f}".format))
median = cmp.groupby("model_2", sort=False).distance.median()
print("\nmedian distance to nb68 over all pairs")
print(median.to_string(float_format="{:.3f}".format))

# the 6 pairs that differ most from nb68 (largest distance over the three models)
top = (
    cmp.groupby(["block_a", "mark_a", "block_b", "mark_b"], sort=False)
    .distance.max()
    .sort_values(ascending=False, kind="stable")
    .head(6)
)
pairs = [((ba, ma), (bb, mb)) for ba, ma, bb, mb in top.index]
fig = pl.compare_interaction(models, pairs, hard_core=HARD_CORE)
# the figure's legend sits on top; the title goes with it, not into a suptitle
fig.legends[0].set_title(f"{SECTION}: the 6 pairs that differ most from nb68 (seed 0)",
                         prop={"size": 10})  # fmt: skip
(OUT / "plots").mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "plots" / "compare_interaction.png", dpi=150)
plt.close(fig)
print(f"\nwrote {OUT / 'plots' / 'compare_interaction.png'}")
