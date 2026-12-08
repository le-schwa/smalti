"""The size-relative interaction heatmap of the workshop paper (Fig. 2c), with smalti.

1. A rebuild of Fig. 2c without fitting: the curves of the five microbe
   subsampling draws of st-analysis's nb76 fit
   (``st-analysis/results/nb76/interaction_phi.parquet``: one row per draw
   ``label`` mic_seed0..mic_seed4, unordered pair and distance ``r_um``, 2 to
   120 µm in steps of 2, 595 pairs of 34 types ``"cell:<mark>"`` /
   ``"mic:<mark>"``; ``phi`` before hard core and saturation), the sizes of
   ``_size_relative.sizes("GSM8516368")`` (median radius of gyration per cell
   type from ``results/baseline/GSM8516368/cells.parquet``; 2 µm for every
   microbe, the bin resolution) and ``interaction_strength(draws, sizes=...,
   window=(1, 5))``. Compared with the CSV of ``plot_size_relative_integral.py``
   (``results/nb76/GSM8516368_size_relative_integral.csv``) and written to
   ``out/plots/interaction_heatmap_nb76.png``.
2. The same heatmap for smalti's Region (embedding) fit (the saved model, one
   fit, so without stars): ``out/plots/interaction_heatmap_region_emb.png``.
3. The same for Latent-rec (embedding), where the intensity is learned too
   (``out/model_latent_rec_emb.pt``):
   ``out/plots/interaction_heatmap_latent_rec_emb.png``.

    uv run python examples/ntekas/interaction_heatmap.py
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
from smalti.model import RadialBasis
from smalti.pp import Split

SECTION = "GSM8516368"
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
ST = HERE.parents[2] / "st-analysis"
NB76_PHI = ST / "results" / "nb76" / "interaction_phi.parquet"
NB76_CSV = ST / "results" / "nb76" / f"{SECTION}_size_relative_integral.csv"
CELLS = ST / "results" / "baseline" / SECTION / "cells.parquet"
FRACS = {"fit": 0.5, "val": 0.2, "test": 0.3}
BLOCK = {"cell": "cell", "mic": "microbe"}
MICROBE_UM = 2.0  # the bin resolution, not a measured bacterium (as st-analysis)
WINDOW = (1.0, 5.0)


def to_curves(raw: pd.DataFrame) -> pd.DataFrame:
    """nb76 rows ("cell:<mark>", "mic:<mark>", r_um) in the format of compare.curves."""
    a = raw.mark_a.str.split(":", n=1, expand=True)
    b = raw.mark_b.str.split(":", n=1, expand=True)
    return compare.curves(
        pd.DataFrame(
            {
                "block_a": a[0].map(BLOCK),
                "mark_a": a[1],
                "block_b": b[0].map(BLOCK),
                "mark_b": b[1],
                "r": raw.r_um.to_numpy(),
                "phi": raw.phi.to_numpy(),
            }
        )
    )


# -- 1. nb76, five draws ------------------------------------------------------------ #
raw = pd.read_parquet(NB76_PHI)
labels = sorted(raw.label.unique())
draws = [to_curves(raw[raw.label == lb]) for lb in labels]
print(f"nb76: {len(labels)} draws {labels}, {draws[0].groupby(['mark_a', 'mark_b']).ngroups} "
      f"pairs, r {draws[0].r.min():g} to {draws[0].r.max():g} µm")  # fmt: skip

r_gyr = pd.read_parquet(CELLS).groupby("celltype", observed=True).r_gyr.median()
sizes = {("cell", str(k)): float(v) for k, v in r_gyr.items()} | {"microbe": MICROBE_UM}
table = compare.interaction_strength(draws, sizes=sizes, window=WINDOW)
print(f"size_sum {table.size_sum.min():.2f} to {table.size_sum.max():.2f} µm, so the window "
      f"is {table.r_lo.min():.1f} to {table.r_hi.max():.1f} µm depending on the pair")  # fmt: skip

# against st-analysis's own numbers
ref = pd.read_csv(NB76_CSV)
for side in ("a", "b"):
    parts = ref[f"mark_{side}"].str.split(":", n=1, expand=True)
    ref[f"block_{side}"], ref[f"mark_{side}"] = parts[0].map(BLOCK), parts[1]
ref["key"] = [compare._key((ba, ma), (bb, mb))
              for ba, ma, bb, mb in zip(ref.block_a, ref.mark_a, ref.block_b, ref.mark_b)]  # fmt: skip
table["key"] = [compare._key((ba, ma), (bb, mb)) for ba, ma, bb, mb in
                zip(table.block_a, table.mark_a, table.block_b, table.mark_b)]  # fmt: skip
both = table.merge(ref[["key", "size_sum", "I_rel", "sem", "t"]], on="key", suffixes=("", "_st"))
print(f"\nagainst st-analysis ({NB76_CSV.name}): {len(both)} of {len(table)} pairs matched")
for ours, theirs in (("size_sum", "size_sum_st"), ("mean", "I_rel"), ("sem", "sem_st"),
                     ("t", "t_st")):  # fmt: skip
    d = np.abs(both[ours] - both[theirs])
    rel = d / np.abs(both[theirs]).clip(lower=1e-12)
    print(f"  max |{ours} - st-analysis| = {d.max():.3g} (relative {rel.max():.3g})")
counts = table.stars.value_counts()
print(
    f"\nstars (BH over {len(table)} pairs): *** {counts.get('***', 0)}, "
    f"** {counts.get('**', 0)}, * {counts.get('*', 0)}; q < 0.05: {(table.q < 0.05).sum()}"
)

(OUT / "plots").mkdir(parents=True, exist_ok=True)
ax = pl.interaction_heatmap(table.drop(columns="key"))
ax.figure.savefig(OUT / "plots" / "interaction_heatmap_nb76.png", dpi=170)
plt.close(ax.figure)
print(f"wrote {OUT / 'plots' / 'interaction_heatmap_nb76.png'}")

# -- 2. smalti Region (embedding), one fit ------------------------------------------- #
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
sm.model.load_state_dict(torch.load(OUT / "model_region_emb.pt"))
ax = sm.pl.interaction_heatmap(sizes=sizes, window=WINDOW, stars=False)
ax.figure.savefig(OUT / "plots" / "interaction_heatmap_region_emb.png", dpi=170)
plt.close(ax.figure)
print(f"wrote {OUT / 'plots' / 'interaction_heatmap_region_emb.png'}")


# -- 3. smalti Latent-rec (embedding), one fit: intensity and interaction learned -- #
def covariates(quad, split):
    # the 11 nb68 channels, density included: the saved reference fits were fitted
    # on them (reproduction only; the default is without, see latent_covariates.py)
    return latent_covariates.covariates(quad, split, with_density=True)


sm = Smalti(pp, domain, support={"cell": "tissue", "microbe": ["tissue", "lumen"]},
            hard_core={"cell": 8.4}, split=split, intensity="latent", covariates=covariates,
            latent_kw=LATENT_NB68 | {"private_dims": {"microbe": 16}, "private_hidden": (32,)},
            basis=RadialBasis.quadratic(120.0, 8))  # smalti 0.1, as the saved model  # fmt: skip
sm.model.load_state_dict(torch.load(OUT / "model_latent_rec_emb.pt"))
ax = sm.pl.interaction_heatmap(sizes=sizes, window=WINDOW, stars=False)
ax.figure.savefig(OUT / "plots" / "interaction_heatmap_latent_rec_emb.png", dpi=170)
plt.close(ax.figure)
print(f"wrote {OUT / 'plots' / 'interaction_heatmap_latent_rec_emb.png'}")
