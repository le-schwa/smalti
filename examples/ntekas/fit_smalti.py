"""The fits of ``fit_latent.py --interaction embedding``, through `smalti.Smalti`.

Same data, reference split (``part_ref``), support, quadrature, hard core,
saturation, basis, lr, epochs and seeds; three fits: Region (linear), Region
(embedding) and Latent-rec (embedding, with the private microbe columns of the
reference and the 11 nb68 covariates of ``out/covariates_ref_nb68.npz``, density
channels included, as the saved fits). The PNLL is
compared with the models ``fit_latent.py`` saved (``out/model_region.pt``,
``out/model_region_emb.pt``, ``out/model_latent_rec_emb.pt``), evaluated here on
the same designs:

    uv run python examples/ntekas/fit_smalti.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import latent_covariates
import numpy as np
import pandas as pd
import torch

from smalti import LATENT_NB68, Domain, PointPattern, Smalti
from smalti.model import RadialBasis
from smalti.pp import Split

SECTION = "GSM8516368"
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
FRACS = {"fit": 0.5, "val": 0.2, "test": 0.3}

# -- data ------------------------------------------------------------------------- #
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


# -- the analysis ------------------------------------------------------------------- #
common = {
    "support": {"cell": "tissue", "microbe": ["tissue", "lumen"]},
    "hard_core": {"cell": 8.4},
    "split": split,
    "basis": RadialBasis.quadratic(120.0, 8),  # smalti 0.1, as the saved models
}
setups = {
    "Region (linear)": ({"interaction": "linear"}, "model_region.pt"),
    "Region (embedding)": ({}, "model_region_emb.pt"),
    "Latent-rec (embedding)": (
        {
            "intensity": "latent",
            "covariates": covariates,
            "latent_kw": LATENT_NB68 | {"private_dims": {"microbe": 16}, "private_hidden": (32,)},
        },
        "model_latent_rec_emb.pt",
    ),
}
rows = {}
for label, (kw, saved) in setups.items():
    sm = Smalti(pp, domain, **common, **kw)
    t = time.perf_counter()
    sm.fit()
    seconds = time.perf_counter() - t
    print(f"\n{sm}\n  {seconds:.1f} s")

    # fit_latent.py's saved model, on the same designs
    fitted = {k: v.detach().clone() for k, v in sm.model.state_dict().items()}
    ours = sm.pnll()
    sm.model.load_state_dict(torch.load(OUT / saved))
    ref = sm.pnll()
    same = all(torch.equal(fitted[k], v) for k, v in sm.model.state_dict().items())
    best = int(sm.trace_.epoch[sm.trace_.best].iloc[0])
    rows[label] = {
        **{f"{k} Smalti": v for k, v in ours.items()},
        **{f"{k} fit_latent": v for k, v in ref.items()},
        "max |diff|": max(abs(ours[k] - ref[k]) for k in ours),
        "same parameters": same,
        "best epoch": best,
        "run time (s)": seconds,
    }

table = pd.DataFrame(rows).T
print("\nPNLL per point (cell hard core, saturation; latent at the posterior mean)")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(
        table.to_string(
            formatters={
                **{
                    c: "{:.5f}".format for c in table.columns if " Smalti" in c or "fit_latent" in c
                },
                "max |diff|": "{:.1e}".format,
                "run time (s)": "{:.1f}".format,
            }
        )
    )
