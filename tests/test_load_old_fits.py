"""Fits saved before the v0.2.0 defaults load unchanged.

v0.2.0 changed defaults that a saved file did not always store: the
reconstruction weight (now ``9 / F`` by default) and ``private_dims`` (now
``{"microbe": 16}`` with a block ``"microbe"``). `Smalti.load` fills in the
defaults of the time of saving. Here, for one fit of every kind on disk:

- the settings of the loaded model are those of the file (or the old defaults
  where the file has none);
- the validation PNLL of the loaded model equals the one the trace recorded at
  the selected epoch, so the loaded model is the fitted one.

Skipped for files that are not on disk (they are not in git).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "NB68 era (no latent_defaults), latent": "studies/latent/out/fits/A1_s0.pt",
    "NB68 era, region": "studies/latent/out/fits/R_s0.pt",
    "latent, no recon weight stored": "studies/latent/out/nodens/fits/D_s0.pt",
    "latent, R = 40 µm": "studies/scales/out/fits/L_R40_s0.pt",
    "final_l800 (poster)": "studies/genes/out/fits_final_l800/Genes_final_l800_seed0.pt",
    "tumour E514 (common)": "studies/tumour/out/fits_common/GSM9456848_common_seed0.pt",
    "G511 (poster)": "studies/tumour/out/fits_common/GSM9247063_common_g511_seed0.pt",
    "E514 (poster)": "studies/tumour/out/fits_common/GSM9456848_common_g511_seed0.pt",
}
NB68 = {"mark_siren_w0": 5.0, "mark_ce_weight": 20.0, "class_balanced": True}


@pytest.mark.slow
@pytest.mark.parametrize("kind", list(FILES))
def test_old_fit_loads_unchanged(kind):
    from smalti import Smalti

    path = ROOT / FILES[kind]
    if not path.exists():
        pytest.skip(f"no file {path}")
    raw = torch.load(path, weights_only=True)["settings"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti.load(path)

    assert sm.intensity_kind == raw["intensity"]
    assert sm.basis.r_max == raw["basis"]["r_max"]
    assert sm.basis.centres.tolist() == raw["basis"]["centres"]
    if raw["hard_core"] is None:
        assert sm.hard_core is None
    else:
        assert dict(sm.hard_core.r0) == raw["hard_core"]["r0"]
    if raw["intensity"] == "latent":
        term = sm.model.intensity.terms[0]
        kw = raw["latent_kw"]
        defaults = raw.get("latent_defaults", NB68)
        recon = kw.get("weights", {}).get("recon", 1.0)  # the old default: 1
        assert term.loss_weights["recon"] == recon
        assert term.private_dims == kw.get("private_dims", {})  # the old default: none
        assert term.mark_ce_weight == kw.get("mark_ce_weight", defaults["mark_ce_weight"])
        assert term.class_balanced == kw.get("class_balanced", defaults["class_balanced"])

    trace = sm.trace_
    best = float(trace.loc[trace.best, "nll_val"].iloc[0])
    assert sm.pnll()["val"] == pytest.approx(best, rel=1e-9, abs=0)
