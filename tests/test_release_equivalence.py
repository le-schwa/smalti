"""The release API reproduces the poster model (ml4spatialbio, ``final_l800``).

Two ways to the same model on the reference section GSM8516368, seed 0:

- **old**: the configuration of ``studies/genes/run_final_l800.py`` as it was
  for the poster, written out literally, on the stored gene input
  ``studies/genes/out/covariates_genes_final_l800.npz``;
- **new**: `smalti.pp.expression_field` (through ``examples/ntekas/genes.py``)
  and the v0.2.0 defaults: ``Smalti(pattern, domain, support,
  covariates=..., split=part_ref, seed=0, latent_kw={"mark_siren_w0": 5.0})``,
  the only argument being the SIREN mark net of the poster (the default is tanh).

They must give the same covariates, the same settings and, after a few epochs,
the same parameters. On the tumour section E514, ``hard_core="auto"`` must give
the 7.6 µm of ``studies/tumour/run_common.py``. Skipped without the Ntekas data,
the cell-level counts of st-analysis or the stored gene input.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NTEKAS = ROOT / "examples" / "ntekas"
STORED = ROOT / "studies" / "genes" / "out" / "covariates_genes_final_l800.npz"
CELL_HOST = ROOT.parent / "st-analysis" / "data" / "processed" / "GSM8516368_cell_host.h5ad"
EPOCHS = 3


def _need(path: Path, what: str) -> None:
    if not path.exists():
        pytest.skip(f"no {what} ({path})")


@pytest.mark.slow
def test_release_api_gives_the_poster_model():
    _need(ROOT / "data" / "ntekas" / "GSM8516368_points_ref.parquet", "Ntekas data")
    _need(CELL_HOST, "cell-level counts")
    _need(STORED, "stored gene input")
    anndata = pytest.importorskip("anndata")
    import torch

    sys.path.insert(0, str(NTEKAS))
    from evaluate import SUPPORT, load_data
    from genes import gene_input

    from smalti import Smalti
    from smalti.model import RadialBasis, quadrature
    from smalti.pp import Covariates

    pp, domain, split = load_data()
    quad = quadrature(domain, split.fit, SUPPORT, spacing_um=20.0)

    with np.load(STORED) as z:
        old_cov = Covariates(z["values"], tuple(str(n) for n in z["names"]), quad)
    new_cov = gene_input(anndata.read_h5ad(CELL_HOST), quad, domain, split.fit)
    assert new_cov.names == old_cov.names
    np.testing.assert_array_equal(new_cov.values, old_cov.values)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        old = Smalti(pp, domain, SUPPORT, intensity="latent", covariates=old_cov,
                     latent_kw={"mark_siren_w0": 5.0, "private_dims": {"microbe": 16},
                                "private_hidden": (32,),
                                "weights": {"recon": 9 / old_cov.n_channels}},
                     hard_core={"cell": 8.4}, split=split, seed=0,
                     basis=RadialBasis.quadratic(90.0, 8), trend_scale_um=None)  # fmt: skip
        new = Smalti(pp, domain, SUPPORT, covariates=new_cov, split=split, seed=0,
                     latent_kw={"mark_siren_w0": 5.0})

    # the same configuration
    t_old, t_new = old.model.intensity.terms[0], new.model.intensity.terms[0]
    assert t_new.loss_weights == t_old.loss_weights
    for attr in ("latent_dim", "hidden", "ground_hidden", "mark_hidden", "mark_siren_w0",
                 "mc_samples", "private_dims", "private_hidden", "mark_ce_weight",
                 "class_balanced", "seed"):  # fmt: skip
        assert getattr(t_new, attr) == getattr(t_old, attr), attr
    np.testing.assert_array_equal(new.basis.centres, old.basis.centres)
    np.testing.assert_array_equal(new.basis.widths, old.basis.widths)
    assert new.basis.r_max == old.basis.r_max
    assert new.trend_scale_um is None and old.trend_scale_um is None
    assert (new.saturation.bound, new.saturation.mode) == (
        old.saturation.bound,
        old.saturation.mode,
    )
    assert new.calib_weight == old.calib_weight
    assert new.interaction_kind == old.interaction_kind == "embedding"
    assert new.intensity_kind == old.intensity_kind == "latent"
    assert dict(new.hard_core.r0) == dict(old.hard_core.r0) == {"cell": 8.4}
    assert new.hard_core.penalty == old.hard_core.penalty
    assert new.spacing_um == old.spacing_um

    def params(sm):
        return {k: v.detach().clone() for k, v in sm.model.state_dict().items()}

    p_old, p_new = params(old), params(new)
    assert p_old.keys() == p_new.keys()
    for k in p_old:
        assert torch.equal(p_old[k], p_new[k]), f"initial {k}"

    # the same parameters after a few epochs
    old.fit(epochs=EPOCHS, early_stopping=False)
    new.fit(epochs=EPOCHS, early_stopping=False)
    p_old, p_new = params(old), params(new)
    for k in p_old:
        assert torch.equal(p_old[k], p_new[k]), f"after {EPOCHS} epochs: {k}"


@pytest.mark.slow
def test_hard_core_auto_on_e514():
    import json

    import pandas as pd

    from smalti import Domain, PointPattern, Smalti

    data = ROOT / "data" / "ntekas"
    _need(data / "GSM9456848_points_ref.parquet", "E514 export")
    df = pd.read_parquet(data / "GSM9456848_points_ref.parquet")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = PointPattern.from_dataframe(df, "x_um", "y_um", "mark", block="block")
    with np.load(data / "GSM9456848_domain.npz") as z:
        domain = Domain.from_labels(z["labels"], px_um=float(z["px_um"]), origin=tuple(z["origin"]),
                                    names={int(k): v for k, v in json.loads(str(z["names"])).items()})  # fmt: skip
    support = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sm = Smalti(pp, domain, support, seed=0)
    assert dict(sm.hard_core.r0) == {"cell": 7.6}
    assert any("7.6 µm instead of 8.4" in str(w.message) for w in caught)
