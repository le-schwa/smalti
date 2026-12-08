"""Tests of `smalti.pp.expression_field` and of the defaults of the final model (synthetic data)."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model import RadialBasis, quadrature
from smalti.pp import ARTEFACT_PATTERNS, expression_field

anndata = pytest.importorskip("anndata")

VOCAB = (("cell", "a"), ("cell", "b"), ("microbe", "m"))
GENES = ["G1", "G2", "MT-CO1", "Gm123", "RARE", "G3"]


def rectangle(width=200, height=100, px=1.0) -> Domain:
    """Lumen (label 2) in x < width / 2, tissue (label 1) in x >= width / 2."""
    labels = np.ones((int(height / px), int(width / px)), dtype=np.int64)
    labels[:, : labels.shape[1] // 2] = 2
    return Domain.from_labels(labels, px_um=px, names={1: "tissue", 2: "lumen"})


def make(xy, mark) -> PointPattern:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PointPattern(np.asarray(xy, dtype=float).reshape(-1, 2), np.asarray(mark), VOCAB)


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    n = 30
    xy = np.column_stack([rng.uniform(100, 200, n), rng.uniform(0, 100, n)]).round(3)
    mark = np.array([0, 1] * (n // 2))
    microbes = np.array([[20.0, 50.0], [40.0, 30.0]])
    cells = make(np.vstack([xy, microbes]), np.concatenate([mark, [2, 2]]))
    counts = rng.poisson(3.0, (n, len(GENES))).astype(np.float64)
    counts[:, GENES.index("RARE")] = 0
    counts[0, GENES.index("RARE")] = 5  # expressed in 1 of 30 cells
    order = rng.permutation(n)  # AnnData rows in another order than the cells
    adata = anndata.AnnData(
        X=sparse.csr_matrix(counts[order]),
        var=pd.DataFrame(index=GENES),
        obsm={"spatial": xy[order]},
    )
    domain = rectangle()
    quad = quadrature(domain, cells, {"cell": "tissue", "microbe": ["tissue", "lumen"]},
                      spacing_um=10.0)  # fmt: skip
    return adata, quad, domain, cells, counts, xy, mark


def by_hand(counts, xy, mark, quad, domain, keep, sd):
    """The steps of the docstring, written out directly."""
    total = counts[:, keep].sum(axis=1)
    use = [g for g in keep if (counts[:, g] > 0).mean() >= 0.05]
    x = np.log1p(1e4 * counts[:, use] / total[:, None])
    r = x.copy()
    for t in np.unique(mark):
        r[mark == t] -= x[mark == t].mean(axis=0)
    label = domain.label_at(quad.xy)
    out = np.zeros((len(quad.xy), len(use)))
    for code, name in domain.names.items():
        at = label == code
        d2 = ((quad.xy[at, None, :] - xy[None]) ** 2).sum(-1)
        k = np.exp(-0.5 * d2 / sd[name] ** 2)
        v = (k @ r) / k.sum(axis=1, keepdims=True)
        out[at] = (v - v.mean(axis=0)) / v.std(axis=0)
    return [GENES[g] for g in use], out


def test_matches_the_steps_by_hand(data):
    adata, quad, domain, cells, counts, xy, mark = data
    sd = {"tissue": 15.0, "lumen": 40.0}
    cov, info = expression_field(adata, quad, domain, cells, region_sd=sd, return_info=True)
    genes, expected = by_hand(counts, xy, mark, quad, domain, list(range(len(GENES))), sd)
    assert cov.names == tuple(f"g:{g}" for g in genes)
    assert "g:RARE" not in cov.names  # 1 / 30 < 5 %
    np.testing.assert_allclose(cov.values, expected, rtol=1e-10, atol=1e-10)
    assert info["n_cells"] == 30 and set(info["n_nodes"]) == {"tissue", "lumen"}


def test_total_is_taken_after_the_artefact_filter_and_before_min_frac(data):
    adata, quad, domain, cells, counts, xy, mark = data
    sd = {"tissue": 15.0, "lumen": 40.0}
    cov, info = expression_field(adata, quad, domain, cells, region_sd=sd, exclude_artefacts=True,
                                 exclude_genes=["G3"], return_info=True)  # fmt: skip
    assert info["removed"]["mitochondrial"] == ["MT-CO1"]
    assert info["removed"]["pseudogene Gm"] == ["Gm123"]  # case-insensitive
    assert info["removed"]["exclude_genes"] == ["G3"]
    keep = [GENES.index(g) for g in ("G1", "G2", "RARE")]  # RARE counts in total, then drops
    genes, expected = by_hand(counts, xy, mark, quad, domain, keep, sd)
    assert genes == ["G1", "G2"] and cov.names == ("g:G1", "g:G2")
    np.testing.assert_allclose(cov.values, expected, rtol=1e-10, atol=1e-10)


def test_patterns_are_off_by_default_and_case_sensitive(data):
    adata, quad, domain, cells, *_ = data
    sd = {"tissue": 15.0, "lumen": 40.0}
    cov = expression_field(adata, quad, domain, cells, region_sd=sd, exclude_patterns=["^mt-"])
    assert "g:MT-CO1" in cov.names and "g:Gm123" in cov.names
    cov = expression_field(
        adata, quad, domain, cells, region_sd=sd, exclude_patterns={"mt": "^MT-"}
    )
    assert "g:MT-CO1" not in cov.names
    assert set(ARTEFACT_PATTERNS) >= {"mitochondrial", "rRNA", "rRNA 5S", "snoRNA"}


def test_errors(data):
    adata, quad, domain, cells, *_ = data
    with pytest.raises(ValueError, match="none of the regions"):
        expression_field(adata, quad, domain, cells, region_sd={"tissue": 15.0})
    with pytest.raises(ValueError, match="no region"):
        expression_field(adata, quad, domain, cells, region_sd={"tissue": 15.0, "mucus": 5.0})
    with pytest.raises(ValueError, match="one to one"):
        expression_field(adata[1:], quad, domain, cells, region_sd={"tissue": 1.0, "lumen": 1.0})
    with pytest.raises(ValueError, match="no block"):
        expression_field(adata, quad, domain, cells, region_sd={"tissue": 1.0}, block="host")


def _pattern_with_microbes(cells):
    rng = np.random.default_rng(0)
    xy = np.vstack([cells.xy, np.column_stack([rng.uniform(5, 95, 20), rng.uniform(5, 95, 20)])])
    return make(xy, np.concatenate([cells.mark, np.full(20, 2)]))


def test_defaults_give_the_final_model(data):
    from smalti import Smalti

    adata, _, domain, cells, *_ = data
    pattern = _pattern_with_microbes(cells)
    support = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti(pattern, domain, support, split={"fit": 0.6, "val": 0.4}, seed=0,
                    covariates=lambda q, s: expression_field(
                        _subset(adata, s.fit), q, domain, s.fit,
                        region_sd={"tissue": 15.0, "lumen": 40.0}))  # fmt: skip
    assert sm.intensity_kind == "latent"  # intensity="auto" with covariates
    term = sm.model.intensity.terms[0]
    assert term.loss_weights["recon"] == 9 / sm.covariates.n_channels
    assert term.private_dims == {"microbe": 16} and term.private_hidden == (32,)
    assert sm.basis.r_max == 90.0 and sm.trend_scale_um is None
    np.testing.assert_allclose(sm.basis.centres, RadialBasis.quadratic(90.0, 8).centres)
    assert sm.hard_core is not None  # "auto": the fixture's cells lie closer than 8.4 µm
    assert sm.hard_core.r0["cell"] < min(8.4, pattern.min_distance("cell"))
    assert sm.latent_kw["private_dims"] == {"microbe": 16} and sm.latent_kw["recon_channels"] == 9
    pickle.dumps(sm.latent_kw)


def test_defaults_without_covariates_or_microbes(data):
    from smalti import Smalti

    _, _, domain, cells, *_ = data
    pattern = _pattern_with_microbes(cells)
    support = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti(pattern, domain, support, split={"fit": 0.6, "val": 0.4})
        assert sm.intensity_kind == "region" and sm.latent_kw == {}
        only_microbes = make(pattern.xy[pattern.mark == 2], pattern.mark[pattern.mark == 2])
        sm = Smalti(only_microbes, domain, {"microbe": ["tissue", "lumen"]},
                    split={"fit": 0.6, "val": 0.4})  # fmt: skip
    assert sm.hard_core is None  # no block "cell"


def _grid_cells(extra):
    """Cells on a 20 µm grid in the tissue, plus the points ``extra`` (alternating types)."""
    gx, gy = np.meshgrid(np.arange(130.0, 200.0, 20.0), np.arange(10.0, 100.0, 20.0))
    xy = np.vstack([np.column_stack([gx.ravel(), gy.ravel()]), extra])
    return make(xy, np.arange(len(xy)) % 2)


@pytest.mark.parametrize(
    ("gap", "r0", "message"),
    [(25.0, 8.4, None), (7.66, 7.6, "7.6 µm instead of 8.4"), (8.0, 7.9, "7.9 µm")],
)
def test_hard_core_auto(gap, r0, message):
    from smalti import Smalti

    domain = rectangle()
    pattern = _grid_cells([[101.0, 1.0], [101.0 + gap, 1.0]])
    support = {"cell": "tissue"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if message is None:
            sm = Smalti(pattern, domain, support, split={"fit": 0.6, "val": 0.4})
    if message is not None:
        with pytest.warns(UserWarning, match=message):
            sm = Smalti(pattern, domain, support, split={"fit": 0.6, "val": 0.4})
    assert dict(sm.hard_core.r0) == {"cell": r0}


def test_hard_core_none_and_explicit():
    from smalti import Smalti

    domain = rectangle()
    pattern = _grid_cells([[101.0, 1.0], [108.66, 1.0]])
    support = {"cell": "tissue"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert Smalti(pattern, domain, support, split={"fit": 0.6, "val": 0.4},
                      hard_core=None).hard_core is None  # fmt: skip
        sm = Smalti(pattern, domain, support, split={"fit": 0.6, "val": 0.4},
                    hard_core={"cell": 5.0})  # fmt: skip
    assert dict(sm.hard_core.r0) == {"cell": 5.0}


def _subset(adata, fit):
    """The AnnData rows of the cells in ``fit`` (all rows hold cells of the fixture)."""
    is_cell = fit.point_block == fit.blocks.index("cell")
    key = {tuple(p) for p in np.asarray(fit.xy[is_cell])}
    rows = [i for i, p in enumerate(np.asarray(adata.obsm["spatial"])) if tuple(p) in key]
    return adata[rows]


def test_recon_weight_rule(data):
    from smalti.model import Latent
    from smalti.pp import Covariates

    _, quad, *_ = data
    cov = Covariates(np.random.default_rng(0).normal(size=(len(quad.xy), 4)), list("abcd"), quad)
    assert Latent(cov).loss_weights["recon"] == 9 / 4  # default recon_channels=9
    assert Latent(cov, recon_channels=2).loss_weights["recon"] == 2 / 4
    assert Latent(cov, recon_channels=None).loss_weights["recon"] == 1.0
    assert Latent(cov, weights={"recon": 0.3}).loss_weights["recon"] == 0.3  # explicit wins
    with pytest.raises(ValueError, match="not both"):
        Latent(cov, recon_channels=9, weights={"recon": 1.0})
