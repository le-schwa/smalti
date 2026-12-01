"""`smalti.tl`: the trend at the nodes, the latent embedding and its clusters."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from test_smalti import EPOCHS, smalti

from smalti import tl

pytest.importorskip("sklearn")


@pytest.fixture(scope="module")
def region():
    sm = smalti(interaction="linear")
    sm.fit(EPOCHS, early_stopping=False)
    return sm


@pytest.fixture(scope="module")
def latent():
    sm = smalti(intensity="latent", latent_kw={"latent_dim": 2, "hidden": (8,),
                "ground_hidden": (8,), "mark_hidden": (8,), "mc_samples": 2,
                "private_dims": {"microbe": 2}, "private_hidden": (4,)})  # fmt: skip
    sm.fit(EPOCHS, early_stopping=False)
    return sm


def _types(sm):
    return list(sm.split.fit.vocab)


def test_fields_match_the_intensity(region):
    f = region.fields()
    quad, intensity = region.quad, region.model.intensity
    region.model.eval()
    with torch.no_grad():
        want = intensity.log_lambda_inputs(intensity.inputs(quad.xy)).numpy()
    vocab = _types(region)
    got = f[[f"log_lambda:{b}:{m}" for b, m in vocab]].to_numpy()
    np.testing.assert_array_equal(np.isnan(got), ~np.isfinite(want))
    np.testing.assert_allclose(got[np.isfinite(want)], want[np.isfinite(want)])
    np.testing.assert_array_equal(f[["x", "y"]].to_numpy(), quad.xy)
    assert f.attrs["spacing_um"] == quad.spacing_um and f.attrs["scale"] == "fit"
    # the cells live in "a" only: NaN in "b", for log lambda, total, shares and dominant
    in_b = (f.compartment == "b").to_numpy()
    assert in_b.any()
    cell_cols = [c for c in f.columns if c.startswith(("log_lambda:cell:", "p:cell:"))]
    assert f.loc[in_b, cell_cols].isna().all().all()
    assert f.loc[in_b, "total:cell"].isna().all() and f.loc[in_b, "dominant:cell"].isna().all()


def test_shares_total_and_dominant(region):
    f = region.fields()
    for block in ("cell", "microbe"):
        marks = [m for b, m in _types(region) if b == block]
        p = f[[f"p:{block}:{m}" for m in marks]].to_numpy()
        lam = np.exp(f[[f"log_lambda:{block}:{m}" for m in marks]].to_numpy())
        ok = np.isfinite(f[f"total:{block}"].to_numpy())
        np.testing.assert_allclose(p[ok].sum(axis=1), 1.0)
        np.testing.assert_allclose(f[f"total:{block}"][ok], lam[ok].sum(axis=1))
        best = np.array(marks, dtype=object)[np.argmax(p[ok], axis=1)]
        assert (f[f"dominant:{block}"][ok].to_numpy() == best).all()


def test_region_model_is_constant_per_compartment(region):
    f = region.fields()
    num = [c for c in f.columns if c.startswith(("log_lambda:", "total:", "p:"))]
    for _, g in f.groupby("compartment"):
        spread = g[num].max() - g[num].min()
        assert (spread.fillna(0.0) < 1e-12).all()


def test_scale_full(region):
    fit, full = region.fields(), region.fields(scale="full")
    col = "log_lambda:microbe:x"
    np.testing.assert_allclose(full[col] - fit[col], region.split.offset("full"))
    np.testing.assert_allclose(full["p:microbe:x"], fit["p:microbe:x"])
    with pytest.raises(ValueError, match="scale"):
        region.fields(scale="test")


def test_latent_z_is_the_posterior_mean(latent):
    f = latent.fields()
    term = latent.model.intensity.terms[0]
    z = f[[c for c in f.columns if c.startswith("z_")]].to_numpy()
    np.testing.assert_allclose(z, term.posterior_mean())
    assert [c for c in f.columns if c.startswith("z_")] == [
        "z_shared_0", "z_shared_1", "z_microbe_0", "z_microbe_1"
    ]  # fmt: skip
    latent.model.train()
    np.testing.assert_allclose(latent.fields()["z_shared_0"], f["z_shared_0"])  # eval inside
    assert latent.model.training  # and the mode is restored
    latent.model.eval()


def test_no_latent_field_errors(region):
    with pytest.raises(ValueError, match="no latent field"):
        region.latent_clusters(on="z")
    with pytest.raises(ValueError, match="no latent field"):
        tl.latent_umap(region)


# ----------------------------------------------------------------------
# clusters


def toy_fields(seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Three blobs along z0 (the PC1): true order of the means -4, 0, 5."""
    rng = np.random.default_rng(seed)
    centres = np.array([[5.0, 0.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    which = np.repeat([0, 1, 2], [40, 60, 50])
    z = centres[which] + rng.normal(0, 0.4, (len(which), 3))
    z[:, 2] = rng.normal(0, 0.05, len(which))  # a dead dimension (sd < 0.2)
    f = pd.DataFrame({"x": np.arange(len(which)) * 10.0, "y": 0.0,
                      "compartment": np.where(which == 1, "lumen", "tissue")})  # fmt: skip
    for k in range(3):
        f[f"z_shared_{k}"] = z[:, k]
    f.attrs = {"spacing_um": 10.0}
    expected = np.array([2, 0, 1])[which]  # renumbered by the mean on PC1
    return f, expected


@pytest.mark.parametrize("on", ["z", "gmm"])
def test_clusters_are_numbered_along_pc1(on):
    f, expected = toy_fields()
    labels, table = tl.latent_clusters(f, k=3, on=on)
    np.testing.assert_array_equal(labels, expected)
    assert list(table.cluster) == [0, 1, 2]
    assert (np.diff(table.pc1_mean) > 0).all()
    assert list(table.n_nodes) == [60, 50, 40]
    assert table.loc[0, "share:lumen"] == 1.0 and table.loc[1, "share:tissue"] == 1.0
    assert table.area_mm2.iloc[0] == pytest.approx(60 * 100 / 1e6)


def test_clusters_on_a_given_embedding():
    f, expected = toy_fields()
    emb = f[["z_shared_0", "z_shared_1"]].to_numpy() * 3  # any 2-D map of the nodes
    labels, _ = tl.latent_clusters(f, k=3, embedding=emb)
    np.testing.assert_array_equal(labels, expected)
    idx = np.arange(0, 150, 2)
    sub, _ = tl.latent_clusters(f, k=3, embedding=(emb[idx], idx))
    assert (sub[1::2] == -1).all()
    np.testing.assert_array_equal(sub[idx], expected[idx])
    with pytest.raises(ValueError, match="on must"):
        tl.latent_clusters(f, on="dbscan")


def test_cluster_agreement():
    a = np.array([0, 0, 1, 1, 2, 2])
    assert tl.cluster_agreement(a, np.array([2, 2, 0, 0, 1, 1])) == pytest.approx(1.0)
    assert tl.cluster_agreement(a, np.array([0, 1, 0, 1, 0, 1])) < 0.1
    assert tl.cluster_agreement(np.r_[a, -1], np.r_[a[::-1] * 0 + a, 3]) == pytest.approx(1.0)


def test_umap_shape_subsample_and_reproducibility():
    pytest.importorskip("umap")
    f, _ = toy_fields()
    emb = tl.latent_umap(f, n_neighbors=10, seed=1)
    assert emb.shape == (150, 2)
    again = tl.latent_umap(f, n_neighbors=10, seed=1)
    np.testing.assert_array_equal(emb, again)  # random_state: one thread, reproducible
    sub, idx = tl.latent_umap(f, n_neighbors=10, subsample=60)
    assert sub.shape == (60, 2) and idx.shape == (60,) and (np.diff(idx) > 0).all()


def test_latent_umap_and_clusters_of_a_smalti(latent):
    pytest.importorskip("umap")
    emb = latent.latent_umap(n_neighbors=10)
    labels, table = latent.latent_clusters(k=3, embedding=emb)
    assert emb.shape == (latent.quad.n_nodes, 2) and labels.shape == (latent.quad.n_nodes,)
    assert table.n_nodes.sum() == latent.quad.n_nodes
