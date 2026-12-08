"""Bin basis and free-form interaction (the ablation of the radial basis)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from smalti import PointPattern
from smalti.model import (
    BinBasis,
    EmbeddingInteraction,
    FreeFormInteraction,
    RadialBasis,
    neighbour_sums,
)

VOCAB = [("cell", "a"), ("cell", "b"), ("microbe", "m")]


def pattern(n=300, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 200, size=(n, 2))
    mark = rng.integers(0, len(VOCAB), size=n)
    return PointPattern(xy, mark, VOCAB)


def test_bins_tile_and_classify():
    b = RadialBasis.bins(90.0, 24)
    assert isinstance(b, BinBasis) and b.n_basis == 24
    np.testing.assert_allclose(b.lower[1:], b.upper[:-1])
    r = np.array([0.0, 3.749, 3.75, 89.99, 90.0, 90.01, -1.0])
    v = b(r)
    assert v.sum(axis=1).tolist() == [1, 1, 1, 1, 1, 0, 0]
    assert v.argmax(axis=1)[:5].tolist() == [0, 0, 1, 23, 23]
    with pytest.raises(ValueError):
        BinBasis(np.array([1.0, 4.0]), np.array([1.0, 1.0]), 5.0)  # gap between the bins


def test_bin_sums_are_brute_force_counts():
    pp = pattern()
    b = RadialBasis.bins(40.0, 8)
    nb = neighbour_sums(pp.xy, pp, b, exclude_zero=True).dense()
    d = np.linalg.norm(pp.xy[:, None] - pp.xy[None], axis=-1)
    edges = np.append(b.lower, b.r_max)
    for i in range(0, len(pp.xy), 37):
        for t in range(len(VOCAB)):
            r = d[i][(pp.mark == t) & (d[i] > 1e-9) & (d[i] <= b.r_max)]
            k = np.minimum(np.searchsorted(edges, r, side="right") - 1, b.n_basis - 1)
            np.testing.assert_array_equal(nb[i, :, t], np.bincount(k, minlength=b.n_basis))


def test_free_form_starts_at_zero_and_is_symmetric():
    ff = FreeFormInteraction(VOCAB, RadialBasis.bins(90.0, 45), seed=3)
    assert float(ff.theta().detach().abs().max()) == 0.0
    with torch.no_grad():  # move away from zero to test symmetry
        for p in ff.parameters():
            p.add_(0.3 * torch.randn_like(p))
    th = ff.theta().detach()
    torch.testing.assert_close(th, th.transpose(1, 2))
    prof = ff.profile(np.linspace(0, 100, 51))
    np.testing.assert_allclose(prof, prof.transpose(0, 2, 1), atol=1e-6)
    assert np.all(prof[np.linspace(0, 100, 51) > 90] == 0)


def test_profile_matches_theta_at_bin_centres():
    b = RadialBasis.bins(90.0, 45)
    ff = FreeFormInteraction(VOCAB, b, seed=1)
    with torch.no_grad():
        for p in ff.parameters():
            p.add_(0.2 * torch.randn_like(p))
    np.testing.assert_allclose(ff.profile(b.centres), ff.theta().detach().numpy(), atol=1e-6)


def test_capacity_matched_to_the_embedding_interaction():
    vocab = [("cell", f"c{i}") for i in range(21)] + [("microbe", f"m{i}") for i in range(13)]
    emb = EmbeddingInteraction(vocab, RadialBasis.quadratic(90.0, 8))
    ff = FreeFormInteraction(vocab, RadialBasis.bins(90.0, 45))
    assert emb.n_free == 1080
    assert abs(ff.n_free / emb.n_free - 1) < 0.01


def test_free_form_needs_bins_and_bins_have_no_smoothness():
    with pytest.raises(TypeError):
        FreeFormInteraction(VOCAB, RadialBasis.quadratic(90.0, 8))
    with pytest.raises(ValueError):
        EmbeddingInteraction(VOCAB, RadialBasis.bins(90.0, 24), smooth=1.0)
    emb = EmbeddingInteraction(VOCAB, RadialBasis.bins(90.0, 24))  # step function
    with torch.no_grad():
        for p in emb.parameters():
            p.add_(0.2 * torch.randn_like(p))
    prof = emb.profile(np.array([1.0, 2.0, 3.7, 3.8]))
    np.testing.assert_allclose(prof[0], prof[2])
    assert not np.allclose(prof[2], prof[3])
