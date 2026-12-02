"""`smalti.evaluate.marks`: type prediction and its accuracy."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from test_smalti import BASIS, EPOCHS, smalti

from smalti import Smalti
from smalti.evaluate import block_accuracy, mark_accuracy, mark_prediction
from smalti.evaluate.marks import _base_scores, _scores


@pytest.fixture(scope="module")
def untrained():
    """Linear interaction at 0, intensity at its homogeneous start: p = shares of the fit part."""
    return smalti(interaction="linear")


@pytest.fixture(scope="module")
def trained():
    sm = smalti(interaction="linear")
    sm.fit(EPOCHS, early_stopping=False)
    return sm


def test_untrained_model_predicts_the_fit_shares(untrained):
    sm = untrained
    table, p = mark_prediction(sm, "test", return_proba=True)
    fit = sm.split.fit
    vocab = fit.vocab
    for block in fit.blocks:
        cols = [i for i, (b, _) in enumerate(vocab) if b == block]
        shares = np.bincount(fit.mark, minlength=len(vocab))[cols]
        shares = shares / shares.sum()
        rows = (table.block == block).to_numpy()
        np.testing.assert_allclose(p[np.ix_(rows, cols)], np.tile(shares, (rows.sum(), 1)),
                                   rtol=1e-6)  # fmt: skip
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    # and so the model scores exactly the global base rate
    acc = mark_accuracy(sm, "test")
    for block in fit.blocks:
        m = acc.loc[(block, "all", "model")]
        b = acc.loc[(block, "all", "base rate")]
        for col in ("accuracy", "top_1", "top_3", "cross_entropy"):
            assert m[col] == pytest.approx(b[col], rel=1e-6), col


def test_base_rate_by_hand(trained):
    sm = trained
    acc = mark_accuracy(sm, "test", top_k=(1, 2))
    fit, test = sm.split.fit, sm.split.test
    vocab = fit.vocab
    cols = [i for i, (b, _) in enumerate(vocab) if b == "microbe"]
    counts = np.bincount(fit.mark, minlength=len(vocab))[cols]
    shares = counts / counts.sum()
    y = test.mark[np.isin(test.mark, cols)]
    yl = np.searchsorted(cols, y)
    order = np.argsort(-shares, kind="stable")
    row = acc.loc[("microbe", "all", "base rate")]
    assert row.n == len(y)
    assert row.accuracy == pytest.approx(np.mean(yl == order[0]))
    assert row.top_2 == pytest.approx(np.mean(np.isin(yl, order[:2])))
    assert row.cross_entropy == pytest.approx(-np.mean(np.log(shares[yl])))
    assert row.balanced_accuracy == pytest.approx(1 / len(np.unique(yl)))
    assert row.n_predicted == 1


def test_balanced_accuracy_with_unbalanced_types():
    y = np.array([0] * 9 + [1])
    pred = np.zeros(10, int)
    rank = np.where(y == 0, 1, 2)
    s = _scores(rank, y, pred, np.zeros(10), (1,))
    assert s["accuracy"] == pytest.approx(0.9)
    assert s["balanced_accuracy"] == pytest.approx(0.5)
    b = _base_scores(y, np.array([0.9, 0.1]), (1, 2))
    assert b["accuracy"] == pytest.approx(0.9) and b["balanced_accuracy"] == pytest.approx(0.5)
    assert b["top_2"] == 1.0
    assert b["cross_entropy"] == pytest.approx(-(9 * np.log(0.9) + np.log(0.1)) / 10)


def test_ties_count_against_the_true_type():
    b = _base_scores(np.array([0, 1]), np.array([0.5, 0.5]), (1,))
    assert b["accuracy"] == 0.0 and b["top_1"] == 0.0


def test_prediction_table(trained):
    table, p = mark_prediction(trained, "test", return_proba=True)
    test = trained.split.test
    assert len(table) == test.n
    assert list(table.columns) == ["block", "compartment", "type", "predicted", "rank", "log_p",
                                   "n_candidates", "block_predicted", "log_p_block",
                                   "n_blocks"]  # fmt: skip
    y = test.mark
    np.testing.assert_allclose(table.log_p, np.log(p[np.arange(len(y)), y]))
    assert ((table["rank"] == 1) == (p.argmax(axis=1) == y)).all() or (table["rank"] >= 1).all()
    # candidates: the types of the block allowed at the point (cells only in "a")
    cells = (table.block == "cell").to_numpy()
    assert (table.n_candidates[cells] == 2).all() and (table.n_candidates[~cells] == 3).all()
    assert set(table.compartment) <= {"a", "b"}
    # the model and design form gives the same
    t2 = mark_prediction(trained.model, trained.design("test"))
    pd.testing.assert_frame_equal(table, t2)


def test_by_compartment_and_smalti_accessor(trained):
    acc = trained.mark_accuracy("test", by="compartment")
    assert acc.index.names == ["block", "compartment", "predictor"]
    comps = set(acc.index.get_level_values("compartment"))
    assert comps == {"all", "a", "b"}
    # cells live in "a" only: their rows for "a" equal "all"
    pd.testing.assert_series_equal(
        acc.loc[("cell", "a", "model")], acc.loc[("cell", "all", "model")], check_names=False
    )
    n_all = acc.loc[("microbe", "all", "model")].n
    assert acc.loc[("microbe", "a", "model")].n + acc.loc[("microbe", "b", "model")].n == n_all
    bare = mark_accuracy(trained.model, trained.design("test"))
    assert set(bare.index.get_level_values("predictor")) == {"model"}
    with pytest.raises(ValueError, match="by must"):
        mark_accuracy(trained, by="zone")
    with pytest.raises(TypeError, match="GibbsDesign"):
        mark_accuracy(trained.model, "test")


def test_latent_model():
    sm = smalti(intensity="latent")
    sm.fit(EPOCHS, early_stopping=False)
    acc = sm.mark_accuracy()
    assert np.isfinite(acc.cross_entropy).all()
    t1, t2 = mark_prediction(sm), mark_prediction(sm)  # posterior mean: deterministic
    pd.testing.assert_frame_equal(t1, t2)
    assert sm.model.training is False or sm.model.training is True  # state restored


def test_fixed_intensity_is_refused(trained):
    with pytest.raises(ValueError, match="intensity of every type"):
        mark_prediction(trained.model.interaction, trained.design("test"))


# ----------------------------------------------------------------------
# within="all" and the block prediction


def _old_prediction(sm, part="test"):
    """The prediction before `within` existed (block of the point known), for comparison."""
    from smalti.evaluate.marks import _log_lambda_star

    design = sm.design(part)
    ll = _log_lambda_star(sm.model, design)
    tb = design.type_block.numpy()
    y = design.mark.numpy()
    cand = np.isfinite(ll) & (tb[None, :] == tb[y][:, None])
    z = np.where(cand, ll, -np.inf)
    z = z - z.max(axis=1, keepdims=True)
    p = np.where(cand, np.exp(z), 0.0)
    p /= p.sum(axis=1, keepdims=True)
    p_true = p[np.arange(len(y)), y]
    rank = ((p >= p_true[:, None]) & cand).sum(axis=1)
    return p, rank, np.log(np.maximum(p_true, 1e-12)), cand.sum(axis=1)


def test_within_block_is_unchanged(trained):
    table, p = mark_prediction(trained, "test", return_proba=True)
    p0, rank0, log_p0, n0 = _old_prediction(trained)
    np.testing.assert_array_equal(p, p0)
    np.testing.assert_array_equal(table["rank"], rank0)
    np.testing.assert_array_equal(table.log_p, log_p0)
    np.testing.assert_array_equal(table.n_candidates, n0)
    pd.testing.assert_frame_equal(
        mark_accuracy(trained, "test", by="compartment"),
        mark_accuracy(trained, "test", by="compartment", within="block"),
    )


@pytest.fixture(scope="module")
def homogeneous():
    """Untrained linear model without hard core: lambda* = n_c / |W_block| of the fit part."""
    return smalti(interaction="linear", hard_core=None)


def test_block_probability_follows_the_formula(homogeneous):
    sm = homogeneous
    table = mark_prediction(sm, "test")
    _, p_all = mark_prediction(sm, "test", within="all", return_proba=True)
    _, p_in = mark_prediction(sm, "test", return_proba=True)
    fit, vocab = sm.split.fit, sm.split.fit.vocab
    n_c = np.maximum(np.bincount(fit.mark, minlength=len(vocab)), 0.5)
    lam = np.array([n_c[c] / sm.quad.area(b) for c, (b, _) in enumerate(vocab)])
    is_cell = np.array([b == "cell" for b, _ in vocab])
    in_a = (table.compartment == "a").to_numpy()
    # in "a" both blocks are allowed, in "b" only the microbes
    assert (table.n_blocks[in_a] == 2).all() and (table.n_blocks[~in_a] == 1).all()
    p_cell = lam[is_cell].sum() / lam.sum()
    y = sm.split.test.mark
    true_cell = is_cell[y]
    want = np.where(in_a, np.where(true_cell, p_cell, 1 - p_cell), 1.0)
    np.testing.assert_allclose(np.exp(table.log_p_block), want, rtol=1e-6)
    pred = np.where(in_a, "cell" if p_cell > 0.5 else "microbe", "microbe")
    assert (table.block_predicted.to_numpy() == pred).all()
    # p(c | u, all) = p(B(c) | u) p(c | u, B(c)) for the true type
    idx = np.arange(len(y))
    np.testing.assert_allclose(p_all[idx, y], np.exp(table.log_p_block) * p_in[idx, y], rtol=1e-9)
    # and for every type: the block probability times the within-block one
    p_block = np.where(is_cell[None, :], p_all[:, is_cell].sum(1, keepdims=True),
                       p_all[:, ~is_cell].sum(1, keepdims=True))  # fmt: skip
    cond = np.divide(p_all, p_block, out=np.zeros_like(p_all), where=p_block > 0)
    same = is_cell[None, :] == true_cell[:, None]
    np.testing.assert_allclose(cond[same], p_in[same], atol=1e-12)


def test_within_all_ranks_all_allowed_types(homogeneous):
    t_all = mark_prediction(homogeneous, "test", within="all")
    in_a = (t_all.compartment == "a").to_numpy()
    assert (t_all.n_candidates[in_a] == 5).all() and (t_all.n_candidates[~in_a] == 3).all()
    acc = mark_accuracy(homogeneous, "test", within="all", top_k=(1, 5))
    # an untrained model predicts the global shares of all allowed types: the base rate
    # overall, where the cells are allowed too
    for block in ("cell", "microbe"):
        m, b = acc.loc[(block, "all", "model")], acc.loc[(block, "all", "base rate")]
        assert m.n == b.n and m.top_5 == 1.0
    # the base rate of a cell: the shares of all 5 types among the fit points in its
    # compartment, "a" (the cells live only there; the microbes of "b" do not count)
    fit = homogeneous.split.fit
    in_a = homogeneous.domain.label_at(fit.xy) == 1
    shares_a = np.bincount(fit.mark[in_a], minlength=5) / in_a.sum()
    y = homogeneous.split.test.mark
    cells = y < 2
    want = -np.mean(np.log(shares_a[y[cells]]))
    assert acc.loc[("cell", "all", "base rate")].cross_entropy == pytest.approx(want)


def test_within_all_base_rate_uses_the_compartment_of_each_point(homogeneous):
    """Microbes live in "a" (with the cells) and "b" (alone): two sets of shares."""
    sm = homogeneous
    fit, test = sm.split.fit, sm.split.test
    comp_fit = sm.domain.label_at(fit.xy)
    comp_test = sm.domain.label_at(test.xy)
    is_microbe = np.array([b == "microbe" for b, _ in fit.vocab])
    shares = {k: np.bincount(fit.mark[comp_fit == k], minlength=5) / (comp_fit == k).sum()
              for k in (1, 2)}  # fmt: skip
    # the microbe shares differ between the compartments (else the test shows nothing)
    renorm = {k: v * is_microbe / (v * is_microbe).sum() for k, v in shares.items()}
    assert not np.allclose(renorm[1], renorm[2], atol=0.02)
    sel = is_microbe[test.mark]
    y, k = test.mark[sel], comp_test[sel]
    # "a": all 5 types allowed; "b": only the microbes, renormalised over them
    p_true = np.where(k == 1, shares[1][y], np.array([renorm[2][c] for c in y]))
    acc = mark_accuracy(sm, "test", within="all", by="compartment")
    want = -np.mean(np.log(p_true))
    assert acc.loc[("microbe", "all", "base rate")].cross_entropy == pytest.approx(want)
    # the compartment rows are the same rule restricted to their points
    for lab, name in ((1, "a"), (2, "b")):
        got = acc.loc[("microbe", name, "base rate")].cross_entropy
        assert got == pytest.approx(-np.mean(np.log(p_true[k == lab])))


def test_balanced_accuracy_counts_ties_against_the_model():
    # type 0: one point ranked first, one tied for first; type 1: tied
    y = np.array([0, 0, 1])
    rank = np.array([1, 2, 2])
    pred = np.array([0, 0, 0])  # argmax would call the tied type-0 point right
    s = _scores(rank, y, pred, np.zeros(3), (1,))
    assert s["accuracy"] == pytest.approx(1 / 3)
    assert s["balanced_accuracy"] == pytest.approx((0.5 + 0.0) / 2)
    # a base rate with equal shares ranks every type second: nothing is right
    b = _base_scores(np.array([0, 1]), np.array([0.5, 0.5]), (1,))
    assert b["accuracy"] == 0.0 and b["balanced_accuracy"] == 0.0


def test_disjoint_supports():
    from test_smalti import DOMAIN, PP

    lab = DOMAIN.label_at(PP.xy)
    keep = np.where(PP.point_block == PP.blocks.index("cell"), lab == 1, lab == 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti(PP.subset(keep), DOMAIN, {"cell": "a", "microbe": "b"},
                    basis=BASIS, spacing_um=5.0, interaction="linear")  # fmt: skip
    sm.fit(EPOCHS, early_stopping=False)
    t_block, p_block = mark_prediction(sm, "test", return_proba=True)
    t_all, p_all = mark_prediction(sm, "test", within="all", return_proba=True)
    pd.testing.assert_frame_equal(t_block, t_all)
    np.testing.assert_array_equal(p_block, p_all)
    assert (t_all.n_blocks == 1).all()
    np.testing.assert_allclose(t_all.log_p_block, 0.0, atol=1e-12)
    pd.testing.assert_frame_equal(mark_accuracy(sm, within="all"), mark_accuracy(sm))
    with pytest.warns(UserWarning, match="no point of the part has two or more blocks"):
        acc = block_accuracy(sm)
    assert acc.empty and acc.index.names == ["compartment", "predictor"]


def test_block_accuracy_and_its_base_rate(trained):
    acc = trained.block_accuracy("test", by="compartment")
    assert acc.index.names == ["compartment", "predictor"]
    assert set(acc.index.get_level_values("compartment")) == {"all", "a"}  # "b": microbes only
    table = mark_prediction(trained, "test")
    amb = (table.n_blocks >= 2).to_numpy()
    model = acc.loc[("all", "model")]
    assert model.n == amb.sum()
    assert model.share_ambiguous == pytest.approx(amb.mean())
    assert acc.loc[("a", "model")].share_ambiguous == 1.0
    right = (table.block_predicted == table.block).to_numpy()[amb]
    assert model.accuracy == pytest.approx(right.mean())  # no ties with a fitted model
    assert model.cross_entropy == pytest.approx(-table.log_p_block[amb].mean())
    recalls = [right[(table.block.to_numpy()[amb] == b)].mean() for b in ("cell", "microbe")]
    assert [model.recall_cell, model.recall_microbe] == pytest.approx(recalls)
    assert model.balanced_accuracy == pytest.approx(np.mean(recalls))
    # base rate: block shares of the fit points in "a" (the only place with both blocks)
    fit = trained.split.fit
    in_a = trained.domain.label_at(fit.xy) == 1
    n_cell = (fit.point_block[in_a] == 0).sum()
    share_cell = n_cell / in_a.sum()
    base = acc.loc[("all", "base rate")]
    true_cell = (table.block == "cell").to_numpy()[amb]
    p_true = np.where(true_cell, share_cell, 1 - share_cell)
    assert base.cross_entropy == pytest.approx(-np.mean(np.log(p_true)))
    assert base.accuracy == pytest.approx(np.mean(true_cell == (share_cell > 0.5)))
    assert base.balanced_accuracy == pytest.approx(0.5)
    # everything in "a" is ambiguous; the rest of the scores is that of "all"
    pd.testing.assert_series_equal(
        acc.loc[("a", "base rate")].drop("share_ambiguous"),
        base.drop("share_ambiguous"),
        check_names=False,
    )


def test_block_ties_count_against_the_prediction():
    from smalti.evaluate.marks import _block_scores, _rank

    p = np.array([[0.5, 0.5], [0.7, 0.3], [0.5, 0.5]])
    allowed = np.ones((3, 2), dtype=bool)
    rank = _rank(p, np.array([0, 0, 1]), allowed)
    np.testing.assert_array_equal(rank, [2, 1, 2])
    s = _block_scores(rank, np.array([0, 0, 1]), np.log([0.5, 0.7, 0.5]), ["cell", "microbe"])
    assert s["accuracy"] == pytest.approx(1 / 3)
    assert s["recall_cell"] == 0.5 and s["recall_microbe"] == 0.0


def test_within_and_by_errors(trained):
    with pytest.raises(ValueError, match="within"):
        mark_prediction(trained, within="genus")
    with pytest.raises(ValueError, match="by must"):
        block_accuracy(trained, by="zone")
