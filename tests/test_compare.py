from __future__ import annotations

import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from smalti import Domain, PointPattern, Smalti, compare
from smalti.model import HardCore, LinearInteraction, PinnedInteraction, RadialBasis

BASIS = RadialBasis.quadratic(20.0, 4)
VOCAB = (("cell", "c0"), ("cell", "c1"), ("microbe", "m0"), ("microbe", "m1"), ("microbe", "m2"))
HC = HardCore({"cell": 3.0})
R = np.linspace(0.0, 20.0, 241)


def make_inter(seed=1, vocab=VOCAB, basis=BASIS):
    inter = LinearInteraction(vocab, basis)
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for p in inter.parameters():
            p.copy_(torch.as_tensor(rng.normal(size=p.shape)))
    return inter


def pair(df, a, b):
    k = compare._key(a, b)
    m = (
        (df.block_a == k[0][0])
        & (df.mark_a == k[0][1])
        & (df.block_b == k[1][0])
        & (df.mark_b == k[1][1])
    )
    return df[m]


def make_smalti():
    labels = np.ones((16, 20), dtype=np.int8)
    labels[:, 12:] = 2
    dom = Domain.from_labels(labels, px_um=5.0, names={1: "a", 2: "b"})
    rng = np.random.default_rng(0)
    gx, gy = np.meshgrid(np.arange(4.0, 98.0, 6.0), np.arange(4.0, 78.0, 6.0))
    cell_xy = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(-1, 1, (gx.size, 2))
    mic_xy = rng.uniform([1, 1], [99, 79], (200, 2))
    xy = np.vstack([cell_xy, mic_xy])
    mark = np.concatenate([rng.integers(0, 2, len(cell_xy)), rng.integers(2, 5, len(mic_xy))])
    pp = PointPattern(xy, mark, VOCAB)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti(pp, dom, {"cell": ["a", "b"], "microbe": ["a", "b"]}, hard_core={"cell": 2.0},
                      basis=BASIS, spacing_um=5.0, interaction="linear")  # fmt: skip


# ----------------------------------------------------------------------
# curves


def test_curves_format_and_profile():
    inter = make_inter()
    c = compare.curves(inter)
    assert list(c.columns) == compare.COLUMNS
    assert c.r.dtype == np.float64 and c.phi.dtype == np.float64
    index = {t: i for i, t in enumerate(VOCAB)}
    ia = np.array([index[t] for t in zip(c.block_a, c.mark_a)])
    ib = np.array([index[t] for t in zip(c.block_b, c.mark_b)])
    assert (ia <= ib).all()  # each unordered pair once, a <= b in vocab order
    assert len(set(zip(ia, ib))) == 15  # 5 * 6 / 2, the diagonal included
    assert ((ia == ib).sum()) == 5 * len(R)
    assert len(c) == 15 * len(R)
    np.testing.assert_allclose(c.phi, inter.profile(c.r.to_numpy())[np.arange(len(c)), ia, ib])
    np.testing.assert_allclose(np.sort(c.r.unique()), R)


def test_curves_hard_core():
    inter = make_inter()
    hc = HardCore({"cell": 3.1})  # not on the grid: inserted
    c = compare.curves(inter, hard_core=hc)
    cc = pair(c, ("cell", "c0"), ("cell", "c1"))
    assert cc.r.min() == 3.1 and (cc.r == 3.1).sum() == 1  # r0 itself is a row
    assert len(cc) == (R >= 3.1).sum() + 1
    np.testing.assert_allclose(cc.phi, inter.profile(cc.r.to_numpy())[:, 0, 1])
    for a, b in ((("cell", "c0"), ("microbe", "m0")), (("microbe", "m0"), ("microbe", "m1"))):
        p = pair(c, a, b)
        assert p.r.min() == 0.0 and len(p) == len(R) and 3.1 not in set(p.r)  # no hard core
    on = pair(compare.curves(inter, hard_core=HC), ("cell", "c0"), ("cell", "c1"))
    assert on.r.min() == 3.0 and len(on) == (R >= 3.0).sum()  # r0 on the grid: once


def test_curves_inputs():
    sm = make_smalti()
    inter = sm.model.interaction
    a = compare.curves(inter)
    pd.testing.assert_frame_equal(compare.curves(sm.model), a)  # GibbsModel
    b = compare.curves(sm)  # Smalti: its hard core
    pd.testing.assert_frame_equal(b, compare.curves(inter, hard_core=sm.hard_core))
    pd.testing.assert_frame_equal(sm.curves(), b)
    assert pair(b, ("cell", "c0"), ("cell", "c0")).r.min() == 2.0
    # a table, with both orders of every off-diagonal pair and shuffled
    swapped = a.rename(columns={"block_a": "block_b", "mark_a": "mark_b",
                                "block_b": "block_a", "mark_b": "mark_a"})  # fmt: skip
    table = pd.concat([a, swapped]).sample(frac=1.0, random_state=0)
    t = compare.curves(table)
    assert len(t) == len(a)
    key = ["block_a", "mark_a", "block_b", "mark_b", "r"]
    pd.testing.assert_frame_equal(
        t.sort_values(key, ignore_index=True), a.sort_values(key, ignore_index=True)
    )
    assert all((x, y) <= (u, v) for x, y, u, v in zip(t.block_a, t.mark_a, t.block_b, t.mark_b))
    bad = swapped.copy()
    bad["phi"] += 1.0
    with pytest.raises(ValueError, match="different phi"):
        compare.curves(pd.concat([a, bad[bad.mark_a != bad.mark_b]]))
    with pytest.raises(ValueError, match="lacks the columns"):
        compare.curves(a.drop(columns="phi"))
    with pytest.raises(TypeError):
        compare.curves(object())


# ----------------------------------------------------------------------
# compare_curves


def test_identical_models():
    inter = make_inter()
    out = compare.compare_curves({"a": inter, "b": inter})
    assert len(out) == 15
    np.testing.assert_allclose(out.distance, 0.0)
    assert list(out.columns) == ["block_a", "mark_a", "block_b", "mark_b", "model_1", "model_2",
                                 "distance", "max_abs_diff", "r_at_max", "norm_1", "norm_2",
                                 "r0"]  # fmt: skip


def test_known_difference():
    inter = make_inter()
    pinned = PinnedInteraction(inter, [(("cell", "c0"), ("microbe", "m1"), 10.0, 5.0)])
    out = compare.compare_curves({"base": inter, "pinned": pinned})
    top = out.iloc[0]
    assert (top.block_a, top.mark_a, top.block_b, top.mark_b) == ("cell", "c0", "microbe", "m1")
    np.testing.assert_allclose(out.distance.iloc[1:], 0.0, atol=1e-10)
    d = pinned.profile(R)[:, 0, 3] - inter.profile(R)[:, 0, 3]
    np.testing.assert_allclose(top.distance, np.sqrt(np.trapezoid(d**2, R)), rtol=1e-6)
    i = np.argmax(np.abs(d))
    assert np.isclose(top.max_abs_diff, abs(d[i])) and np.isclose(top.r_at_max, R[i])
    norm = np.sqrt(np.trapezoid(inter.profile(R)[:, 0, 3] ** 2, R))
    assert np.isclose(top.norm_1, norm)
    assert np.isnan(top.r0)
    # with a hard core the range of a cell x cell pair starts at r0
    out = compare.compare_curves({"base": inter, "pinned": pinned}, hard_core=HC)
    cc = pair(out, ("cell", "c0"), ("cell", "c1")).iloc[0]
    assert cc.r0 == 3.0
    x = np.concatenate([[3.0], R[R > 3.0]])
    norm = np.sqrt(np.trapezoid(inter.profile(x)[:, 0, 1] ** 2, x))
    assert np.isclose(cc.norm_1, norm)


def test_ref_and_three_models():
    inter = make_inter()
    p1 = PinnedInteraction(inter, [(("cell", "c0"), ("microbe", "m1"), 10.0, 5.0)])
    p2 = PinnedInteraction(inter, [(("microbe", "m2"), ("microbe", "m2"), 5.0, -4.0)])
    models = {"a": inter, "b": p1, "c": p2}
    out = compare.compare_curves(models)
    assert len(out) == 15 * 3
    assert set(zip(out.model_1, out.model_2)) == {("a", "b"), ("a", "c"), ("b", "c")}
    out = compare.compare_curves(models, ref="c")
    assert len(out) == 15 * 2 and set(zip(out.model_1, out.model_2)) == {("c", "a"), ("c", "b")}
    top = out.iloc[0]
    assert (top.mark_a, top.mark_b) in {("m2", "m2"), ("c0", "m1")}
    with pytest.raises(ValueError, match="ref"):
        compare.compare_curves(models, ref="nope")
    with pytest.raises(ValueError, match="at least two"):
        compare.compare_curves({"a": inter})


def test_missing_types_warned():
    inter = make_inter()
    t = compare.curves(inter)
    t = t[(t.mark_a != "m2") & (t.mark_b != "m2")]
    with pytest.warns(UserWarning, match="1 types are not in every model"):
        out = compare.compare_curves({"a": inter, "b": t})
    assert len(out) == 10  # 4 * 5 / 2
    assert "m2" not in set(out.mark_a) | set(out.mark_b)


def test_table_interpolated_and_common_range():
    inter = make_inter()
    fine = np.linspace(0.0, 20.0, 961)
    table = compare.curves(inter, fine)
    out = compare.compare_curves({"a": inter, "b": table})
    assert out.distance.max() < 1e-2  # linear interpolation of a smooth curve
    # a table on [2, 16]: the comparison stays inside, no extrapolation
    short = table[(table.r >= 2.0) & (table.r <= 16.0)]
    out = compare.compare_curves({"a": inter, "b": short})
    assert out.r_at_max.between(2.0, 16.0).all()
    # another basis: the common range ends at the smaller r_max
    other = make_inter(seed=2, basis=RadialBasis.quadratic(30.0, 4))
    out = compare.compare_curves({"a": inter, "b": other})
    assert out.r_at_max.max() <= 20.0
    x = np.linspace(0.0, 20.0, 241)
    d = inter.profile(x)[:, 2, 2] - other.profile(x)[:, 2, 2]
    row = pair(out, ("microbe", "m0"), ("microbe", "m0")).iloc[0]
    assert np.isclose(row.distance, np.sqrt(np.trapezoid(d**2, x)))


# ----------------------------------------------------------------------
# pl.compare_interaction


def test_compare_interaction():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    from smalti import pl

    inter = make_inter()
    p1 = PinnedInteraction(inter, [(("cell", "c0"), ("microbe", "m1"), 10.0, 5.0)])
    p2 = PinnedInteraction(inter, [(("microbe", "m2"), ("microbe", "m2"), 5.0, -4.0)])
    models = {"a": inter, "b": p1, "c": p2}
    fig = pl.compare_interaction(models, n=4, hard_core=HC)
    assert len(fig.axes) == 4
    # the pairs: the top of compare_curves (largest distance over the model pairs)
    cmp = compare.compare_curves(models, hard_core=HC)
    top = (cmp.groupby(["mark_a", "mark_b"], sort=False).distance.max()
           .sort_values(ascending=False, kind="stable").head(4))  # fmt: skip
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert titles == [f"{a} × {b}" for a, b in top.index]
    for ax in fig.axes:
        curves = [ln for ln in ax.get_lines() if len(ln.get_xdata()) > 2]
        assert [to_hex(ln.get_color()) for ln in curves] == pl.CATEGORICAL[:3]
        assert ax.get_legend() is None
    assert len(fig.legends) == 1
    plt.close(fig)

    fig = pl.compare_interaction(models, [("c0", "c1"), ("m0", "m2")], hard_core=HC)
    assert len(fig.axes) == 2
    for ax, (a, b) in zip(fig.axes, [(("cell", "c0"), ("cell", "c1")),
                                      (("microbe", "m0"), ("microbe", "m2"))]):  # fmt: skip
        for ln, m in zip([ln for ln in ax.get_lines() if len(ln.get_xdata()) > 2], models):
            want = pair(compare.curves(models[m], hard_core=HC), a, b)
            np.testing.assert_allclose(ln.get_xdata(), want.r)
            np.testing.assert_allclose(ln.get_ydata(), want.phi)
    assert fig.axes[0].get_lines()[-1].get_xdata().min() == 3.0  # from r0 on
    plt.close(fig)

    with pytest.raises(ValueError, match="at most 8"):
        pl.compare_interaction({str(i): inter for i in range(9)})
    with pytest.raises(ValueError, match="unknown"):
        pl.compare_interaction(models, [("c0", "zz")])


def test_import_smalti_loads_no_torch():
    code = (
        "import sys, smalti; smalti.compare; "
        "assert 'torch' not in sys.modules and 'matplotlib' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ----------------------------------------------------------------------
# interaction_strength


class _Line:
    """phi = r for every pair, so int phi dr is exact under the trapezoidal rule."""

    def __init__(self, vocab=VOCAB, r_max=20.0):
        self.vocab, self.basis = vocab, RadialBasis.quadratic(r_max, 4)

    def profile(self, r):
        r = np.atleast_1d(np.asarray(r, float))
        return np.broadcast_to(r[:, None, None], (len(r), len(self.vocab), len(self.vocab)))


def test_strength_known_curve():
    out = compare.interaction_strength(_Line(), window=(2.0, 10.0))
    np.testing.assert_allclose(out["mean"], (10.0**2 - 2.0**2) / 2)  # int_2^10 r dr = 48
    assert out.attrs == {"window": (2.0, 10.0), "relative": False}
    assert len(out) == 15 and out.size_sum.isna().all()
    assert (out.r_lo == 2.0).all() and (out.r_hi == 10.0).all()
    sizes = {"cell": 1.5, "microbe": 0.5}
    rel = compare.interaction_strength(_Line(), sizes=sizes)  # window (1, 5)
    s = rel.size_sum.to_numpy()
    assert set(np.round(s, 9)) == {3.0, 2.0, 1.0}
    np.testing.assert_allclose(rel["mean"], s * (5.0**2 - 1.0**2) / 2)  # int_1^5 x s dx
    np.testing.assert_allclose(rel.r_lo, s) and np.testing.assert_allclose(rel.r_hi, 5 * s)
    assert rel.attrs["relative"] is True


def test_strength_relative_is_scaled_absolute():
    inter = make_inter()
    sizes = {("cell", "c0"): 1.2, "c1": 0.8, "microbe": 0.5}
    rel = compare.interaction_strength(inter, sizes=sizes, window=(1.0, 4.0))
    for row in rel.itertuples():
        a = compare.interaction_strength(inter, window=(row.r_lo, row.r_hi))
        absolute = pair(a, (row.block_a, row.mark_a), (row.block_b, row.mark_b))["mean"].item()
        np.testing.assert_allclose(row.mean, absolute / row.size_sum, rtol=1e-6)


def test_strength_replicates_and_stars():
    from scipy import stats

    base = make_inter()
    reps = [base]
    for seed in (2, 3, 4):  # the base curves plus small noise
        other = make_inter(seed)
        with torch.no_grad():
            other.A.copy_(base.A + 0.05 * other.A)
        reps.append(other)
    out = compare.interaction_strength(reps, window=(1.0, 15.0))
    each = np.array([compare.interaction_strength(m, window=(1.0, 15.0))["mean"] for m in reps])
    np.testing.assert_allclose(out["mean"], each.mean(0))
    np.testing.assert_allclose(out.sd, each.std(0, ddof=1))
    np.testing.assert_allclose(out["sem"], each.std(0, ddof=1) / 2.0)
    test = stats.ttest_1samp(each, 0.0, axis=0)
    np.testing.assert_allclose(out.t, test.statistic)
    np.testing.assert_allclose(out.p, test.pvalue)
    np.testing.assert_allclose(out.q, stats.false_discovery_control(test.pvalue, method="bh"))
    assert (out.n == 4).all()
    want = np.select([out.q < 0.001, out.q < 0.01, out.q < 0.05], ["***", "**", "*"], "")
    assert list(out.stars) == list(want) and (out.stars != "").any()
    one = compare.interaction_strength(base, window=(1.0, 15.0))
    assert one[["sd", "sem", "t", "p", "q"]].isna().all().all() and (one.stars == "").all()
    # a table of the same curves gives (nearly) the same numbers
    table = compare.interaction_strength(compare.curves(base, np.linspace(0, 20, 961)),
                                         window=(1.0, 15.0))  # fmt: skip
    key = ["block_a", "mark_a", "block_b", "mark_b"]
    merged = one.merge(table, on=key, suffixes=("", "_t"))
    np.testing.assert_allclose(merged["mean"], merged["mean_t"], atol=1e-2)


def test_strength_errors():
    inter = make_inter()
    with pytest.raises(ValueError, match=r"window=\(20, 120\)"):
        compare.interaction_strength(inter)
    with pytest.raises(ValueError, match="no radius for 3 types"):
        compare.interaction_strength(inter, sizes={"cell": 1.0})
    with pytest.raises(ValueError, match="neither a type"):
        compare.interaction_strength(inter, sizes={"cell": 1.0, "microbe": 1.0, "zz": 1.0})
    with pytest.raises(ValueError, match="not inside"):
        compare.interaction_strength(inter, window=(1.0, 25.0))  # r_max 20
    with pytest.raises(ValueError, match="not inside"):  # relative: 5 * (3 + 3) = 30 > 20
        compare.interaction_strength(inter, sizes={"cell": 3.0, "microbe": 1.0})
    with pytest.raises(ValueError, match="inside the hard core"):
        compare.interaction_strength(inter, window=(2.0, 10.0), hard_core=HC)  # r0 = 3
    assert len(compare.interaction_strength(inter, window=(3.0, 10.0), hard_core=HC)) == 15
    other = LinearInteraction(VOCAB[:4], BASIS)
    with pytest.raises(ValueError, match="other types"):
        compare.interaction_strength([inter, other], window=(1.0, 10.0))


def test_smalti_interaction_heatmap():
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    from smalti import pl

    sm = make_smalti()
    sizes = {"cell": 1.0, "microbe": 0.5}
    ax = sm.pl.interaction_heatmap(sizes=sizes, n_x=50)
    table = compare.interaction_strength(sm, sizes=sizes, hard_core=sm.hard_core, n_x=50)
    direct = pl.interaction_heatmap(table)
    np.testing.assert_array_equal(ax.images[0].get_array(), direct.images[0].get_array())
    with pytest.raises(ValueError, match="hard core"):  # s = 1 < r0 = 2 of the cells
        sm.pl.interaction_heatmap(sizes={"cell": 0.5, "microbe": 0.5})
    plt.close("all")


# ----------------------------------------------------------------------
# difference of two conditions


def strength_table(rows, *, window=(1.0, 5.0), relative=True, size=2.0):
    """A hand-made `interaction_strength` table from ``(a, b, mean, sem, n)`` rows."""
    out = pd.DataFrame(
        [{"block_a": a[0], "mark_a": a[1], "block_b": b[0], "mark_b": b[1],
          "size_sum": size if relative else np.nan, "r_lo": window[0] * size,
          "r_hi": window[1] * size, "mean": m, "sd": s * np.sqrt(n), "sem": s, "n": n}
         for a, b, m, s, n in rows]
    )  # fmt: skip
    out.attrs = {"window": window, "relative": relative}
    return out


C0, C1, M0, M1 = ("cell", "c0"), ("cell", "c1"), ("microbe", "m0"), ("microbe", "m1")


def test_difference_is_welch():
    from scipy import stats

    a = strength_table([(C0, C0, 1.0, 0.2, 5), (C0, C1, -0.5, 0.1, 5), (C1, C1, 0.3, 0.05, 4)])
    b = strength_table([(C0, C0, 0.2, 0.3, 3), (C0, C1, -0.4, 0.1, 5), (C1, C1, 0.0, 0.2, 6)],
                       size=3.0)  # fmt: skip
    d = compare.difference(a, b, labels=("T", "H"))
    for k in range(3):
        ra, rb = a.iloc[k], b.iloc[k]
        ref = stats.ttest_ind_from_stats(ra["mean"], ra.sd, ra.n, rb["mean"], rb.sd, rb.n,
                                         equal_var=False)  # fmt: skip
        row = d.iloc[k]
        assert row.delta == pytest.approx(ra["mean"] - rb["mean"])
        assert row.se == pytest.approx(np.hypot(ra["sem"], rb["sem"]))
        assert row.t == pytest.approx(ref.statistic)
        assert row.p == pytest.approx(ref.pvalue)
        sa, sb = ra["sem"] ** 2, rb["sem"] ** 2
        assert row.df == pytest.approx((sa + sb) ** 2 / (sa**2 / (ra.n - 1) + sb**2 / (rb.n - 1)))
    np.testing.assert_allclose(d.q, compare._bh(d.p.to_numpy()))
    assert list(d.columns) == [
        "block_a", "mark_a", "block_b", "mark_b", "mean_T", "mean_H", "delta", "se", "t", "df",
        "p", "q", "stars", "n_T", "n_H", "size_sum_T", "size_sum_H", "r_lo_T", "r_hi_T",
        "r_lo_H", "r_hi_H",
    ]  # fmt: skip
    assert (d.size_sum_T == 2.0).all() and (d.size_sum_H == 3.0).all()
    assert d.attrs["labels"] == ("T", "H") and d.attrs["window"] == (1.0, 5.0)
    big = compare.difference(strength_table([(C0, C0, 10.0, 0.1, 5)]),
                             strength_table([(C0, C0, 0.0, 0.1, 5)]))  # fmt: skip
    assert big.stars.iloc[0] == "***"


def test_difference_matches_pairs_by_name():
    a = strength_table([(C0, C1, 1.0, 0.1, 3), (C0, M0, 2.0, 0.1, 3), (M0, M0, 3.0, 0.1, 3)])
    # the other order of the pairs and of the rows
    b = strength_table([(M0, M0, 0.3, 0.1, 3), (M0, C0, 0.2, 0.1, 3), (C1, C0, 0.1, 0.1, 3)])
    d = compare.difference(a, b)
    assert list(zip(d.mark_a, d.mark_b)) == [("c0", "c1"), ("c0", "m0"), ("m0", "m0")]
    np.testing.assert_allclose(d.mean_b, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(d.delta, [0.9, 1.8, 2.7])


def test_difference_with_other_types():
    a = strength_table([(C0, C0, 1.0, 0.1, 3), (C0, M0, 2.0, 0.1, 3), (M0, M0, 3.0, 0.1, 3)])
    b = strength_table([(C0, C0, 0.5, 0.1, 3), (C0, M1, 1.0, 0.1, 3), (M1, M1, 1.0, 0.1, 3)])
    with pytest.warns(UserWarning, match="one table only"):
        d = compare.difference(a, b)
    assert len(d) == 1 and d.mark_a.iloc[0] == "c0" and d.mark_b.iloc[0] == "c0"
    assert d.attrs["only_a"] == [M0] and d.attrs["only_b"] == [M1]


def test_difference_errors():
    a = strength_table([(C0, C0, 1.0, 0.1, 3)])
    with pytest.raises(ValueError, match="different windows"):
        compare.difference(a, strength_table([(C0, C0, 1.0, 0.1, 3)], window=(1.0, 4.0)))
    with pytest.raises(ValueError, match="different windows"):
        compare.difference(a, strength_table([(C0, C0, 1.0, 0.1, 3)], relative=False))
    with pytest.raises(ValueError, match="labels must differ"):
        compare.difference(a, a, labels=("x", "x"))


def test_difference_with_one_fit_or_no_spread():
    one = strength_table([(C0, C0, 1.0, np.nan, 1), (C0, C1, 1.0, np.nan, 1)])
    d = compare.difference(one, strength_table([(C0, C0, 0.0, 0.1, 3), (C0, C1, 0.0, 0.1, 3)]))
    assert d[["se", "t", "df", "p", "q"]].isna().all().all() and (d.stars == "").all()
    np.testing.assert_allclose(d.delta, 1.0)
    flat = strength_table([(C0, C0, 1.0, 0.0, 3)])
    with pytest.warns(UserWarning, match="sem = 0"):
        d = compare.difference(flat, strength_table([(C0, C0, 0.0, 0.0, 3)]))
    assert np.isnan(d.t.iloc[0]) and d.stars.iloc[0] == ""


def test_difference_summary():
    a = strength_table([(C0, C0, 1.0, 0.1, 3), (C0, C1, -1.0, 0.1, 3), (C1, C1, 2.0, 0.1, 3),
                        (C0, M0, 0.5, 0.1, 3), (M0, M0, -0.2, 0.1, 3)])  # fmt: skip
    b = strength_table([(C0, C0, 0.5, 0.1, 3), (C0, C1, -0.5, 0.1, 3), (C1, C1, 1.0, 0.1, 3),
                        (C0, M0, 0.5, 0.1, 3), (M0, M0, 0.2, 0.1, 3)])  # fmt: skip
    d = compare.difference(a, b)
    s = compare.difference_summary(d)
    assert list(s.index) == ["cell x cell", "cell x microbe", "microbe x microbe", "all"]
    cc = s.loc["cell x cell"]
    assert cc.n_pairs == 3 and cc.mean_delta == pytest.approx((0.5 - 0.5 + 1.0) / 3)
    assert cc.share_negative == pytest.approx(1 / 3)
    assert cc.spearman == pytest.approx(1.0) and cc.share_same_sign == 1.0
    assert cc.median_abs_t == pytest.approx(0.5 / np.hypot(0.1, 0.1))
    assert s.loc["microbe x microbe"].share_same_sign == 0.0
    assert s.loc["all"].n_pairs == 5 and s.loc["all"].n_q05 == int((d.q < 0.05).sum())


def test_heatmap_value_and_shared_scale():
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    from smalti import pl

    ta = compare.interaction_strength([make_inter(s) for s in range(3)], window=(1.0, 15.0))
    tb = compare.interaction_strength([make_inter(s + 10) for s in range(3)], window=(1.0, 15.0))
    # value="mean" is the default and the scale is the rule of the docstring
    a1, a2 = pl.interaction_heatmap(ta), pl.interaction_heatmap(ta, value="mean")
    np.testing.assert_array_equal(a1.images[0].get_array(), a2.images[0].get_array())
    norm = a1.images[0].norm
    assert norm.vmax == pytest.approx(np.percentile(np.abs(ta["mean"]), 99.5))
    one = compare.shared_scale(ta)
    assert (norm.vmax, norm.linthresh) == pytest.approx((one["vmax"], one["linthresh"]))
    # two tables on one scale
    both = compare.shared_scale(ta, tb)
    allv = np.abs(np.r_[ta["mean"], tb["mean"]])
    assert both["vmax"] == pytest.approx(np.percentile(allv, 99.5))
    for t in (ta, tb):
        n = pl.interaction_heatmap(t, **both).images[0].norm
        assert (n.vmax, n.linthresh) == pytest.approx((both["vmax"], both["linthresh"]))
    # the difference
    d = compare.difference(ta, tb, labels=("E514", "G511"))
    ax = pl.interaction_heatmap(d, value="delta")
    m = ax.images[0].get_array()
    k = d.index[(d.mark_a == "c0") & (d.mark_b == "c1")][0]
    assert d.delta[k] in m  # the delta of a pair is drawn
    assert "E514 − G511" in ax.get_title(loc="left")
    assert "E514 − G511" in ax.figure.axes[-1].get_ylabel()
    assert compare.shared_scale(d, value="delta")["vmax"] == pytest.approx(
        np.percentile(np.abs(d.delta), 99.5)
    )
    with pytest.raises(ValueError, match="lacks the columns"):
        pl.interaction_heatmap(ta, value="delta")
    plt.close("all")


def _condition_fit(targets: dict, seed: int):
    """Simulate a two-type pattern with ``targets`` (as test_recovery) and fit it."""
    from test_recovery import BURN_IN, N_SWEEPS, POISSON_COUNT, R0, SIZE_UM, SPLIT
    from test_recovery import VOCAB as XY

    from smalti.model import HomogeneousIntensity, Saturation, birth_death, quadrature

    domain = Domain.rectangle(SIZE_UM, SIZE_UM, px_um=5)
    empty = PointPattern(np.zeros((0, 2)), np.zeros(0, dtype=np.int64), XY)
    support = {"cell": "window"}
    quad = quadrature(domain, empty, support, spacing_um=20.0)
    basis = RadialBasis.quadratic(120.0, 8)
    r = np.linspace(R0, basis.r_max, 2001)
    w = np.full(r.size, r[1] - r[0])
    w[[0, -1]] /= 2
    bb = basis(r)
    gram = bb.T @ (w[:, None] * bb)
    truth = LinearInteraction(XY, basis, saturation=Saturation(3.0, "soft"))
    with torch.no_grad():
        for (i, j), f in targets.items():
            c = torch.tensor(np.linalg.solve(gram, bb.T @ (w * f(r))), dtype=truth.A.dtype)
            truth.A[:, i, j] = truth.A[:, j, i] = c
    intensity = HomogeneousIntensity(XY, np.full(2, np.log(POISSON_COUNT / domain.area())))
    sim, _ = birth_death(truth, quad, empty, intensity=intensity, hard_core=HardCore({"cell": R0}),
                         n_sweeps=N_SWEEPS, burn_in=BURN_IN, rng=np.random.default_rng(seed))  # fmt: skip
    sm = Smalti(sim, domain, support, hard_core={"cell": R0}, interaction="linear", split=SPLIT,
                seed=seed, basis=basis)  # the truth's basis  # fmt: skip
    sm.fit(epochs=150, restore_best=False)
    return sm


@pytest.mark.slow
def test_difference_finds_the_changed_pair():
    """Same truth in both conditions except X x Y (attraction in a, none in b)."""
    rep = lambda r: -2.0 * np.exp(-((r / 15.0) ** 2))
    att = lambda r: 0.8 * np.exp(-((r / 25.0) ** 2))
    cond_a = {(0, 0): rep, (0, 1): att}
    cond_b = {(0, 0): rep}
    window = (10.0, 120.0)
    ta = compare.interaction_strength([_condition_fit(cond_a, s) for s in (0, 1, 2)], window=window)
    tb = compare.interaction_strength([_condition_fit(cond_b, s) for s in (10, 11, 12)],
                                      window=window)  # fmt: skip
    d = compare.difference(ta, tb, labels=("a", "b"))
    changed = (d.mark_a == "X") & (d.mark_b == "Y")
    t = d.t.abs()
    print("\n" + d[["mark_a", "mark_b", "mean_a", "mean_b", "delta", "t", "q"]].to_string())
    assert t[changed].iloc[0] == t.max()  # the changed pair has the largest |t|
    assert d.delta[changed].iloc[0] > 0  # attraction in a only: a - b > 0
    assert (t[~changed] < t[changed].iloc[0] / 2).all()
