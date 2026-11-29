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
