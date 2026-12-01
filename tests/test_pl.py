from __future__ import annotations

import subprocess
import sys
import warnings

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb

from smalti import Domain, PointPattern, Smalti, pl
from smalti.model import (
    HardCore,
    LinearInteraction,
    PinnedInteraction,
    RadialBasis,
)
from smalti.pl._interaction import _pair_hard_core
from smalti.pl._style import _LIGHT_DOMAIN, _lighten

BASIS = RadialBasis.quadratic(20.0, 4)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def make_pattern(n_cell_types=2, n_mic_types=3, n=300, seed=0):
    rng = np.random.default_rng(seed)
    cells = [f"c{i}" for i in range(n_cell_types)]
    mics = [f"m{i}" for i in range(n_mic_types)]
    vocab = [("cell", c) for c in cells] + [("microbe", m) for m in mics]
    # frequencies fall with the index, so the most frequent types are known
    p = 1.0 / np.arange(1, len(vocab) + 1)
    mark = rng.choice(len(vocab), size=n, p=p / p.sum())
    mark[: len(vocab)] = np.arange(len(vocab))  # every type occurs
    xy = rng.uniform([1, 1], [99, 79], (n, 2))
    return PointPattern(xy, mark, tuple(vocab), name="toy")


def make_domain():
    labels = np.ones((16, 20), dtype=np.int8)  # 5 µm pixels, 100 x 80 µm from (10, 20)
    labels[:, 12:] = 2
    labels[:4, :6] = 0
    labels[12:, 16:] = -1
    return Domain.from_labels(labels, px_um=5.0, origin=(10.0, 20.0), names={1: "a", 2: "b"})


def offsets_and_colors(ax):
    coll = ax.collections[-1]
    return coll.get_offsets().data, [to_hex(c) for c in coll.get_facecolors()]


def colour_of_point(ax, xy, pattern):
    """Map each drawn point back to its type by its coordinates."""
    off, col = offsets_and_colors(ax)
    index = {tuple(p): i for i, p in enumerate(pattern.xy)}
    return {pattern.vocab[pattern.mark[index[tuple(p)]]]: c for p, c in zip(off, col)}


# ----------------------------------------------------------------------
# axes


@pytest.mark.parametrize("which", ["pattern", "domain", "interaction", "trace"])
def test_returns_axes_with_and_without_ax(which, monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(1))
    pp, dom = make_pattern(), make_domain()
    inter = LinearInteraction(pp.vocab, BASIS)
    trace = _trace()
    calls = {
        "pattern": lambda **kw: pl.pattern(pp, dom, **kw),
        "domain": lambda **kw: pl.domain(dom, pp, **kw),
        "interaction": lambda **kw: pl.interaction(inter, [("c0", "m0")], **kw),
        "trace": lambda **kw: pl.trace(trace, **kw),
    }
    ax = calls[which]()
    assert isinstance(ax, matplotlib.axes.Axes)
    _, own = plt.subplots()
    assert calls[which](ax=own) is own
    assert not shown


# ----------------------------------------------------------------------
# colours


def test_color_by_block():
    pp = make_pattern()
    assert pl.colors(pp) == {"cell": pl.CATEGORICAL[0], "microbe": pl.CATEGORICAL[1]}
    ax = pl.pattern(pp)
    got = colour_of_point(ax, None, pp)
    assert all(c == pl.CATEGORICAL[0 if t[0] == "cell" else 1] for t, c in got.items())
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["cell", "microbe"]
    # one block: one colour, no legend
    assert pl.pattern(pp, block="cell").get_legend() is None


def test_color_by_type_few_types_in_vocab_order():
    pp = make_pattern(2, 3)
    cmap = pl.colors(pp, "type")
    assert list(cmap) == list(pp.vocab)
    assert list(cmap.values()) == pl.CATEGORICAL[:5]
    ax = pl.pattern(pp, color_by="type")
    assert colour_of_point(ax, None, pp) == cmap


def test_more_than_8_types_seven_colours_and_other():
    pp = make_pattern(6, 6, n=2000)  # 12 types
    with pytest.warns(UserWarning, match="types="):
        cmap = pl.colors(pp, "type")
    counts = np.bincount(pp.mark, minlength=pp.n_types)
    top = {pp.vocab[i] for i in np.argsort(-counts, kind="stable")[:7]}
    assert set(cmap) == top
    assert list(cmap) == [t for t in pp.vocab if t in top]  # slots in vocab order
    assert list(cmap.values()) == pl.CATEGORICAL[:7]
    with pytest.warns(UserWarning):
        ax = pl.pattern(pp, color_by="type")
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels[-1] == "other (5 types)"
    got = colour_of_point(ax, None, pp)
    assert all(c == pl.OTHER for t, c in got.items() if t not in top)


def test_types_and_bare_marks():
    pp = make_pattern(2, 3)
    cmap = pl.colors(pp, "type", ["m2", ("cell", "c1")])
    assert cmap == {("cell", "c1"): pl.CATEGORICAL[0], ("microbe", "m2"): pl.CATEGORICAL[1]}
    ax = pl.pattern(pp, types=["m2", ("cell", "c1")])
    _, col = offsets_and_colors(ax)
    grey = np.array([c == pl.OTHER for c in col])
    assert grey.any() and not grey[np.argmax(~grey) :].any()  # grey points drawn first
    # ambiguous and unknown marks
    amb = PointPattern(np.zeros((2, 2)) + [[0, 0], [1, 1]], np.array([0, 1]),
                       (("cell", "x"), ("microbe", "x")))  # fmt: skip
    with pytest.raises(ValueError, match="several blocks"):
        pl.colors(amb, "type", ["x"])
    with pytest.raises(ValueError, match="unknown mark"):
        pl.colors(pp, "type", ["nope"])
    with pytest.raises(ValueError, match="palette="):
        pl.colors(
            make_pattern(5, 5), "type", [f"m{i}" for i in range(5)] + ["c0", "c1", "c2", "c3"]
        )


def test_palette():
    pp = make_pattern(6, 6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning with a palette
        cmap = pl.colors(pp, "type", palette="tab20")
        assert len(cmap) == 12
        given = pl.colors(pp, "type", palette={"m0": "red", ("cell", "c0"): "#000000"})
    assert given == {("cell", "c0"): "#000000", ("microbe", "m0"): "#ff0000"}
    assert pl.colors(pp, palette={"cell": "black"}) == {"cell": "#000000"}


def test_colours_follow_the_type():
    pp = make_pattern(2, 3)
    full = pl.colors(pp, "type")
    sub = pp.subset(pp.mark != 1)  # one type gone, vocab kept
    ax = pl.pattern(sub, color_by="type")
    for t, c in colour_of_point(ax, None, sub).items():
        assert c == full[t]
    part = pp.subset(np.arange(pp.n) % 2 == 0)
    assert pl.colors(part, "type", ["m1", "c0"]) == pl.colors(pp, "type", ["c0", "m1"])


def test_max_points():
    pp = make_pattern(n=500)
    ax = pl.pattern(pp, max_points=100)
    assert len(ax.collections[-1].get_offsets()) == 100
    assert "showing 100 of 500 points" in ax.get_title(loc="left")
    again = pl.pattern(pp, max_points=100)
    np.testing.assert_array_equal(
        np.sort(ax.collections[-1].get_offsets(), axis=0),
        np.sort(again.collections[-1].get_offsets(), axis=0),
    )
    ax = pl.pattern(pp, max_points=None)
    assert len(ax.collections[-1].get_offsets()) == 500
    assert "showing" not in ax.get_title(loc="left")
    ax = pl.pattern(pp, block="cell", max_points=None)
    assert len(ax.collections[-1].get_offsets()) == int((pp.point_block == 0).sum())


# ----------------------------------------------------------------------
# domain


def _rendered_rgb(ax, xy):
    fig = ax.figure
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3] / 255.0
    disp = ax.transData.transform(xy)
    h = buf.shape[0]
    return np.array([buf[int(h - y), int(x)] for x, y in disp])


def test_domain_alignment_and_colours():
    dom = make_domain()
    centres = []
    for label in (-1, 0, 1, 2):
        i, j = np.argwhere(np.asarray(dom.labels) == label)[0]
        centres.append(dom._index_to_um(np.array([i + 0.5]), np.array([j + 0.5]))[0])
    centres = np.array(centres)
    assert list(dom.label_at(centres)) == [-1, 0, 1, 2]
    _, ax = plt.subplots(figsize=(6, 5), dpi=100)
    pl.domain(dom, ax=ax)
    rgb = _rendered_rgb(ax, centres)
    expect = [
        to_rgb(pl.OTHER),
        (1.0, 1.0, 1.0),
        _lighten(pl.CATEGORICAL[0], _LIGHT_DOMAIN),
        _lighten(pl.CATEGORICAL[1], _LIGHT_DOMAIN),
    ]
    np.testing.assert_allclose(rgb, expect, atol=2 / 255)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["a", "b", "empty", "not observed"]
    # a point drawn on the raster sits at its own coordinates
    pp = PointPattern(centres, np.zeros(4, dtype=int), (("cell", "x"),))
    ax = pl.domain(dom, pp)
    np.testing.assert_allclose(ax.collections[-1].get_offsets(), centres)
    xmin, ymin, xmax, ymax = dom.extent
    assert ax.images[0].get_extent() == [xmin, xmax, ymin, ymax]


# ----------------------------------------------------------------------
# interaction


def _model(pp):
    inter = LinearInteraction(pp.vocab, BASIS)
    rng = np.random.default_rng(1)
    with __import__("torch").no_grad():
        for p in inter.parameters():
            p.copy_(__import__("torch").as_tensor(rng.normal(size=p.shape)))
    return inter


def test_interaction_curves_match_profile():
    pp = make_pattern()
    inter = _model(pp)
    pairs = [("c0", "c1"), (("microbe", "m0"), ("cell", "c0")), ("m2", "m2")]
    ax = pl.interaction(inter, pairs)
    r = np.linspace(0.0, BASIS.r_max, 241)
    phi = inter.profile(r)
    curves = [ln for ln in ax.get_lines() if len(ln.get_xdata()) == len(r)]
    v = list(pp.vocab)
    for ln, (a, b), color in zip(curves, [(0, 1), (2, 0), (4, 4)], pl.CATEGORICAL):
        np.testing.assert_allclose(ln.get_xdata(), r)
        np.testing.assert_allclose(ln.get_ydata(), phi[:, a, b])
        assert to_hex(ln.get_color()) == color
    assert v[0] == ("cell", "c0")
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["c0 × c1", "m0 × c0", "m2 × m2"]
    assert ax.get_xlabel() == "distance r (µm)" and ax.get_ylabel() == "pair potential φ(r)"


class _Stub:
    """An interaction with a known profile: c0 x c1 is -100 below 3 µm."""

    def __init__(self, vocab):
        self.vocab, self.basis = vocab, BASIS

    def profile(self, r):
        r = np.atleast_1d(np.asarray(r, float))
        out = np.zeros((len(r), len(self.vocab), len(self.vocab)))
        out[:] = (0.5 * np.sin(r / 3.0))[:, None, None]
        deep = np.where(r < 3.0, -100.0, 0.5 * np.sin(r / 3.0))
        out[:, 0, 1] = out[:, 1, 0] = deep
        return out


def _curves(ax):
    """The curve pieces (not the zero line, not pins)."""
    return [ln for ln in ax.get_lines() if ln.get_marker() in ("None", "", None)
            and len(ln.get_xdata()) > 2]  # fmt: skip


HC = HardCore({"cell": 3.0})


def test_interaction_hard_core_per_pair():
    pp = make_pattern()
    inter = _model(pp)
    ax = pl.interaction(inter, [("c0", "c1"), ("m0", "m1"), ("c0", "m1")], hard_core=HC)
    lines = _curves(ax)
    assert len(lines) == 3  # one line per pair; nothing below r0
    hc, mic, mixed = lines
    assert hc.get_xdata()[0] == 3.0 and hc.get_xdata().min() == 3.0  # from r0 on
    assert all(ln.get_linestyle() == "-" for ln in lines)
    assert to_hex(hc.get_color()) == pl.CATEGORICAL[0]
    for ln in (mic, mixed):
        assert ln.get_xdata()[0] == 0.0  # no hard core: the whole curve
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["c0 × c1 (hard core 3 µm)", "m0 × m1", "c0 × m1"]
    assert not ax.patches  # mixed pairs: no shaded area
    assert _pair_hard_core(HC, ("cell", "c0"), ("microbe", "m1")) is None
    assert _pair_hard_core(HC, ("microbe", "m0"), ("microbe", "m1")) is None
    assert _pair_hard_core(HC, ("cell", "c0"), ("cell", "c0")) == 3.0
    assert _pair_hard_core(None, ("cell", "c0"), ("cell", "c0")) is None
    # the lines are profile(r) at their own distances
    v = list(pp.vocab)
    pairs = [(0, 1), (v.index(("microbe", "m0")), v.index(("microbe", "m1"))),
             (0, v.index(("microbe", "m1")))]  # fmt: skip
    for ln, (a, b) in zip(lines, pairs):
        np.testing.assert_allclose(ln.get_ydata(), inter.profile(ln.get_xdata())[:, a, b])
    # the same r0 for every pair: shaded, with the text
    ax = pl.interaction(inter, [("c0", "c1"), ("c1", "c1")], hard_core=HC)
    assert len(ax.patches) == 1
    assert np.isclose(ax.patches[0].get_x(), 0.0) and np.isclose(ax.patches[0].get_width(), 3.0)
    assert "hard core" in [t.get_text() for t in ax.texts]
    # no end labels: the only texts are the hard-core note
    assert [t.get_text() for t in ax.texts] == ["hard core"]
    # without hard_core: whole curves, no note
    ax = pl.interaction(inter, [("c0", "c1"), ("m0", "m1")])
    assert len(_curves(ax)) == 2 and not ax.texts and not ax.patches


def test_interaction_y_range_from_the_valid_parts():
    pp = make_pattern()
    stub = _Stub(pp.vocab)
    ax = pl.interaction(stub, [("c0", "c1"), ("m0", "m1")], hard_core=HC)
    lo, hi = ax.get_ylim()
    assert -1.0 < lo < -0.5 and 0.5 < hi < 1.0  # -100 inside the hard core does not count
    assert not ax.texts  # no note: nothing is drawn below r0
    # without the hard core the -100 is valid and sets the range
    ax = pl.interaction(stub, [("c0", "c1")])
    assert ax.get_ylim()[0] < -100


def test_interaction_pins():
    pp = make_pattern()
    inter = _model(pp)
    pinned = PinnedInteraction(inter, [(("cell", "c0"), ("cell", "c1"), 10.0, 0.5)])
    ax = pl.interaction(pinned, [("c1", "c0"), ("m0", "m1")])
    markers = [ln for ln in ax.get_lines() if ln.get_marker() == "o"]
    assert len(markers) == 1
    np.testing.assert_allclose(markers[0].get_xydata(), [[10.0, 0.5]])
    assert to_hex(markers[0].get_color()) == pl.CATEGORICAL[0]
    assert markers[0].get_markersize() >= 8
    # a pin inside the hard core is drawn too
    pinned = PinnedInteraction(inter, [(("cell", "c0"), ("cell", "c1"), 2.0, 0.0)])
    ax = pl.interaction(pinned, [("c0", "c1")], hard_core=HC)
    markers = [ln for ln in ax.get_lines() if ln.get_marker() == "o"]
    np.testing.assert_allclose(markers[0].get_xydata(), [[2.0, 0.0]])


def test_interaction_errors():
    pp = make_pattern(4, 4)
    inter = LinearInteraction(pp.vocab, BASIS)
    with pytest.raises(ValueError, match="several plots"):
        pl.interaction(inter, [("c0", "c0")] * 9)
    with pytest.raises(ValueError, match="unknown"):
        pl.interaction(inter, [("c0", "zz")])


# ----------------------------------------------------------------------
# trace


def _trace():
    import pandas as pd

    e = np.arange(0, 50, 5)
    t = pd.DataFrame({"epoch": e, "nll_fit": 5 - e / 50, "nll_val": 5.2 - e / 60})
    t["best"] = t.epoch == 35
    return t


def test_trace_marks_the_selected_epoch():
    ax = pl.trace(_trace(), select_from=20)
    texts = [t.get_text().strip() for t in ax.texts]
    assert "selected epoch 35" in texts and "end of ramp" in texts
    vlines = [ln for ln in ax.get_lines() if ln.get_linestyle() == "--"]
    assert len(vlines) == 1 and vlines[0].get_xdata()[0] == 35
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["fit", "val"]


# ----------------------------------------------------------------------
# sm.pl


def test_smalti_pl_same_as_direct():
    dom = make_domain()
    pp = make_pattern(n=600)
    pp = pp.subset(dom.label_at(pp.xy) > 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti(pp, dom, {"cell": ["a", "b"], "microbe": ["a", "b"]}, hard_core={"cell": 0.1},
                    basis=BASIS, spacing_um=5.0, interaction="linear")  # fmt: skip
    with pytest.raises(ValueError, match="not fitted"):
        sm.pl.trace()
    sm.fit(epochs=4)

    def same(a, b):
        np.testing.assert_array_equal(
            a.collections[-1].get_offsets(), b.collections[-1].get_offsets()
        )
        assert [to_hex(c) for c in a.collections[-1].get_facecolors()] == [
            to_hex(c) for c in b.collections[-1].get_facecolors()
        ]

    same(sm.pl.pattern(color_by="type"), pl.pattern(pp, dom, color_by="type"))
    same(sm.pl.domain(), pl.domain(dom, pp))
    pairs = [("c0", "c1")]
    a = sm.pl.interaction(pairs)
    b = pl.interaction(sm.model.interaction, pairs, hard_core=sm.hard_core)
    for la, lb in zip(a.get_lines(), b.get_lines()):
        np.testing.assert_array_equal(la.get_xydata(), lb.get_xydata())
    assert len(a.patches) == len(b.patches) == 1
    a, b = sm.pl.trace(), pl.trace(sm.trace_)
    for la, lb in zip(a.get_lines(), b.get_lines()):
        np.testing.assert_array_equal(la.get_xydata(), lb.get_xydata())


def test_import_smalti_loads_no_matplotlib():
    code = (
        "import sys, smalti; "
        "assert 'matplotlib' not in sys.modules; "
        "smalti.pl; assert 'matplotlib' not in sys.modules; "
        "smalti.pl.CATEGORICAL"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ----------------------------------------------------------------------
# interaction_heatmap


def _strength_table():
    from smalti import compare

    pp = make_pattern(3, 4)
    base = _model(pp)
    reps = [base]
    for k in range(3):
        other = LinearInteraction(pp.vocab, BASIS)
        rng = np.random.default_rng(10 + k)
        with __import__("torch").no_grad():
            other.A.copy_(
                base.A + 0.05 * __import__("torch").as_tensor(rng.normal(size=base.A.shape))
            )
        reps.append(other)
    return compare.interaction_strength(reps, sizes={"cell": 1.0, "microbe": 0.5})


def test_interaction_heatmap():
    table = _strength_table()
    ax = pl.interaction_heatmap(table)
    M = np.asarray(ax.images[0].get_array())
    np.testing.assert_allclose(M, M.T)
    names = [t.get_text() for t in ax.get_yticklabels()]
    cells, mics = names[:3], names[3:]
    assert set(cells) == {"c0", "c1", "c2"} and set(mics) == {"m0", "m1", "m2", "m3"}
    for block in (slice(0, 3), slice(3, 7)):  # row_mean: ascending within each block
        means = np.nanmean(M[block, block], axis=1)
        assert (np.diff(means) >= 0).all()
    ax = pl.interaction_heatmap(table, order="table")
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        "c0",
        "c1",
        "c2",
        "m0",
        "m1",
        "m2",
        "m3",
    ]
    # the stars: each off-diagonal pair twice, the diagonal once
    starred = table[table.stars != ""]
    want = sum(1 if a == b else 2 for a, b in zip(starred.mark_a, starred.mark_b))
    drawn = [t for t in ax.texts if set(t.get_text()) == {"*"}]
    assert len(drawn) == want > 0
    assert not [t for t in pl.interaction_heatmap(table, stars=False).texts
                if set(t.get_text()) == {"*"}]  # fmt: skip
    # pinned colour scale, and the line between the blocks
    ax = pl.interaction_heatmap(table, vmax=2.0, linthresh=0.1)
    norm = ax.images[0].norm
    assert norm.vmax == 2.0 and norm.vmin == -2.0 and np.isclose(norm.linthresh, 0.1)
    edges = sorted(
        {ln.get_ydata()[0] for ln in ax.get_lines() if ln.get_ydata()[0] == ln.get_ydata()[1]}
    )
    assert edges == [2.5]
    ax = pl.interaction_heatmap(table, norm="linear", vmax=2.0)
    assert type(ax.images[0].norm).__name__ == "TwoSlopeNorm"
    cb_label = ax.figure.axes[-1].get_ylabel()
    assert "I_" in cb_label and "rel" in cb_label


# ----------------------------------------------------------------------
# maps of smalti.tl


def _tl_fields():
    from test_tl import toy_fields

    f, expected = toy_fields()
    f["y"] = np.tile([0.0, 10.0, 20.0], 50)
    f["x"] = np.repeat(np.arange(50) * 10.0, 3)
    f["total:cell"] = np.linspace(0.001, 0.01, len(f))
    f["log_lambda:cell:A"] = np.log(f["total:cell"] / 2)
    f["dominant:cell"] = np.where(expected == 0, "A", "B").astype(object)
    f.attrs |= {"vocab": [("cell", "A"), ("cell", "B")], "blocks": ["cell"]}
    return f, expected


def test_field_and_dominant_maps():
    f, _ = _tl_fields()
    ax = pl.field(f, "total:cell")
    im = ax.get_images()[0]
    assert im.get_array().shape == (3, 50)
    assert im.get_extent() == [-5.0, 495.0, -5.0, 25.0]  # pixel = node spacing, y up
    lo, hi = np.log10(0.001), np.log10(0.01)
    np.testing.assert_allclose([np.nanmin(im.get_array()), np.nanmax(im.get_array())], [lo, hi])
    ax = pl.field(f, "log_lambda:cell:A", vmin=-4, vmax=-2)
    assert ax.get_images()[0].get_clim() == (-4, -2)
    with pytest.raises(TypeError, match="dominant"):
        pl.field(f, "dominant:cell")
    ax = pl.dominant(f, "cell")
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["A (60 nodes)", "B (90 nodes)"]


def test_cluster_colours_are_the_same_in_umap_and_on_the_section():
    f, labels = _tl_fields()
    emb = f[["z_shared_0", "z_shared_1"]].to_numpy()
    ax1 = pl.latent_umap(emb, labels)
    ax2 = pl.clusters_on_section(f, labels)
    colours = pl.cluster_colors(3)
    leg1 = [to_hex(h.get_markerfacecolor()) for h in ax1.get_legend().legend_handles]
    leg2 = [to_hex(h.get_markerfacecolor()) for h in ax2.get_legend().legend_handles]
    assert leg1 == leg2 == colours
    pts = ax1.collections[0].get_facecolors()
    np.testing.assert_allclose(pts[:, :3], [to_rgb(colours[c]) for c in labels], atol=1e-6)
    img = ax2.get_images()[0].get_array()
    # node (x = 0, y = 0) is the first row of fields: its colour, at row 0, col 0
    np.testing.assert_allclose(img[0, 0, :3], to_rgb(colours[labels[0]]), atol=1e-6)
    assert "cluster 0 (60 nodes)" in [t.get_text() for t in ax1.get_legend().get_texts()]
