"""`smalti.evaluate.stats`: G, K, L and g against naive double loops and Poisson theory."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from smalti import Domain, PointPattern
from smalti.evaluate import stats
from smalti.evaluate.stats import (
    k_function,
    l_function,
    nearest_neighbour_G,
    overlap_area,
    pair_correlation,
)

# an L-shaped tissue with a hole, a lumen strip; 2-µm pixels, 160 x 120 µm
LABELS = np.ones((60, 80), dtype=np.int8)
LABELS[35:, 45:] = 0  # the missing corner of the L
LABELS[10:18, 10:20] = 0  # a hole
LABELS[:, 70:] = 2  # lumen strip on the right
DOMAIN = Domain(LABELS, 2.0, names={1: "tissue", 2: "lumen"})
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
VOCAB = (("cell", "A"), ("cell", "B"), ("microbe", "x"))


def small_pattern(seed: int = 0, n: int = 260) -> PointPattern:
    rng = np.random.default_rng(seed)
    xy = rng.uniform([0, 0], [160, 120], (4 * n, 2))
    lab = DOMAIN.label_at(xy)
    mark = rng.integers(0, 3, len(xy))
    ok = np.where(mark < 2, lab == 1, lab >= 1)
    xy, mark = xy[ok][:n], mark[ok][:n]
    xy[1] = xy[0]  # a duplicate pair at distance 0
    mark[1] = mark[0]
    return PointPattern(xy, mark, VOCAB)


PP = small_pattern()
R = np.array([0.0, 0.5, 3.0, 7.5, 12.0, 20.0, 25.0])
PAIRS = [
    (("cell", "A"), ("cell", "A")),  # the same type
    ("A", "B"),  # same window
    ("A", "x"),  # windows differ
    ("x", "A"),
    ("block:cell", "A"),  # A lies inside the block
    ("block:cell", "block:microbe"),
]


# ----------------------------------------------------------------------
# naive references


def _type(spec):
    return stats._types(PP, DOMAIN, SUPPORT, [spec])[stats._key(spec)]


def naive_second_order(spec_a, spec_b, r, correction, h=None):
    """K (h None) or g by a double loop over all pairs, with the module's weights."""
    ta, tb = _type(spec_a), _type(spec_b)
    b_i = stats._boundary_distance(DOMAIN, tb.mask, ta.xy)
    out = np.zeros(len(r))
    eligible = np.zeros(len(r))
    w_none = 1.0 / ((ta.mask & tb.mask).sum() * DOMAIN.pixel_area)
    for i in range(ta.n):
        for k, rk in enumerate(r):
            if correction == "border" and b_i[i] < rk:
                continue
            eligible[k] += 1
            for j in range(tb.n):
                if ta.gid[i] == tb.gid[j]:
                    continue
                dxy = tb.xy[j] - ta.xy[i]
                d = math.hypot(*dxy)
                if d > rk + (h or 0.0):
                    continue
                if correction == "translation":
                    w = 1.0 / overlap_area(DOMAIN, ta.mask, tb.mask, dxy[None], reach=40.0)[0]
                elif correction == "none":
                    w = w_none
                else:
                    w = 1.0
                if h is None:
                    out[k] += w * (d <= rk)
                elif abs(rk - d) <= h:
                    out[k] += w * 0.75 / h * (1 - (rk - d) ** 2 / h**2)
    same = np.array_equal(ta.gid, tb.gid)
    if correction == "border":
        lam_b = ((tb.n - 1) if same else tb.n) / tb.area
        den = lam_b * eligible
    else:
        den = (ta.n * (ta.n - 1) / ta.area**2) if same else ta.n * tb.n / (ta.area * tb.area)
        den = np.full(len(r), den)
    with np.errstate(divide="ignore", invalid="ignore"):
        if h is None:
            return np.where(den > 0, out / den, np.nan)
        return np.where((den > 0) & (r > 0), out / (den * 2 * np.pi * r), np.nan)


def naive_G(spec_a, spec_b, r, correction):
    ta, tb = _type(spec_a), _type(spec_b)
    nn = np.array(
        [
            min(math.hypot(*(tb.xy[j] - ta.xy[i])) for j in range(tb.n) if tb.gid[j] != ta.gid[i])
            for i in range(ta.n)
        ]
    )
    if correction == "none":
        return np.array([(nn <= rk).mean() for rk in r])
    b = stats._boundary_distance(DOMAIN, tb.mask, ta.xy)
    return np.array([((nn <= rk) & (b >= rk)).sum() / (b >= rk).sum() for rk in r])


MAX_DEV: dict[str, float] = {}


def _compare(got, want, name):
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12, equal_nan=True)
    both = np.isfinite(want)
    MAX_DEV[name] = float(np.abs(got[both] - want[both]).max(initial=0.0))


@pytest.mark.parametrize("correction", ["translation", "border", "none"])
@pytest.mark.parametrize("pair", PAIRS, ids=str)
def test_k_l_g_against_double_loop(pair, correction):
    K = k_function(PP, DOMAIN, SUPPORT, [pair], R, correction=correction).value.to_numpy()
    want_k = naive_second_order(*pair, R, correction)
    _compare(K, want_k, f"K {pair} {correction}")
    L = l_function(PP, DOMAIN, SUPPORT, [pair], R, correction=correction).value.to_numpy()
    _compare(L, np.sqrt(want_k / np.pi), f"L {pair} {correction}")
    h = 4.0
    g = pair_correlation(PP, DOMAIN, SUPPORT, [pair], R, correction=correction, bandwidth=h)
    _compare(g.value.to_numpy(), naive_second_order(*pair, R, correction, h), f"g {pair}")


@pytest.mark.parametrize("correction", ["border", "none"])
@pytest.mark.parametrize("pair", PAIRS, ids=str)
def test_G_against_double_loop(pair, correction):
    got = nearest_neighbour_G(PP, DOMAIN, SUPPORT, [pair], R, correction=correction)
    _compare(got.value.to_numpy(), naive_G(*pair, R, correction), f"G {pair} {correction}")


def test_chunks_do_not_change_the_result(monkeypatch):
    whole = pair_correlation(PP, DOMAIN, SUPPORT, PAIRS, R, bandwidth=3.0)
    monkeypatch.setattr(stats, "_CHUNK_PAIRS", 7)
    chunked = pair_correlation(PP, DOMAIN, SUPPORT, PAIRS, R, bandwidth=3.0)
    np.testing.assert_allclose(chunked.value, whole.value, rtol=1e-12, equal_nan=True)


# ----------------------------------------------------------------------
# gamma by FFT


def _direct_overlap(a: np.ndarray, b: np.ndarray, dy: int, dx: int) -> int:
    """``sum_x A[x] B[x + (dy, dx)]`` by shifting."""
    h, w = a.shape
    total = 0
    for i in range(h):
        for j in range(w):
            ii, jj = i + dy, j + dx
            if a[i, j] and 0 <= ii < h and 0 <= jj < w and b[ii, jj]:
                total += 1
    return total


def test_overlap_fft_against_direct_shifts():
    rng = np.random.default_rng(3)
    a = rng.random((17, 23)) < 0.6
    b = rng.random((17, 23)) < 0.5
    dom = Domain(np.ones((17, 23), np.int8), 1.5, origin=(3.0, -2.0), names={1: "t"})
    offsets = [(dy, dx) for dy in range(-6, 7, 2) for dx in range(-7, 8, 3)]
    dxy = np.array([[dx * 1.5, dy * 1.5] for dy, dx in offsets])
    got = overlap_area(dom, a, b, dxy, reach=15.0)
    want = np.array([_direct_overlap(a, b, dy, dx) for dy, dx in offsets]) * 1.5**2
    np.testing.assert_array_equal(got, want)


def test_overlap_between_pixels_is_exact():
    # quarter-pixel offsets: on a raster refined 4x they are whole pixels
    rng = np.random.default_rng(4)
    a = rng.random((9, 11)) < 0.6
    b = rng.random((9, 11)) < 0.6
    dom = Domain(np.ones((9, 11), np.int8), 1.0, names={1: "t"})
    fine_a, fine_b = np.kron(a, np.ones((4, 4), bool)), np.kron(b, np.ones((4, 4), bool))
    for dy4, dx4 in [(1, 0), (3, -2), (-5, 7), (6, 6), (-9, -3)]:
        got = overlap_area(dom, a, b, np.array([[dx4 / 4, dy4 / 4]]), reach=5.0)[0]
        want = _direct_overlap(fine_a, fine_b, dy4, dx4) / 16
        assert got == pytest.approx(want, abs=1e-12)


# ----------------------------------------------------------------------
# Poisson


SQUARE = Domain(np.ones((100, 100), np.int8), 2.0, names={1: "tissue"})  # 200 µm side
R_P = np.array([5.0, 10.0, 20.0, 40.0])
LAM = 0.004  # 160 points


def _poisson(rng) -> PointPattern:
    n = rng.poisson(LAM * 200 * 200)
    return PointPattern(rng.uniform(0, 200, (n, 2)), np.zeros(n, int), (("cell", "A"),))


def test_poisson_theory_over_repetitions():
    """Mean over 150 Poisson patterns within 4 standard errors of the theory.

    The tolerance is the spread of the estimate between the repetitions,
    sd / sqrt(150); 4 standard errors fail by chance with probability ~6e-5
    per value. Without correction K is biased low at 40 µm by far more.
    """
    rng = np.random.default_rng(11)
    reps = 150
    out = {k: [] for k in ("Kt", "Kb", "Kn", "g", "G", "Gn", "L")}
    pair = [("A", "A")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(reps):
            pp = _poisson(rng)
            lam = pp.n / SQUARE.area()
            area_k = np.pi * R_P**2
            out["Kt"].append(k_function(pp, SQUARE, None, pair, R_P).value / area_k)
            out["Kb"].append(
                k_function(pp, SQUARE, None, pair, R_P, correction="border").value / area_k
            )
            out["Kn"].append(
                k_function(pp, SQUARE, None, pair, R_P, correction="none").value / area_k
            )
            out["L"].append(l_function(pp, SQUARE, None, pair, R_P).value / R_P)
            out["g"].append(pair_correlation(pp, SQUARE, None, pair, R_P[1:]).value)
            theory = 1 - np.exp(-lam * np.pi * R_P**2)
            out["G"].append(nearest_neighbour_G(pp, SQUARE, None, pair, R_P).value - theory)
            out["Gn"].append(
                nearest_neighbour_G(pp, SQUARE, None, pair, R_P, correction="none").value - theory
            )
    target = {"Kt": 1, "Kb": 1, "L": 1, "g": 1, "G": 0}
    for k, t in target.items():
        v = np.array(out[k], dtype=float)
        mean, se = np.nanmean(v, axis=0), np.nanstd(v, axis=0, ddof=1) / np.sqrt(reps)
        # L = sqrt(K / pi) is biased by Jensen; allow 1 % on top
        slack = 0.01 if k == "L" else 0.0
        assert (np.abs(mean - t) <= 4 * se + slack).all(), (k, mean, se)
    kn = np.array(out["Kn"]).mean(axis=0)
    kt = np.array(out["Kt"]).mean(axis=0)
    assert kn[-1] < 0.9  # without correction pairs across the edge are lost (0.84 here)
    assert abs(kt[-1] - 1) < abs(kn[-1] - 1) / 5
    gn = np.array(out["Gn"]).mean(axis=0)
    assert (gn[1:3] < 0).all()  # G without correction underestimates (nearest points outside)


# ----------------------------------------------------------------------
# properties and edge cases


def test_symmetry_with_the_same_windows():
    for corr in ("translation", "none"):
        ab = k_function(PP, DOMAIN, SUPPORT, [("A", "B")], R, correction=corr).value
        ba = k_function(PP, DOMAIN, SUPPORT, [("B", "A")], R, correction=corr).value
        np.testing.assert_allclose(ab, ba, rtol=1e-12, equal_nan=True)


def test_table_layout_and_default_r():
    out = pair_correlation(PP, DOMAIN, SUPPORT, [("A", "x"), ("block:cell", "block:cell")])
    assert list(out.columns) == stats.COLUMNS
    assert set(out.type_a) == {"A", "block:cell"}
    r = out[out.type_a == "A"].r.to_numpy()
    # W_A ∩ W_x is the tissue: bbox 140 x 120 µm -> r up to 30 µm
    assert r[0] == 0 and r[-1] == 30.0 and np.allclose(np.diff(r), 0.5)
    row = out.iloc[0]
    assert row.n_a == (PP.mark == 0).sum()
    assert row.lambda_a == pytest.approx(row.n_a / DOMAIN.area("tissue"))
    assert row.lambda_b == pytest.approx(row.n_b / DOMAIN.area(["tissue", "lumen"]))


def test_points_outside_their_window_are_dropped_with_a_warning():
    xy = np.r_[PP.xy, [[150.0, 60.0]]]  # lumen, but type A lives in the tissue
    pp = PointPattern(xy, np.r_[PP.mark, 0], VOCAB)
    with pytest.warns(UserWarning, match="outside the window"):
        a = k_function(pp, DOMAIN, SUPPORT, [("A", "A")], R)
    np.testing.assert_allclose(a.value, k_function(PP, DOMAIN, SUPPORT, [("A", "A")], R).value)


def test_empty_and_tiny_types_give_nan():
    vocab = (*VOCAB[:2], ("cell", "C"), VOCAB[2])
    mark = np.where(PP.mark == 2, 3, PP.mark)
    pp = PointPattern(np.r_[PP.xy, [[30.0, 50.0]]], np.r_[mark, 2], vocab)
    with pytest.warns(UserWarning, match="too few points"):
        out = k_function(pp, DOMAIN, SUPPORT, [("C", "C")], R)
    assert out.value.isna().all()
    pp0 = PointPattern(PP.xy, mark, vocab)  # C has no points
    with pytest.warns(UserWarning, match="too few points"):
        out = nearest_neighbour_G(pp0, DOMAIN, SUPPORT, [("A", "C")], R)
    assert out.value.isna().all()


def test_errors():
    with pytest.raises(ValueError, match="unknown type"):
        k_function(PP, DOMAIN, SUPPORT, [("A", "nope")])
    with pytest.raises(ValueError, match="unknown block"):
        k_function(PP, DOMAIN, SUPPORT, [("block:nope", "A")])
    pp = PointPattern(PP.xy, PP.mark, (("cell", "A"), ("cell", "B"), ("microbe", "A")))
    with pytest.raises(ValueError, match="several blocks"):
        k_function(pp, DOMAIN, SUPPORT, [("A", "B")])
    with pytest.raises(ValueError, match="correction"):
        nearest_neighbour_G(PP, DOMAIN, SUPPORT, [("A", "B")], correction="translation")
    with pytest.raises(ValueError, match="increasing"):
        k_function(PP, DOMAIN, SUPPORT, [("A", "B")], [3.0, 1.0])
    with pytest.raises(ValueError, match="pairs"):
        k_function(PP, DOMAIN, SUPPORT, [])


def test_large_pair_counts_warn(monkeypatch):
    monkeypatch.setattr(stats, "WARN_PAIRS", 10)
    with pytest.warns(UserWarning, match="subsample"):
        k_function(PP, DOMAIN, SUPPORT, [("A", "B")], R)


def test_import_smalti_does_not_load_evaluate():
    import subprocess
    import sys

    code = (
        "import smalti, sys; print('smalti.evaluate.stats' in sys.modules, 'torch' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]
    code = "import smalti; smalti.evaluate.k_function; import sys; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False"]


def test_report_max_deviation():
    """Prints the largest absolute deviation from the double loops (for the report)."""
    if MAX_DEV:
        name = max(MAX_DEV, key=MAX_DEV.get)
        print(f"\nmax |implementation - double loop| = {MAX_DEV[name]:.2e} ({name})")
