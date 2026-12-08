"""Lumen-kernel control of the E514 clustering: diagnostics, simulations, statistics.

Variants: ``800`` (the main tanh case-study fits), ``300`` and ``150`` (lumen
kernel of the gene input; ``g_lumen_fits.py``). Per variant and section (G511,
E514; the reference section for ``800`` only), on the seed-0 fit:

- 39 joint birth-death simulations (``simulate_many``, root seed 0, defaults of
  `Smalti.simulate`), cached in ``out/lumen_control/L<v>/sims_<section>.npz``
  (the main E514 and reference simulations of round 1 are reused);
- point counts per block (and microbes in tissue / lumen) against the fit part;
- G(r) envelope tests of the three block pairs, BH over the three;
- 1a: the unsaturated interaction sum S(u, c_u) at every microbial point, with
  the fit part (observed) or the simulated pattern itself as neighbours: share
  with S > 2 and S > 2.9 (the soft bound is 3);
- 1b: per genus, G(10 µm) and G(20 µm) (nearest same-genus neighbour, no edge
  correction) and the share of points with >= 5 same-genus neighbours within
  20 µm, observed vs simulated (mean over the 39 chains);
- a map of observed vs one simulation (host cells, microbial reads).

Over the seeds (curves of all 5 seeds per section): I_rel over 1-2 contact
diameters, ``compare.difference`` (E514 - G511, Welch, BH), the case-study
statistics, and the agreement with the main variant.

    uv run python studies/paper_regen/g_lumen_analyse.py diag      # 1a-1d, main fits
    uv run python studies/paper_regen/g_lumen_analyse.py variants  # 300 and 150
    uv run python studies/paper_regen/g_lumen_analyse.py stats     # case-study statistics
"""

from __future__ import annotations

import importlib.util
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.spatial import cKDTree

import common as C

LC = C.OUT / "lumen_control"
VARIANTS = (800, 300, 150)
SECTIONS = {"G511": "GSM9247063", "E514": "GSM9456848"}
N_SIM = 39
BLOCK_PAIRS = [("block:cell", "block:cell"), ("block:cell", "block:microbe"),
               ("block:microbe", "block:microbe")]  # fmt: skip
WINDOW = (1.0, 2.0)
MIN_FIT = 50


def _module(name, file):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fit_path(name: str, v: int):
    folder = "fits_common_tanh" + ("" if v == 800 else f"_L{v}")
    return C.TUMOUR / "out" / folder / f"{SECTIONS[name]}_common_g511_seed0.pt"


def load_fit(name: str, v: int):
    from smalti import Smalti

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "ref":
            return C.ref_fits(seeds=(0,))[0]
        return Smalti.load(fit_path(name, v))


def sims_of(sm, name: str, v: int):
    if name == "ref":
        cache = C.SIMS_REF
    elif name == "E514" and v == 800:
        cache = C.OUT / "sims_e514_tanh_seed0.npz"
    else:
        cache = LC / f"L{v}" / f"sims_{name}.npz"
        cache.parent.mkdir(parents=True, exist_ok=True)
    return C.ref_sims(sm, N_SIM, cache=cache)


# ----------------------------------------------------------------------
# diagnostics


@torch.no_grad()
def s_at_microbes(sm, p) -> np.ndarray:
    """Unsaturated S(u, c_u) at the microbial points of ``p``, with ``p`` as neighbours."""
    from smalti.model import neighbour_sums

    inter = sm._base
    nb = neighbour_sums(p.xy, p, sm.basis, exclude_zero=True)
    dtype = next(inter.parameters()).dtype
    s = np.zeros((p.n, len(p.vocab)))
    if nb.n_active:
        s[nb.active] = inter.raw(torch.as_tensor(nb.values, dtype=dtype)).double().numpy()
    own = s[np.arange(p.n), p.mark]
    mic = p.point_block == p.blocks.index("microbe")
    return own[mic]


def genus_stats(p) -> pd.DataFrame:
    rows = []
    for k, (b, g) in enumerate(p.vocab):
        if b != "microbe":
            continue
        xy = p.xy[p.mark == k]
        if len(xy) < 2:
            rows.append({"genus": g, "n": len(xy), "G10": np.nan, "G20": np.nan, "share5": np.nan})
            continue
        tree = cKDTree(xy)
        d, _ = tree.query(xy, k=2)
        nn = d[:, 1]
        cnt = tree.query_ball_point(xy, 20.0, return_length=True) - 1
        rows.append({"genus": g, "n": len(xy), "G10": float((nn <= 10).mean()), "G20": float((nn <= 20).mean()),
                     "share5": float((cnt >= 5).mean())})  # fmt: skip
    return pd.DataFrame(rows)


def counts(sm, p) -> dict:
    gm = sm.model.intensity
    region = gm.region_index(p.xy)
    out = {}
    for i, b in enumerate(p.blocks):
        on = p.point_block == i
        out[b] = int(on.sum())
        if b == "microbe":
            for r, rn in enumerate(gm.regions):
                out[f"microbe_{rn}"] = int((on & (region == r)).sum())
    return out


def section_map(sm, sims, path, title: str) -> None:
    F3 = _module("sections_fig3a", C.TUMOUR / "sections_fig3a.py")
    F3.palettes()
    fit = sm.split.fit
    xy = np.vstack([fit.xy, sims[0].xy])
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    pad = 0.02 * (hi - lo).max()
    fig, axes = plt.subplots(2, 2, figsize=(14, 14), layout="constrained")
    for col, (p, lab) in enumerate(((fit, "observed (fit part)"), (sims[0], "simulated (seed-0 fit)"))):
        for row, block in enumerate(("cell", "microbe")):
            ax = axes[row, col]
            on = p.point_block == p.blocks.index(block)
            names = [p.vocab[k][1] for k in p.mark[on]]
            pal = F3.CELL_PALETTE if block == "cell" else F3.MICROBE_PALETTE
            ax.scatter(p.xy[on, 0], p.xy[on, 1], s=2.0 if block == "cell" else 0.6,
                       c=[pal.get(m, pal.get(F3.OTHER, "0.5")) for m in names], lw=0, rasterized=True)  # fmt: skip
            ax.set_xlim(lo[0] - pad, hi[0] + pad)
            ax.set_ylim(lo[1] - pad, hi[1] + pad)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(f"{'host cells' if block == 'cell' else 'microbial reads'}, {lab} ({int(on.sum()):,})",
                         fontsize=13)  # fmt: skip
    fig.suptitle(title, fontsize=15)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def cluster_map(sm, sims, genera, path) -> None:
    fit = sm.split.fit
    dom = sm.domain
    code = {v: k for k, v in dom.names.items()}
    x0, y0 = dom.origin
    h, w = dom.labels.shape
    xs = x0 + (np.arange(w) + 0.5) * dom.px_um
    ys = y0 + (np.arange(h) + 0.5) * dom.px_um
    fig, axes = plt.subplots(1, 2, figsize=(18, 9), layout="constrained")
    colors = plt.get_cmap("tab10").colors
    for ax, (p, lab) in zip(axes, ((fit, "observed (fit part)"), (sims[0], "simulated (seed 0, chain 0)"))):
        mic = p.point_block == p.blocks.index("microbe")
        ax.scatter(fit.xy[fit.point_block == fit.blocks.index("microbe"), 0],
                   fit.xy[fit.point_block == fit.blocks.index("microbe"), 1], s=0.4, c="0.75", lw=0,
                   rasterized=True, label="observed reads (all genera)")  # fmt: skip
        for g, c in zip(genera, colors):
            k = p.vocab.index(("microbe", g))
            sel = mic & (p.mark == k)
            ax.scatter(p.xy[sel, 0], p.xy[sel, 1], s=2.5, color=c, lw=0, label=f"{C.short(g)} ({int(sel.sum())})",
                       rasterized=True)  # fmt: skip
        ax.contour(xs, ys, dom.labels == code["lumen"], levels=[0.5], colors="black", linewidths=0.8)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"E514, {lab}: the five genera with the largest simulated excess", fontsize=12)
        ax.legend(markerscale=4, fontsize=9, loc="lower left", frameon=False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def simulate_and_diagnose(name: str, v: int) -> dict:
    sm = load_fit(name, v)
    sims = sims_of(sm, name, v)
    fit = sm.split.fit
    out = {"section": name, "lumen": v}
    # counts
    obs = counts(sm, fit)
    sim = pd.DataFrame([counts(sm, q) for q in sims]).mean()
    for k, val in obs.items():
        out[f"obs_{k}"], out[f"sim_{k}"] = val, float(sim[k])
    # envelopes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, tests = sm.envelope("G", BLOCK_PAIRS, simulated=sims)
    for (a, b), p, q in zip(BLOCK_PAIRS, tests.p, tests.p_bh):
        tag = f"{a.split(':')[1]}-{b.split(':')[1]}"
        out[f"p_{tag}"], out[f"p_bh_{tag}"] = float(p), float(q)
    # 1a
    s_obs = s_at_microbes(sm, fit)
    s_sim = np.concatenate([s_at_microbes(sm, q) for q in sims])
    for thr in (2.0, 2.9):
        out[f"S>{thr}_obs"], out[f"S>{thr}_sim"] = float((s_obs > thr).mean()), float((s_sim > thr).mean())
    out["S_median_obs"], out["S_median_sim"] = float(np.median(s_obs)), float(np.median(s_sim))
    # 1b
    g_obs = genus_stats(fit).set_index("genus")
    g_sim = pd.concat([genus_stats(q).set_index("genus") for q in sims]).groupby(level=0).mean()
    gen = g_obs.join(g_sim, lsuffix="_obs", rsuffix="_sim")
    gen["excess_share5"] = gen.share5_sim - gen.share5_obs
    gen["excess_G20"] = gen.G20_sim - gen.G20_obs
    gen.to_csv(LC / f"L{v}" / f"genus_{name}.csv")
    out["share5_obs_all"] = float((g_obs.share5 * g_obs.n).sum() / g_obs.n.sum())
    out["share5_sim_all"] = float((g_sim.share5 * g_sim.n).sum() / g_sim.n.sum())
    out["top5_excess"] = ", ".join(gen.excess_share5.sort_values(ascending=False).index[:5])
    if name != "ref":
        section_map(sm, sims, C.OUT / f"{name.lower()}_sim_map_{'main' if v == 800 else f'L{v}'}.png",
                    f"{name}, lumen kernel {v} µm: observed vs one simulation of the seed-0 fit")  # fmt: skip
    if name == "E514" and v == 800:
        cluster_map(sm, sims, list(gen.excess_share5.sort_values(ascending=False).index[:5]),
                    C.OUT / "e514_cluster_diagnostic.png")  # fmt: skip
    print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in out.items()}, flush=True)
    return out


def run_sims(variants, names) -> None:
    rows = []
    for v in variants:
        (LC / f"L{v}").mkdir(parents=True, exist_ok=True)
        for name in names:
            if name == "ref" and v != 800:
                continue
            rows.append(simulate_and_diagnose(name, v))
    out = LC / "simulation_diagnostics.csv"
    old = pd.read_csv(out) if out.exists() else None
    new = pd.DataFrame(rows)
    if old is not None:
        old = old[~old.set_index(["section", "lumen"]).index.isin(new.set_index(["section", "lumen"]).index)]
    pd.concat([old, new]).to_csv(out, index=False)


# ----------------------------------------------------------------------
# case-study statistics over the seeds


def strength(name: str, v: int):
    from smalti import compare

    DC = _module("tumour_difference_common", C.TUMOUR / "difference_common.py")
    tabs = [pd.read_parquet(LC / f"L{v}" / f"{name}_seed{s}_curves.parquet") for s in range(5)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compare.interaction_strength(tabs, sizes=DC.sizes(SECTIONS[name]), window=WINDOW)


def case_stats() -> None:
    from smalti import compare

    fitcnt = {n: load_fit(n, 800).split.fit.counts() for n in SECTIONS}

    def enough(t):
        return all(fitcnt[n].get(t, 0) >= MIN_FIT for n in SECTIONS)

    diffs, rows, pnll = {}, [], []
    for v in VARIANTS:
        if not all((LC / f"L{v}" / f"{n}_seed4_curves.parquet").exists() for n in SECTIONS):
            continue
        t = {n: strength(n, v) for n in SECTIONS}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = compare.difference(t["E514"], t["G511"], labels=("E514", "G511"))
        d["compared"] = [enough((a, b)) and enough((c, e)) for a, b, c, e in zip(d.block_a, d.mark_a, d.block_b, d.mark_b)]
        d = d[d.compared].copy()
        d["kind"] = d.block_a + "-" + d.block_b
        d.to_csv(LC / f"L{v}" / "case_difference.csv", index=False)
        diffs[v] = d
        row = {"lumen": v, "pairs": len(d), "q<0.05": int((d.q < 0.05).sum())}
        for k, g in d.groupby("kind"):
            sig = g[g.q < 0.05]
            row |= {f"{k}_n": len(g), f"{k}_increase": int((g.delta > 0).sum()), f"{k}_q05": len(sig),
                    f"{k}_q05_up": int((sig.delta > 0).sum()), f"{k}_q05_down": int((sig.delta < 0).sum()),
                    f"{k}_median_delta": float(g.delta.median()),
                    f"{k}_same_sign": int((np.sign(g.mean_E514) == np.sign(g.mean_G511)).sum())}  # fmt: skip
        mm = d[d.kind == "microbe-microbe"]
        for partner in ("Lactobacillus", "Clostridium", "Faecalibaculum"):
            r = mm[((mm.mark_a == "Lactobacillus") & (mm.mark_b == partner)) |
                   ((mm.mark_b == "Lactobacillus") & (mm.mark_a == partner))]  # fmt: skip
            if len(r):
                row |= {f"Lacto_x_{partner}_E514": float(r.mean_E514.iloc[0]),
                        f"Lacto_x_{partner}_G511": float(r.mean_G511.iloc[0]), f"Lacto_x_{partner}_q": float(r.q.iloc[0])}  # fmt: skip
        lac = mm[(mm.mark_a == "Lactobacillus") | (mm.mark_b == "Lactobacillus")]
        row |= {"Lacto_gain": int((lac.delta > 0).sum()), "Lacto_gain_q05": int(((lac.delta > 0) & (lac.q < 0.05)).sum())}
        rows.append(row)
        for n in SECTIONS:
            for s in range(5):
                p = pd.read_csv(LC / f"L{v}" / f"{n}_seed{s}_pnll.csv")
                pnll.append(p)
    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(LC / "case_stats.csv", index=False)
    pd.set_option("display.width", 250)
    print(stats_df.T.to_string())
    # agreement with the main variant
    agree = []
    key = ["block_a", "mark_a", "block_b", "mark_b"]
    for v, d in diffs.items():
        if v == 800 or 800 not in diffs:
            continue
        j = diffs[800].set_index(key).join(d.set_index(key), rsuffix="_v", how="inner")
        for k, g in j.groupby("kind"):
            agree.append({"lumen": v, "block": k, "n": len(g),
                          "spearman_E514": stats.spearmanr(g.mean_E514, g.mean_E514_v).statistic,
                          "spearman_G511": stats.spearmanr(g.mean_G511, g.mean_G511_v).statistic,
                          "spearman_delta": stats.spearmanr(g.delta, g.delta_v).statistic,
                          "delta_same_sign": float((np.sign(g.delta) == np.sign(g.delta_v)).mean())})  # fmt: skip
    ag = pd.DataFrame(agree)
    ag.to_csv(LC / "agreement_with_main.csv", index=False)
    print(ag.round(3).to_string(index=False))
    pn = pd.concat(pnll)
    summ = pn.groupby(["lumen", "section", "part", "block", "region"]).pnll.agg(["mean", "std"]).reset_index()
    summ.to_csv(LC / "pnll_summary.csv", index=False)
    show = summ[((summ.block == "all") & (summ.region == "all")) |
                ((summ.block == "cell") & (summ.region == "tissue")) |
                ((summ.block == "microbe") & (summ.region != "all"))]  # fmt: skip
    print(show.pivot_table(index=["section", "part", "block", "region"], columns="lumen", values="mean").round(4))


if __name__ == "__main__":
    C.quiet()
    what = sys.argv[1] if len(sys.argv) > 1 else "diag"
    if what == "diag":
        run_sims([800], ["E514", "G511", "ref"])
    elif what == "variants":
        run_sims([300, 150], ["E514", "G511"])
    elif what == "stats":
        case_stats()
