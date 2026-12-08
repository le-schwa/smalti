"""B1-B8: case-study figures from the tanh fits (G511 = GSM9247063, E514 = GSM9456848).

Fits: ``studies/tumour/run_common.py --sections GSM9247063 GSM9456848 --tag _g511
--seeds 5 --tanh`` (one microbe vocabulary, hard core 7.6 µm in both sections).
I_rel over 1-2 contact diameters per section (its own cell sizes, microbes
2 µm), `compare.difference` (E514 - G511, Welch over the seeds, BH); pairs
with a type of < 50 fit points in either section are not compared.

- B1/B2 ``appendix_hosthost_all_pairs_healthy_tumor.png``,
  ``appendix_micmic_all_pairs_healthy_tumor.png``: every compared host-host /
  microbe-microbe pair, G511 blue, E514 red, mean +- sd over 5 seeds against
  r / (rho_a + rho_b), ordered by Delta I_rel, star for q < 0.05;
- B3/B4 ``appendix_heatmap_{g511,e514}_relative.png``: I_rel heatmap per
  section (types with >= 50 fit points), symlog, reproducibility stars;
- B5-B7: 39 simulations of the E514 seed-0 fit: map (observed fit part vs the
  first simulation), G(r) per block with the global rank envelope, per-mark
  counts;
- B8 ``latent_clusters_g511_e514.png``: UMAP of the latent field with 8
  k-means clusters and the clusters on the section, both sections.

    caffeinate -i uv run python studies/paper_regen/b_case_study.py [parts]
"""

from __future__ import annotations

import importlib.util
import math
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C


def _module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


DC = _module("tumour_difference_common", C.TUMOUR / "difference_common.py")
RC = DC.RC
assert RC.TANH
G511, E514 = "GSM9247063", "GSM9456848"
NAME = {G511: "G511", E514: "E514"}
COL = {G511: "#2166ac", E514: "#b2182b"}
TAG = "_g511"
SEEDS = range(5)
WINDOW = (1.0, 2.0)
MIN_FIT = 50
N_SIM = 39


def fits():
    return {g: [RC.load(g, s, TAG) for s in SEEDS] for g in (G511, E514)}


def counts(sm):
    fit = sm.split.fit
    return pd.Series([fit.vocab[k] for k in fit.mark]).value_counts()


def strength_tables(F):
    from smalti import compare

    tabs = {}
    for g, sms in F.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tabs[g] = compare.interaction_strength(sms, sizes=DC.sizes(g), window=WINDOW,
                                                   hard_core=sms[0].hard_core)  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diff = compare.difference(tabs[E514], tabs[G511], labels=("E514", "G511"))
    cnt = {g: counts(F[g][0]) for g in F}

    def enough(t):
        return all(cnt[g].get(t, 0) >= MIN_FIT for g in F)

    diff["compared"] = [enough((ba, ma)) and enough((bb, mb)) for ba, ma, bb, mb in
                        zip(diff.block_a, diff.mark_a, diff.block_b, diff.mark_b)]  # fmt: skip
    return tabs, diff, cnt


def label(m: str) -> str:
    return C.short(m)


def pair_grids(F, diff) -> None:
    sizes = {g: DC.sizes(g) for g in F}
    x = np.linspace(0, C.X_MAX, 201)
    prof = {}
    for g, sms in F.items():
        rmax = 2 * max(v for v in sizes[g].values()) * C.X_MAX + 1
        r = np.linspace(0, rmax, 2401)
        prof[g] = (r, C.profiles(sms, r), list(sms[0].split.fit.vocab))
    d = diff[diff.compared]
    for kind, name, cols in ((("cell", "cell"), "appendix_hosthost_all_pairs_healthy_tumor.png", 17),
                             (("microbe", "microbe"), "appendix_micmic_all_pairs_healthy_tumor.png", 15)):
        sub = d[(d.block_a == kind[0]) & (d.block_b == kind[1])].sort_values("delta")
        n = len(sub)
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.35, rows * 1.15), sharex=True,
                                 sharey=True, squeeze=False)  # fmt: skip
        for ax, row in zip(axes.flat, sub.itertuples()):
            a, b = (row.block_a, row.mark_a), (row.block_b, row.mark_b)
            for g in (G511, E514):
                r, P, vocab = prof[g]
                s = sizes[g].get(a, sizes[g].get(a[0])) + sizes[g].get(b, sizes[g].get(b[0]))
                i, j = vocab.index(a), vocab.index(b)
                m = np.interp(x * s, r, P[:, :, i, j].mean(axis=0))
                e = np.interp(x * s, r, P[:, :, i, j].std(axis=0))
                xs = x
                if kind == ("cell", "cell"):
                    keep = x * s >= F[g][0].hard_core.r0.get("cell", 0.0)
                    m, e, xs = m[keep], e[keep], x[keep]
                ax.fill_between(xs, m - e, m + e, color=COL[g], alpha=0.2, lw=0)
                ax.plot(xs, m, color=COL[g], lw=0.9)
            ax.axhline(0, color="0.5", lw=0.4)
            star = "*" if row.q < 0.05 else ""
            ax.set_title(f"{label(a[1])} × {label(b[1])}\nΔI={row.delta:+.2f}{star}", fontsize=5.5,
                         pad=2, style="italic" if kind[0] == "microbe" else "normal")  # fmt: skip
            ax.tick_params(labelsize=5, length=2, pad=1)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for ax in axes.flat[n:]:
            ax.axis("off")
        for ax in axes[:, 0]:
            ax.set_ylabel(r"$\varphi$", fontsize=6, labelpad=1)
        for ax in axes.flat[max(0, n - cols):n]:
            ax.set_xlabel(r"$r/(\rho_a+\rho_b)$", fontsize=5.5, labelpad=1)
            ax.xaxis.set_tick_params(labelbottom=True)
        axes.flat[0].set_xlim(0, C.X_MAX)
        handles = [plt.Line2D([], [], color=COL[g], lw=1.5, label=f"{NAME[g]} ({'healthy' if g == G511 else 'tumor'})")
                   for g in (G511, E514)]  # fmt: skip
        fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=7)
        fig.subplots_adjust(hspace=0.8, wspace=0.12, left=0.02, right=0.995, top=0.95, bottom=0.04)
        print(kind, n, "pairs, q<0.05:", int((sub.q < 0.05).sum()), "->", C.save(fig, name))
        plt.close(fig)


def heatmaps(F, tabs, cnt) -> None:
    from smalti import compare, pl

    shown = {}
    for g in F:
        t = tabs[g]
        few = {k for k, v in cnt[g].items() if v < MIN_FIT}
        keep = [(ba, ma) not in few and (bb, mb) not in few
                for ba, ma, bb, mb in zip(t.block_a, t.mark_a, t.block_b, t.mark_b)]  # fmt: skip
        s = t[keep].reset_index(drop=True)
        s.attrs = dict(t.attrs)
        for c in ("mark_a", "mark_b"):
            s[c] = s[c].replace({"andere": "other"})
        shown[g] = s
        print(f"{NAME[g]}: {len(s)} pairs in the heatmap, left out {sorted(m for _, m in few)}")
    scale = compare.shared_scale(*shown.values())
    for g, fname in ((G511, "appendix_heatmap_g511_relative.png"), (E514, "appendix_heatmap_e514_relative.png")):
        ax = pl.interaction_heatmap(shown[g], **scale)
        DC.style_blocks(ax)
        for loc in ("left", "center", "right"):
            ax.set_title("", loc=loc)
        print(C.save(ax.figure, fname))
        plt.close(ax.figure)


def simulation(F) -> None:
    from smalti import pl
    from smalti.evaluate import stats

    sm = F[E514][0]
    fit = sm.split.fit
    sims = C.ref_sims(sm, N_SIM, cache=C.OUT / "sims_e514_tanh_seed0.npz")
    n = np.array([s.n for s in sims])
    cnt_obs = fit.counts()
    cnt_sim = pd.concat([s.counts() for s in sims], axis=1).fillna(0)
    comp = pd.DataFrame({"observed": cnt_obs, "simulated_mean": cnt_sim.mean(axis=1),
                         "simulated_first": sims[0].counts()}).fillna(0)  # fmt: skip
    comp.to_csv(C.OUT / "e514_sim_counts.csv")
    blocks = comp.groupby(level=0).sum()
    print(f"E514: fit {fit.n} points, simulated {n.mean():.0f} +- {n.std():.0f}; first {sims[0].n}")
    print(blocks.assign(ratio=blocks.simulated_first / blocks.observed).round(3))

    # B5 map
    F3 = _module("sections_fig3a", C.TUMOUR / "sections_fig3a.py")
    F3.palettes()
    lims = None
    xy = np.vstack([fit.xy, sims[0].xy])
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    pad = 0.02 * (hi - lo).max()
    fig, axes = plt.subplots(2, 2, figsize=(16, 16), layout="constrained")
    for col, (p, title) in enumerate(((fit, "observed (fit part)"), (sims[0], "simulated (seed-0 fit)"))):
        for row, block in enumerate(("cell", "microbe")):
            ax = axes[row, col]
            on = p.point_block == p.blocks.index(block)
            names = [p.vocab[k][1] for k in p.mark[on]]
            pal = F3.CELL_PALETTE if block == "cell" else F3.MICROBE_PALETTE
            cols = [pal.get(m, pal.get(F3.OTHER, "0.5")) for m in names]
            ax.scatter(p.xy[on, 0], p.xy[on, 1], s=2.0 if block == "cell" else 0.6, c=cols, lw=0,
                       rasterized=True)  # fmt: skip
            ax.set_xlim(lo[0] - pad, hi[0] + pad)
            ax.set_ylim(lo[1] - pad, hi[1] + pad)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(f"{'host cells' if block == 'cell' else 'microbial reads'}, {title} "
                         f"({int(on.sum()):,})", fontsize=14)  # fmt: skip
    x0, y0 = lo[0], lo[1] - pad / 2
    axes[0, 0].plot([x0, x0 + 500], [y0, y0], color="black", lw=3)
    axes[0, 0].text(x0 + 250, y0 + pad / 3, "500 µm", ha="center", fontsize=12)
    print(C.save(fig, "appendix_e514_map_original_vs_simulated.png", dpi=200))
    plt.close(fig)

    # B6 G per block with envelopes
    pairs = [("block:cell", "block:cell"), ("block:cell", "block:microbe"),
             ("block:microbe", "block:microbe")]  # fmt: skip
    curves, tests = sm.envelope("G", pairs, simulated=sims)
    tests.to_csv(C.OUT / "e514_g_envelopes_tests.csv", index=False)
    curves.to_csv(C.OUT / "e514_g_envelopes_curves.csv", index=False)
    print(tests.to_string(index=False))
    fig = pl.envelope(curves, tests, ncols=3)
    fig.set_size_inches(17, 5)
    print(C.save(fig, "appendix_e514_gofr_observed_vs_simulated.png", dpi=200))
    plt.close(fig)
    for (a, b), g in curves.groupby(["type_a", "type_b"], sort=False):
        at = g.iloc[(g.r - 20).abs().argsort()[:1]]
        print(f"G(20 µm) {a} x {b}: observed {float(at.observed.iloc[0]):.3f}, "
              f"simulated mean {float(at['mean'].iloc[0]) if 'mean' in at else float('nan'):.3f}")

    # B7 composition
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), layout="constrained", width_ratios=[1, 1.4])
    blue, red = "#2166ac", "#b2182b"
    c = comp[comp.observed > 0]
    colors = [blue if b == "cell" else red for b in c.index.get_level_values(0)]
    ax = axes[0]
    ax.scatter(c.observed, c.simulated_mean, c=colors, s=30)
    lim = (c[["observed", "simulated_mean"]].min().min() * 0.7, c[["observed", "simulated_mean"]].max().max() * 1.4)
    ax.plot(lim, lim, color="0.4", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("observed count (fit part)", fontsize=12)
    ax.set_ylabel(f"simulated count (mean of {N_SIM})", fontsize=12)
    ax.set_title(f"per-mark counts, {len(c)} marks", fontsize=13)
    ratio = (c.simulated_mean / c.observed).sort_values()
    ax = axes[1]
    ax.bar(range(len(ratio)), ratio, color=[blue if b == "cell" else red for b in ratio.index.get_level_values(0)])
    ax.axhline(1, color="0.3", lw=1)
    for v in (0.8, 1.2):
        ax.axhline(v, color="0.6", lw=0.8, ls=":")
    ax.set_xticks(range(len(ratio)), [label(m) for _, m in ratio.index], rotation=90, fontsize=9)
    ax.set_ylabel("simulated / observed", fontsize=12)
    ax.set_title("ratio per mark (host cells blue, genera red)", fontsize=13)
    for a_ in axes:
        for side in ("top", "right"):
            a_.spines[side].set_visible(False)
    print(f"marks within +-20 %: {int(((ratio > 0.8) & (ratio < 1.2)).sum())} of {len(ratio)}")
    print(C.save(fig, "appendix_e514_composition_observed_vs_simulated.png", dpi=250))
    plt.close(fig)


def latent(F) -> None:
    from smalti import pl, tl

    fig, axes = plt.subplots(2, 2, figsize=(18, 16), layout="constrained")
    for row, g in zip(axes, (G511, E514)):
        sm = F[g][0]
        f = sm.fields()
        emb = tl.latent_umap(f, seed=0)
        labels, _ = tl.latent_clusters(f, k=8, embedding=emb)
        pl.latent_umap(emb, labels, ax=row[0])
        pl.clusters_on_section(f, labels, domain=sm.domain, ax=row[1])
        row[0].set_title(f"{NAME[g]} ({'healthy' if g == G511 else 'tumor'}): latent field, UMAP "
                         "with 8 k-means clusters", loc="left", fontsize=15)  # fmt: skip
        row[1].set_title("the same clusters on the section", loc="left", fontsize=15)
    print(C.save(fig, "latent_clusters_g511_e514.png", dpi=200))
    plt.close(fig)


def main() -> None:
    C.quiet()
    parts = sys.argv[1:] or ["grids", "heatmaps", "simulation", "latent"]
    F = fits()
    tabs, diff, cnt = strength_tables(F)
    diff.to_csv(C.OUT / "case_difference.csv", index=False)
    for g in F:
        tabs[g].to_csv(C.OUT / f"case_strength_{NAME[g]}.csv", index=False)
    if "grids" in parts:
        pair_grids(F, diff)
    if "heatmaps" in parts:
        heatmaps(F, tabs, cnt)
    if "simulation" in parts:
        simulation(F)
    if "latent" in parts:
        latent(F)


if __name__ == "__main__":
    main()
