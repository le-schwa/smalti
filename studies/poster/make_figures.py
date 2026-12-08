"""Figures of the poster (DIN A1), one file per panel, with the requested corrections.

Section 3 (trend), reference GSM8516368, final gene-input model with the
800 µm lumen kernel (``studies/genes/run_final_l800.py``), seed-0 fit:
  ``s3_zones``  k-means zones of the latent field (8 clusters on its UMAP), a
                categorical palette, a 500 µm scale bar.
  ``s3_trends`` log10 lambda of Mesothelial cells, TA cells, Duncaniella and
                Lactobacillus on one scale, with one shared colour bar below.
Section 4 (interactions), the same model, seeds 0-4:
  ``s4_curves``  B cells x Goblet cells, Paneth cells x Duncaniella,
                 Butyricimonas x Duncaniella; the window [1, 2] of I_rel shaded;
                 phi once on the left, the x label once in the middle.
  ``s4_heatmap`` I_rel over 1-2 contact diameters, with the stars; "symlog" in the
                 colour bar. Both heatmaps keep the size of `pl.interaction_heatmap`.
Section 5 (healthy against tumour), G511 and E514 with one microbe vocabulary,
5 seeds each (``studies/tumour/run_common.py --tag _g511``):
  ``s5_curves``  Lactobacillus against itself, Clostridium and Faecalibaculum,
                 the pair above each panel, one y axis for all three, the window
                 [1, 2] shaded, the legend ("healthy (G511)", "tumor (E514)") in the
                 last panel only (the only free corner); G511 grey, E514 orange; wide enough to replace
                 the caption beside it on the poster.
  ``s5_heatmap`` Delta I_rel (E514 - G511) with thick yellow boxes around the
                 three pairs of ``s5_curves``.
Section 6 (generative model), the seed-0 reference fit and one birth-death
simulation of cells and microbes together:
  ``s6_cells`` / ``s6_microbes`` observed (fit part) and simulated, a scale bar
                 in every panel, no legend; cells and microbes as dots on a pale
                 outline of tissue and lumen, so the pattern is readable.
  ``s6_G``       G(r) of the three block pairs against 39 simulations
                 (``studies/genes/out/g_envelopes_ref_curves.csv``), "r [µm]" on
                 every panel, a stronger envelope colour.

Each figure is sized close to its printed size on the poster so the text
prints at about 7-12 pt; PNG at 600 dpi and PDF, in ``out/``.

    caffeinate -i uv run python studies/poster/make_figures.py
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
GENES = ROOT / "studies" / "genes"
TUMOUR = ROOT / "studies" / "tumour"
sys.path.insert(0, str(GENES))
import run_final_l800 as RF


def _module(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


F3 = _module("sections_fig3a", TUMOUR / "sections_fig3a.py")
RC = _module("tumour_run_common", TUMOUR / "run_common.py")
DC = _module("tumour_difference_common", TUMOUR / "difference_common.py")

FONT = 15
SEEDS = range(5)
WINDOW = (1.0, 2.0)
WINDOW_COLOR = "#fff2a8"
CURVE_COLOR = "#2f5f98"
CONDITION = {"GSM9247063": ("G511", "#7f7f7f"), "GSM9456848": ("E514", "#e8710a")}
STATE = {"GSM9247063": "healthy", "GSM9456848": "tumor"}
MICROBE_UM = 2.0
HARD_CORE_UM = 8.4
REF_CELLS = ROOT.parent / "st-analysis" / "results" / "baseline" / "GSM8516368" / "cells.parquet"


def fonts(size: float) -> None:
    """Base font size of the next figure (each figure is sized for its place on the poster)."""
    plt.rcParams.update({"font.size": size, "axes.labelsize": size + 1, "xtick.labelsize": size - 1,
                         "ytick.labelsize": size - 1, "legend.fontsize": size - 1})  # fmt: skip


fonts(FONT)


def save(fig, name: str, **kw) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, bbox_inches="tight", **kw)
    plt.close(fig)


def cell_radii() -> dict:
    r = pd.read_parquet(REF_CELLS).groupby("celltype", observed=True).r_gyr.median()
    return {str(k): float(v) for k, v in r.items()}


def scale_bar(
    ax,
    x0: float,
    y0: float,
    span: float,
    label: str = "500 µm",
    y_up: bool = False,
    fontsize: float = FONT,
    lw: float = 4,
) -> None:
    """500 µm bar with its label above it (``y_up``: the y axis points up)."""
    ax.plot([x0, x0 + 500], [y0, y0], color="black", lw=lw, solid_capstyle="butt")
    dy = 0.02 * span if y_up else -0.02 * span
    ax.text(x0 + 250, y0 + dy, label, ha="center", va="bottom", fontsize=fontsize)


def clean(ax) -> None:
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------------------- 3


def section3(sm, f) -> None:
    from smalti import pl, tl

    emb = tl.latent_umap(f, seed=0)
    labels, _ = tl.latent_clusters(f, k=8, embedding=emb)
    cmap = ListedColormap(plt.get_cmap("tab10").colors[:8])
    fig, ax = plt.subplots(figsize=(7, 7))
    xy = f[["x", "y"]].to_numpy()
    ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap=cmap, vmin=-0.5, vmax=7.5, s=3.2, marker="s",
               linewidths=0, rasterized=True)  # fmt: skip
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    span = (hi - lo).max()
    ax.set_xlim(lo[0] - 0.02 * span, hi[0] + 0.02 * span)
    ax.set_ylim(lo[1] - 0.09 * span, hi[1] + 0.02 * span)
    scale_bar(ax, lo[0], lo[1] - 0.06 * span, span, y_up=True, fontsize=34, lw=8)
    clean(ax)
    save(fig, "s3_zones")

    types = ("cell:Mesothelial cells", "cell:TA cells", "microbe:Duncaniella",
             "microbe:Lactobacillus")  # fmt: skip
    cols = [f"log_lambda:{t}" for t in types]
    v = np.concatenate([f[c].to_numpy() for c in cols]) / np.log(10)
    vmin, vmax = np.quantile(v[np.isfinite(v)], [0.01, 0.999])
    fig, axes = plt.subplots(2, 2, figsize=(10, 11.2), layout="constrained")
    for ax, c, t in zip(axes.ravel(), cols, types):
        pl.field(f, c, domain=sm.domain, vmin=vmin, vmax=vmax, ax=ax)
        for extra in ax.figure.axes[4:]:  # pl.field adds one colour bar per map: drop them
            if extra not in axes.ravel():
                extra.remove()
        for loc in ("left", "right"):  # pl.field puts the column name on the left
            ax.set_title("", loc=loc)
        ax.set_title(t.split(":", 1)[1], fontsize=30,
                     style="italic" if t.startswith("microbe") else "normal")  # fmt: skip
        clean(ax)
    sm_ = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin, vmax))
    cb = fig.colorbar(sm_, ax=axes, orientation="horizontal", fraction=0.04, pad=0.02, aspect=40,
                      shrink=0.7)  # fmt: skip
    cb.set_label(r"$\log_{10}\,\lambda_c(u)$  (points / µm$^2$)", fontsize=28)
    cb.ax.tick_params(labelsize=24)
    save(fig, "s3_trends")


# ---------------------------------------------------------------------------- 4


def section4(sms) -> None:
    from smalti import compare, pl

    radius = cell_radii()
    pairs = ((("cell", "B cells"), ("cell", "Goblet cells")),
             (("cell", "Paneth cells"), ("microbe", "Duncaniella")),
             (("microbe", "Butyricimonas"), ("microbe", "Duncaniella")))  # fmt: skip
    vocab = list(sms[0].split.fit.vocab)
    x = np.linspace(0.0, 5.0, 401)
    fonts(16)
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), layout="constrained")
    for ax, (a, b) in zip(axes, pairs):
        size = sum(MICROBE_UM if t[0] == "microbe" else radius[t[1]] for t in (a, b))
        r = x * size
        with torch.no_grad():
            phis = np.array([np.asarray(sm.model.interaction.profile(r))[:, vocab.index(a),
                                                                         vocab.index(b)]
                             for sm in sms])  # fmt: skip
        m, sd = phis.mean(axis=0), phis.std(axis=0)
        ax.axvspan(*WINDOW, color=WINDOW_COLOR, zorder=0, lw=0)
        xs = x
        if a[0] == b[0] == "cell":
            ax.axvspan(0, HARD_CORE_UM / size, color="0.88", zorder=0, lw=0)
            keep = r >= HARD_CORE_UM
            m, sd, xs = m[keep], sd[keep], x[keep]
        ax.fill_between(xs, m - sd, m + sd, color=CURVE_COLOR, alpha=0.22, lw=0)
        ax.plot(xs, m, color=CURVE_COLOR, lw=2.0)
        ax.axhline(0, color="0.35", lw=0.9)
        ax.set_xlim(0, 5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(r"$\varphi$", labelpad=8)
    fig.supxlabel(r"$r\,/\,(\rho_a + \rho_b)$", fontsize=17)
    save(fig, "s4_curves")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = compare.interaction_strength(sms, sizes=DC.sizes("GSM8516368"), window=WINDOW,
                                           hard_core=sms[0].hard_core)  # fmt: skip
    fit = sms[0].split.fit
    cnt = pd.Series([fit.vocab[k] for k in fit.mark]).value_counts()
    few = {t for t in fit.vocab if cnt.get(t, 0) < DC.MIN_FIT}
    keep = [(ba, ma) not in few and (bb, mb) not in few
            for ba, ma, bb, mb in zip(tab.block_a, tab.mark_a, tab.block_b, tab.mark_b)]  # fmt: skip
    shown = tab[keep].reset_index(drop=True)
    shown.attrs = dict(tab.attrs)
    for c in ("mark_a", "mark_b"):
        shown[c] = shown[c].replace({"andere": "other"})
    ax = pl.interaction_heatmap(shown)
    heatmap_finish(ax)
    save(ax.figure, "s4_heatmap")


def heatmap_finish(ax) -> None:
    for t in (*ax.get_xticklabels(), *ax.get_yticklabels()):  # the type names a bit larger
        t.set_fontsize(9)
    DC.style_blocks(ax)
    for loc in ("left", "center", "right"):
        ax.set_title("", loc=loc)
    cbar = ax.figure.axes[-1]
    cbar.set_ylabel(cbar.get_ylabel() + "\n(symlog scale)", fontsize=FONT)
    cbar.tick_params(labelsize=11)


# ---------------------------------------------------------------------------- 5


def section5() -> None:
    from smalti import compare, pl

    tag, gsms = "_g511", ("GSM9247063", "GSM9456848")
    fits = {g: [RC.load(g, s, tag) for s in SEEDS] for g in gsms}
    pairs = (("Lactobacillus", "Lactobacillus"), ("Lactobacillus", "Clostridium"),
             ("Lactobacillus", "Faecalibaculum"))  # fmt: skip
    x = np.linspace(0.0, 5.0, 201)
    r = x * 2 * MICROBE_UM
    data = {}
    for g, sms in fits.items():
        vocab = list(sms[0].split.fit.vocab)
        with torch.no_grad():
            prof = np.array([np.asarray(sm.model.interaction.profile(r)) for sm in sms])
        for a, b in pairs:
            data[(g, a, b)] = prof[:, :, vocab.index(("microbe", a)), vocab.index(("microbe", b))]
    lo = min((v.mean(0) - v.std(0)).min() for v in data.values())
    hi = max((v.mean(0) + v.std(0)).max() for v in data.values())
    fonts(16)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), layout="constrained", sharey=True)
    for ax, (a, b) in zip(axes, pairs):
        ax.set_title(f"{a} × {b}", fontsize=14.5, style="italic")
        ax.axvspan(*WINDOW, color=WINDOW_COLOR, zorder=0, lw=0)
        for g in gsms:
            name, color = CONDITION[g]
            v = data[(g, a, b)]
            m, sd = v.mean(axis=0), v.std(axis=0)
            ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.25, lw=0)
            ax.plot(x, m, color=color, lw=2.0, label=f"{STATE[g]} ({name})")
        ax.axhline(0, color="0.35", lw=0.9)
        ax.set_xlim(0, 5)
        ax.set_ylim(lo - 0.03, hi + 0.03)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(r"$\varphi$", labelpad=8)
    axes[2].legend(
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.04, 1.0),
        fontsize=14,
        handlelength=1.0,
        handletextpad=0.5,
    )  # the only free corner
    fig.supxlabel(r"$r\,/\,(\rho_a + \rho_b)$", fontsize=17)
    save(fig, "s5_curves")

    tables, counts = {}, {}
    for g, sms in fits.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tables[g] = compare.interaction_strength(sms, sizes=DC.sizes(g), window=WINDOW,
                                                     hard_core=sms[0].hard_core)  # fmt: skip
        fit = sms[0].split.fit
        counts[g] = pd.Series([fit.vocab[k] for k in fit.mark]).value_counts().to_dict()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        diff = compare.difference(tables[gsms[1]], tables[gsms[0]], labels=("E514", "G511"))
    ok = np.array([all(counts[g].get(t, 0) >= DC.MIN_FIT for g in gsms for t in ((ba, ma), (bb, mb)))
                   for ba, ma, bb, mb in zip(diff.block_a, diff.mark_a, diff.block_b,
                                             diff.mark_b)])  # fmt: skip
    sub = diff[ok].reset_index(drop=True)
    sub.attrs = dict(diff.attrs)
    for c in ("mark_a", "mark_b"):
        sub[c] = sub[c].replace({"andere": "other"})
    ax = pl.interaction_heatmap(sub, value="delta")
    heatmap_finish(ax)
    rows = [t.get_text() for t in ax.get_yticklabels()]
    cols = [t.get_text() for t in ax.get_xticklabels()]
    for a, b in pairs:
        for ra, cb_ in ((a, b), (b, a)):
            if ra in rows and cb_ in cols:
                i, j = rows.index(ra), cols.index(cb_)
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#ffd400",
                                       lw=4.5, zorder=10))  # fmt: skip
    save(ax.figure, "s5_heatmap")


# ---------------------------------------------------------------------------- 6


def section6(sm) -> None:
    from smalti import set_threads

    set_threads()
    fit = sm.split.fit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim, _ = sm.simulate(rng=np.random.default_rng(0))
    F3.palettes()
    xy_all = np.vstack([fit.xy, sim.xy])
    lo, hi = xy_all.min(axis=0), xy_all.max(axis=0)
    span = (hi - lo).max()
    pad = 0.02 * span
    # pale outline of tissue and lumen behind the dots
    dom = sm.domain
    code = {v: k for k, v in dom.names.items()}
    labels = dom.labels
    x0, y0 = dom.origin
    h, w = labels.shape
    extent = (x0, x0 + w * dom.px_um, y0 + h * dom.px_um, y0)
    back = np.full(labels.shape + (4,), 0.0)
    back[labels == code["tissue"]] = (0.86, 0.86, 0.86, 1.0)
    back[labels == code["lumen"]] = (0.95, 0.95, 0.95, 1.0)

    def split(p):
        block = np.array([p.vocab[k][0] for k in p.mark])
        mark = np.array([p.vocab[k][1] for k in p.mark])
        return block, mark

    for kind in ("cell", "microbe"):
        fonts(16)
        fig, axes = plt.subplots(1, 2, figsize=(8, 4.4), layout="constrained")
        for ax, p, title in zip(axes, (fit, sim), ("observed", "simulated")):
            block, mark = split(p)
            on = block == kind
            # both kinds as dots on the pale outline of tissue and lumen (true cell sizes are
            # far too small to see at poster size)
            palette, size = ((F3.CELL_PALETTE, 3.2) if kind == "cell"
                             else (F3.MICROBE_PALETTE, 1.6))  # fmt: skip
            ax.imshow(back, extent=extent, interpolation="nearest", zorder=0)
            order = np.random.default_rng(0).permutation(int(on.sum()))
            ax.scatter(
                p.xy[on][order, 0],
                p.xy[on][order, 1],
                s=size,
                linewidths=0,
                c=[palette[t] for t in mark[on][order]],
                rasterized=True,
                zorder=1,
            )
            ax.set_xlim(lo[0] - pad, hi[0] + pad)
            ax.set_ylim(hi[1] + 4 * pad, lo[1] - pad)
            scale_bar(ax, lo[0] + 0.06 * span, hi[1] + 3 * pad, span, fontsize=17, lw=3)
            clean(ax)
            ax.set_title(title, fontsize=20)
        save(fig, f"s6_{kind}s")  # no legend: the colours only have to match left and right

    curves = pd.read_csv(GENES / "out" / "g_envelopes_ref_curves.csv")
    tests = pd.read_csv(GENES / "out" / "g_envelopes_ref_tests.csv")
    blocks = (("block:cell", "block:cell", "cells × cells"),
              ("block:cell", "block:microbe", "cells × microbes"),
              ("block:microbe", "block:microbe", "microbes × microbes"))  # fmt: skip
    fonts(19)
    fig, axes = plt.subplots(3, 1, figsize=(7, 10.5), layout="constrained")
    for ax, (a, b, name) in zip(axes, blocks):
        c = curves[(curves.type_a == a) & (curves.type_b == b)]
        p = tests[(tests.type_a == a) & (tests.type_b == b)].p_bh.iloc[0]
        ax.fill_between(c.r, c.lo_global, c.hi_global, color="#4c8fd6", alpha=0.45, lw=0,
                        label="global envelope (39 simulations)")  # fmt: skip
        ax.plot(c.r, c["mean"], color="#1f5fa8", lw=1.6, ls="--", label="mean of simulations")
        ax.plot(c.r, c.observed, color="black", lw=2.2, label="observed")
        ax.set_xlim(0, c.r.max())
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("r [µm]")
        ax.set_ylabel("G(r)")
        ax.text(0.97, 0.08, f"{name}\np = {p:.2g} (BH)", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=19)  # fmt: skip
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    leg = fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
                     bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False, fontsize=17,
                     columnspacing=1.2, handlelength=1.6)  # fmt: skip
    save(fig, "s6_G", bbox_extra_artists=[leg])


def main() -> None:
    only = set(sys.argv[1:]) or {"3", "4", "5", "6"}
    sms = [RF.load(150, s) for s in SEEDS]
    if "3" in only:
        section3(sms[0], sms[0].fields())
    print("section 3 done", flush=True)
    if "4" in only:
        section4(sms)
        print("section 4 done", flush=True)
    if "5" in only:
        section5()
        print("section 5 done", flush=True)
    if "6" in only:
        section6(sms[0])
    print("section 6 done", flush=True)


if __name__ == "__main__":
    main()
