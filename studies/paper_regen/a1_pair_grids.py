"""A1-A3: every interaction curve of the reference section, one panel per pair.

Tanh fits of the final model, seeds 0-4; types with >= 50 fit points (the
pooled class left out). Seed mean +- sd of phi against r / (rho_a + rho_b);
grey: below the cell hard core (host-host pairs). Panels ordered by I_rel over
1-2 contact diameters, largest first; a star marks q < 0.05 over the seeds.
Also the shoulder extraction of app_identifiability (in µm and in contact
diameters) to ``out/shoulders_ref.csv``.

    uv run python studies/paper_regen/a1_pair_grids.py
"""

from __future__ import annotations

import math
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
from smalti import compare

FILES = {("cell", "cell"): "appendix_gsm8516368_hosthost_curves.png",
         ("cell", "microbe"): "appendix_gsm8516368_hostmicrobe_curves.png",
         ("microbe", "microbe"): "appendix_gsm8516368_micmic_curves.png"}  # fmt: skip
SHORT = {"Gland. epithelial": "Gland. epith.", "Enteroendocrine": "Enteroendocr."}


def label(t) -> str:
    return C.short(t[1])


def grid(kind, pairs, table, prof, r_grid, vocab, sizes, cols):
    n = len(pairs)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.05), sharex=True,
                             sharey=True, squeeze=False)  # fmt: skip
    x = np.linspace(0, C.X_MAX, 251)
    mean, sd = prof.mean(axis=0), prof.std(axis=0)
    for ax, (a, b) in zip(axes.flat, pairs):
        s = sizes[a] + sizes[b]
        i, j = vocab.index(a), vocab.index(b)
        m = np.interp(x * s, r_grid, mean[:, i, j])
        e = np.interp(x * s, r_grid, sd[:, i, j])
        if kind == ("cell", "cell"):
            ax.axvspan(0, C.HARD_CORE_UM / s, color=C.GREY, lw=0, zorder=0)
            keep = x * s >= C.HARD_CORE_UM
            m, e, xs = m[keep], e[keep], x[keep]
        else:
            xs = x
        ax.fill_between(xs, m - e, m + e, color=C.BLUE, alpha=0.25, lw=0)
        ax.plot(xs, m, color=C.BLUE, lw=0.9)
        ax.axhline(0, color="0.5", lw=0.4)
        row = table[(a, b)]
        ax.set_title(f"{label(a)} × {label(b)}\nI={row['mean']:+.2f}{'*' if row['q'] < 0.05 else ''}",
                     fontsize=5.5, pad=2)  # fmt: skip
        ax.tick_params(labelsize=5, length=2, pad=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\varphi$", fontsize=6, labelpad=1)
    for ax in axes[-1]:
        ax.set_xlabel(r"$r/(\rho_a+\rho_b)$", fontsize=5.5, labelpad=1)
        ax.xaxis.set_tick_params(labelbottom=True)
    for ax in axes.flat[n - cols:n]:
        ax.xaxis.set_tick_params(labelbottom=True)
    ax0 = axes.flat[0]
    ax0.set_xlim(0, C.X_MAX)
    fig.subplots_adjust(hspace=0.75, wspace=0.12, left=0.02, right=0.995, top=0.97, bottom=0.04)
    return fig


def main() -> None:
    C.quiet()
    cells = C.cell_radii()
    sms = C.ref_fits()
    types = C.frequent_types(sms[0])
    vocab = list(sms[0].split.fit.vocab)
    sizes = C.sizes_of(vocab, cells)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = compare.interaction_strength(sms, window=(1, 2), sizes=sizes)
    tab = {((ba, ma), (bb, mb)): {"mean": m, "q": q} for ba, ma, bb, mb, m, q in
           zip(tab.block_a, tab.mark_a, tab.block_b, tab.mark_b, tab["mean"], tab.q)}  # fmt: skip
    r_grid = np.linspace(0, 2 * max(sizes[t] for t in types) * C.X_MAX + 1, 3001)
    prof = C.profiles(sms, r_grid)

    rows = []
    for kind, cols in ((("cell", "cell"), 20), (("cell", "microbe"), 20), (("microbe", "microbe"), 13)):
        pairs = []
        for ia, a in enumerate(types):
            for b in types[ia:]:
                if tuple(sorted((a[0], b[0]))) == kind:
                    key = (a, b) if (a, b) in tab else (b, a)
                    pairs.append(key)
        pairs.sort(key=lambda p: -tab[p]["mean"])
        fig = grid(kind, pairs, tab, prof, r_grid, vocab, sizes, cols)
        print(kind, len(pairs), "pairs ->", C.save(fig, FILES[kind]))
        plt.close(fig)
        mean = prof.mean(axis=0)
        for a, b in pairs:
            i, j = vocab.index(a), vocab.index(b)
            r0 = C.HARD_CORE_UM if kind == ("cell", "cell") else 0.0
            sh = C.shoulder(r_grid, mean[:, i, j], r0=r0)
            s = sizes[a] + sizes[b]
            rows.append({"kind": "-".join(kind), "a": a[1], "b": b[1], "size_sum": s,
                         "I_rel": tab[(a, b)]["mean"], "q": tab[(a, b)]["q"],
                         "has_shoulder": sh is not None,
                         "r_cross": sh[0] if sh else np.nan, "r_star": sh[1] if sh else np.nan,
                         "phi_star": sh[2] if sh else np.nan,
                         "x_star": sh[1] / s if sh else np.nan})  # fmt: skip
    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / "shoulders_ref.csv", index=False)
    for kind, g in df.groupby("kind", sort=False):
        h = g[g.has_shoulder]
        print(f"{kind}: shoulder {len(h)}/{len(g)}; r* {h.r_star.mean():.1f} +- {h.r_star.std():.1f} µm "
              f"(CV {h.r_star.std() / h.r_star.mean():.2f}); zero crossing {h.r_cross.median():.1f} µm; "
              f"x* CV {h.x_star.std() / h.x_star.mean():.2f}; q<0.05: {(g.q < 0.05).sum()}")  # fmt: skip


if __name__ == "__main__":
    main()
