"""All interaction curves of the reference fit per block pair, with the three examples.

The final gene-input model with the 800 µm lumen kernel, seeds 0-4. For every
type pair (both types with >= 50 fit points, "andere" left out) the seed mean
of phi against ``x = r / (rho_a + rho_b)``; per block pair all curves (thin
grey), their median and 10-90 % band, and the example of
``curves_ref_examples.py`` (blue). Cell-cell curves start at the hard core of
their pair. Prints, per block pair, the share of curves with each sign in the
short window (1-2 contact diameters) and the rank of the example's curve by
its correlation with the median curve. Output ``out/curves_ref_blocks.png``.

    uv run python studies/genes/curves_ref_blocks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import curves_ref_examples as E
import run_final_l800 as RF

OUT = HERE / "out"
MIN_FIT = 50
KINDS = (("cell", "cell"), ("cell", "microbe"), ("microbe", "microbe"))


def main() -> None:
    cells = (pd.read_parquet(E.ROOT.parent / "st-analysis" / "results" / "baseline" / "GSM8516368"
                             / "cells.parquet").groupby("celltype", observed=True).r_gyr.median())  # fmt: skip
    sms = [RF.load(150, s) for s in E.SEEDS]
    fit = sms[0].split.fit
    vocab = list(fit.vocab)
    cnt = pd.Series([vocab[k] for k in fit.mark]).value_counts()
    types = [t for t in vocab if cnt.get(t, 0) >= MIN_FIT and t[1] != "andere"]
    x = np.linspace(0.0, E.X_MAX, 251)
    radii = {t: E.radius(t, cells) for t in types}
    r_max = max(2 * max(radii.values()) * E.X_MAX, 1.0)
    r_grid = np.linspace(0.0, r_max, 2001)
    with torch.no_grad():
        prof = np.mean([np.asarray(sm.model.interaction.profile(r_grid)) for sm in sms], axis=0)
    curves = {k: {} for k in KINDS}
    for ia, a in enumerate(types):
        for b in types[ia:]:
            kind = tuple(sorted((a[0], b[0])))
            s = radii[a] + radii[b]
            y = np.interp(x * s, r_grid, prof[:, vocab.index(a), vocab.index(b)])
            if kind == ("cell", "cell"):
                y = np.where(x * s >= E.HARD_CORE_UM, y, np.nan)
            curves[kind][(a, b)] = y
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    short = (x >= 1) & (x <= 2)
    for ax, kind, (ea, eb) in zip(axes, KINDS, E.PAIRS):
        Y = np.array(list(curves[kind].values()))
        med = np.nanmedian(Y, axis=0)
        lo, hi = np.nanquantile(Y, [0.1, 0.9], axis=0)
        for y in Y:
            ax.plot(x, y, color="0.75", lw=0.4, alpha=0.5)
        ax.fill_between(x, lo, hi, color="0.4", alpha=0.18, lw=0)
        ax.plot(x, med, color="black", lw=2.2, label="median of all pairs")
        key = (ea, eb) if (ea, eb) in curves[kind] else (eb, ea)
        ax.plot(x, curves[kind][key], color=E.COLOR, lw=2.4, label="example")
        ax.axhline(0, color="0.35", lw=0.9)
        ax.set_xlim(0, E.X_MAX)
        ax.set_ylim(np.nanquantile(Y, 0.005) - 0.2, np.nanquantile(Y, 0.995) + 0.2)
        ax.set_title(f"{kind[0]} × {kind[1]} ({len(Y)} pairs)", fontsize=15)
        ax.set_xlabel(r"$r\,/\,(\rho_a + \rho_b)$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        # how typical is the example?
        integ = np.nanmean(Y[:, short], axis=1)
        ex = curves[kind][key]
        ok = np.isfinite(med)
        corr = np.array(
            [np.corrcoef(y[ok & np.isfinite(y)], med[ok & np.isfinite(y)])[0, 1] for y in Y]
        )
        ex_corr = np.corrcoef(ex[ok & np.isfinite(ex)], med[ok & np.isfinite(ex)])[0, 1]
        ex_int = np.nanmean(ex[short])
        print(f"{kind}: {len(Y)} pairs; mean phi over 1-2: > 0 in {np.mean(integ > 0):.0%}; "
              f"example {ex_int:+.2f} (percentile {np.mean(integ <= ex_int):.0%}); "
              f"correlation with the median: example {ex_corr:.2f}, pairs median {np.median(corr):.2f}, "
              f"share of pairs with correlation > 0.8: {np.mean(corr > 0.8):.0%}")  # fmt: skip
        # pairs closest to the median curve (root mean square distance over x)
        names = list(curves[kind])
        dist = [np.sqrt(np.nanmean((y - med) ** 2)) for y in Y]
        order = np.argsort(dist)[:5]
        print("   closest to the median:", [(names[k][0][1], names[k][1][1], round(dist[k], 3))
                                            for k in order])  # fmt: skip
    axes[0].set_ylabel(r"$\varphi$")
    axes[0].legend(frameon=False, fontsize=12, loc="lower right")
    fig.savefig(OUT / "curves_ref_blocks.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
