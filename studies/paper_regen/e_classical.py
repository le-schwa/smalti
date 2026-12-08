"""Classical comparison (app:ablation-study): phi_bar_c of the tanh fits against log gamma of Geyer.

phi_bar_c is the area-weighted mean of phi(r, c, c) over a window,
int phi 2 pi r dr / int 2 pi r dr, with R_c the Geyer interaction radius of cell
type c (spatstat fits of st-analysis,
``results/interaction_ablation_study/task2_spatstat_vs_phi.csv``, the 16
converged types), per seed of the tanh main model (seeds 0-2):

- on [0, R_c] (as in the paper), which includes the range below the hard
  core, where phi is not identified;
- on [r0, R_c] with r0 = 8.4 µm, the cell hard core, where phi is identified.

Table ``out/classical_phi_bar.csv`` (mean and sd over seeds, sign agreement
with log gamma) and the scatter ``figures/classical_phi_bar_vs_loggamma.png``
(x = log gamma, y = phi_bar_c on [r0, R_c], error bars: sd over seeds).

    uv run python studies/paper_regen/e_classical.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

TASK2 = C.ROOT.parent / "st-analysis" / "results" / "interaction_ablation_study" / "task2_spatstat_vs_phi.csv"
SEEDS = (0, 1, 2)
#: label offsets (points) where labels would overlap
OFFSET = {"Tuft cells": (5, 6), "Enteroendocrine cells": (-6, -4), "Macrophages": (5, 6),
          "CD8 T cells": (5, -12), "Mature Enterocytes 4": (-6, 2)}  # fmt: skip


def phi_bar(r, phi, lo, hi) -> float:
    sel = (r >= lo) & (r <= hi)
    w = 2 * np.pi * r[sel]
    return float(np.trapezoid(phi[sel] * w, r[sel]) / np.trapezoid(w, r[sel]))


def main() -> None:
    C.quiet()
    old = pd.read_csv(TASK2)
    geyer = old.groupby("celltype").agg(log_gamma=("log_gamma_geyer", "first"), R=("r_geyer_um", "first"),
                                        phi_bar_submitted=("phi_bar", "mean"))  # fmt: skip
    sms = C.ref_fits(seeds=SEEDS)
    vocab = list(sms[0].split.fit.vocab)
    r = np.linspace(0, 90, 3601)
    prof = C.profiles(sms, r)  # (seed, r, K, K)
    rows = []
    for ct, g in geyer.iterrows():
        t = ("cell", ct)
        if t not in vocab:
            continue
        k = vocab.index(t)
        full = [phi_bar(r, p[:, k, k], 0.0, g.R) for p in prof]
        core = [phi_bar(r, p[:, k, k], C.HARD_CORE_UM, g.R) for p in prof]
        rows.append({"celltype": ct, "log_gamma": g.log_gamma, "R_um": g.R,
                     "phi_bar_submitted": g.phi_bar_submitted,
                     "phi_bar_0_R": np.mean(full), "phi_bar_0_R_sd": np.std(full, ddof=1),
                     "phi_bar_r0_R": np.mean(core), "phi_bar_r0_R_sd": np.std(core, ddof=1),
                     "agree_0_R": np.sign(np.mean(full)) == np.sign(g.log_gamma),
                     "agree_r0_R": np.sign(np.mean(core)) == np.sign(g.log_gamma)})  # fmt: skip
    df = pd.DataFrame(rows).sort_values("log_gamma")
    df.to_csv(C.OUT / "classical_phi_bar.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    for col in ("phi_bar_0_R", "phi_bar_r0_R"):
        agree = (np.sign(df[col]) == np.sign(df.log_gamma)).sum()
        print(f"{col}: < 0 in {(df[col] < 0).sum()}/{len(df)}, median {df[col].median():+.3f}, "
              f"range {df[col].min():+.3f} to {df[col].max():+.3f}; sign agreement with log gamma "
              f"{agree}/{len(df)}")  # fmt: skip
    from scipy import stats

    rho = stats.spearmanr(df.log_gamma, df.phi_bar_r0_R)
    print(f"Spearman log gamma vs phi_bar [r0, R]: {rho.statistic:+.2f} (p = {rho.pvalue:.3f})")

    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(6.2, 4.8), layout="constrained")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.axvline(0, color="0.5", lw=0.8)
    ax.errorbar(df.log_gamma, df.phi_bar_r0_R, yerr=df.phi_bar_r0_R_sd, fmt="o", color=C.BLUE,
                ms=6, capsize=3, lw=1)  # fmt: skip
    for _, row in df.iterrows():
        ax.annotate(C.short(row.celltype), (row.log_gamma, row.phi_bar_r0_R),
                    xytext=OFFSET.get(row.celltype, (4, 3)),
                    textcoords="offset points", fontsize=8.5, color="0.25",
                    ha="right" if OFFSET.get(row.celltype, (4, 3))[0] < 0 else "left")  # fmt: skip
    ax.set_xlabel(r"Geyer $\log\gamma$ (homogeneous trend, spatstat)")
    ax.set_ylabel(r"$\bar\varphi_c$ on $[r_0, R_c]$")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    print(C.save(fig, "classical_phi_bar_vs_loggamma.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
