"""A4/A5 (and panel (a) of fig:sim_validation): simulations of the tanh reference fit.

- 39 joint birth-death simulations of the seed-0 fit (``simulate_many``,
  defaults of `Smalti.simulate`: 600 sweeps, burn-in 400, root seed 0); the
  point counts and the xy/marks of the first one go to ``out/``.
- ``g_envelopes_ref.png``: global rank envelope tests of G(r), fit part against
  these 39 simulations, three block pairs and three type pairs (as
  ``studies/genes/sim_compare_ref.py``).
- ``87_G_of_r_per_mark.png``: G(r) per mark (nearest neighbour of the same mark,
  border correction) for every mark with >= 200 points in the fit part and in
  every simulation; observed fit part (black) against the simulated mean and
  2.5-97.5 % band (green).
- ``87_g_blocks.png``: block-level cross-type pair correlation g(r), the
  unweighted mean over all distinct-mark pairs per block (types with >= 50 fit
  points, pooled class included), observed fit part (black) against two
  chains of the seed-0 and the seed-1 fit (green). The reference split is
  fixed, so all fits share one observed fit part.

    caffeinate -i uv run python studies/paper_regen/a4_simulation.py [--per-mark-only]

G per mark is cached in ``out/G_per_mark_ref.npz``; ``--per-mark-only`` redraws
only that panel.
"""

from __future__ import annotations

import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
from smalti import pl
from smalti.evaluate import simulate_many, stats

N_SIM = 39
PAIRS = [("block:cell", "block:cell"), ("block:cell", "block:microbe"),
         ("block:microbe", "block:microbe"), ("B cells", "B cells"),
         ("Paneth cells", "Duncaniella"), ("Duncaniella", "Duncaniella")]  # fmt: skip
GREEN = "#2e9e5b"
BLOCK_COLOR = {"cell": "#2f6db5", "microbe": "#c8650c"}
R_G = np.arange(0, 120.5, 1.0)
R_PCF = np.arange(5.0, 300.0, 10.0)


def block_pcf(pattern, sm, types) -> dict:
    out = {}
    for kind in (("cell", "cell"), ("microbe", "microbe"), ("cell", "microbe")):
        pairs = [(a, b) for ia, a in enumerate(types) for b in types[ia + 1:]
                 if tuple(sorted((a[0], b[0]))) == kind]  # fmt: skip
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = stats.pair_correlation(pattern, sm.domain, sm.support, pairs, R_PCF, bandwidth=5.0)
        out[kind] = df.groupby("r").value.mean().reindex(R_PCF).to_numpy()
    return out


def main() -> None:
    C.quiet()
    sms = C.ref_fits(seeds=(0, 1))
    sm = sms[0]
    fit = sm.split.fit
    sims = C.ref_sims(sm, N_SIM)
    counts = pd.DataFrame({"observed": fit.counts()} | {f"sim{k}": s.counts() for k, s in enumerate(sims)})
    counts.to_csv(C.OUT / "sim_counts_ref.csv")
    n_sim = np.array([s.n for s in sims])
    print(f"points: fit {fit.n}, simulated {n_sim.mean():.0f} +- {n_sim.std():.0f} "
          f"(first {sims[0].n}, {sims[0].n / fit.n - 1:+.1%})", flush=True)  # fmt: skip
    s0 = sims[0]
    np.savez_compressed(C.OUT / "sim0_ref.npz", xy=s0.xy.astype(np.float32), mark=s0.mark,
                        vocab=np.array(["|".join(t) for t in s0.vocab]))  # fmt: skip

    # (a) envelopes of G
    if "--per-mark-only" not in sys.argv:
        curves, tests = sm.envelope("G", PAIRS, simulated=sims)
        tests.to_csv(C.OUT / "g_envelopes_ref_tests.csv", index=False)
        curves.to_csv(C.OUT / "g_envelopes_ref_curves.csv", index=False)
        print(tests.to_string(index=False), flush=True)
        fig = pl.envelope(curves, tests, ncols=3)
        fig.set_size_inches(17, 9.5)
        print(C.save(fig, "g_envelopes_ref.png", dpi=200))
        plt.close(fig)

    # (b) G per mark
    vocab = list(fit.vocab)
    cnt = fit.counts()
    sim_min = pd.concat([s.counts() for s in sims], axis=1).min(axis=1)
    marks = [t for t in vocab if cnt.get(t, 0) >= 200 and sim_min.get(t, 0) >= 200]
    marks = sorted(marks, key=lambda t: (t[0] != "cell", -cnt[t]))

    def G_of(p):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = stats.nearest_neighbour_G(p, sm.domain, sm.support, [(t, t) for t in marks], R_G)
        return {t: df[(df.type_a == f"{t[0]}:{t[1]}") | (df.type_a == t[1])].value.to_numpy()
                for t in marks}  # fmt: skip

    cache = C.OUT / "G_per_mark_ref.npz"
    if cache.exists():
        with np.load(cache) as z:
            keys = ["|".join(t) for t in marks]
            g_obs = {t: z[f"obs|{k}"] for t, k in zip(marks, keys)}
            g_sim = [{t: z[f"sim{i}|{k}"] for t, k in zip(marks, keys)} for i in range(len(sims))]
    else:
        g_obs = G_of(fit)
        g_sim = [G_of(s) for s in sims]
        np.savez_compressed(cache, **{f"obs|{'|'.join(t)}": v for t, v in g_obs.items()},
                            **{f"sim{i}|{'|'.join(t)}": v for i, g in enumerate(g_sim)
                               for t, v in g.items()})  # fmt: skip
    ncols = 5
    nrows = int(np.ceil(len(marks) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.9 * nrows), sharex=True,
                             sharey=True, layout="constrained", squeeze=False)  # fmt: skip
    rows = []
    for ax, t in zip(axes.flat, marks):
        Y = np.array([g[t] for g in g_sim])
        lo, hi = np.nanquantile(Y, [0.025, 0.975], axis=0)
        ax.fill_between(R_G, lo, hi, color=GREEN, alpha=0.25, lw=0)
        ax.plot(R_G, np.nanmean(Y, axis=0), color=GREEN, lw=1.8, label="simulated (39)")
        ax.plot(R_G, g_obs[t], color="0.15", lw=1.4, label="observed (fit part)")
        name = "other" if t[1] == "andere" else t[1]
        ax.set_title(f"{name}  (n={cnt[t]:,})", color=BLOCK_COLOR[t[0]], fontsize=11)
        ax.tick_params(labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        out = (g_obs[t] < lo) | (g_obs[t] > hi)
        rows.append({"type": t[1], "block": t[0], "n_fit": cnt[t], "share_r_outside_band": np.nanmean(out)})
    for ax in axes.flat[len(marks):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$G(r)$", fontsize=11)
    for ax in axes.flat[max(0, len(marks) - ncols):len(marks)]:
        ax.set_xlabel(r"$r$ [$\mu$m]", fontsize=11)
        ax.xaxis.set_tick_params(labelbottom=True)
    axes.flat[0].legend(frameon=False, fontsize=9, loc="lower right")
    axes.flat[0].set_xlim(0, 120)
    print(C.save(fig, "87_G_of_r_per_mark.png"))
    plt.close(fig)
    pd.DataFrame(rows).to_csv(C.OUT / "G_per_mark_ref.csv", index=False)
    print(f"G per mark: {len(marks)} of {len(vocab)} marks", flush=True)

    if "--per-mark-only" in sys.argv:
        return
    # g per block: seed-0 chains 0, 1 and two chains of the seed-1 fit
    types = C.frequent_types(sm, drop_pooled=False)
    sims1 = simulate_many(sms[1], 2, seed=0)
    obs = block_pcf(fit, sm, types)
    sim_g = [block_pcf(p, sm, types) for p in (sims[0], sims[1], *sims1)]
    titles = {("cell", "cell"): ("host x host", "#2f6db5"),
              ("microbe", "microbe"): ("microbe x microbe", "#c8650c"),
              ("cell", "microbe"): ("host x microbe", "#7b3fa0")}  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    for ax, kind in zip(axes, titles):
        for k, g in enumerate(sim_g):
            ax.plot(R_PCF, g[kind], color=GREEN, lw=1.2, alpha=0.85, label="simulated" if k == 0 else None)
        ax.plot(R_PCF, obs[kind], color="0.15", lw=2.0, label="observed")
        ax.axhline(1, color="0.5", ls="--", lw=1)
        ax.set_title(titles[kind][0], color=titles[kind][1], fontsize=14)
        ax.set_xlabel(r"$r$ [$\mu$m]", fontsize=12)
        ax.tick_params(labelsize=10)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(r"block-mean $g(r)$", fontsize=12)
    axes[0].legend(frameon=False, fontsize=11)
    print(C.save(fig, "87_g_blocks.png", dpi=200))
    plt.close(fig)
    pd.DataFrame({"r": R_PCF} | {f"obs_{'-'.join(k)}": v for k, v in obs.items()}
                 | {f"sim{i}_{'-'.join(k)}": v for i, g in enumerate(sim_g) for k, v in g.items()}
                 ).to_csv(C.OUT / "g_blocks_ref.csv", index=False)  # fmt: skip


if __name__ == "__main__":
    main()
