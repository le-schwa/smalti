"""Steps 2-3: simulations, metrics and figures of the saturation sweep.

For every section (E514, G511, reference) and sat in {1, 2, 3, 5}:

- 39 birth-death chains of the seed-0 fit (600 sweeps, burn-in 400) with the
  corrected sampler of ``sampler_corrected.py`` (the trend at the point, see
  ``consistency.py``), cached in ``out/sims/``;
- total simulated points relative to the fit part; G(r) global rank envelope
  tests for host-host, host-microbe, microbe-microbe (BH over the three); the
  clumping measure (share of microbial reads with >= 5 same-genus reads within
  20 µm), data vs mean and range of the simulations; share of microbial
  reads with S > 2.9; for the reference also the envelope of Mesothelial x TA
  cells (as tab:encoders);
- held-out PNLL and type accuracy (seeds 0-4) and the difference to sat = 3;
- host-host: shoulder r* on the seed-mean curves (190 / all pairs of the types
  with >= 50 fit points, as app_identifiability) and the Spearman of the
  host-host I_rel (1-2 contact diameters, seed means) against sat = 3;
- case study (E514 - G511, Welch over 5 seeds, BH): microbe-microbe pairs that
  gain attraction (sat = 3: 96 of 105) and host-microbe pairs that increase
  (sat = 3: 111 of 224), with the counts at q < 0.05.

Figures in ``figures/``: ``sat_sim_snapshots_E514.png``, ``sat_sim_snapshots_G511.png``,
``sat_summary.png``. Tables in ``out/``.

    caffeinate -i uv run python studies/sat_sweep/analyse.py sims     # the simulations
    uv run python studies/sat_sweep/analyse.py metrics                # tables and figures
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
from scipy import stats

import fits as F

sys.path.insert(0, str(F.HERE))
import common as C  # noqa: E402  (studies/paper_regen)
import g_lumen_analyse as G  # noqa: E402
import sampler_corrected as SC  # noqa: E402

SATS = (1.0, 2.0, 3.0, 5.0)
OUT = F.HERE / "out"
SIMS = OUT / "sims"
FIG = F.HERE / "figures"
N_SIM = 39
#: chains in parallel per process (three sections run side by side)
SIM_JOBS = 4
WINDOW = (1.0, 2.0)
DATA_SHARE5 = {"E514 (reference-style export)": 0.22, "reference": 0.0024}


def fit_path(sec: str, sat: float):
    if sat == 3.0:
        import sat3

        return sat3.path(sec, 0)
    return F.FITS / f"{F.tag(sec, sat, 0)}.pt"


def load(sec: str, sat: float):
    from smalti import Smalti

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Smalti.load(fit_path(sec, sat))


def sims_of(sec: str, sat: float, sm=None):
    from smalti import PointPattern

    cache = SIMS / f"{sec}_sat{sat:g}.npz"
    sm = sm or load(sec, sat)
    if cache.exists():
        with np.load(cache) as z:
            cuts = np.cumsum(z["sizes"])[:-1]
            return [PointPattern(a, b, sm.split.fit.vocab) for a, b in zip(np.split(z["xy"], cuts), np.split(z["mark"], cuts))]
    SIMS.mkdir(parents=True, exist_ok=True)
    sims = SC.simulate_many_corrected(fit_path(sec, sat), N_SIM, seed=0, jobs=SIM_JOBS)
    np.savez(cache, sizes=[p.n for p in sims], xy=np.concatenate([p.xy for p in sims]),
             mark=np.concatenate([p.mark for p in sims]))  # fmt: skip
    return sims


def s_at_microbes_chunked(sm, p, chunk: int = 2000) -> np.ndarray:
    """`g_lumen_analyse.s_at_microbes` in blocks of points (dense clumps have millions of pairs)."""
    import torch

    from smalti.model import neighbour_sums

    inter = sm._base
    dtype = next(inter.parameters()).dtype
    idx = np.flatnonzero(p.point_block == p.blocks.index("microbe"))
    out = np.zeros(idx.size)
    with torch.no_grad():
        for s in range(0, idx.size, chunk):
            sel = idx[s:s + chunk]
            nb = neighbour_sums(p.xy[sel], p, sm.basis, exclude_zero=True)
            v = np.zeros((sel.size, len(p.vocab)))
            if nb.n_active:
                v[nb.active] = inter.raw(torch.as_tensor(nb.values, dtype=dtype)).double().numpy()
            out[s:s + chunk] = v[np.arange(sel.size), p.mark[sel]]
    return out


def share5(p) -> float:
    g = G.genus_stats(p)
    return float((g.share5 * g.n).sum() / g.n.sum())


def sim_metrics(sec: str, sat: float) -> dict:
    sm = load(sec, sat)
    sims = sims_of(sec, sat, sm)
    fit = sm.split.fit
    n_sim = np.array([p.n for p in sims])
    out = {"section": sec, "sat": sat, "n_obs": fit.n, "n_sim_mean": n_sim.mean(), "n_ratio": n_sim.mean() / fit.n}
    mic = fit.blocks.index("microbe")
    out["mic_ratio"] = np.mean([(p.point_block == mic).sum() for p in sims]) / (fit.point_block == mic).sum()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, tests = sm.envelope("G", G.BLOCK_PAIRS, simulated=sims)
    for (a, b), p, q in zip(G.BLOCK_PAIRS, tests.p, tests.p_bh):
        t = f"{a.split(':')[1]}-{b.split(':')[1]}"
        out[f"p_{t}"], out[f"p_bh_{t}"] = float(p), float(q)
    out["p_bh_min"] = float(tests.p_bh.min())
    if sec == "ref":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, t2 = sm.envelope("G", [C.geometry().S.PAIR], simulated=sims)
        out["p_mesothelial_ta"] = float(t2.p.iloc[0])
    s = [share5(p) for p in sims]
    out |= {"share5_data": share5(fit), "share5_sim_mean": float(np.mean(s)), "share5_sim_min": float(np.min(s)),
            "share5_sim_max": float(np.max(s))}  # fmt: skip
    s_sim = np.concatenate([s_at_microbes_chunked(sm, p) for p in sims[:10]])
    out["S>2.9_sim"] = float((s_sim > 2.9).mean())
    out["S>2.9_obs"] = float((s_at_microbes_chunked(sm, fit) > 2.9).mean())
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
    return out


def curves_of(sec: str, sat: float):
    return [pd.read_parquet(F.FITS / f"{F.tag(sec, sat, k)}_curves.parquet") for k in F.SEEDS]


def sizes(sec: str):
    DC = G._module("tumour_difference_common", C.TUMOUR / "difference_common.py")
    return DC.sizes(F.GSM[sec])


def strength(sec: str, sat: float):
    from smalti import compare

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compare.interaction_strength(curves_of(sec, sat), sizes=sizes(sec), window=WINDOW)


def host_metrics(sec: str, sat: float, base: pd.DataFrame | None, counts) -> dict:
    """Shoulder r* on the seed-mean host-host curves and the Spearman of host-host I_rel vs sat = 3."""
    tabs = curves_of(sec, sat)
    keep = {t for t, v in counts.items() if v >= 50 and t[0] == "cell"}
    allc = pd.concat(tabs)
    hh = allc[(allc.block_a == "cell") & (allc.block_b == "cell")]
    mean = hh.groupby(["mark_a", "mark_b", "r"]).phi.mean().reset_index()
    rs = []
    r0 = 8.4 if sec == "ref" else 7.6
    for (a, b), g in mean.groupby(["mark_a", "mark_b"]):
        if ("cell", a) not in keep or ("cell", b) not in keep:
            continue
        sh = C.shoulder(g.r.to_numpy(), g.phi.to_numpy(), r0=r0)
        if sh is not None:
            rs.append(sh[1])
    st = strength(sec, sat)
    st = st[(st.block_a == "cell") & (st.block_b == "cell")].set_index(["mark_a", "mark_b"])["mean"]
    rho = np.nan if base is None else stats.spearmanr(st, base.reindex(st.index)).statistic
    return {"r_star_mean": float(np.mean(rs)), "r_star_sd": float(np.std(rs, ddof=1)), "n_shoulder": len(rs),
            "spearman_hh_vs_sat3": rho}, st  # fmt: skip


def case_metrics(sat: float, counts) -> dict:
    from smalti import compare

    t = {s: strength(s, sat) for s in ("E514", "G511")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = compare.difference(t["E514"], t["G511"], labels=("E514", "G511"))

    def enough(x):
        return all(counts[s].get(x, 0) >= 50 for s in ("E514", "G511"))

    d = d[[enough((a, b)) and enough((c, e)) for a, b, c, e in zip(d.block_a, d.mark_a, d.block_b, d.mark_b)]]
    mm = d[(d.block_a == "microbe") & (d.block_b == "microbe")]
    hm = d[(d.block_a == "cell") & (d.block_b == "microbe")]
    hh = d[(d.block_a == "cell") & (d.block_b == "cell")]
    return {"sat": sat, "mm_n": len(mm), "mm_gain": int((mm.delta > 0).sum()), "mm_gain_q05": int(((mm.delta > 0) & (mm.q < 0.05)).sum()),
            "mm_median_delta": float(mm.delta.median()), "hm_n": len(hm), "hm_increase": int((hm.delta > 0).sum()),
            "hm_q05": int((hm.q < 0.05).sum()), "hh_n": len(hh), "hh_q05": int((hh.q < 0.05).sum()),
            "hh_same_sign": int((np.sign(hh.mean_E514) == np.sign(hh.mean_G511)).sum())}  # fmt: skip


def snapshots(sec: str) -> None:
    F3 = G._module("sections_fig3a", C.TUMOUR / "sections_fig3a.py")
    F3.palettes()
    sm = load(sec, 3.0)
    fit = sm.split.fit
    mic = fit.point_block == fit.blocks.index("microbe")
    lo, hi = fit.xy[mic].min(axis=0), fit.xy[mic].max(axis=0)
    pad = 0.02 * (hi - lo).max()
    pats = [("data (fit part)", fit)] + [(f"sat = {s:g}", sims_of(sec, s)[0]) for s in SATS]
    fig, axes = plt.subplots(1, len(pats), figsize=(4.2 * len(pats), 5.2), layout="constrained")
    for ax, (lab, p) in zip(axes, pats):
        on = p.point_block == p.blocks.index("microbe")
        names = [p.vocab[k][1] for k in p.mark[on]]
        ax.scatter(p.xy[on, 0], p.xy[on, 1], s=0.5, lw=0, rasterized=True,
                   c=[F3.MICROBE_PALETTE.get(m, F3.MICROBE_PALETTE.get(F3.OTHER, "0.5")) for m in names])  # fmt: skip
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.03, 0.97, f"{lab}\n{int(on.sum()):,} reads", transform=ax.transAxes, va="top", fontsize=11)
    x0, y0 = lo[0], lo[1] - pad / 2
    axes[0].plot([x0, x0 + 500], [y0, y0], color="black", lw=2.5)
    axes[0].text(x0 + 250, y0 + pad / 2, "500 µm", ha="center", fontsize=10)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"sat_sim_snapshots_{sec}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def summary_figure(fitm, sim, host, case) -> None:
    colors = {"E514": "#b2182b", "G511": "#2166ac", "ref": "0.25"}
    label = {"E514": "E514 (tumor)", "G511": "G511 (healthy)", "ref": "reference"}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), layout="constrained")
    for sec in F.SECTIONS:
        f = fitm[fitm.section == sec].sort_values("sat")
        axes[0].errorbar(f.sat, f.d_test, f.d_test_sd, marker="o", color=colors[sec], capsize=3, label=label[sec])
        s = sim[sim.section == sec].sort_values("sat")
        axes[1].errorbar(s.sat, s.share5_sim_mean * 100, [(s.share5_sim_mean - s.share5_sim_min) * 100,
                         (s.share5_sim_max - s.share5_sim_mean) * 100], marker="o", color=colors[sec], capsize=3)  # fmt: skip
        axes[1].axhline(s.share5_data.iloc[0] * 100, color=colors[sec], ls="--", lw=1)
        h = host[host.section == sec].sort_values("sat")
        axes[2].errorbar(h.sat, h.r_star_mean, h.r_star_sd, marker="o", color=colors[sec], capsize=3)
    c = case.sort_values("sat")
    axes[3].plot(c.sat, c.mm_gain, "o-", color="#7b3fa0", label="gain attraction")
    axes[3].plot(c.sat, c.mm_gain_q05, "s--", color="#7b3fa0", label="gain attraction, q < 0.05")
    axes[0].axhline(0, color="0.5", lw=0.8)
    axes[0].set_ylabel("test PNLL - test PNLL at sat = 3 (nats / point)")
    axes[1].set_ylabel("microbial reads with >= 5 same-genus\nreads within 20 µm (%)")
    axes[1].set_yscale("symlog", linthresh=1)
    axes[2].set_ylabel("host-host shoulder r* (µm)")
    axes[3].set_ylabel("microbe-microbe pairs, E514 vs G511 (of 105)")
    for ax in axes:
        ax.set_xlabel("saturation bound sat")
        ax.set_xticks(SATS)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].plot([], [], "k--", lw=1, label="data")
    axes[1].plot([], [], "ko-", label="simulations (mean, range)")
    axes[1].legend(frameon=False, fontsize=9)
    axes[3].legend(frameon=False, fontsize=9)
    fig.savefig(FIG / "sat_summary.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def metrics() -> None:
    C.quiet()
    fits = pd.concat([pd.read_csv(OUT / "fits.csv"), pd.read_csv(OUT / "fits_sat3.csv")])
    fits = fits[fits.get("error").isna()] if "error" in fits else fits
    agg = fits.groupby(["section", "sat"])[["pnll_val", "pnll_test", "acc_cell", "acc_microbe"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    # seed-paired difference to sat = 3
    base = fits[fits.sat == 3.0].set_index(["section", "seed"])
    fits["d_test_seed"] = [r.pnll_test - base.loc[(r.section, r.seed), "pnll_test"] for r in fits.itertuples()]
    d = fits.groupby(["section", "sat"]).d_test_seed.agg(["mean", "std"]).reset_index().rename(columns={"mean": "d_test", "std": "d_test_sd"})
    fitm = agg.merge(d, on=["section", "sat"])
    for col in ("pnll_val", "acc_cell", "acc_microbe"):
        b = fitm[fitm.sat == 3.0].set_index("section")[f"{col}_mean"]
        fitm[f"d_{col}"] = fitm[f"{col}_mean"] - fitm.section.map(b)
    sim = pd.concat([pd.read_csv(OUT / f"sim_metrics_{s}.csv") for s in F.SECTIONS])
    counts = {s: load(s, 3.0).split.fit.counts() for s in F.SECTIONS}
    host_rows, base_st = [], {}
    for sec in F.SECTIONS:
        _, base_st[sec] = host_metrics(sec, 3.0, None, counts[sec])
        for sat in SATS:
            h, _ = host_metrics(sec, sat, base_st[sec], counts[sec])
            host_rows.append({"section": sec, "sat": sat} | h)
    host = pd.DataFrame(host_rows)
    case = pd.DataFrame([case_metrics(s, counts) for s in SATS])
    table = fitm.merge(sim, on=["section", "sat"]).merge(host, on=["section", "sat"])
    table.to_csv(OUT / "sat_sweep_table.csv", index=False)
    case.to_csv(OUT / "sat_sweep_case.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 80)
    print(table.round(4).T.to_string())
    print(case.to_string(index=False))
    for sec in ("E514", "G511"):
        snapshots(sec)
    summary_figure(fitm, sim, host, case)
    print("figures written", flush=True)


def run_sims(sections=F.SECTIONS) -> None:
    """Simulations and their metrics, one CSV per section (run sections in parallel)."""
    C.quiet()
    for sec in sections:
        out = OUT / f"sim_metrics_{sec}.csv"
        done = pd.read_csv(out) if out.exists() else None
        rows = [] if done is None else done.to_dict("records")
        for sat in SATS:
            if any(r["sat"] == sat for r in rows):
                continue
            rows.append(sim_metrics(sec, sat))
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    if sys.argv[1] == "sims":
        run_sims(sys.argv[2:] or F.SECTIONS)
    else:
        metrics()
