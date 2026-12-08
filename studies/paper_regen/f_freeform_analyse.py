"""Analysis of the free-form ablation (``f_freeform.py``): table and two figures.

Reads ``out/freeform/<arm>_seed<k>.npz`` (phi on r = 0, 0.25, ..., 90 µm and the
PNLL) and ``out/freeform_runs.csv`` (n_free, best epoch).

- ``out/freeform_ablation.csv``, per arm (mean ± sd over seeds): n_free,
  PNLL on fit / val / test, fit-test gap, Spearman of I_rel between seeds
  (1-2 and 2-5 contact diameters, cut at R, all 595 pairs), the host-host
  shoulder (190 pairs of the 19 host types with >= 50 fit points; on the seed
  mean as in app_identifiability, and on every pair x seed curve: share with a
  shoulder, r* mean ± sd, median, CV), the curve amplitude (median of
  max |phi| beyond r0) and roughness per curve (number of local maxima of phi
  beyond r0; mean |second difference| on the 0.25 µm grid, raw and divided by
  the amplitude), median per block.
- ``appendix_phi_full_curves_by_parameterisation.png``: rows basis, free-form
  matched, free-form wide; columns host-host, host-microbe, microbe-microbe;
  every pair x seed curve of all types, divided by its own max |phi| beyond
  r0, faint lines, IQR band, black median; x in contact diameters, 0-4; host
  pairs only beyond their hard core, grey up to the median r0 / s.
- ``freeform_pnll_shoulder.png``: test PNLL per arm (mean ± sd) and r* of the
  host-host shoulder per arm (box over the pair x seed curves).

    uv run python studies/paper_regen/f_freeform_analyse.py
"""

from __future__ import annotations

from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import common as C
from f_freeform import FF, LABEL, SEEDS

ARMS = ("basis", "bins24", "ff_matched", "ff_wide", "ff_init")
ROWS = (("basis", "8 Gaussian bumps (main)", "#2f6db5"), ("ff_matched", "free-form MLP, matched", "#c0392b"),
        ("ff_wide", "free-form MLP, (64, 64)", "#7b3fa0"))  # fmt: skip
KINDS = (("cell", "cell"), ("cell", "microbe"), ("microbe", "microbe"))
KIND_TITLE = {("cell", "cell"): "host x host", ("cell", "microbe"): "host x microbe",
              ("microbe", "microbe"): "microbe x microbe"}  # fmt: skip
WINDOWS = {"short": (1.0, 2.0), "long": (2.0, 5.0)}
X_MAX = 4.0


def load(arm: str):
    out = []
    for s in SEEDS:
        p = FF / f"{arm}_seed{s}.npz"
        if not p.exists():
            continue
        with np.load(p) as z:
            vocab = [tuple(str(v).split("|", 1)) for v in z["vocab"]]
            out.append({"seed": s, "r": z["r"], "phi": z["phi"].astype(np.float64), "vocab": vocab,
                        "pnll": {k: float(z[f"pnll_{k}"]) for k in ("fit", "val", "test")}})  # fmt: skip
    return out


def r0_of(a, b) -> float:
    return C.HARD_CORE_UM if a[0] == "cell" and b[0] == "cell" else 0.0


def irel(r, y, s, lo, hi, r_max=90.0) -> float:
    lo_um, hi_um = lo * s, min(hi * s, r_max)
    if hi_um <= lo_um:
        return np.nan
    x = np.linspace(lo_um, hi_um, 200)
    return float(np.trapezoid(np.interp(x, r, y), x) / s)


def roughness(r, y, r0):
    sel = r >= r0
    y = y[sel]
    amp = np.max(np.abs(y)) if y.size else np.nan
    d = np.diff(y)
    n_max = int(np.sum((d[:-1] > 0) & (d[1:] <= 0)))
    d2 = float(np.mean(np.abs(np.diff(y, 2)))) if y.size > 2 else np.nan
    return n_max, d2, amp


def main() -> None:
    C.quiet()
    cells = C.cell_radii()
    runs = pd.read_csv(C.OUT / "freeform_runs.csv")
    ref = C.ref_fits(seeds=(0,))[0]
    frequent = set(C.frequent_types(ref))  # 19 host types + 12 genera, >= 50 fit points
    data = {a: load(a) for a in ARMS + ("ff_matched_1um",)}
    rows, curves, shoulders = [], {}, {}
    for arm in ARMS:
        fits = data[arm]
        if not fits:
            continue
        vocab, r = fits[0]["vocab"], fits[0]["r"]
        sizes = C.sizes_of(vocab, cells)
        T = len(vocab)
        pairs = [(i, j) for i in range(T) for j in range(i, T)]
        # I_rel per seed and the Spearman between seeds
        strength = {w: [] for w in WINDOWS}
        for f in fits:
            for w, (lo, hi) in WINDOWS.items():
                strength[w].append(np.array([irel(r, f["phi"][:, i, j], sizes[vocab[i]] + sizes[vocab[j]], lo, hi)
                                             for i, j in pairs]))  # fmt: skip
        rho = {}
        for w in WINDOWS:
            vals = []
            for a, b in combinations(range(len(fits)), 2):
                x, y = strength[w][a], strength[w][b]
                ok = np.isfinite(x) & np.isfinite(y)
                vals.append(stats.spearmanr(x[ok], y[ok]).statistic)
            rho[w] = float(np.mean(vals)) if vals else np.nan
        # shoulder of the host-host curves: seed mean, and every pair x seed curve
        hh = [(i, j) for i, j in pairs if vocab[i][0] == vocab[j][0] == "cell"
              and vocab[i] in frequent and vocab[j] in frequent]  # fmt: skip
        mean_phi = np.mean([f["phi"] for f in fits], axis=0)
        sh_mean = [C.shoulder(r, mean_phi[:, i, j], r0=C.HARD_CORE_UM) for i, j in hh]
        sh_all = [C.shoulder(r, f["phi"][:, i, j], r0=C.HARD_CORE_UM) for f in fits for i, j in hh]
        rs_mean = np.array([s[1] for s in sh_mean if s is not None])
        rs_all = np.array([s[1] for s in sh_all if s is not None])
        shoulders[arm] = rs_all
        # roughness and amplitude per curve and block
        rough = {k: [] for k in KINDS}
        curves[arm] = {k: [] for k in KINDS}
        for f in fits:
            for i, j in pairs:
                a, b = vocab[i], vocab[j]
                kind = tuple(sorted((a[0], b[0])))
                r0 = r0_of(a, b)
                n_max, d2, amp = roughness(r, f["phi"][:, i, j], r0)
                rough[kind].append((n_max, d2, amp))
                curves[arm][kind].append((r / (sizes[a] + sizes[b]), f["phi"][:, i, j], r0 / (sizes[a] + sizes[b])))
        row = {"arm": arm, "label": LABEL[arm], "n_seeds": len(fits),
               "n_free": int(runs[runs.arm == arm].n_free.iloc[0]) if (runs.arm == arm).any() else np.nan}  # fmt: skip
        for part in ("fit", "val", "test"):
            v = [f["pnll"][part] for f in fits]
            row[f"pnll_{part}"], row[f"pnll_{part}_sd"] = np.mean(v), np.std(v, ddof=1) if len(v) > 1 else np.nan
        gap = [f["pnll"]["test"] - f["pnll"]["fit"] for f in fits]
        row["gap_fit_test"] = np.mean(gap)
        row["spearman_1_2"], row["spearman_2_5"] = rho["short"], rho["long"]
        row |= {"shoulder_share_seedmean": len(rs_mean) / len(hh), "r_star_seedmean": rs_mean.mean(),
                "r_star_seedmean_sd": rs_mean.std(ddof=1), "r_star_seedmean_cv": rs_mean.std(ddof=1) / rs_mean.mean(),
                "shoulder_share_curves": len(rs_all) / len(sh_all), "r_star_curves_median": np.median(rs_all),
                "r_star_curves_mean": rs_all.mean(), "r_star_curves_sd": rs_all.std(ddof=1),
                "r_star_curves_cv": rs_all.std(ddof=1) / rs_all.mean()}  # fmt: skip
        for kind in KINDS:
            arr = np.array(rough[kind])
            tag = "_".join(kind)
            row[f"n_max_{tag}"] = float(np.median(arr[:, 0]))
            row[f"d2_{tag}"] = float(np.median(arr[:, 1]))
            row[f"d2_rel_{tag}"] = float(np.median(arr[:, 1] / arr[:, 2]))
            row[f"amp_{tag}"] = float(np.median(arr[:, 2]))
            row[f"n_curves_{tag}"] = len(arr)
        rows.append(row)
    df = pd.DataFrame(rows)
    base = df.set_index("arm").loc["basis"]
    for kind in KINDS:
        tag = "_".join(kind)
        df[f"amp_ratio_to_basis_{tag}"] = df[f"amp_{tag}"] / base[f"amp_{tag}"]
    df.to_csv(C.OUT / "freeform_ablation.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    print(df.round(4).T.to_string())
    one = data["ff_matched_1um"]
    if one:
        two = [f for f in data["ff_matched"] if f["seed"] == 0]
        if two:
            print("1 µm vs 2 µm bins (ff_matched, seed 0): test PNLL "
                  f"{one[0]['pnll']['test']:.4f} vs {two[0]['pnll']['test']:.4f} "
                  f"(diff {one[0]['pnll']['test'] - two[0]['pnll']['test']:+.4f}); val "
                  f"{one[0]['pnll']['val']:.4f} vs {two[0]['pnll']['val']:.4f}")  # fmt: skip

    # curve figure
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, sharey=True, layout="constrained")
    grid = np.linspace(0, X_MAX, 321)
    for (arm, name, color), row_axes in zip(ROWS, axes):
        if arm not in curves:
            continue
        for ax, kind in zip(row_axes, KINDS):
            Y, r0s = [], []
            for x, y, x0 in curves[arm][kind]:
                yi = np.interp(grid, x, y, right=np.nan)
                yi[grid < x0] = np.nan
                amp = np.nanmax(np.abs(yi))
                Y.append(yi / amp if amp > 0 else yi)
                r0s.append(x0)
            Y = np.array(Y)
            if kind == ("cell", "cell"):
                ax.axvspan(0, float(np.median(r0s)), color=C.GREY, lw=0, zorder=0)
            for y in Y:
                ax.plot(grid, y, color=color, lw=0.3, alpha=0.08)
            q1, med, q3 = np.nanquantile(Y, [0.25, 0.5, 0.75], axis=0)
            ax.fill_between(grid, q1, q3, color=color, alpha=0.35, lw=0)
            ax.plot(grid, med, color="black", lw=1.8)
            ax.axhline(0, color="0.5", lw=0.8)
            ax.text(0.97, 0.04, f"{len(Y)} curves", transform=ax.transAxes, ha="right", fontsize=9,
                    color="0.35")  # fmt: skip
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        row_axes[0].set_ylabel(f"{name}\n" + r"$\varphi\,/\,\max_r|\varphi|$")
    for ax, kind in zip(axes[0], KINDS):
        ax.set_title(KIND_TITLE[kind], fontsize=12)
    for ax in axes[-1]:
        ax.set_xlabel(r"$r\,/\,(\rho_a+\rho_b)$  [contact diameters]")
    axes[0, 0].set_xlim(0, X_MAX)
    axes[0, 0].set_ylim(-1.05, 1.05)
    print(C.save(fig, "appendix_phi_full_curves_by_parameterisation.png", dpi=200))
    plt.close(fig)

    # PNLL and shoulder figure
    arms = [a for a in ARMS if a in set(df.arm)]
    colors = {"basis": "#2f6db5", "bins24": "#1a9e5f", "ff_matched": "#c0392b", "ff_wide": "#7b3fa0",
              "ff_init": "#e08a2c"}  # fmt: skip
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    d = df.set_index("arm")
    for k, arm in enumerate(arms):
        a1.errorbar(k, d.loc[arm, "pnll_test"], d.loc[arm, "pnll_test_sd"], fmt="o", ms=8, capsize=4,
                    color=colors[arm])  # fmt: skip
    a1.set_xticks(range(len(arms)), [LABEL[a].replace(", ", ",\n") for a in arms], fontsize=9)
    a1.set_ylabel("test PNLL (nats / point)")
    a1.set_title("held-out pseudo-NLL (seeds 0-2)", loc="left")
    a1.grid(axis="y", alpha=0.3)
    box = a2.boxplot([shoulders[a] for a in arms], widths=0.55, patch_artist=True, showfliers=True,
                     flierprops={"markersize": 2}, medianprops={"color": "black"})  # fmt: skip
    for patch, arm in zip(box["boxes"], arms):
        patch.set_facecolor(colors[arm])
        patch.set_alpha(0.5)
    a2.set_xticks(range(1, len(arms) + 1), [LABEL[a].replace(", ", ",\n") for a in arms], fontsize=9)
    a2.set_ylabel(r"host-host shoulder $r^*$ (µm)")
    a2.set_title("shoulder location, every pair x seed curve", loc="left")
    a2.grid(axis="y", alpha=0.3)
    for ax in (a1, a2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    print(C.save(fig, "freeform_pnll_shoulder.png", dpi=200))
    plt.close(fig)


if __name__ == "__main__":
    main()
