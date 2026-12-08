"""Recovery of known interaction curves from a simulated pattern, without private data.

A marked Gibbs model with hand-set interaction curves (the *truth*) is simulated
with `birth_death`; the simulated pattern is fitted with `Smalti` (linear and
embedding interaction), and the fitted curves are compared with the truth. This
is also a first check that the sampler and the pseudolikelihood fit agree.

Steps

1. The truth: 4 types of one block ``"cell"`` in a 1.5 x 1.5 mm window, the
   basis ``RadialBasis.quadratic(120, 8)`` of the truth, ``Saturation(3, "soft")``
   and a 6 µm hard core. Three target curves (A x A repulsion, A x B bump, C x C
   mild attraction) are projected onto the basis (L² on ``[r0, r_max]``); the
   other 7 pairs are exactly 0 (controls for false findings).
2. Simulation: two joint birth-death chains with different seeds; counts per
   type and the nearest-neighbour distribution ``G(r)`` per type must agree.
3. Fit: ``Smalti(..., interaction="linear")`` and ``"embedding"``, all other
   settings at their defaults.
4. Comparison: curve distances to the truth, the curves of all 10 pairs, the
   interaction strength over 10 to 120 µm as heatmaps, and the test PNLL.

Figures go to ``examples/synthetic/out/``. Run from the repository root::

    uv run python examples/synthetic/recovery.py
"""

# %% Setup
from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# the known model and its simulation, shared with studies/regularisation (the
# folder of this script is on the path when it is run as a script)
from truth import (
    BURN_IN,
    HARD_CORE,
    MARKS,
    N_SWEEPS,
    R0,
    SUPPORT,
    TARGETS,
    WINDOW,
    basis,
    domain,
    empty,
    make_intensity,
    make_truth,
    quad,
    run_chain,
)

from smalti import PointPattern, Smalti, compare, pl
from smalti.model import birth_death

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

CHAIN_SEEDS = (1, 2)

print(basis)
print(f"{quad.n_nodes:,} quadrature nodes, window {domain.area():,.0f} µm²")

# %% 1. The truth: target curves projected onto the basis (see truth.py)
truth = make_truth()
idx = {m: i for i, m in enumerate(MARKS)}

r_plot = np.linspace(0.0, basis.r_max, 481)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
print("\nprojection of the targets (from r0 on):")
for ax, ((a, b), f) in zip(axes, TARGETS.items()):
    phi = truth.profile(r_plot)[:, idx[a], idx[b]]
    keep = r_plot >= R0
    err = np.abs(phi[keep] - f(r_plot[keep]))
    print(f"  {a} x {b}: max |projected - target| = {err.max():.4f} "
          f"at r = {r_plot[keep][err.argmax()]:.1f} µm (peak |target| {np.abs(f(r_plot)).max():.2f})")  # fmt: skip
    ax.axhline(0, color="0.6", lw=0.8)
    ax.axvspan(0, R0, color="0.92", lw=0, label="hard core")
    ax.plot(r_plot, f(r_plot), color="k", ls="--", lw=1.5, label="target")
    ax.plot(r_plot, phi, color="C3", lw=1.8, label="projected (truth)")
    ax.set_title(f"{a} x {b}")
    ax.set_xlabel("r (µm)")
axes[0].set_ylabel("phi(r)")
axes[0].legend(frameon=False, fontsize=8)
fig.savefig(OUT / "truth.png", dpi=150)
plt.close(fig)

# %% 2. Simulate: two joint chains from scratch
intensity = make_intensity()


def nn_g(pattern: PointPattern, mark: int, r: np.ndarray) -> np.ndarray:
    """Nearest-neighbour distance CDF ``G(r)`` of one type to its own type.

    No edge correction: both chains share the window, so the edge bias is the
    same in both and cancels in the comparison.
    """
    xy = pattern.xy[pattern.mark == mark]
    d, _ = cKDTree(xy).query(xy, k=2)
    return (d[:, 1][None, :] <= r[:, None]).mean(axis=1)


# `run_chain` follows every type over the sweeps (the trace of `birth_death`
# counts per block only); with the same generator it draws exactly what one call
# of `birth_death` draws, checked below for the first chain.
R_G = np.linspace(0.0, 80.0, 161)
G_EVERY = 10  # G(r) of the current pattern every 10 sweeps of the second half
chains = {}
for seed in CHAIN_SEEDS:
    t0 = time.perf_counter()
    g_snap = []

    def record_g(sweep, cur, g_snap=g_snap):
        if sweep >= BURN_IN and (sweep - BURN_IN) % G_EVERY == 0:
            g_snap.append([nn_g(cur, i, R_G) for i in range(len(MARKS))])

    pattern, counts = run_chain(truth, seed, on_sweep=record_g)
    chains[seed] = {
        "pattern": pattern,
        "counts": counts,
        "G": np.mean(g_snap, axis=0),  # (types, r), mean over the second half
        "seconds": time.perf_counter() - t0,
    }
    print(f"chain seed {seed}: {chains[seed]['pattern'].n:,} points, "
          f"{chains[seed]['seconds']:.0f} s")  # fmt: skip

sim = chains[CHAIN_SEEDS[0]]["pattern"]  # the pattern that is fitted below

# the same chain through the public function: the same pattern
t0 = time.perf_counter()
check, check_trace = birth_death(truth, quad, empty, intensity=intensity, hard_core=HARD_CORE,
                                 n_sweeps=N_SWEEPS, burn_in=BURN_IN,
                                 rng=np.random.default_rng(CHAIN_SEEDS[0]))  # fmt: skip
assert np.array_equal(check.xy, sim.xy) and np.array_equal(check.mark, sim.mark)
assert not check_trace.diverged.any() and check_trace.n_violations.max() == 0
print(f"birth_death gives the same pattern ({time.perf_counter() - t0:.0f} s)")

# %% 2b. Stationarity: counts per type and G(r) per type, second half
second = {s: c["counts"][c["counts"].sweep >= BURN_IN] for s, c in chains.items()}
stat = pd.DataFrame({f"chain {s}": d[list(MARKS)].mean() for s, d in second.items()})
stat["sd (chain 1)"] = second[CHAIN_SEEDS[0]][list(MARKS)].std()
c1, c2 = (f"chain {s}" for s in CHAIN_SEEDS)
stat["rel. diff (%)"] = 100 * (stat[c1] - stat[c2]).abs() / stat[[c1, c2]].mean(axis=1)
stat.loc["total"] = [stat[c1].sum(), stat[c2].sum(), np.nan,
                     100 * abs(stat[c1].sum() - stat[c2].sum()) / stat[[c1, c2]].sum().mean()]  # fmt: skip
print("\nmean count per type over the second half:\n" + stat.round(1).to_string())
g1, g2 = (chains[s]["G"] for s in CHAIN_SEEDS)
g_diff = np.abs(g1 - g2).max(axis=1)
print("max |G_1(r) - G_2(r)| per type (second-half means): "
      + ", ".join(f"{m} {v:.3f}" for m, v in zip(MARKS, g_diff)))  # fmt: skip
min_d = sim.min_distance("cell")
print(f"smallest distance within the block: {min_d:.2f} µm (r0 = {R0:g} µm)")
assert min_d >= R0

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
for i, m in enumerate(MARKS):
    for k, (seed, c) in enumerate(chains.items()):
        axes[0].plot(c["counts"].sweep, c["counts"][m], color=f"C{i}", lw=1.1,
                     ls="-" if k == 0 else "--", label=m if k == 0 else None)  # fmt: skip
        axes[1].plot(R_G, c["G"][i], color=f"C{i}", lw=1.4, ls="-" if k == 0 else "--",
                     label=m if k == 0 else None)  # fmt: skip
axes[0].axvline(BURN_IN, color="0.5", ls=":", lw=1)
axes[0].text(BURN_IN, 0.02, " end of burn-in", transform=axes[0].get_xaxis_transform(),
             fontsize=8, color="0.4")  # fmt: skip
axes[0].set_xlabel("sweep")
axes[0].set_ylabel("points per type")
axes[0].legend(frameon=False, title="type", ncol=4, fontsize=8)
axes[1].set_xlabel("r (µm)")
axes[1].set_ylabel("G(r), same type")
axes[1].legend(frameon=False, title="type")
for ax in axes:
    ax.set_title(f"solid: chain {CHAIN_SEEDS[0]}, dashed: chain {CHAIN_SEEDS[1]}", fontsize=9)
fig.savefig(OUT / "chain_stationarity.png", dpi=150)
plt.close(fig)

ax = pl.pattern(sim, domain, color_by="type")
ax.set_title(f"simulated pattern, chain {CHAIN_SEEDS[0]} ({sim.n:,} points)")
ax.figure.savefig(OUT / "pattern.png", dpi=150)
plt.close(ax.figure)

# %% 3. Fit with Smalti: linear and embedding interaction
fits, fit_time = {}, {}
for kind in ("linear", "embedding"):
    t0 = time.perf_counter()
    sm = Smalti(sim, domain, support=SUPPORT, hard_core={"cell": R0}, interaction=kind,
                basis=truth.basis)  # the basis of the truth  # fmt: skip
    sm.fit()
    fit_time[kind] = time.perf_counter() - t0
    fits[kind] = sm
    print(f"\n{kind} ({fit_time[kind]:.0f} s):\n{sm}")
sm_lin, sm_emb = fits["linear"], fits["embedding"]

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
for ax, (kind, sm) in zip(axes, fits.items()):
    sm.pl.trace(ax=ax)
    ax.set_title(kind, loc="right", fontsize=10)
fig.savefig(OUT / "traces.png", dpi=150)
plt.close(fig)

# %% 4. Compare with the truth
models = {"truth": truth, "linear": sm_lin, "embedding": sm_emb}
dist = compare.compare_curves(models, ref="truth", hard_core=HARD_CORE)
cols = ["mark_a", "mark_b", "model_2", "distance", "max_abs_diff", "r_at_max", "norm_1", "norm_2"]
wide = dist[cols].pivot_table(index=["mark_a", "mark_b"], columns="model_2",
                              values=["distance", "max_abs_diff", "norm_2"])  # fmt: skip
wide.insert(0, ("norm_truth", ""), dist.groupby(["mark_a", "mark_b"]).norm_1.first())
print("\nL² distance to the truth (from r0 on), max |diff|, L² norm of the fit:")
with pd.option_context("display.width", 140):
    print(wide.round(3).to_string())
dist.to_csv(OUT / "compare_curves.csv", index=False)

pairs = [(a, b) for i, a in enumerate(MARKS) for b in MARKS[i:]]
fig = pl.compare_interaction(models, pairs, ncols=5, hard_core=HARD_CORE)
fig.savefig(OUT / "compare_interaction.png", dpi=150)
plt.close(fig)

# %% 4b. Interaction strength I = int_10^120 phi(r) dr as heatmaps
tables = {
    name: compare.interaction_strength(obj, window=WINDOW, hard_core=HARD_CORE)
    for name, obj in models.items()
}
strength = pd.DataFrame(
    {name: t.set_index(["mark_a", "mark_b"])["mean"] for name, t in tables.items()}
)
print(f"\ninteraction strength I over {WINDOW[0]:g} to {WINDOW[1]:g} µm:")
print(strength.round(2).to_string())
vmax = float(np.abs(strength.to_numpy()).max())
linthresh = 0.5  # |I| below 0.5 drawn linearly: separates the null pairs from the signals
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
for ax, (name, t) in zip(axes, tables.items()):
    pl.interaction_heatmap(t, stars=False, order="table", vmax=vmax, linthresh=linthresh, ax=ax)
    ax.set_title(name)
fig.savefig(OUT / "interaction_heatmaps.png", dpi=150)
plt.close(fig)

# %% 4c. Test PNLL of the true curves
# Smalti with the true interaction (frozen: requires_grad False), the same split
# (seed 0), and only the Region intensity trained.
t0 = time.perf_counter()
sm_true = Smalti(sim, domain, support=SUPPORT, hard_core={"cell": R0}, interaction=truth)
sm_true.fit()
fit_time["truth (intensity only)"] = time.perf_counter() - t0
pnll = pd.DataFrame(
    {"truth": sm_true.pnll(), "linear": sm_lin.pnll(), "embedding": sm_emb.pnll()}
).T
print("\nPNLL per point (lower is better):")
print(pnll.round(5).to_string())

# %% 4d. Diagnostic: the same fits without early stopping
# With the defaults, early stopping on "val" selects a very early epoch (see the
# traces): the val PNLL of the fitted curves rises above that of the Poisson
# start, because the noise in the 7 null pairs costs more on "val" than the three
# signals gain. The selected curves are then shrunk towards 0 (embedding: not
# moved at all). The fits below keep the parameters of the last epoch
# (``restore_best=False``) to show what the pseudolikelihood itself recovers.
# Not a recommendation of a default; the split and the stopping rule are left to
# a later study.
#
# Note: the fits see only the "fit" part (50 % of the points) as neighbours. The
# truth is the potential of the whole pattern; whether thinning the neighbours
# biases phi is not addressed here.
late = {"truth": truth}
for kind in ("linear", "embedding"):
    sm = Smalti(sim, domain, support=SUPPORT, hard_core={"cell": R0}, interaction=kind,
                basis=truth.basis)  # the basis of the truth  # fmt: skip
    sm.fit(restore_best=False)
    late[f"{kind}, last epoch"] = sm
dist_late = compare.compare_curves(late, ref="truth", hard_core=HARD_CORE)
strength_late = pd.DataFrame({
    name: compare.interaction_strength(obj, window=WINDOW, hard_core=HARD_CORE)
    .set_index(["mark_a", "mark_b"])["mean"]
    for name, obj in late.items()
})  # fmt: skip
print("\nwithout early stopping: L² distance to the truth and interaction strength I")
print(
    dist_late.pivot_table(index=["mark_a", "mark_b"], columns="model_2", values="distance")
    .add_prefix("distance: ")
    .join(strength_late.add_prefix("I: "))
    .round(2)
    .to_string()
)
print("PNLL: " + "; ".join(
    f"{k} " + ", ".join(f"{p} {v:.5f}" for p, v in sm.pnll().items())
    for k, sm in late.items() if k != "truth"
))  # fmt: skip
fig = pl.compare_interaction(late, pairs, ncols=5, hard_core=HARD_CORE)
fig.savefig(OUT / "compare_interaction_last_epoch.png", dpi=150)
plt.close(fig)

print("\nruntimes (s): " + ", ".join(
    [f"chain {s} {chains[s]['seconds']:.0f}" for s in CHAIN_SEEDS]
    + [f"fit {k} {v:.0f}" for k, v in fit_time.items()]
))  # fmt: skip
print(f"figures in {OUT}")
