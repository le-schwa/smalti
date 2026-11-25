"""Birth-death draws from the saturated hard-core model fitted on GSM8516368.

Needs ``out/model_saturation.pt`` from ``fit_saturation.py``. Builds the same
quadrature, intensity and hard core, conditions on the fit part, and runs three
chains each (seeds 0, 1, 2) of

    a) the joint chain: cells and microbes simulated,
    b) cells only, microbes frozen, total sum saturated (the fitted model),
    c) cells only, microbes frozen, parts saturated separately (the reference).

Writes ``out/simulate_trace.png``, ``out/simulate_map.png`` and
``out/simulate_G.png``:

    uv run python examples/ntekas/simulate.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from smalti import Domain, PointPattern
from smalti.model import (
    HardCore,
    HomogeneousIntensity,
    LinearInteraction,
    RadialBasis,
    Saturation,
    birth_death,
    neighbour_sums,
    quadrature,
)

SECTION = "GSM8516368"
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
R0_CELL = 8.4
SATURATION = Saturation(3.0, "soft")
N_SWEEPS, BURN_IN = 60, 30
SEEDS = (0, 1, 2)
MAX_JOINT_S = 30 * 60
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3: runs a, b, c
OBSERVED = "#333333"

# -- data and model ------------------------------------------------------------- #
df = pd.read_parquet(DATA / f"{SECTION}_points_ref.parquet")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # duplicate coordinates are expected
    full = PointPattern.from_dataframe(
        df, x="x_um", y="y_um", mark="mark", block="block", name=SECTION
    )
hard_core = HardCore({"cell": R0_CELL})
hard_core.check(full)
fit_pp = full.subset((df.part_ref == "fit").to_numpy())
with np.load(DATA / f"{SECTION}_domain.npz") as z:
    domain = Domain.from_labels(
        z["labels"],
        px_um=float(z["px_um"]),
        origin=tuple(z["origin"]),
        names={int(k): v for k, v in json.loads(str(z["names"])).items()},
        name=SECTION,
    )
quad = quadrature(domain, fit_pp, SUPPORT, spacing_um=20.0)
basis = RadialBasis.quadratic(120.0, 8)
intensity = HomogeneousIntensity.from_pattern(fit_pp, quad)
model = LinearInteraction(fit_pp.vocab, basis, saturation=SATURATION)
model.load_state_dict(torch.load(OUT / "model_saturation.pt"))
model.eval()
print(model)
observed = {b: int((fit_pp.point_block == i).sum()) for i, b in enumerate(fit_pp.blocks)}
print("observed fit part: " + ", ".join(f"{b} {n:,}" for b, n in observed.items()))

RUNS = {
    "a": {"label": "a) joint", "resample": None, "separately": False},
    "b": {"label": "b) cells, total saturated", "resample": ["cell"], "separately": False},
    "c": {"label": "c) cells, parts saturated", "resample": ["cell"], "separately": True},
}


def run_chain(key: str, seed: int) -> dict:
    spec = RUNS[key]
    t = time.perf_counter()
    draw, trace = birth_death(
        model,
        quad,
        fit_pp,
        intensity=intensity,
        resample=spec["resample"],
        hard_core=hard_core,
        saturate_frozen_separately=spec["separately"],
        n_sweeps=N_SWEEPS,
        burn_in=BURN_IN,
        rng=np.random.default_rng(seed),
    )
    seconds = time.perf_counter() - t
    post = trace[trace.sweep >= BURN_IN]
    blocks = [c[2:] for c in trace.columns if c.startswith("n_") and c != "n_violations"]
    row = {
        "run": key,
        "seed": seed,
        "time_s": seconds,
        "Z": trace.attrs["Z"],
        **{f"final_{b}": int(trace[f"n_{b}"].iloc[-1]) for b in blocks},
        **{f"mean_{b}": float(post[f"n_{b}"].mean()) for b in blocks},
        "max_violations": int(trace.n_violations.max()),
        "diverged": bool(trace.diverged.iloc[0]),
    }
    print(
        f"{spec['label']}, seed {seed}: {seconds / 60:.1f} min, Z {row['Z']:,.0f}, "
        + ", ".join(
            f"{b} final {row[f'final_{b}']:,} / mean {row[f'mean_{b}']:,.0f}" for b in blocks
        )
        + f", violations {row['max_violations']}, diverged {row['diverged']}",
        flush=True,
    )
    return {"row": row, "draw": draw, "trace": trace}


# -- saturation difference between b) and c), on the nodes ---------------------- #
cell = fit_pp.blocks.index("cell")
is_cell = fit_pp.point_block == cell


@torch.no_grad()
def raw_at_nodes(points: PointPattern) -> np.ndarray:
    nb = neighbour_sums(quad.xy, points, basis)
    out = np.zeros((quad.n_nodes, len(fit_pp.vocab)))
    out[nb.active] = model.raw(torch.from_numpy(np.array(nb.values, copy=True))).double().numpy()
    return out


s_live = raw_at_nodes(fit_pp.subset(is_cell))
s_frozen = raw_at_nodes(fit_pp.subset(~is_cell))
cell_types = fit_pp.type_block == cell
entries = quad.type_support(fit_pp) & cell_types[None, :]
both = entries & (s_live > 0) & (s_frozen > 0)


def sat(s: np.ndarray) -> np.ndarray:
    return SATURATION(torch.from_numpy(s)).numpy()


gap = (sat(s_live) + sat(s_frozen) - sat(s_live + s_frozen))[both]
print(
    "\nsaturation difference b) vs c) at (node, cell type) entries in the support:\n"
    f"  both raw parts > 0 at {both.sum() / entries.sum():.1%} of {entries.sum():,} entries; "
    f"there [sat(live) + sat(frozen)] - sat(live + frozen) has mean {gap.mean():.3f}, "
    f"max {gap.max():.3f}"
)

# -- chains ----------------------------------------------------------------------- #
print(f"\nchains: {N_SWEEPS} sweeps, burn-in {BURN_IN}, seeds {list(SEEDS)}", flush=True)
results = {("a", SEEDS[0]): run_chain("a", SEEDS[0])}
if results[("a", SEEDS[0])]["row"]["time_s"] > MAX_JOINT_S:
    print(f"one joint chain took longer than {MAX_JOINT_S / 60:.0f} min; stopping here")
    sys.exit(0)
for key in RUNS:
    for seed in SEEDS:
        if (key, seed) not in results:
            results[(key, seed)] = run_chain(key, seed)

table = pd.DataFrame([r["row"] for r in results.values()]).set_index(["run", "seed"])
with pd.option_context("display.width", 200, "display.max_columns", 20):
    print("\n" + table.to_string(float_format=lambda v: f"{v:,.1f}"))


# -- nearest-neighbour distance CDF ----------------------------------------------- #
def nn_dist(points: PointPattern, block: str) -> np.ndarray:
    xy = points.xy[points.point_block == points.blocks.index(block)]
    if len(xy) < 2:
        return np.full(len(xy), np.inf)
    d, _ = cKDTree(xy).query(xy, k=2)
    return d[:, 1]


r_grid = np.linspace(0.0, 60.0, 241)


def g_curve(d: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.sort(d), r_grid, side="right") / max(len(d), 1)


g_obs = {b: nn_dist(fit_pp, b) for b in fit_pp.blocks}
print("\nG(20 µm), nearest neighbour within the block")
print("  observed fit part: " + ", ".join(f"{b} {np.mean(d <= 20):.3f}" for b, d in g_obs.items()))
g_draw = {}
for (key, seed), res in results.items():
    blocks = ["cell", "microbe"] if key == "a" else ["cell"]
    g_draw[(key, seed)] = {b: nn_dist(res["draw"], b) for b in blocks}
    print(
        f"  {RUNS[key]['label']}, seed {seed}: "
        + ", ".join(f"{b} {np.mean(d <= 20):.3f}" for b, d in g_draw[(key, seed)].items())
    )

# -- figures ------------------------------------------------------------------------ #
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#888888",
        "axes.labelcolor": "#333333",
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "font.size": 10,
    }
)
colour = dict(zip(RUNS, SERIES))

# trace
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, block in zip(axes, ["cell", "microbe"]):
    for (key, seed), res in results.items():
        tr = res["trace"]
        if f"n_{block}" not in tr:
            continue
        ax.plot(
            tr.sweep,
            tr[f"n_{block}"],
            color=colour[key],
            lw=1.5,
            label=RUNS[key]["label"] if seed == SEEDS[0] else None,
        )
    ax.axhline(observed[block], color=OBSERVED, lw=1, ls="--", label="observed fit part")
    ax.axvline(BURN_IN, color="#888888", lw=1, ls=":")
    ax.set_title(f"{block}s per sweep", loc="left")
    ax.set_xlabel("sweep")
    ax.set_ylabel("number of points")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle(
    f"{SECTION}: birth-death chains, {SATURATION}, cell hard core {R0_CELL:g} µm "
    f"(3 seeds per run; dotted: end of burn-in)",
    x=0.01,
    ha="left",
)
fig.tight_layout()
fig.savefig(OUT / "simulate_trace.png", dpi=150)
plt.close(fig)

# map
joint = results[("a", SEEDS[0])]["draw"]
fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharex=True, sharey=True)
for ax, (title, pts) in zip(
    axes, [("observed fit part", fit_pp), (f"joint draw (run a, seed {SEEDS[0]})", joint)]
):
    for block, c, size in (("microbe", SERIES[1], 0.6), ("cell", SERIES[0], 1.2)):
        xy = pts.xy[pts.point_block == pts.blocks.index(block)]
        ax.scatter(xy[:, 0], xy[:, 1], s=size, color=c, lw=0, label=f"{block}s ({len(xy):,})")
    ax.set_title(title, loc="left")
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.legend(frameon=False, fontsize=8, markerscale=6, loc="upper right")
axes[0].set_ylabel("y (µm)")
axes[0].invert_yaxis()
fig.suptitle(f"{SECTION}: observed fit part and one joint draw", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "simulate_map.png", dpi=150)
plt.close(fig)

# G
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, block in zip(axes, ["cell", "microbe"]):
    for (key, seed), g in g_draw.items():
        if block in g:
            ax.plot(
                r_grid,
                g_curve(g[block]),
                color=colour[key],
                lw=1.5,
                label=RUNS[key]["label"] if seed == SEEDS[0] else None,
            )
    ax.plot(r_grid, g_curve(g_obs[block]), color=OBSERVED, lw=2, ls="--", label="observed fit part")
    if block == "cell":
        ax.axvline(R0_CELL, color="#888888", lw=1, ls=":")
    ax.set_title(f"{block}s: nearest-neighbour distance within the block", loc="left")
    ax.set_xlabel("distance r (µm)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
axes[0].set_ylabel("G(r)")
fig.suptitle(f"{SECTION}: nearest-neighbour distance CDF G(r)", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "simulate_G.png", dpi=150)
plt.close(fig)
print(f"\nfigures in {OUT}")
