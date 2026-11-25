"""Region intensity fitted jointly with the interaction, and a joint simulation.

Same data, split, quadrature, hard core (8.4 µm for cells), ``Saturation(3,
"soft")``, learning rate, epochs and seed as ``fit_saturation.py``. The
homogeneous intensity is replaced by a `GroundMarkIntensity` with
the term ``Region()``: a ground intensity and a mark distribution per domain
compartment (tissue, lumen), both trainable and starting at the homogeneous
fit. Steps:

1. check that the fresh model reproduces ``pnll_baseline.py``;
2. Poisson region fit (theta frozen at 0), against ``n_{c, r} / area_r``;
3. joint fit of intensity and interaction (hard core, saturation);
4. two-stage fit (intensity fixed at the result of 2, theta trained);
5. PNLL table, 6. profile plot, 7. ``out/model_region.pt``;
8. joint birth-death chains with the joint model.

Needs ``out/model_saturation.pt`` from ``fit_saturation.py`` (the homogeneous
reference). Writes ``out/fit_region_profiles.png``,
``out/simulate_region_{trace,map,G}.png``:

    uv run python examples/ntekas/fit_region_intensity.py
"""

from __future__ import annotations

import copy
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
    GibbsModel,
    GroundMarkIntensity,
    HardCore,
    LinearInteraction,
    RadialBasis,
    Region,
    Saturation,
    birth_death,
    fit,
    gibbs_design,
    pseudo_nll,
    quadrature,
    saturation_report,
)

SECTION = "GSM8516368"
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
FRACTIONS = {"fit": 0.5, "val": 0.2, "test": 0.3}
R0_CELL = 8.4
SATURATION = Saturation(3.0, "soft")
LR, EPOCHS = 0.01, 500
BASELINE = {"fit": 10.179421, "val": 11.093936, "test": 10.686217}  # pnll_baseline.py
N_SWEEPS, BURN_IN, SEEDS = 300, 150, (0, 1, 2)
MAX_CHAIN_S = 30 * 60
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3
OBSERVED = "#333333"
MM2 = 1e6


def pnll_all(model, designs) -> dict[str, float]:
    with torch.no_grad():
        return {name: pseudo_nll(model, d).item() for name, d in designs.items()}


def by_region(intensity: GroundMarkIntensity) -> torch.Tensor:
    """(R, T) log lambda per region, for terms that read only the region."""
    regions = torch.arange(len(intensity.regions))
    return intensity.log_lambda_inputs({"region": regions})


def show(label: str, values: dict[str, float]) -> None:
    print(f"  {label}: " + ", ".join(f"{k} {v:.6f}" for k, v in values.items()))


# -- data ---------------------------------------------------------------------- #
df = pd.read_parquet(DATA / f"{SECTION}_points_ref.parquet")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # duplicate coordinates are expected
    full = PointPattern.from_dataframe(
        df, x="x_um", y="y_um", mark="mark", block="block", name=SECTION
    )
hard_core = HardCore({"cell": R0_CELL})
hard_core.check(full)
parts = {s: full.subset((df.part_ref == s).to_numpy()) for s in FRACTIONS}
with np.load(DATA / f"{SECTION}_domain.npz") as z:
    domain = Domain.from_labels(
        z["labels"],
        px_um=float(z["px_um"]),
        origin=tuple(z["origin"]),
        names={int(k): v for k, v in json.loads(str(z["names"])).items()},
        name=SECTION,
    )
fit_pp = parts["fit"]
quad = quadrature(domain, fit_pp, SUPPORT, spacing_um=20.0)
basis = RadialBasis.quadratic(120.0, 8)


def fresh_intensity() -> GroundMarkIntensity:
    return GroundMarkIntensity.from_pattern(fit_pp, domain, SUPPORT, quad=quad, terms=[Region()])


intensity0 = fresh_intensity()
print(intensity0)
region_quad = intensity0.region_index(quad.xy)
area_r = np.bincount(region_quad, minlength=len(intensity0.regions)) * quad.weight
print("regions (label order): area in the domain / in the quadrature")
for i, name in enumerate(intensity0.regions):
    print(f"  {i} {name}: {domain.area(name) / MM2:.3f} mm² / {area_r[i] / MM2:.3f} mm²")

t = time.perf_counter()
designs = {}
for hc_label, hc in (("plain", None), ("hc", hard_core)):
    designs[hc_label] = {
        name: gibbs_design(
            points,
            fit_pp,
            quad,
            basis,
            intensity0,
            offset=float(np.log(FRACTIONS[name] / FRACTIONS["fit"])),
            domain=domain,
            support=SUPPORT,
            hard_core=hc,
        )
        for name, points in parts.items()
    }
print(f"designs: {time.perf_counter() - t:.1f} s")
plain, with_hc = designs["plain"], designs["hc"]
rows: dict[str, dict[str, float]] = {}

# -- 1. start ------------------------------------------------------------------- #
print(
    "\n1. start: GibbsModel(LinearInteraction, fresh GroundMarkIntensity), theta = 0, no hard core"
)
start = pnll_all(GibbsModel(LinearInteraction(fit_pp.vocab, basis), fresh_intensity()), plain)
show("PNLL", start)
show("pnll_baseline.py", BASELINE)
diff = max(abs(start[k] - BASELINE[k]) for k in BASELINE)
print(f"  max |difference| = {diff:.2e}" + ("  OK" if diff < 5e-6 else "  MISMATCH"))
rows["homogeneous Poisson"] = start

# -- 2. Poisson region fit -------------------------------------------------------- #
print(
    f"\n2. Poisson region fit: theta frozen at 0, no hard core; "
    f"Adam lr {LR}, {EPOCHS} epochs, then LBFGS"
)
intensity_p = fresh_intensity()
model_p = GibbsModel(LinearInteraction(fit_pp.vocab, basis).requires_grad_(False), intensity_p)
t = time.perf_counter()
fit(model_p, lambda: pseudo_nll(model_p, plain["fit"]) + model_p.penalty(), lr=LR, epochs=EPOCHS)
after_adam = pnll_all(model_p, plain)
opt = torch.optim.LBFGS(
    intensity_p.parameters(),
    max_iter=2000,
    history_size=50,
    tolerance_grad=1e-12,
    tolerance_change=1e-15,
    line_search_fn="strong_wolfe",
)


def closure():
    opt.zero_grad()
    loss = pseudo_nll(model_p, plain["fit"]) + model_p.penalty()
    loss.backward()
    return loss


opt.step(closure)
print(f"  fit {time.perf_counter() - t:.1f} s")
show("PNLL after Adam", after_adam)
rows["Poisson region"] = pnll_all(model_p, plain)
show("PNLL after LBFGS", rows["Poisson region"])

n_cr = np.zeros((len(intensity_p.regions), len(fit_pp.vocab)))
np.add.at(n_cr, (intensity_p.region_index(fit_pp.xy), fit_pp.mark), 1)
with torch.no_grad():
    lam = torch.exp(by_region(intensity_p)).numpy()
lam_hom = torch.exp(intensity0.log_pi).numpy()
allowed = intensity_p.allowed
lines = []
for r, region in enumerate(intensity_p.regions):
    for c, (block, mark) in enumerate(fit_pp.vocab):
        if allowed[r, c]:
            lines.append(
                {
                    "region": region,
                    "block": block,
                    "mark": mark,
                    "n": int(n_cr[r, c]),
                    "fitted /mm²": lam[r, c] * MM2,
                    "n / area /mm²": n_cr[r, c] / area_r[r] * MM2,
                    "homogeneous /mm²": lam_hom[c] * MM2,
                }
            )
lam_table = pd.DataFrame(lines)
pos = lam_table.n > 0
rel = (lam_table["fitted /mm²"] / lam_table["n / area /mm²"] - 1)[pos].abs()
with pd.option_context("display.width", 200, "display.max_rows", 500):
    print(lam_table.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
print(f"  max relative error against n / area where n > 0: {rel.max():.2e} ({pos.sum()} entries)")
for r, region in enumerate(intensity_p.regions):
    total = lam[r][allowed[r]].sum() * MM2
    print(
        f"  ground intensity in {region}: {total:,.1f} /mm² "
        f"(observed {n_cr[r].sum() / area_r[r] * MM2:,.1f})"
    )

# -- homogeneous + saturation (fit_saturation.py) --------------------------------- #
hom_model = LinearInteraction(fit_pp.vocab, basis, saturation=SATURATION)
hom_model.load_state_dict(torch.load(OUT / "model_saturation.pt"))
hom_model.eval()
rows["homogeneous + saturation"] = pnll_all(hom_model, with_hc)
print("\nhomogeneous + saturation (out/model_saturation.pt from fit_saturation.py)")
show("PNLL", rows["homogeneous + saturation"])

# -- 3. joint fit ------------------------------------------------------------------ #
fitted = {}
fmt = {"n": "{:,.0f}".format}
for label, intensity, train in (
    ("joint", fresh_intensity(), True),
    ("two-stage", copy.deepcopy(intensity_p), False),
):
    print(
        f"\n{'3' if label == 'joint' else '4'}. {label} fit: hard core, {SATURATION}, "
        f"lr {LR}, {EPOCHS} epochs"
    )
    torch.manual_seed(0)
    model = GibbsModel(
        LinearInteraction(fit_pp.vocab, basis, saturation=SATURATION),
        intensity,
        train_intensity=train,
    )
    t = time.perf_counter()
    trace = fit(
        model,
        lambda m=model: pseudo_nll(m, with_hc["fit"]) + m.penalty(),
        lambda m=model: pseudo_nll(m, with_hc["val"]),
        lr=LR,
        epochs=EPOCHS,
        log_every=100,
    )
    best = int(trace.epoch[trace.best].item())
    print(f"  fit {time.perf_counter() - t:.1f} s, best epoch {best}")
    rows[label] = pnll_all(model, with_hc)
    show("PNLL", rows[label])
    print(f"  saturation_report, fit design ({SATURATION})")
    report = saturation_report(model, with_hc["fit"])
    print(report.to_string(formatters=fmt, float_format=lambda v: f"{v:.4f}"))
    with torch.no_grad():
        lam = torch.exp(by_region(model.intensity)).numpy()
    for r, region in enumerate(model.intensity.regions):
        print(f"  ground intensity in {region}: {lam[r][allowed[r]].sum() * MM2:,.1f} /mm²")
    fitted[label] = model

# -- 5. table ------------------------------------------------------------------------ #
table = pd.DataFrame(rows)
table.index.name = "part"
print("\n5. PNLL (Poisson rows without hard core, the others with the cell hard core)")
with pd.option_context("display.width", 200):
    print(table.to_string(float_format=lambda v: f"{v:.5f}"))

# -- 6. profiles ----------------------------------------------------------------------- #
OUT.mkdir(exist_ok=True)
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
counts = fit_pp.counts()
cells = counts.loc["cell"].sort_values(ascending=False).index.tolist()
microbes = counts.loc["microbe"].sort_values(ascending=False).index.tolist()
index = {t: i for i, t in enumerate(fit_pp.vocab)}
groups = {
    "same cell type": [(("cell", c), ("cell", c)) for c in cells[:3]],
    "cell – cell": [
        (("cell", cells[0]), ("cell", cells[1])),
        (("cell", cells[0]), ("cell", cells[2])),
    ],
    "cell – microbe": [
        (("cell", cells[0]), ("microbe", microbes[0])),
        (("cell", cells[0]), ("microbe", microbes[1])),
    ],
}
r = np.linspace(0.0, 120.0, 241)
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True, sharey=True)
for row, (label, model) in enumerate(
    (("homogeneous intensity", hom_model), ("joint region fit", fitted["joint"].interaction))
):
    phi = model.profile(r)
    for col, (title, pairs) in enumerate(groups.items()):
        ax = axes[row, col]
        ax.axhline(0.0, color="#555555", lw=1, ls="--")
        if title != "cell – microbe":
            ax.axvline(R0_CELL, color="#555555", lw=1, ls=":")
        for color, (a, b) in zip(SERIES, pairs):
            name = a[1] if a == b else f"{a[1]} – {b[1]}"
            ax.plot(r, phi[:, index[a], index[b]], color=color, lw=2, label=name)
        ax.set_title(f"{title}, {label}", loc="left", fontsize=10)
        if row == 1:
            ax.set_xlabel("distance r (µm)")
            ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[row, 0].set_ylabel("pair potential φ(r)")
fig.suptitle(
    f"{SECTION}: pair potentials with a cell hard core and {SATURATION}, "
    "homogeneous vs jointly fitted region intensity",
    x=0.01,
    ha="left",
)
fig.tight_layout()
fig.savefig(OUT / "fit_region_profiles.png", dpi=150)
plt.close(fig)

# -- 7. save --------------------------------------------------------------------------- #
torch.save(fitted["joint"].state_dict(), OUT / "model_region.pt")
print(f"\nsaved {OUT / 'model_region.pt'} and {OUT / 'fit_region_profiles.png'}")

# -- 8. joint simulation ------------------------------------------------------------- #
joint = fitted["joint"]
blocks = list(fit_pp.blocks)
regions = joint.intensity.regions


def per_region(points: PointPattern) -> dict[str, int]:
    r = joint.intensity.region_index(points.xy)
    out = {}
    for b in blocks:
        in_b = points.point_block == points.blocks.index(b)
        for i, region in enumerate(regions):
            out[f"{b}s in {region}"] = int((in_b & (r == i)).sum())
    return out


observed = per_region(fit_pp)
print(f"\n8. joint chains: {N_SWEEPS} sweeps, burn-in {BURN_IN}, seeds {list(SEEDS)}")
print("  observed fit part: " + ", ".join(f"{k} {v:,}" for k, v in observed.items()))
results = {}
for seed in SEEDS:
    t = time.perf_counter()
    draw, trace = birth_death(
        joint,
        quad,
        fit_pp,
        hard_core=hard_core,
        n_sweeps=N_SWEEPS,
        burn_in=BURN_IN,
        stop_if_n_exceeds=20 * fit_pp.n,
        rng=np.random.default_rng(seed),
    )
    seconds = time.perf_counter() - t
    post = trace[trace.sweep >= BURN_IN]
    sim = per_region(draw)
    print(
        f"  seed {seed}: {seconds / 60:.1f} min, Z {trace.attrs['Z']:,.0f}, "
        + ", ".join(
            f"{b} final {int(trace[f'n_{b}'].iloc[-1]):,} / mean {post[f'n_{b}'].mean():,.0f}"
            for b in blocks
        )
        + f", violations {int(trace.n_violations.max())}, diverged {bool(trace.diverged.iloc[0])}",
        flush=True,
    )
    print("    simulated: " + ", ".join(f"{k} {v:,} (obs {observed[k]:,})" for k, v in sim.items()))
    results[seed] = {"draw": draw, "trace": trace, "seconds": seconds}
    if seed == SEEDS[0] and seconds > MAX_CHAIN_S:
        print(f"one chain took longer than {MAX_CHAIN_S / 60:.0f} min; stopping here")
        sys.exit(0)


def nn_dist(points: PointPattern, block: str) -> np.ndarray:
    xy = points.xy[points.point_block == points.blocks.index(block)]
    if len(xy) < 2:
        return np.full(len(xy), np.inf)
    d, _ = cKDTree(xy).query(xy, k=2)
    return d[:, 1]


r_grid = np.linspace(0.0, 60.0, 241)


def g_curve(d: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.sort(d), r_grid, side="right") / max(len(d), 1)


g_obs = {b: nn_dist(fit_pp, b) for b in blocks}
g_draw = {seed: {b: nn_dist(res["draw"], b) for b in blocks} for seed, res in results.items()}
print("\nG(20 µm), nearest neighbour within the block")
print("  observed fit part: " + ", ".join(f"{b} {np.mean(d <= 20):.3f}" for b, d in g_obs.items()))
for seed, g in g_draw.items():
    print(f"  seed {seed}: " + ", ".join(f"{b} {np.mean(d <= 20):.3f}" for b, d in g.items()))

# trace
total_obs = {b: int((fit_pp.point_block == i).sum()) for i, b in enumerate(blocks)}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, block in zip(axes, blocks):
    for color, (seed, res) in zip(SERIES, results.items()):
        tr = res["trace"]
        ax.plot(tr.sweep, tr[f"n_{block}"], color=color, lw=1.5, label=f"seed {seed}")
    ax.axhline(total_obs[block], color=OBSERVED, lw=1, ls="--", label="observed fit part")
    ax.axvline(BURN_IN, color="#888888", lw=1, ls=":")
    ax.set_title(f"{block}s per sweep", loc="left")
    ax.set_xlabel("sweep")
    ax.set_ylabel("number of points")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle(
    f"{SECTION}: joint birth-death chains, region intensity, {SATURATION}, "
    f"cell hard core {R0_CELL:g} µm (dotted: end of burn-in)",
    x=0.01,
    ha="left",
)
fig.tight_layout()
fig.savefig(OUT / "simulate_region_trace.png", dpi=150)
plt.close(fig)

# map
draw0 = results[SEEDS[0]]["draw"]
fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharex=True, sharey=True)
for ax, (title, pts) in zip(
    axes, [("observed fit part", fit_pp), (f"joint draw (seed {SEEDS[0]})", draw0)]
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
fig.suptitle(
    f"{SECTION}: observed fit part and one joint draw, region intensity", x=0.01, ha="left"
)
fig.tight_layout()
fig.savefig(OUT / "simulate_region_map.png", dpi=150)
plt.close(fig)

# G
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, block in zip(axes, blocks):
    for color, (seed, g) in zip(SERIES, g_draw.items()):
        ax.plot(r_grid, g_curve(g[block]), color=color, lw=1.5, label=f"seed {seed}")
    ax.plot(r_grid, g_curve(g_obs[block]), color=OBSERVED, lw=2, ls="--", label="observed fit part")
    if block == "cell":
        ax.axvline(R0_CELL, color="#888888", lw=1, ls=":")
    ax.set_title(f"{block}s: nearest-neighbour distance within the block", loc="left")
    ax.set_xlabel("distance r (µm)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
axes[0].set_ylabel("G(r)")
fig.suptitle(f"{SECTION}: nearest-neighbour distance CDF G(r), joint chains", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT / "simulate_region_G.png", dpi=150)
plt.close(fig)
print(f"\nfigures in {OUT}")
