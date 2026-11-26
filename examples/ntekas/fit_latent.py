"""Latent-field intensity fitted jointly with the interaction.

Same data, split, support, quadrature (20 µm), hard core (8.4 µm for cells),
``Saturation(3, "soft")`` and `LinearInteraction` as
``fit_region_intensity.py``. The first-order intensity is a
`GroundMarkIntensity` with one `Latent` term: an encoder maps the 11
standardised covariate channels of ``covariates.py`` to a latent field ``z``
at the nodes, and a ground net and a mark net on ``z`` give ``g`` and ``m``
(the core of the reference SI-VAE, ``recommended-sat``: latent_dim 16,
hidden (64, 64), S = 16, mark net SIREN w0 = 5; loss weights recon 1, kl 0.1,
smooth_z 1, smooth_lambda 10; Adam lr 0.01, 500 epochs, PNLL weight 0 for 150
epochs, then ramped in over 150; early stopping on the validation PNLL at the
posterior mean from epoch 300 on).

For comparison the joint Region fit of ``fit_region_intensity.py`` is refitted
here with the same settings (to time it and read its best epoch). Writes
``out/fit_latent_trace.png``, ``out/fit_latent_intensity.png``,
``out/fit_latent_z.png`` and ``out/model_latent.pt``. Needs
``out/covariates_ref_smalti.npz`` from ``covariates.py``:

    uv run python examples/ntekas/fit_latent.py

Diagnostic variant: with ``--drop-density`` the latent fit runs twice, with
all 11 channels (Latent-11, the default run) and without the two log density
channels ``mic:logdens`` and ``cell:logdens`` (Latent-9, the other 9 channels
re-standardised over the nodes), with the same seed, schedule and model
otherwise. It writes ``out/fit_latent_density_check.png`` and
``out/model_latent_nodens.pt`` and none of the default outputs:

    uv run python examples/ntekas/fit_latent.py --drop-density
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from smalti import Domain, PointPattern
from smalti.model import (
    GibbsModel,
    GroundMarkIntensity,
    HardCore,
    Latent,
    LinearInteraction,
    RadialBasis,
    Ramp,
    Region,
    Saturation,
    fit,
    gibbs_design,
    loss_terms,
    pseudo_nll,
    quadrature,
)
from smalti.pp import Covariates

SECTION = "GSM8516368"
SUPPORT = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
FRACTIONS = {"fit": 0.5, "val": 0.2, "test": 0.3}
R0_CELL = 8.4
SATURATION = Saturation(3.0, "soft")
LR, EPOCHS = 0.01, 500
RAMP = Ramp(warmup=150, ramp=150, weight=1.0)
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "ntekas"
OUT = HERE / "out"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3
MM2 = 1e6
DENSITY_CHANNELS = ("mic:logdens", "cell:logdens")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument(
    "--drop-density",
    action="store_true",
    help="also fit the latent model without the log density channels (diagnostic)",
)
args = parser.parse_args()


def pnll_all(model, designs) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        return {name: pseudo_nll(model, d).item() for name, d in designs.items()}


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

with np.load(OUT / "covariates_ref_smalti.npz") as z:
    if not np.array_equal(z["xy"], quad.xy):
        raise SystemExit("covariates_ref_smalti.npz is not on this quadrature; rerun covariates.py")
    cov = Covariates(z["values"], tuple(str(n) for n in z["names"]), quad)
print(f"covariates: {len(quad.xy):,} nodes x {cov.n_channels} channels {list(cov.names)}")
variants = {"Latent": cov}
if args.drop_density:
    keep = [j for j, n in enumerate(cov.names) if n not in DENSITY_CHANNELS]
    assert len(keep) == cov.n_channels - len(DENSITY_CHANNELS), cov.names
    nodens = Covariates(cov.values[:, keep], tuple(cov.names[j] for j in keep), quad).standardise()
    variants = {"Latent-11": cov, "Latent-9": nodens}
    print(f"without density: {nodens.n_channels} channels {list(nodens.names)}")


def designs_for(intensity) -> dict:
    return {
        name: gibbs_design(
            points,
            fit_pp,
            quad,
            basis,
            intensity,
            offset=float(np.log(FRACTIONS[name] / FRACTIONS["fit"])),
            domain=domain,
            support=SUPPORT,
            hard_core=hard_core,
        )
        for name, points in parts.items()
    }


rows, traces, models = {}, {}, {}

# -- Region (as fit_region_intensity.py, step 3) ----------------------------------- #
print(f"\nRegion: joint fit, hard core, {SATURATION}, lr {LR}, {EPOCHS} epochs")
torch.manual_seed(0)
region = GibbsModel(
    LinearInteraction(fit_pp.vocab, basis, saturation=SATURATION),
    GroundMarkIntensity.from_pattern(fit_pp, domain, SUPPORT, quad=quad, terms=[Region()]),
)
d_region = designs_for(region.intensity)
t = time.perf_counter()
trace = fit(
    region,
    lambda: pseudo_nll(region, d_region["fit"]) + region.penalty(),
    lambda: pseudo_nll(region, d_region["val"]),
    lr=LR,
    epochs=EPOCHS,
)
seconds = time.perf_counter() - t
rows["Region"] = {
    **pnll_all(region, d_region),
    "best epoch": int(trace.epoch[trace.best].item()),
    "run time (s)": seconds,
    "s / epoch": seconds / EPOCHS,
}
saved = OUT / "model_region.pt"
if saved.exists():
    ref = GibbsModel(
        LinearInteraction(fit_pp.vocab, basis, saturation=SATURATION),
        GroundMarkIntensity.from_pattern(fit_pp, domain, SUPPORT, quad=quad, terms=[Region()]),
    )
    ref.load_state_dict(torch.load(saved))
    diff = max(abs(pnll_all(ref, d_region)[k] - rows["Region"][k]) for k in FRACTIONS)
    print(f"  max |PNLL - out/model_region.pt| = {diff:.2e}")


# -- Latent -------------------------------------------------------------------------- #
def fit_latent(label: str, cov: Covariates):
    print(
        f"\n{label}: joint fit, hard core, {SATURATION}, lr {LR}, {EPOCHS} epochs, "
        f"PNLL weight {RAMP}, early stopping from epoch {RAMP.ready}"
    )
    torch.manual_seed(0)
    # SIREN w0 = 5 in the mark net, as in the nb68 (recommended-sat) reference fits
    latent = Latent(cov, mark_siren_w0=5.0, seed=0)
    model = GibbsModel(
        LinearInteraction(fit_pp.vocab, basis, saturation=SATURATION),
        GroundMarkIntensity.from_pattern(fit_pp, domain, SUPPORT, quad=quad, terms=[latent]),
    )
    print(f"  {model.intensity}")
    print(f"  {latent.extra_repr()}")
    t = time.perf_counter()
    d_latent = designs_for(model.intensity)
    print(f"  designs {time.perf_counter() - t:.1f} s")
    fresh_region = GibbsModel(
        LinearInteraction(fit_pp.vocab, basis, saturation=SATURATION),
        GroundMarkIntensity.from_pattern(fit_pp, domain, SUPPORT, quad=quad, terms=[Region()]),
    )
    start, start_region = pnll_all(model, d_latent), pnll_all(fresh_region, d_region)
    diff = max(abs(start[k] - start_region[k]) for k in FRACTIONS)
    print(f"  start (theta = 0, heads 0): max |PNLL - fresh Region model| = {diff:.2e}")
    torch.manual_seed(0)
    t = time.perf_counter()
    trace = fit(
        model,
        lambda: loss_terms(model, d_latent["fit"]),
        lambda: pseudo_nll(model, d_latent["val"]),
        lr=LR,
        epochs=EPOCHS,
        weights=model.loss_weights,
        pp_weight=RAMP,
        select_from=RAMP.ready,
        log_every=50,
    )
    seconds = time.perf_counter() - t
    best = int(trace.epoch[trace.best].item())
    rows[label] = {
        **pnll_all(model, d_latent),
        "best epoch": best,
        "run time (s)": seconds,
        "s / epoch": seconds / EPOCHS,
    }
    print(f"  fit {seconds:.1f} s ({seconds / EPOCHS:.3f} s / epoch), best epoch {best}")
    traces[label], models[label] = trace, model
    return model, latent, trace, best


traces["Region"] = trace
for label, c in variants.items():
    model, latent, trace, best = fit_latent(label, c)

# -- table ----------------------------------------------------------------------------- #
table = pd.DataFrame(rows).T
table.index.name = "intensity"
fmt = {k: "{:.5f}".format for k in FRACTIONS}
fmt.update({"best epoch": "{:.0f}".format, "run time (s)": "{:.1f}".format})
fmt["s / epoch"] = "{:.3f}".format
if args.drop_density:  # the val PNLL over all recorded epochs, also before select_from
    for label, tr in traces.items():
        j = tr.nll_val.idxmin()
        table.loc[label, "min val epoch"] = tr.epoch[j]
        table.loc[label, "min val"] = tr.nll_val[j]
        table.loc[label, "last val"] = tr.nll_val.iloc[-1]
    fmt.update({"min val epoch": "{:.0f}".format, "min val": "{:.5f}".format})
    fmt["last val"] = "{:.5f}".format
print(
    "\nPNLL (cell hard core, saturation; latent at the posterior mean; fit/val/test at the "
    "selected epoch)"
)
with pd.option_context("display.width", 200):
    print(table.to_string(formatters=fmt))

OUT.mkdir(exist_ok=True)
saved = OUT / ("model_latent_nodens.pt" if args.drop_density else "model_latent.pt")
torch.save(models["Latent-9" if args.drop_density else "Latent"].state_dict(), saved)
print(f"\nsaved {saved}")

# -- plots ------------------------------------------------------------------------------- #
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#888888",
        "axes.labelcolor": "#333333",
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "font.size": 10,
    }
)

# maps on the node grid
k = np.rint((quad.xy - quad.xy.min(axis=0)) / quad.spacing_um).astype(np.int64)
shape = (int(k[:, 1].max()) + 1, int(k[:, 0].max()) + 1)
x0, y0 = quad.xy.min(axis=0) - quad.spacing_um / 2
extent = (x0, x0 + shape[1] * quad.spacing_um, y0 + shape[0] * quad.spacing_um, y0)


def image(v: np.ndarray) -> np.ndarray:
    img = np.full(shape, np.nan)
    img[k[:, 1], k[:, 0]] = v
    return img


type_block = np.asarray(fit_pp.type_block)


def log_totals(model) -> dict[str, np.ndarray]:
    """log10 total intensity (per mm²) of each block at the nodes, NaN where 0."""
    lam = np.exp(model.intensity.log_lambda(quad.xy))  # posterior mean, -inf -> 0
    out = {}
    for block in fit_pp.blocks:
        total = lam[:, type_block == fit_pp.blocks.index(block)].sum(axis=1) * MM2
        out[block] = np.where(total > 0, np.log10(np.where(total > 0, total, 1.0)), np.nan)
    return out


def density_check() -> None:
    """Val PNLL of Latent-11 and Latent-9 over epochs, and the Latent-9 maps.

    The maps use the colour scale of ``fit_latent_intensity.png`` (the range
    of Latent-11's log10 totals, imshow's default there).
    """
    fig = plt.figure(figsize=(19, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.15])
    ax = fig.add_subplot(gs[0])
    for color, label in zip(SERIES, ("Latent-11", "Latent-9")):
        tr = traces[label]
        ax.plot(tr.epoch, tr.nll_val, color=color, lw=1.5, label=label)
        b = int(tr.epoch[tr.best].item())
        ax.plot(b, tr.nll_val[tr.best].item(), "o", color=color, ms=5)
    ax.axhline(rows["Region"]["val"], color="#333333", lw=1, label="Region (selected)")
    for e, ls in ((RAMP.warmup, ":"), (RAMP.ready, "--")):
        ax.axvline(e, color="#888888", lw=1, ls=ls)
    vals = np.concatenate([traces[k].nll_val[traces[k].epoch >= RAMP.warmup] for k in traces])
    lo, hi = np.nanmin(vals), np.nanmax(vals)  # the start sits far above the fitted values
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.set_xlabel("epoch")
    ax.set_ylabel("PNLL per point (val)")
    ax.set_title("validation PNLL (posterior mean)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ref = log_totals(models["Latent-11"])
    for i, (block, v) in enumerate(log_totals(models["Latent-9"]).items()):
        ax = fig.add_subplot(gs[i + 1], sharex=None)
        im = ax.imshow(
            image(v),
            extent=extent,
            cmap="viridis",
            vmin=np.nanmin(ref[block]),
            vmax=np.nanmax(ref[block]),
        )
        ax.set_title(f"Latent-9: total {block} intensity", loc="left", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)")
        if i == 0:
            ax.set_ylabel("y (µm)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="log10 intensity (per mm²)")
    fig.suptitle(
        f"{SECTION}: latent fit with (11) and without (9) the log density channels. Dotted: "
        "end of warm-up, dashed: end of ramp, dots: selected epochs; maps at the posterior "
        "mean on the colour scales of fit_latent_intensity.png",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fit_latent_density_check.png", dpi=150)
    plt.close(fig)


if args.drop_density:
    density_check()
else:
    # trace
    panels = [
        ("pnll", "PNLL per point (fit, sampled z)"),
        ("nll_val", "PNLL per point (val, posterior mean)"),
        ("recon", "reconstruction"),
        ("kl", "KL divergence"),
        ("smooth_z", "Dirichlet energy of mu"),
        ("smooth_lambda", "Dirichlet energy of log lambda"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    for ax, (col, title) in zip(axes.flat, panels):
        ax.plot(trace.epoch, trace[col], color=SERIES[0], lw=1.5)
        for e, ls in ((RAMP.warmup, ":"), (RAMP.ready, "--")):
            ax.axvline(e, color="#888888", lw=1, ls=ls)
        ax.axvline(best, color=SERIES[1], lw=1.2)
        ax.set_title(title, loc="left", fontsize=10)
        if col in ("pnll", "nll_val"):  # the start sits far above the fitted values
            lo, hi = np.nanpercentile(trace[col][trace.epoch >= RAMP.warmup], [0, 100])
            ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    fig.suptitle(
        f"{SECTION}: latent fit, loss terms over epochs (unweighted). Dotted: end of warm-up, "
        f"dashed: end of ramp, orange: selected epoch {best}",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fit_latent_trace.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
    for ax, (block, v) in zip(axes, log_totals(model).items()):
        im = ax.imshow(image(v), extent=extent, cmap="viridis")
        ax.set_title(f"total {block} intensity", loc="left")
        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="log10 intensity (per mm²)")
    axes[0].set_ylabel("y (µm)")
    fig.suptitle(
        f"{SECTION}: fitted first-order intensity at the nodes (latent field at its posterior "
        "mean, without the interaction)",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fit_latent_intensity.png", dpi=150)
    plt.close(fig)

    mu = latent.posterior_mean()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharex=True, sharey=True)
    for j, ax in enumerate(axes):
        lo, hi = np.percentile(mu[:, j], [1, 99])
        im = ax.imshow(image(mu[:, j]), extent=extent, cmap="viridis", vmin=lo, vmax=hi)
        ax.set_title(f"z dimension {j + 1}", loc="left")
        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    axes[0].set_ylabel("y (µm)")
    fig.suptitle(
        f"{SECTION}: posterior mean of the latent field, first three dimensions", x=0.01, ha="left"
    )
    fig.tight_layout()
    fig.savefig(OUT / "fit_latent_z.png", dpi=150)
    plt.close(fig)
print(f"figures in {OUT}")
