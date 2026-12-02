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
``out/covariates_ref_nb68.npz`` from ``covariates.py``: this script reproduces
st-analysis nb68 and keeps its 11 channels, the two log densities of the fit
points included. They give the trend a self-signal (``studies/identifiability``)
and are no longer a default anywhere else; ``--drop-density`` below is the fit
without them:

    uv run python examples/ntekas/fit_latent.py

Diagnostic variant: with ``--drop-density`` the latent fit runs twice, with
all 11 channels (Latent-11, the default run) and without the two log density
channels ``mic:logdens`` and ``cell:logdens`` (Latent-9, the other 9 channels
re-standardised over the nodes), with the same seed, schedule and model
otherwise. It writes ``out/fit_latent_density_check.png`` and
``out/model_latent_nodens.pt`` and none of the default outputs:

    uv run python examples/ntekas/fit_latent.py --drop-density

Full reference configuration: with ``--rec`` the default latent fit (Latent)
runs next to Latent-rec, the nb68 / ``recommended-sat`` intensity of the
reference: the same model plus 16 private latent columns for the microbe
block (private encoder trunk (32,)), a class-balanced mark cross-entropy of
weight 20 and the mass calibration per block of weight 1, with the same
schedule. The table adds the minimum of the val PNLL over all recorded
epochs, the mark cross-entropy and accuracy per block on the test part
(the posterior of the full model, interaction included, renormalised over
the types of the point's block, as the reference's ``mark_scores``) and the
nb68 reference values (seed 0). It writes ``out/fit_latent_rec_trace.png``
and ``out/model_latent_rec.pt`` and none of the default outputs:

    uv run python examples/ntekas/fit_latent.py --rec

The reference's interaction: with ``--interaction embedding`` the Region fit
and Latent-rec run twice, with the free coefficient table
(`LinearInteraction`, the default everywhere else) and with mark embeddings
and a pair network (`EmbeddingInteraction`, embed_dim 8, hidden_pair (32,),
seed 2, as nb68). The table compares the four fits with the nb68 reference
(seed 0) and adds the number of interaction parameters. It writes
``out/fit_latent_interaction_check.png`` (val PNLL over epochs of both
Latent-rec fits and of the nb68 trace), ``out/fit_latent_interaction_phi.png``
(phi of four type pairs, both fits and nb68 seed 0), ``out/model_region_emb.pt``
and ``out/model_latent_rec_emb.pt`` and none of the other outputs:

    uv run python examples/ntekas/fit_latent.py --interaction embedding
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
    EmbeddingInteraction,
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

# Latent-rec: the remaining parts of the nb68 (recommended-sat) intensity
REC_LATENT = {
    "private_dims": {"microbe": 16},  # the reference's genus_private_dim = 16
    "private_hidden": (32,),
    "mark_ce_weight": 20.0,
    "class_balanced": True,
}
REC_CALIB = 1.0
ST_ANALYSIS = HERE.parents[2] / "st-analysis" / "results"
NB68_TRACE = ST_ANALYSIS / "sivae_recommended_sat3.0" / SECTION / "trace_recommended-sat.csv"
NB68_PHI = ST_ANALYSIS / "nb68" / "interaction_phi.parquet"
# reference Interaction at embed_dim 8, hidden_pair (32,), K 8, T 34:
# 34 * 8 + (16 * 32 + 32) + (32 * 8 + 8) (neural_gibbs.FreeFormInteraction docstring)
NB68_INTERACTION_PARAMS = 1080
# nb68 reference fit, seed 0 (st-analysis): PNLL and test mark scores
NB68 = {
    "fit": 9.109,
    "val": 10.511,
    "test": 10.144,
    "CE cell": 2.354,
    "acc cell": 0.362,
    "CE microbe": 1.795,
    "acc microbe": 0.439,
}

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
mode = parser.add_mutually_exclusive_group()
mode.add_argument(
    "--drop-density",
    action="store_true",
    help="also fit the latent model without the log density channels (diagnostic)",
)
mode.add_argument(
    "--rec",
    action="store_true",
    help="also fit the full nb68 configuration (private columns, mark CE, calibration)",
)
parser.add_argument(
    "--interaction",
    choices=("linear", "embedding"),
    default="linear",
    help="embedding: compare LinearInteraction and EmbeddingInteraction (Region, Latent-rec)",
)
args = parser.parse_args()
EMB = args.interaction == "embedding"
if EMB and (args.rec or args.drop_density):
    parser.error("--interaction embedding runs its own comparison; drop --rec / --drop-density")


def make_interaction(kind: str):
    if kind == "embedding":  # seed 2: the reference's seed + 2 with seed 0
        return EmbeddingInteraction(fit_pp.vocab, basis, saturation=SATURATION, seed=2)
    return LinearInteraction(fit_pp.vocab, basis, saturation=SATURATION)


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

with np.load(OUT / "covariates_ref_nb68.npz") as z:  # the nb68 channels (reproduction)
    if not np.array_equal(z["xy"], quad.xy):
        raise SystemExit("covariates_ref_nb68.npz is not on this quadrature; rerun covariates.py")
    cov = Covariates(z["values"], tuple(str(n) for n in z["names"]), quad)
print(f"covariates: {len(quad.xy):,} nodes x {cov.n_channels} channels {list(cov.names)}")
variants = {"Latent": (cov, {}, 0.0, "linear")}
if args.rec:
    variants["Latent-rec"] = (cov, REC_LATENT, REC_CALIB, "linear")
if EMB:
    variants = {
        f"Latent-rec ({kind})": (cov, REC_LATENT, REC_CALIB, kind)
        for kind in ("linear", "embedding")
    }
if args.drop_density:
    keep = [j for j, n in enumerate(cov.names) if n not in DENSITY_CHANNELS]
    assert len(keep) == cov.n_channels - len(DENSITY_CHANNELS), cov.names
    nodens = Covariates(cov.values[:, keep], tuple(cov.names[j] for j in keep), quad).standardise()
    variants = {"Latent-11": (cov, {}, 0.0, "linear"), "Latent-9": (nodens, {}, 0.0, "linear")}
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


rows, traces, models, designs = {}, {}, {}, {}


# -- Region (as fit_region_intensity.py, step 3) ----------------------------------- #
def fit_region(label: str, kind: str):
    print(f"\n{label}: joint fit, hard core, {SATURATION}, lr {LR}, {EPOCHS} epochs")
    torch.manual_seed(0)
    region = GibbsModel(
        make_interaction(kind),
        GroundMarkIntensity.from_pattern(fit_pp, domain, SUPPORT, quad=quad, terms=[Region()]),
    )
    print(f"  {region.interaction}")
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
    rows[label] = {
        **pnll_all(region, d_region),
        "best epoch": int(trace.epoch[trace.best].item()),
        "run time (s)": seconds,
        "s / epoch": seconds / EPOCHS,
    }
    print(f"  fit {seconds:.1f} s, best epoch {rows[label]['best epoch']}")
    saved = OUT / "model_region.pt"
    if kind == "linear" and saved.exists():
        ref = GibbsModel(
            LinearInteraction(fit_pp.vocab, basis, saturation=SATURATION),
            GroundMarkIntensity.from_pattern(fit_pp, domain, SUPPORT, quad=quad, terms=[Region()]),
        )
        ref.load_state_dict(torch.load(saved))
        diff = max(abs(pnll_all(ref, d_region)[k] - rows[label][k]) for k in FRACTIONS)
        print(f"  max |PNLL - out/model_region.pt| = {diff:.2e}")
    traces[label], models[label], designs[label] = trace, region, d_region
    return region, d_region


region_kinds = (
    {"Region (linear)": "linear", "Region (embedding)": "embedding"}
    if EMB
    else {"Region": "linear"}
)
for label, kind in region_kinds.items():
    region, d_region = fit_region(label, kind)
d_region = designs[next(iter(region_kinds))]


# -- Latent -------------------------------------------------------------------------- #
def fit_latent(label: str, cov: Covariates, latent_kw: dict, calib_weight: float, kind: str):
    print(
        f"\n{label}: joint fit, hard core, {SATURATION}, lr {LR}, {EPOCHS} epochs, "
        f"PNLL weight {RAMP}, early stopping from epoch {RAMP.ready}"
    )
    torch.manual_seed(0)
    # SIREN w0 = 5 in the mark net, as in the nb68 (recommended-sat) reference fits
    latent = Latent(cov, mark_siren_w0=5.0, seed=0, **latent_kw)
    model = GibbsModel(
        make_interaction(kind),
        GroundMarkIntensity.from_pattern(
            fit_pp, domain, SUPPORT, quad=quad, terms=[latent], calib_weight=calib_weight
        ),
    )
    print(f"  {model.interaction}")
    print(f"  {model.intensity}")
    print(f"  {latent.extra_repr()}")
    if calib_weight:
        print(f"  mass calibration per block, weight {calib_weight:g}")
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
    traces[label], models[label], designs[label] = trace, model, d_latent
    return model, latent, trace, best


for label, (c, kw, calib, kind) in variants.items():
    model, latent, trace, best = fit_latent(label, c, kw, calib, kind)


@torch.no_grad()
def mark_scores(model, d) -> dict[str, float]:
    """Mark cross-entropy and top-1 accuracy per block on a scored part.

    The posterior of the full model, ``lambda_c(x) * exp(S(x, c))`` at the
    posterior mean, hard core included, renormalised over the types of the
    point's block (all allowed where that block's points lie), as the
    reference's ``mark_scores`` ("cell types | cell", "genera | microbe").
    """
    model.eval()
    inter = model.interaction
    dtype = next(inter.parameters()).dtype
    s = torch.zeros(d.n_points, d.n_types, dtype=torch.float64)
    if d.nb_pts_active.numel():
        s[d.nb_pts_active] = inter(d.nb_pts_values.to(dtype)).double()
    if d.has_hard_core:
        s = s - d.hc_penalty * d.hc_pts[:, d.type_block].double()
    log_lam = model.intensity.log_lambda_inputs(dict(d.inputs_pts)) + s
    mark = d.mark
    block_of = torch.tensor(type_block)
    out = {}
    for b, block in enumerate(fit_pp.blocks):
        keep = block_of[mark] == b
        q = torch.where(block_of == b, log_lam[keep], -torch.inf)  # the block's types
        log_p = q - torch.logsumexp(q, dim=1, keepdim=True)
        y = mark[keep]
        out[f"CE {block}"] = float(-log_p.gather(1, y[:, None]).mean())
        out[f"acc {block}"] = float((q.argmax(1) == y).double().mean())
    return out


# -- table ----------------------------------------------------------------------------- #
type_block = np.asarray(fit_pp.type_block)
table = pd.DataFrame(rows).T
table.index.name = "intensity"
fmt = {k: "{:.5f}".format for k in FRACTIONS}
fmt.update({"best epoch": "{:.0f}".format, "run time (s)": "{:.1f}".format})
fmt["s / epoch"] = "{:.3f}".format
if (
    args.drop_density or args.rec or EMB
):  # the val PNLL over all recorded epochs, also before select_from
    for label, tr in traces.items():
        j = tr.nll_val.idxmin()
        table.loc[label, "min val epoch"] = tr.epoch[j]
        table.loc[label, "min val"] = tr.nll_val[j]
        table.loc[label, "last val"] = tr.nll_val.iloc[-1]
    fmt.update({"min val epoch": "{:.0f}".format, "min val": "{:.5f}".format})
    fmt["last val"] = "{:.5f}".format
if args.rec or EMB:
    for label, m in models.items():
        if EMB and not label.startswith("Latent"):
            continue  # mark scores of the Latent rows only
        for key, v in mark_scores(m, designs[label]["test"]).items():
            table.loc[label, key] = v
    table.loc["nb68 reference (seed 0)", list(NB68)] = list(NB68.values())
    fmt.update({k: "{:.3f}".format for k in NB68 if k not in FRACTIONS})
if EMB:
    for label, m in models.items():
        table.loc[label, "interaction params"] = m.interaction.n_free
    table.loc["nb68 reference (seed 0)", "interaction params"] = NB68_INTERACTION_PARAMS
    fmt["interaction params"] = "{:,.0f}".format
print(
    "\nPNLL (cell hard core, saturation; latent at the posterior mean; fit/val/test at the "
    "selected epoch)" + ("; mark CE and accuracy on test, per block" if args.rec or EMB else "")
)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(table.to_string(formatters=fmt, na_rep="-"))

OUT.mkdir(exist_ok=True)
if EMB:  # only the embedding fits; the linear ones have their own files
    for label, file in (
        ("Region (embedding)", "model_region_emb.pt"),
        ("Latent-rec (embedding)", "model_latent_rec_emb.pt"),
    ):
        torch.save(models[label].state_dict(), OUT / file)
        print(f"saved {OUT / file}")
keep_model = {"drop": "Latent-9", "rec": "Latent-rec"}
name = "drop" if args.drop_density else "rec" if args.rec else None
saved = OUT / {"drop": "model_latent_nodens.pt", "rec": "model_latent_rec.pt"}.get(
    name, "model_latent.pt"
)
if not EMB:
    torch.save(models[keep_model.get(name, "Latent")].state_dict(), saved)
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


def rec_trace() -> None:
    """Loss terms of Latent-rec over epochs, with the new mark CE and calibration."""
    tr = traces["Latent-rec"]
    b = int(tr.epoch[tr.best].item())
    panels = [
        ("pnll", "PNLL per point (fit, sampled z)"),
        ("nll_val", "PNLL per point (val, posterior mean)"),
        ("mark_ce", "mark cross-entropy (fit, class-balanced)"),
        ("calib", "mass calibration"),
        ("recon", "reconstruction"),
        ("kl", "KL divergence"),
        ("smooth_z", "Dirichlet energy of mu"),
        ("smooth_lambda", "Dirichlet energy of log lambda"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharex=True)
    for ax, (col, title) in zip(axes.flat, panels):
        ax.plot(tr.epoch, tr[col], color=SERIES[0], lw=1.5, label="Latent-rec")
        if col == "nll_val":
            other = traces["Latent"]
            ax.plot(other.epoch, other[col], color=SERIES[2], lw=1.2, label="Latent")
            ax.axhline(rows["Region"]["val"], color="#333333", lw=1, label="Region (selected)")
            ax.legend(frameon=False, fontsize=8)
        for e, ls in ((RAMP.warmup, ":"), (RAMP.ready, "--")):
            ax.axvline(e, color="#888888", lw=1, ls=ls)
        ax.axvline(b, color=SERIES[1], lw=1.2)
        ax.set_title(title, loc="left", fontsize=10)
        if col in ("pnll", "nll_val"):  # the start sits far above the fitted values
            vals = tr[col][tr.epoch >= RAMP.warmup]
            if col == "nll_val":
                vals = np.concatenate([vals, other[col][other.epoch >= RAMP.warmup]])
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        if col == "calib":
            ax.set_yscale("log")
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    fig.suptitle(
        f"{SECTION}: Latent-rec (nb68 configuration), loss terms over epochs (unweighted). "
        f"Dotted: end of warm-up, dashed: end of ramp, orange: selected epoch {b}",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fit_latent_rec_trace.png", dpi=150)
    plt.close(fig)


def nb68_phi() -> pd.DataFrame:
    """phi of the nb68 seed-0 fit as (r_um, mark_a, mark_b) -> phi, both orders of a pair."""
    phi = pd.read_parquet(NB68_PHI)
    phi = phi[phi.label == "seed0"]
    swapped = phi.rename(columns={"mark_a": "mark_b", "mark_b": "mark_a"})
    return pd.concat([phi, swapped]).drop_duplicates(["r_um", "mark_a", "mark_b"])


def interaction_check() -> None:
    """val PNLL of both Latent-rec fits with the nb68 trace; phi of four type pairs."""
    ref_trace = pd.read_csv(NB68_TRACE)
    fig, ax = plt.subplots(figsize=(8, 5))
    for color, kind in zip(SERIES, ("linear", "embedding")):
        tr = traces[f"Latent-rec ({kind})"]
        b = int(tr.epoch[tr.best].item())
        ax.plot(tr.epoch, tr.nll_val, color=color, lw=1.5, label=f"smalti, {kind} interaction")
        ax.plot(b, tr.nll_val[tr.best].item(), "o", color=color, ms=5)
    ax.plot(ref_trace.epoch, ref_trace.nll_val, color="#333333", lw=1.5, label="nb68 (seed 0)")
    for e, ls in ((RAMP.warmup, ":"), (RAMP.ready, "--")):
        ax.axvline(e, color="#888888", lw=1, ls=ls)
    vals = np.concatenate(
        [traces[k].nll_val[traces[k].epoch >= RAMP.warmup] for k in traces if "Latent" in k]
        + [ref_trace.nll_val[ref_trace.epoch >= RAMP.warmup]]
    )
    lo, hi = np.nanmin(vals), np.nanmax(vals)  # the warm-up sits far above
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.set_xlabel("epoch")
    ax.set_ylabel("PNLL per point (val, posterior mean)")
    ax.set_title(
        f"{SECTION}: Latent-rec, validation PNLL over epochs\n"
        "dotted: end of warm-up, dashed: end of ramp, dots: selected epochs",
        loc="left",
        fontsize=10,
    )
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fit_latent_interaction_check.png", dpi=150)
    plt.close(fig)

    # the four pairs: per block pair the largest |int_10^60 phi| of nb68, and
    # Duncaniella x Duncaniella (the pair-specific exception named in nb68)
    ref = nb68_phi()
    in_window = ref[(ref.r_um >= 10) & (ref.r_um <= 60)]
    mass = in_window.groupby(["mark_a", "mark_b"]).phi.apply(lambda v: abs(v.sum()))
    mass = mass.reset_index()
    kind_of = {"cell": "cell", "mic": "microbe"}
    mass["blocks"] = [
        tuple(sorted((kind_of[a.split(":")[0]], kind_of[b.split(":")[0]])))
        for a, b in zip(mass.mark_a, mass.mark_b)
    ]
    pairs = []
    for blocks in (("cell", "cell"), ("cell", "microbe"), ("microbe", "microbe")):
        top = mass[mass.blocks == blocks].sort_values("phi", ascending=False).iloc[0]
        pairs.append((top.mark_a, top.mark_b))
    pairs.append(("mic:Duncaniella", "mic:Duncaniella"))
    vocab = list(fit_pp.vocab)

    def index(name: str) -> int:
        prefix, mark = name.split(":", 1)
        return vocab.index((kind_of[prefix], mark))

    r = np.linspace(0.0, basis.r_max, 481)
    prof = {
        kind: models[f"Latent-rec ({kind})"].interaction.profile(r)
        for kind in ("linear", "embedding")
    }
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6), sharex=True)
    for ax, (a, b) in zip(axes, pairs):
        c, t = index(a), index(b)
        for color, kind in zip(SERIES, ("linear", "embedding")):
            ax.plot(r, prof[kind][:, c, t], color=color, lw=1.5, label=f"smalti, {kind}")
        sel = ref[(ref.mark_a == a) & (ref.mark_b == b)].sort_values("r_um")
        ax.plot(sel.r_um, sel.phi, color="#333333", lw=1.5, ls="--", label="nb68 (seed 0)")
        ax.axhline(0.0, color="#bbbbbb", lw=0.8)
        if vocab[c][0] == vocab[t][0] == "cell":
            ax.axvspan(0.0, R0_CELL, color="#eeeeee", lw=0, label="cell hard core")
        ax.set_title(f"{a} x {b}", loc="left", fontsize=9)
        ax.set_xlabel("distance r (µm)")
        hi = np.abs(sel.phi[sel.r_um >= 10]).max() if len(sel) else 1.0
        span = max(hi, np.abs(prof["linear"][r >= 10, c, t]).max(), 0.1)
        ax.set_ylim(-1.3 * span, 1.3 * span)  # the curves at r < 10 µm can be far larger
    axes[0].set_ylabel("pair potential phi (unsaturated)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        f"{SECTION}: Latent-rec pair potentials, linear vs embedding interaction vs nb68 "
        "(y range set by r >= 10 µm)",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fit_latent_interaction_phi.png", dpi=150)
    plt.close(fig)
    print("phi pairs: " + "; ".join(f"{a} x {b}" for a, b in pairs))


if EMB:
    interaction_check()
elif args.drop_density:
    density_check()
elif args.rec:
    rec_trace()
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
