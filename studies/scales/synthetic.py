"""Part C: a known truth with zonation, expression-like channels and the fits.

The truth is scenario S3 of ``studies/identifiability/truth_zoned.py``
(zonation with ``L`` in 300, 150, 75, 40 µm, four interaction curves, hard core
6 µm), plus S2 (the same curves, no zonation) as the column "none". The
patterns are simulated again here with the current sampler (numba engine,
sweeps of ``ceil(Z)`` steps, 400 sweeps, burn-in 200), 5 realisations per
setting, cached in ``out/c_patterns/``.

Expression-like channels
------------------------
A latent trend needs covariates. Every simulated point ``i`` of type ``c_i``
at ``u_i`` gets 8 channels

    e_i = mu[c_i] + GAMMA * W f(u_i) + eps_i,   eps_i ~ N(0, NOISE^2 I_8),

with ``mu`` (4 x 8, N(0, 1) entries) a mean profile per type, ``f(u)`` the 4
true zonation profiles ``AMP * profile_c(x)`` of ``truth_zoned`` (0 for D;
all 0 in S2), ``W`` (8 x 4, N(0, 1) entries) a fixed projection, ``GAMMA =
0.5`` and ``NOISE = 1.5`` (fixed seed 2024 for ``mu`` and ``W``). Per point
the zonation part has sd ~ 0.5 * 1.3 ~ 0.7 against noise 1.5 and type means
of sd 1: one point says little, the smoothing over ~30 points within the
bandwidth makes the zonation visible. As on Ntekas the channels of the fit
points are smoothed onto the nodes with a Gaussian kernel of sd ``SIGMA = 50
µm`` (``smalti.pp.covariates._kernel_smooth``, as `expression_pcs`) and
standardised. Like real expression they also carry the local type
composition of the fit points (through ``mu``), i.e. some self-signal.

Fits
----
Latent with ``trend_scale_um`` (``ell``) in None, 50, 100, 150, 250 µm x
``R`` in 90 (``R*``), 120 µm; and as references at both ``R``: Region on the
window (``F1``, a homogeneous trend per type) and the oracle (``F7`` of
``studies/identifiability``: the true trend shape fixed, levels fitted).
Embedding interaction, basis ``RadialBasis.quadratic(R, 8)``, hard core 6
µm, ``Smalti`` defaults otherwise (split 0.5/0.2/0.3 drawn with the
realisation as seed, 500 epochs, early stopping on val; latent: the current
``LATENT_DEFAULTS``). Each fit saves phi on a grid, ``log lambda`` at the
nodes and the PNLL (``out/c_fits/``).
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "studies" / "identifiability"))
import truth_zoned as Z

OUT = HERE / "out"
PATTERNS = OUT / "c_patterns"
FITS = OUT / "c_fits"
T = Z.T
SETTINGS = [("S2", None)] + [("S3", L) for L in Z.SCALES]
N_REAL = 5
ELLS = (None, 50.0, 100.0, 150.0, 250.0)
RANGES = (90.0, 120.0)
N_CHANNELS, GAMMA, NOISE, SIGMA = 8, 0.5, 1.5, 50.0
_RNG = np.random.default_rng(2024)
MU = _RNG.normal(size=(len(Z.MARKS), N_CHANNELS))
W = _RNG.normal(size=(N_CHANNELS, len(Z.MARKS)))


def tag(scenario: str, L) -> str:
    return Z.tag(scenario, L)


def configs() -> list[tuple[str, float | None, float]]:
    """``(kind, ell, R)``: kind ``latent``, ``region`` or ``oracle``."""
    out = [("latent", ell, r) for r in RANGES for ell in ELLS]
    out += [(k, None, r) for r in RANGES for k in ("region", "oracle")]
    return out


def config_name(kind: str, ell, r_max: float) -> str:
    e = "none" if ell is None else str(int(ell))
    return f"{kind}_ell{e}_R{int(r_max)}" if kind == "latent" else f"{kind}_R{int(r_max)}"


# --------------------------------------------------------------------------
# patterns and channels


def pattern(scenario: str, L, real: int):
    """The pattern of one realisation (point_id = row) and its expression channels."""
    from smalti import PointPattern
    from smalti.model import birth_death

    path = PATTERNS / f"{tag(scenario, L)}_r{real}.npz"
    if not path.exists():
        PATTERNS.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        pp, trace = birth_death(Z.make_truth(scenario), T.quad, T.empty,
                                intensity=Z.make_intensity(scenario, L), hard_core=T.HARD_CORE,
                                n_sweeps=400, burn_in=200, record_every=10,
                                rng=np.random.default_rng([5, int(scenario[1]), int(L or 0), real]))  # fmt: skip
        assert trace.n_violations.max() == 0
        rng = np.random.default_rng([6, int(scenario[1]), int(L or 0), real])
        f = Z.trend_shape(pp.xy, L)  # (n, 4), 0 without zonation
        expr = MU[pp.mark] + GAMMA * f @ W.T + rng.normal(0.0, NOISE, (pp.n, N_CHANNELS))
        np.savez(path, xy=pp.xy, mark=pp.mark, expr=expr, seconds=time.perf_counter() - t0)
    with np.load(path) as z:
        pp = PointPattern(z["xy"], z["mark"], Z.VOCAB, point_id=np.arange(len(z["mark"])))
        return pp, z["expr"]


def covariates_for(expr: np.ndarray):
    """``covariates(quad, split)``: the channels of the fit points smoothed onto the nodes."""

    def covariates(quad, split):
        from smalti.pp.covariates import Covariates, _kernel_smooth

        fit = split.fit
        values = _kernel_smooth(quad.xy, fit.xy, expr[np.asarray(fit.point_id)], SIGMA)
        names = tuple(f"expr_{k + 1}" for k in range(N_CHANNELS))
        return Covariates(values, names, quad).standardise()

    return covariates


# --------------------------------------------------------------------------
# fits


def fit_path(setting: str, real: int, name: str) -> Path:
    return FITS / f"{setting}_r{real}_{name}.npz"


R_GRID = np.linspace(0.0, 120.0, 241)


def _identifiability_run():
    """``studies/identifiability/run.py`` (its name clashes with this study's run.py)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "identifiability_run", ROOT / "studies" / "identifiability" / "run.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_one(scenario: str, L, real: int, kind: str, ell, r_max: float) -> dict:
    import torch

    from smalti import Smalti, set_threads
    from smalti.model import GibbsModel, GroundMarkIntensity, RadialBasis

    set_threads(default=1)  # SMALTI_THREADS, if set
    pp, expr = pattern(scenario, L, real)
    basis = RadialBasis.quadratic(r_max, 8)
    kw = {"hard_core": {"cell": T.R0}, "basis": basis, "seed": real, "trend_scale_um": ell}
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "latent":
            sm = Smalti(pp, T.domain, T.SUPPORT, intensity="latent",
                        covariates=covariates_for(expr), **kw,
                        latent_kw={"mark_siren_w0": 5.0, "private_dims": {}, "recon_channels": None})  # smalti 0.1  # fmt: skip
        else:
            sm = Smalti(pp, T.domain, T.SUPPORT, **kw)
        if kind == "oracle":
            OracleTrend = _identifiability_run().OracleTrend

            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(real)
                term = OracleTrend(L)
                gm = GroundMarkIntensity.from_pattern(sm.split.fit, sm.domain, sm.support,
                                                      quad=sm.quad, terms=[term])  # fmt: skip
                term.log_pi.copy_(gm.log_pi)
            sm.model = GibbsModel(sm.model.interaction, gm)
        sm.fit()
    sec = time.perf_counter() - t0
    sm.model.eval()
    with torch.no_grad():
        phi = np.asarray(sm.model.interaction.profile(R_GRID[R_GRID <= r_max]))
    log_lam = sm.model.intensity.log_lambda(T.quad.xy)
    pn = sm.pnll()
    name = config_name(kind, ell, r_max)
    FITS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fit_path(tag(scenario, L), real, name), r=R_GRID[R_GRID <= r_max],
                        phi=phi, log_lambda=log_lam,
                        best_epoch=int(sm.trace_.epoch[sm.trace_.best].iloc[0]))  # fmt: skip
    return {"setting": tag(scenario, L), "real": real, "config": name, "kind": kind,
            "ell": np.nan if ell is None else ell, "R": r_max, "fit_s": sec,
            **{f"pnll_{k}": v for k, v in pn.items()}}  # fmt: skip
