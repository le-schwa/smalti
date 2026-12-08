"""Are trend and interaction identifiable? Simulations and fits.

Every realisation of every setting of ``truth_zoned.py`` (scenario x L x 5
realisations) is fitted once with each configuration, seed = realisation
(``Smalti(seed=)``: the split 0.5/0.2/0.3, the initial weights and the fit),
with the settings of variant c of ``studies/regularisation``: embedding
interaction, 500 epochs, no early stopping (the last epoch), no penalties on
the interaction.

    F1  homogeneous trend          Region on the window (one level per type)
    F2  Region with 3 depth bands  compartments x in [0, 500), [500, 1000),
                                   [1000, 1500] µm (coarse, piecewise constant)
    F3  Latent, mark_ce 20, class_balanced True    (today's default)
    F4  Latent, mark_ce 20, class_balanced False
    F5  as F4 on a coarse field
    F6  trend from the true covariate d(u) = x, no latent field
    F7  oracle: the true trend shape fixed, only the interaction and one
        level per type are fitted (the upper bound of what is reachable)

Latent fits (F3 to F5) need covariates: the log of the Gaussian-smoothed count
of each type at the nodes (`smalti.pp.covariates.log_density` on the points
of one type of the fit part; 4 channels, standardised), the analogue of the
expression and density channels of the real data. The resolution of the
latent field is set by the smoothing: the encoder sees each node on its own,
so the field cannot vary on scales the covariates do not have. F3/F4 smooth
with sd 30 µm (the default of `log_density`), F5 with sd 75 µm: a Gaussian
profile ``exp(-(d/L)^2)`` keeps ``L / sqrt(L^2 + 2 sd^2)`` of its amplitude,
for sd 75 µm 94 % at L = 300, 82 % at 150, 58 % at 75 and 26 % at 40 µm (sd
30 µm: 99, 96, 87, 55 %).

Two diagnostics were added after the first round (``--configs F8 F9``),
as F4 with other covariates:

    F8  the true depth d(u) = x as the only channel: no information from the points
    F9  the per-type log densities (sd 30 µm) of the *val* part instead of the
        fit part: the field sees the point density, but not the points it is
        fitted on

F6 and F7 are built from the package's building blocks: a `Smalti` with the
Region model is built and its ``model`` replaced by a `GibbsModel` with a
`GroundMarkIntensity` whose terms are defined here (`DepthSpline`,
`OracleTrend`); see their docstrings. Nothing in the package is changed.

After this study the density channels were removed from smalti's defaults:
`log_density` is kept for diagnostics and warns (here it is called with
``warn=False``, on purpose), and the Ntekas examples build the latent field
without them.

Each fit is saved as ``out/fits/<setting>_r<real>_<F>.npz`` (phi on a grid,
log lambda at the nodes, the trace) with a row in ``out/runs.csv``; a run
resumes and skips saved fits. ``analyse.py`` reads them.

    uv run python studies/identifiability/run.py --simulate --jobs 6
    uv run python studies/identifiability/run.py --time-one --jobs 7
    uv run python studies/identifiability/run.py --jobs 6 [--settings S1_L150 ...]
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import truth_zoned as Z

from smalti.model.ground_mark import Const, Inputs, Term, TermShape

T = Z.T
OUT = Z.OUT
FITS = OUT / "fits"
RUNS = OUT / "runs.csv"
CONFIGS = ("F1", "F2", "F3", "F4", "F5", "F6", "F7")
#: diagnostics, outside the planned configurations (``--configs F8 F9``): why the
#: latent fits on density covariates go wrong
DIAGNOSTICS = ("F8", "F9")
#: latent configurations: (covariates, smoothing sd in µm, class_balanced)
LATENT = {"F3": ("fit", 30.0, True), "F4": ("fit", 30.0, False), "F5": ("fit", 75.0, False),
          "F8": ("depth", None, False), "F9": ("val", 30.0, False)}  # fmt: skip
BANDS = (0.0, 500.0, 1000.0, 1500.0)
R_GRID = np.linspace(0.0, T.basis.r_max, 241)
SPLINE_STEP = 30.0  # µm between the depth bumps of F6
SPLINE_RIDGE = 1.0  # ridge on the F6 coefficients (scale of the summed PNLL)


# --------------------------------------------------------------------------
# terms of F6 and F7


class DepthSpline(Term):
    """``g(u) = sum_k a_k B_k(x)``, ``m_c(u) = sum_k b_kc B_k(x)``: a smooth function of depth.

    ``B_k(x) = exp(-((x - x_k) / h)^2 / 2)``, Gaussian bumps with centres
    ``x_k`` every ``step`` µm over ``[0, size]`` and ``h = step``, so the
    function resolves profiles down to ~``step``. The depth ``x`` is the
    covariate ``d(u)``, read from the location (`provide`). A ridge ``ridge *
    (sum a^2 + sum b^2)`` keeps the ~200 coefficients from overfitting.

    Step and ridge come from a pilot (realisations 0 and 1 of S0, S1_L150 and
    S1_L40; step 20, 30, 50 µm x ridge 0, 1, 10; val PNLL and the correlation
    with the true trend): without a ridge, step 20 overfits (val PNLL on
    S1_L150 10.303, worse than the homogeneous fit); step 30 with ridge 1 is
    the best compromise over the scales (val 10.254 / 10.252 on L 150 / 40,
    correlation 0.86 / 0.77), step 50 cannot follow L = 40 (correlation
    <= 0.32) and ridge 10 flattens the L = 40 profile (0.44).
    """

    inputs = ("depth_basis",)

    def __init__(self, size: float = T.SIZE_UM, step: float = SPLINE_STEP,
                 ridge: float = SPLINE_RIDGE) -> None:  # fmt: skip
        super().__init__()
        self.centres = np.arange(0.0, size + step / 2, step)
        self.h = float(step)
        self.ridge = float(ridge)

    def build(self, shape: TermShape) -> None:
        k = len(self.centres)
        self.a = nn.Parameter(torch.zeros(k, dtype=torch.float64))
        self.b = nn.Parameter(torch.zeros(k, shape.n_types, dtype=torch.float64))

    def provide(self, intensity, xy: np.ndarray) -> dict[str, np.ndarray]:
        x = np.asarray(xy, dtype=np.float64)[:, 0]
        return {"depth_basis": np.exp(-0.5 * ((x[:, None] - self.centres) / self.h) ** 2)}

    def forward(self, inputs: Inputs) -> tuple[Tensor, Tensor]:
        b = inputs["depth_basis"].double()
        return b @ self.a, b @ self.b

    def penalty(self) -> Tensor:
        return self.ridge * (self.a.square().sum() + self.b.square().sum())


class OracleTrend(Term):
    """The true trend shape, fixed; one level of the ground and of every type trained.

    With ``f_c(u)`` the true ``AMP * profile_c`` and ``log pi`` the fixed mark
    offsets of the intensity (``log_pi``, set after binding), the term returns

        m_c(u) = f_c(u) + b_c
        g(u)   = a + LSE_c(log pi_c + f_c(u) + b_c) - LSE_c(log pi_c + b_c),

    so that ``log lambda_c(u) = base + a + log pi_c + b_c - LSE(log pi + b) +
    f_c(u)``: the true shape plus a free constant per type, for any ``a, b``.
    """

    inputs = ("oracle_f",)

    def __init__(self, L: float | None) -> None:
        super().__init__()
        self.L = L
        self.register_buffer("log_pi", torch.zeros(len(T.MARKS), dtype=torch.float64))

    def build(self, shape: TermShape) -> None:
        self.a = nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.b = nn.Parameter(torch.zeros(shape.n_types, dtype=torch.float64))

    def provide(self, intensity, xy: np.ndarray) -> dict[str, np.ndarray]:
        return {"oracle_f": Z.trend_shape(xy, self.L)}

    def forward(self, inputs: Inputs) -> tuple[Tensor, Tensor]:
        f = inputs["oracle_f"].double()
        lp = self.log_pi + self.b
        g = self.a + torch.logsumexp(lp + f, dim=1) - torch.logsumexp(lp, dim=0)
        return g, f + self.b


# --------------------------------------------------------------------------
# building the fits


def band_domain():
    from smalti import Domain

    d = T.domain
    x = d.origin[0] + (np.arange(d.labels.shape[1]) + 0.5) * d.px_um
    band = np.searchsorted(BANDS[1:-1], x, side="right") + 1  # 1, 2, 3
    labels = np.broadcast_to(band, d.labels.shape).astype(np.int64)
    return Domain(labels, d.px_um, d.origin, {1: "d1", 2: "d2", 3: "d3"})


def type_densities(bandwidth: float, part: str = "fit"):
    """Covariates ``covariates(quad, split)``: per-type log density of one part of the split."""

    def covariates(quad, split):
        from smalti import PointPattern
        from smalti.pp.covariates import Covariates, log_density

        fit = split[part]
        chans = []
        for j, m in enumerate(T.MARKS):
            keep = fit.mark == j
            sub = PointPattern(fit.xy[keep], fit.mark[keep], fit.vocab)
            chans.append(log_density(sub, quad, block="cell", bandwidth_um=bandwidth,
                                     name=f"{m}:logdens", warn=False))  # fmt: skip
        return Covariates.concat(*chans).standardise()

    return covariates


def depth_covariate(quad, split):
    from smalti.pp.covariates import Covariates

    return Covariates(quad.xy[:, :1], ("depth",), quad).standardise()


def build(config: str, pp, real: int, L: float | None):
    """The `Smalti` of one configuration on one pattern (not fitted)."""
    from smalti import Smalti
    from smalti.model import GibbsModel, GroundMarkIntensity, RadialBasis

    # the basis of smalti 0.1 (R = 120 µm), with which the results were made
    kw = {"hard_core": {"cell": T.R0}, "interaction": "embedding", "seed": real,
          "basis": RadialBasis.quadratic(120.0, 8)}  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if config == "F2":
            return Smalti(pp, band_domain(), {"cell": ["d1", "d2", "d3"]}, **kw)
        if config in LATENT:
            part, sd, balanced = LATENT[config]
            cov = depth_covariate if part == "depth" else type_densities(sd, part)
            return Smalti(pp, T.domain, T.SUPPORT, intensity="latent", covariates=cov,
                          latent_kw={"mark_siren_w0": 5.0, "mark_ce_weight": 20.0, "class_balanced": balanced,
                                     "private_dims": {}, "recon_channels": None},  # smalti 0.1
                          **kw)  # fmt: skip
        sm = Smalti(pp, T.domain, T.SUPPORT, **kw)
    if config in ("F6", "F7"):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(real)
            term = DepthSpline() if config == "F6" else OracleTrend(L)
            terms = [term] if config == "F7" else [Const(), term]
            gm = GroundMarkIntensity.from_pattern(sm.split.fit, sm.domain, sm.support,
                                                  quad=sm.quad, terms=terms)  # fmt: skip
            if config == "F7":
                term.log_pi.copy_(gm.log_pi)
        sm.model = GibbsModel(sm.model.interaction, gm)
    return sm


def path(tag: str, real: int, config: str) -> Path:
    return FITS / f"{tag}_r{real}_{config}.npz"


def fit_one(scenario: str, L: float | None, real: int, config: str) -> dict:
    from smalti import set_threads

    set_threads(default=1)  # SMALTI_THREADS, if set
    tag = Z.tag(scenario, L)
    pp, _, _ = Z.pattern(scenario, L, real)
    t0 = time.perf_counter()
    sm = build(config, pp, real, L)
    t1 = time.perf_counter()
    trace = sm.fit(early_stopping=False)
    t2 = time.perf_counter()
    sm.model.eval()
    with torch.no_grad():
        phi = sm.model.interaction.profile(R_GRID)
    log_lam = sm.model.intensity.log_lambda(T.quad.xy)
    pn = sm.pnll()
    FITS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path(tag, real, config), r=R_GRID, phi=np.asarray(phi),
                        log_lambda=log_lam, epoch=trace.epoch.to_numpy(),
                        nll_val=trace.nll_val.to_numpy())  # fmt: skip
    return {"setting": tag, "scenario": scenario, "L": np.nan if L is None else L,
            "real": real, "config": config, "n_points": pp.n, "build_s": t1 - t0,
            "fit_s": t2 - t1, **{f"pnll_{k}": v for k, v in pn.items()}}  # fmt: skip


def _append(row: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(RUNS, mode="a", header=not RUNS.exists(), index=False)


# --------------------------------------------------------------------------
# main


def simulate(jobs: int, which: list) -> None:
    missing = [(s, L, i) for s, L in which for i in range(Z.N_REAL)
               if not Z.pattern_path(s, L, i).exists()]  # fmt: skip
    print(f"{len(missing)} patterns to simulate", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max(1, min(jobs, len(missing) or 1))) as ex:
        for f in as_completed([ex.submit(Z.pattern, *m) for m in missing]):
            f.result()
    rows = []
    for s, L in which:
        for i in range(Z.N_REAL):
            pp, counts, sec = Z.pattern(s, L, i)
            rows.append({"setting": Z.tag(s, L), "real": i, "n": pp.n, "sim_s": sec}
                        | Z.stationarity(counts))  # fmt: skip
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "patterns.csv", index=False)
    print(f"done in {time.perf_counter() - t0:.0f} s")
    print(df.groupby("setting", sort=False).mean(numeric_only=True).round(3).to_string())


def run(tasks: list, jobs: int) -> None:
    print(f"{len(tasks)} fits to do, {jobs} processes", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max(1, min(jobs, len(tasks) or 1))) as ex:
        futures = {ex.submit(fit_one, *t): t for t in tasks}
        for k, f in enumerate(as_completed(futures)):
            row = f.result()
            _append(row)
            print(f"{k + 1}/{len(tasks)} {row['setting']} r{row['real']} {row['config']}: "
                  f"fit {row['fit_s']:.0f} s, val {row['pnll_val']:.4f}  "
                  f"[{time.perf_counter() - t0:.0f} s]", flush=True)  # fmt: skip


def parse_settings(names: list[str] | None) -> list:
    every = Z.settings()
    if not names:
        return every
    by_tag = {Z.tag(s, L): (s, L) for s, L in every}
    return [by_tag[n] for n in names]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--simulate", action="store_true", help="simulate the patterns only")
    ap.add_argument("--time-one", action="store_true",
                    help="realisation 0 of S0, S1_L150, S2, S3_L150 with every configuration")  # fmt: skip
    ap.add_argument("--settings", nargs="+", help="e.g. S0 S2 S1_L150 S3_L40; default all")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    which = parse_settings(args.settings)
    if args.simulate:
        simulate(args.jobs, which)
        return
    reals = range(Z.N_REAL)
    if args.time_one:
        which = parse_settings(["S0", "S1_L150", "S2", "S3_L150"])
        reals = [0]
    simulate(args.jobs, which) if args.time_one else None
    tasks = [(s, L, i, c) for s, L in which for i in reals for c in args.configs
             if not path(Z.tag(s, L), i, c).exists()]  # fmt: skip
    run(tasks, args.jobs)


if __name__ == "__main__":
    main()
