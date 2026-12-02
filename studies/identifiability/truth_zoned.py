"""A known model with a zoned trend and an interaction, and its simulation.

The setting of ``examples/synthetic/truth.py`` (one block ``"cell"``, types A,
B, C, D, a 1.5 x 1.5 mm window, ``RadialBasis.quadratic(120, 8)``,
``Saturation(3, "soft")``, a 6 µm hard core), with a first-order trend added:

Trend (zonation)
    An "edge" along ``x = 0``; the depth is ``d(u) = x``. Type ``c`` prefers
    the depth ``mu_c``, as a Gaussian profile of width ``L`` repeated with the
    period ``P = 3 L`` (the wrapped distance to the nearest copy):

        log lambda_c(u) = log lambda0_c + AMP * exp(-(delta_c(d) / L)^2),
        delta_c(d) = ((d - mu_c + P/2) mod P) - P/2,

    with ``mu = 0.15 P, 0.45 P, 0.75 P`` for A, B, C (A nearest the edge, B
    deeper, C in the middle of a period) and no profile for D. The profiles
    of A, B and C are ``0.3 P = 0.9 L`` apart. With ``P = 3 L`` every profile
    occurs at least once per 1.5 mm window even for ``L = 300`` (P = 900:
    A at 135 and 1035 µm), 12 times for ``L = 40``.

    ``lambda0_c`` is set so that the Poisson part has the expected count
    ``POISSON_COUNT[setting][c]``: ``lambda0_c = count_c / int exp(AMP
    profile_c)``. The counts are tuned in a pilot run (``--pilot``) to about
    1,000 points per type and stored below.

Interaction
    The three curves of ``truth.TARGETS`` (A x A repulsion, A x B bump at
    25 µm, C x C mild attraction) and a long-range attraction A x C, ``0.15
    exp(-(r / 60)^2)``, whose range overlaps with the zonation (the critical
    case). All other pairs are exactly 0 (controls). Projected onto the basis
    as in ``truth.py``.

Scenarios (``SCENARIOS``)
    S0  homogeneous trend, the 3 curves of truth.py      (the reference)
    S2  homogeneous trend, all 4 curves                  (any fitted zonation
                                                          comes from the interaction)
    S1  zonation, no interaction (hard core only)        (any fitted interaction
                                                          comes from the trend)
    S3  zonation and all 4 curves                         (the realistic case)

S0 is exactly the model of ``truth.py``; S2 adds the A x C attraction, so the
long-range pair has a reference without zonation. S1 and S3 are run for
``L`` in ``SCALES`` (300, 150, 75, 40 µm: above, around and below
``r_max = 120``).

The chain is a joint birth-death chain from scratch, 400 sweeps with 200 of
burn-in as in ``truth.py``, followed type by type (``run_chain``). The
intensity is read at the quadrature nodes (20 µm), so the simulated trend is
piecewise constant on 20 µm squares.

    uv run python studies/identifiability/truth_zoned.py --pilot --jobs 6
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "synthetic"))
import truth as T

from smalti import PointPattern
from smalti.model import LinearInteraction, Saturation

OUT = Path(__file__).resolve().parent / "out"
PATTERNS = OUT / "patterns"

MARKS, VOCAB = T.MARKS, T.VOCAB
AMP = 1.5
PERIOD_FACTOR = 3.0
MU_FRAC = {"A": 0.15, "B": 0.45, "C": 0.75}  # D: no profile
SCALES = (300.0, 150.0, 75.0, 40.0)
N_SWEEPS, BURN_IN = T.N_SWEEPS, T.BURN_IN
N_REAL = 5

TARGETS_ALL = dict(T.TARGETS) | {
    ("A", "C"): lambda r: 0.15 * np.exp(-((r / 60.0) ** 2)),  # long-range attraction
}
PAIRS = T.PAIRS
SIGNAL = [p for p in PAIRS if p in TARGETS_ALL]
NULL = [p for p in PAIRS if p not in TARGETS_ALL]


@dataclass(frozen=True)
class Scenario:
    name: str
    zoned: bool
    targets: str  # "truth" (3 curves), "all" (4 curves) or "none"


SCENARIOS = {
    "S0": Scenario("S0", False, "truth"),
    "S1": Scenario("S1", True, "none"),
    "S2": Scenario("S2", False, "all"),
    "S3": Scenario("S3", True, "all"),
}

#: Expected count per type of the Poisson part, per setting ``(scenario, L)``
#: (L None without zonation). S0 is truth.py's. The others are tuned with
#: ``--pilot`` (4 chains of 150 sweeps per round, the mean of sweeps 75-149;
#: updates ``count *= (1000 / mean) ** 0.5`` towards 1,000 points per type,
#: damped because the attractions couple the counts; 4 rounds) and then fixed
#: here. Only the settings missing here are tuned.
POISSON_COUNT: dict[tuple[str, float | None], dict[str, float]] = {
    ("S0", None): dict(T.POISSON_COUNT),
    ("S1", 300.0): {"A": 1231.0, "B": 1243.0, "C": 1230.0, "D": 1239.0},
    ("S1", 150.0): {"A": 1227.0, "B": 1246.0, "C": 1236.0, "D": 1242.0},
    ("S1", 75.0): {"A": 1239.0, "B": 1244.0, "C": 1239.0, "D": 1243.0},
    ("S1", 40.0): {"A": 1232.0, "B": 1239.0, "C": 1237.0, "D": 1239.0},
    ("S2", None): {"A": 593.0, "B": 671.0, "C": 524.0, "D": 1250.0},
    ("S3", 300.0): {"A": 639.0, "B": 687.0, "C": 518.0, "D": 1251.0},
    ("S3", 150.0): {"A": 635.0, "B": 684.0, "C": 514.0, "D": 1244.0},
    ("S3", 75.0): {"A": 624.0, "B": 680.0, "C": 515.0, "D": 1247.0},
    ("S3", 40.0): {"A": 611.0, "B": 683.0, "C": 513.0, "D": 1252.0},
}


def settings() -> list[tuple[str, float | None]]:
    """Every (scenario, L) of the study, in a fixed order."""
    out: list[tuple[str, float | None]] = [("S0", None), ("S2", None)]
    for s in ("S1", "S3"):
        out += [(s, L) for L in SCALES]
    return out


def tag(scenario: str, L: float | None) -> str:
    return scenario if L is None else f"{scenario}_L{int(L)}"


# --------------------------------------------------------------------------
# the trend


def profile(d: np.ndarray, L: float) -> np.ndarray:
    """(n, 4) ``exp(-(delta_c / L)^2)`` per type at depths ``d``; 0 for D."""
    d = np.asarray(d, dtype=np.float64)
    P = PERIOD_FACTOR * L
    out = np.zeros((len(d), len(MARKS)))
    for j, m in enumerate(MARKS):
        if m in MU_FRAC:
            delta = np.mod(d - MU_FRAC[m] * P + P / 2, P) - P / 2
            out[:, j] = np.exp(-((delta / L) ** 2))
    return out


def trend_shape(xy: np.ndarray, L: float | None) -> np.ndarray:
    """(n, 4) ``AMP * profile`` (0 without zonation): log lambda_c minus log lambda0_c."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if L is None:
        return np.zeros((len(xy), len(MARKS)))
    return AMP * profile(xy[:, 0], L)


def _mean_exp(L: float | None, n: int = 30001) -> np.ndarray:
    """(4,) mean of ``exp(trend_shape)`` over the window (it depends on x only)."""
    if L is None:
        return np.ones(len(MARKS))
    x = np.linspace(0.0, T.SIZE_UM, n)
    return np.exp(AMP * profile(x, L)).mean(axis=0)


@dataclass(frozen=True, eq=False)
class ZonedIntensity:
    """``log lambda_c(u) = log lambda0_c + AMP * profile_c(x)``; the `Intensity` protocol."""

    vocab: tuple
    log_lam0: np.ndarray  # (4,)
    L: float | None

    def log_lambda(self, xy: np.ndarray) -> np.ndarray:
        return self.log_lam0[None, :] + trend_shape(xy, self.L)


def make_intensity(scenario: str, L: float | None, counts: dict | None = None) -> ZonedIntensity:
    """The true intensity of a setting; ``counts`` overrides `POISSON_COUNT` (pilot)."""
    counts = POISSON_COUNT[(scenario, L)] if counts is None else counts
    c = np.array([counts[m] for m in MARKS], dtype=np.float64)
    lam0 = c / (T.domain.area() * _mean_exp(L))
    return ZonedIntensity(VOCAB, np.log(lam0), L)


def true_log_lambda(scenario: str, L: float | None, xy: np.ndarray) -> np.ndarray:
    return make_intensity(scenario, L).log_lambda(xy)


# --------------------------------------------------------------------------
# the interaction


def targets(scenario: str) -> dict:
    kind = SCENARIOS[scenario].targets
    return {"truth": dict(T.TARGETS), "all": TARGETS_ALL, "none": {}}[kind]


def make_truth(scenario: str) -> LinearInteraction:
    """The true interaction of a scenario, projected onto the basis, frozen."""
    project = T.gram_projection(T.basis, T.R0)
    truth = LinearInteraction(VOCAB, T.basis, saturation=Saturation(3.0, "soft"))
    idx = {m: i for i, m in enumerate(MARKS)}
    with torch.no_grad():
        truth.A.zero_()
        for (a, b), f in targets(scenario).items():
            c = torch.tensor(project(f), dtype=truth.A.dtype)
            truth.A[:, idx[a], idx[b]] = c
            truth.A[:, idx[b], idx[a]] = c
    truth.requires_grad_(False)
    return truth


# --------------------------------------------------------------------------
# simulation


def run_chain(scenario: str, L: float | None, seed, *, n_sweeps: int = N_SWEEPS,
              counts: dict | None = None) -> tuple[PointPattern, pd.DataFrame]:  # fmt: skip
    """A joint birth-death chain from scratch, counts per type after every sweep.

    As ``truth.run_chain`` (the private `_Chain`, driven sweep by sweep), with
    the intensity of the setting.
    """
    from smalti.model.simulate import _Chain

    rng = np.random.default_rng(seed)
    chain = _Chain(make_truth(scenario), make_intensity(scenario, L, counts), T.quad, T.empty,
                   resample=None, hard_core=T.HARD_CORE, saturate_frozen_separately=False)  # fmt: skip
    rows = []
    for sweep in range(n_sweeps):
        _, tr = chain.run(1, 1, None, rng)
        assert tr.n_violations.iloc[0] == 0
        cur = chain.pattern()
        rows.append({"sweep": sweep} | dict(zip(MARKS, np.bincount(cur.mark, minlength=4))))
    return chain.pattern(), pd.DataFrame(rows)


def chain_seed(scenario: str, L: float | None, real: int) -> list[int]:
    return [int(scenario[1]), int(L or 0), int(real)]


def pattern_path(scenario: str, L: float | None, real: int) -> Path:
    return PATTERNS / f"{tag(scenario, L)}_r{real}.npz"


def pattern(scenario: str, L: float | None, real: int):
    """The simulated pattern of one realisation, from the cache or simulated once.

    Returns
    -------
    pattern : PointPattern
    counts : np.ndarray
        (n_sweeps, 4) counts per type over the sweeps.
    seconds : float
    """
    path = pattern_path(scenario, L, real)
    if not path.exists():
        PATTERNS.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        sim, counts = run_chain(scenario, L, chain_seed(scenario, L, real))
        np.savez(path, xy=sim.xy, mark=sim.mark, counts=counts[list(MARKS)].to_numpy(),
                 seconds=time.perf_counter() - t0)  # fmt: skip
    with np.load(path) as z:
        return PointPattern(z["xy"], z["mark"], VOCAB), z["counts"], float(z["seconds"])


def stationarity(counts: np.ndarray) -> dict:
    """Mean count per type in the two halves after burn-in and their largest relative gap."""
    half = (len(counts) - BURN_IN) // 2
    a = counts[BURN_IN : BURN_IN + half].mean(axis=0)
    b = counts[BURN_IN + half :].mean(axis=0)
    gap = np.abs(a - b) / ((a + b) / 2)
    return {"max_rel_gap_halves": float(gap.max())} | {f"n_{m}": float(v) for m, v in zip(MARKS, b)}


# --------------------------------------------------------------------------
# pilot


def _pilot_chain(args):
    scenario, L, counts, seed = args
    _, tr = run_chain(scenario, L, [9, int(scenario[1]), int(L or 0), seed], n_sweeps=150,
                      counts=counts)  # fmt: skip
    return tr[list(MARKS)].iloc[75:].mean().to_numpy()


def pilot(jobs: int, rounds: int = 4, chains: int = 4) -> dict:
    """Tune the Poisson counts of the settings missing in `POISSON_COUNT` towards 1,000 per type."""
    from concurrent.futures import ProcessPoolExecutor

    todo = [s for s in settings() if s not in POISSON_COUNT]
    start = dict(T.POISSON_COUNT)  # truth.py's, a start for the settings with interaction
    counts = {s: dict(start) for s in todo}
    with ProcessPoolExecutor(jobs) as ex:
        for k in range(rounds):
            tasks = [(s, L, counts[(s, L)], c) for s, L in todo for c in range(chains)]
            res = list(ex.map(_pilot_chain, tasks))
            for i, (s, L) in enumerate(todo):
                mean = np.mean(res[i * chains : (i + 1) * chains], axis=0)
                print(f"round {k}  {tag(s, L):8s} " + " ".join(f"{v:7.1f}" for v in mean),
                      flush=True)  # fmt: skip
                counts[(s, L)] = {m: float(round(counts[(s, L)][m] * (1000.0 / v) ** 0.5))
                                  for m, v in zip(MARKS, mean)}  # fmt: skip
    print("\nPOISSON_COUNT |= {")
    for (s, L), c in counts.items():
        print(f"    ({s!r}, {L!r}): {c},")
    print("}")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.pilot:
        pilot(args.jobs)


if __name__ == "__main__":
    main()
