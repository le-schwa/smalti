"""The known model of the synthetic examples, and its simulation.

Shared by the tutorial ``examples/synthetic/recovery.py`` and the study
``studies/regularisation/``. Four types of one block ``"cell"`` in a
1.5 x 1.5 mm window, the basis ``RadialBasis.quadratic(120, 8)`` (the default of smalti 0.1),
``Saturation(3, "soft")`` and a 6 µm hard core. Three target curves (A x A
repulsion, A x B bump, C x C mild attraction) are projected onto the basis
(L² on ``[r0, r_max]``), so the truth lies exactly in the basis; the other 7
pairs are exactly 0 (controls for false findings).

Import it with the folder on the path, e.g.::

    sys.path.insert(0, "examples/synthetic")
    import truth
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import torch

from smalti import Domain, PointPattern
from smalti.model import (
    HardCore,
    HomogeneousIntensity,
    LinearInteraction,
    RadialBasis,
    Saturation,
    quadrature,
)

SIZE_UM = 1500.0
R0 = 6.0  # hard-core radius of the block "cell", µm
MARKS = ("A", "B", "C", "D")
VOCAB = tuple(("cell", m) for m in MARKS)
HARD_CORE = HardCore({"cell": R0})
SUPPORT = {"cell": "window"}
WINDOW = (10.0, 120.0)  # window of the interaction strength, µm

#: Expected count per type of the *Poisson* part, ``lambda_c * |W|``: tuned in a
#: pilot run (4 chains of 150 sweeps, multiplicative updates towards 1,000 points
#: per type) and then fixed. The interactions and the hard core change the
#: stationary counts, hence the uneven values.
POISSON_COUNT = {"A": 900.0, "B": 680.0, "C": 825.0, "D": 1220.0}
N_SWEEPS, BURN_IN = 400, 200

#: Target curves phi(r); every pair not listed is 0.
TARGETS = {
    ("A", "A"): lambda r: -1.5 * np.exp(-((r / 15.0) ** 2)),  # repulsion
    ("A", "B"): lambda r: 0.6 * np.exp(-(((r - 25.0) / 10.0) ** 2)),  # bump
    ("C", "C"): lambda r: 0.4 * np.exp(-((r / 30.0) ** 2)),  # mild attraction
}
#: The 10 unordered pairs, in vocab order; signal pairs are the keys of TARGETS.
PAIRS = [(a, b) for i, a in enumerate(MARKS) for b in MARKS[i:]]
SIGNAL = [p for p in PAIRS if p in TARGETS]
NULL = [p for p in PAIRS if p not in TARGETS]

domain = Domain.rectangle(SIZE_UM, SIZE_UM, px_um=5)
basis = RadialBasis.quadratic(120.0, 8)
# birth_death needs a pattern for the vocabulary (and the frozen points of a
# conditional chain); a joint chain starts from scratch, so an empty one will do
empty = PointPattern(np.zeros((0, 2)), np.zeros(0, dtype=np.int64), VOCAB)
quad = quadrature(domain, empty, SUPPORT, spacing_um=20.0)


def gram_projection(basis: RadialBasis, r0: float, n: int = 4001):
    """L² projection onto the basis on ``[r0, r_max]`` (trapezoidal rule).

    Parameters
    ----------
    basis : RadialBasis
        The basis.
    r0 : float
        Lower end of the interval, µm (the hard-core radius: below it no pair is
        observed and ``phi`` is not identified).
    n : int
        Points of the trapezoidal rule.

    Returns
    -------
    callable
        ``f -> c``, the (K,) coefficients minimising ``int (f - sum_k c_k B_k)^2``,
        ``c = G^-1 b`` with ``G_kl = int B_k B_l`` and ``b_k = int B_k f``.
    """
    r = np.linspace(r0, basis.r_max, n)
    w = np.full(n, r[1] - r[0])
    w[[0, -1]] /= 2
    b = basis(r)
    gram = b.T @ (w[:, None] * b)

    def project(f):
        return np.linalg.solve(gram, b.T @ (w * f(r)))

    return project


def make_truth() -> LinearInteraction:
    """The true interaction: the targets projected onto the basis, frozen.

    Returns
    -------
    LinearInteraction
        ``theta[:, a, b]`` the projection of ``TARGETS[(a, b)]``, 0 for every
        other pair; ``requires_grad`` False.
    """
    project = gram_projection(basis, R0)
    truth = LinearInteraction(VOCAB, basis, saturation=Saturation(3.0, "soft"))
    idx = {m: i for i, m in enumerate(MARKS)}
    with torch.no_grad():
        for (a, b), f in TARGETS.items():
            c = torch.tensor(project(f), dtype=truth.A.dtype)
            # theta = (A + A^T) / 2: setting both halves makes theta[:, a, b] == c
            truth.A[:, idx[a], idx[b]] = c
            truth.A[:, idx[b], idx[a]] = c
    truth.requires_grad_(False)
    return truth


def make_intensity() -> HomogeneousIntensity:
    """The true first-order intensity: constant per type, from ``POISSON_COUNT``."""
    log_lam = np.log(np.array([POISSON_COUNT[m] for m in MARKS]) / domain.area())
    return HomogeneousIntensity(VOCAB, log_lam)


def run_chain(
    truth: LinearInteraction,
    seed: int,
    *,
    n_sweeps: int = N_SWEEPS,
    on_sweep: Callable[[int, PointPattern], None] | None = None,
) -> tuple[PointPattern, pd.DataFrame]:
    """A joint birth-death chain from scratch, followed type by type.

    The trace of `birth_death` has the count per *block*, not per type, and the
    function returns only the final pattern. To follow every type over the
    sweeps, the chain object behind `birth_death` is driven one sweep at a time:
    with the same generator the draws are exactly those of one call of
    ``birth_death(truth, quad, empty, intensity=..., hard_core=HARD_CORE,
    n_sweeps=n_sweeps, rng=np.random.default_rng(seed))`` (checked in the
    tutorial). `_Chain` is private; this is a workaround of the examples, not an
    API.

    Parameters
    ----------
    truth : LinearInteraction
        The interaction to simulate.
    seed : int
        Seed of ``np.random.default_rng``.
    n_sweeps : int
        Number of sweeps.
    on_sweep : callable, optional
        ``on_sweep(sweep, pattern)`` after every sweep, e.g. to record ``G(r)``.

    Returns
    -------
    pattern : PointPattern
        The pattern after the last sweep.
    counts : pd.DataFrame
        One row per sweep: ``sweep`` and the count of every mark.
    """
    from smalti.model.simulate import _Chain

    rng = np.random.default_rng(seed)
    chain = _Chain(truth, make_intensity(), quad, empty, resample=None, hard_core=HARD_CORE,
                   saturate_frozen_separately=False)  # fmt: skip
    rows = []
    for sweep in range(n_sweeps):
        _, tr = chain.run(1, 1, None, rng)
        assert tr.n_violations.iloc[0] == 0
        cur = chain.pattern()
        rows.append({"sweep": sweep} | dict(zip(MARKS, np.bincount(cur.mark, minlength=4))))
        if on_sweep is not None:
            on_sweep(sweep, cur)
    return chain.pattern(), pd.DataFrame(rows)
