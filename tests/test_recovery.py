"""Recovery of known interaction curves: simulate with `birth_death`, fit with `Smalti`.

A mini version of ``examples/synthetic/recovery.py`` for CI: 2 types in a
600 x 600 µm window, about 1,500 points, a short chain and a short linear fit.
The checks are deliberately coarse (signs and an ordering of the interaction
strength), so that they hold for every seed; they test that sampler and
pseudolikelihood agree, not how precisely.
"""

from __future__ import annotations

import numpy as np
import torch

from smalti import Domain, PointPattern, Smalti, compare
from smalti.model import (
    HardCore,
    HomogeneousIntensity,
    LinearInteraction,
    RadialBasis,
    Saturation,
    birth_death,
    quadrature,
)

SIZE_UM = 600.0
R0 = 6.0
VOCAB = (("cell", "X"), ("cell", "Y"))
#: X x X repulsion, X x Y attraction, Y x Y zero
TARGETS = {
    (0, 0): lambda r: -2.0 * np.exp(-((r / 15.0) ** 2)),
    (0, 1): lambda r: 0.8 * np.exp(-((r / 25.0) ** 2)),
}
POISSON_COUNT = 400.0  # per type, lambda_c * |W|
N_SWEEPS, BURN_IN = 150, 75
EPOCHS = 150
#: More neighbours than the default 50 % fit part: with half the points as
#: neighbours the fitted curves on this small window are roughly halved and the
#: null pair is often as large as the signals (see examples/synthetic/README.md)
SPLIT = {"fit": 0.9, "val": 0.1}
WINDOW = (10.0, 120.0)


def _truth(basis: RadialBasis) -> LinearInteraction:
    """The true interaction: the targets projected onto ``basis`` (L² on ``[R0, r_max]``)."""
    r = np.linspace(R0, basis.r_max, 2001)
    w = np.full(r.size, r[1] - r[0])
    w[[0, -1]] /= 2
    b = basis(r)
    gram = b.T @ (w[:, None] * b)
    truth = LinearInteraction(VOCAB, basis, saturation=Saturation(3.0, "soft"))
    with torch.no_grad():
        for (i, j), f in TARGETS.items():
            c = torch.tensor(np.linalg.solve(gram, b.T @ (w * f(r))), dtype=truth.A.dtype)
            truth.A[:, i, j] = c
            truth.A[:, j, i] = c
    return truth


def recover(seed: int) -> dict[tuple[str, str], float]:
    """Simulate and fit with ``seed``; the fitted ``I`` over `WINDOW` per pair of marks."""
    domain = Domain.rectangle(SIZE_UM, SIZE_UM, px_um=5)
    empty = PointPattern(np.zeros((0, 2)), np.zeros(0, dtype=np.int64), VOCAB)
    support = {"cell": "window"}
    quad = quadrature(domain, empty, support, spacing_um=20.0)
    truth = _truth(RadialBasis.quadratic(120.0, 8))
    intensity = HomogeneousIntensity(VOCAB, np.full(2, np.log(POISSON_COUNT / domain.area())))
    sim, trace = birth_death(truth, quad, empty, intensity=intensity,
                             hard_core=HardCore({"cell": R0}), n_sweeps=N_SWEEPS, burn_in=BURN_IN,
                             rng=np.random.default_rng(seed))  # fmt: skip
    assert not trace.diverged.any()
    assert trace.n_violations.max() == 0
    assert sim.min_distance("cell") >= R0

    sm = Smalti(sim, domain, support, hard_core={"cell": R0}, interaction="linear", split=SPLIT,
                seed=seed, basis=RadialBasis.quadratic(120.0, 8))  # the truth's basis  # fmt: skip
    # the last epoch, not early stopping: "val" tends to select (nearly) the Poisson
    # start (see examples/synthetic/README.md), and the test is about the
    # pseudolikelihood
    sm.fit(epochs=EPOCHS, restore_best=False)
    table = compare.interaction_strength(sm, window=WINDOW)
    return {(a, b): float(m) for a, b, m in zip(table.mark_a, table.mark_b, table["mean"])}


def check(strength: dict[tuple[str, str], float]) -> None:
    """Signs right for the two signals; the null pair weaker than both.

    The bound 0.8 is loose on purpose: over 90 seeds the ratio
    ``min(|I_rep|, |I_att|) / |I_null|`` was 3 to 4 typically, 1.36 at worst.
    """
    rep, att, null = strength[("X", "X")], strength[("X", "Y")], strength[("Y", "Y")]
    assert rep < 0, strength
    assert att > 0, strength
    assert abs(null) < 0.8 * min(abs(rep), abs(att)), strength


def test_recovers_signs_and_null_pair():
    check(recover(seed=0))
