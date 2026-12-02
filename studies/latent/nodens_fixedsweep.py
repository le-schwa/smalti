"""The G envelope of Mesothelial x TA cells again, with sweeps of a fixed length.

``nodens.py`` simulated with the old sweep of ``max(n, 1)`` steps, which is
biased (the state is read at times that depend on it; ``smalti.model.simulate``).
Here configuration N (Latent-rec without density channels, seed 0) is
simulated again with the current sweep, ``ceil(Z)`` steps: 39 chains with the
settings of ``nodens.py`` (300 sweeps, burn-in 150) and, because the Ntekas
cells need ~400 sweeps of the new length to reach their plateau, 39 chains of
600 sweeps (burn-in 400). Nothing of ``nodens.py`` is overwritten: the
simulations are ``out/nodens/sims_N_fixedsweep{_600}.npz``, the figure and the
table ``out/nodens/envelope_G_mesothel_ta_fixedsweep.{png,csv}``, next to the
old envelope (``sims_N.npz``).

    uv run python studies/latent/nodens_fixedsweep.py --jobs 6
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nodens as D

RUNS = {"old sweep (max(n, 1) steps), 300 / 150": ("sims_N.npz", None),
        "fixed sweep (ceil(Z) steps), 300 / 150": ("sims_N_fixedsweep.npz", (300, 150)),
        "fixed sweep (ceil(Z) steps), 600 / 400": ("sims_N_fixedsweep_600.npz", (600, 400))}  # fmt: skip


def simulations(sm, name: str, sweeps, jobs: int):
    from smalti import PointPattern
    from smalti.evaluate import simulate_many

    path = D.OUT / name
    if not path.exists():
        if sweeps is None:
            raise SystemExit(f"{path} is missing: run nodens.py first")
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sims = simulate_many(sm, D.N_SIM, seed=0, n_jobs=jobs, n_sweeps=sweeps[0],
                                 burn_in=sweeps[1])  # fmt: skip
        np.savez(path, sizes=[p.n for p in sims], xy=np.concatenate([p.xy for p in sims]),
                 mark=np.concatenate([p.mark for p in sims]))  # fmt: skip
        print(f"  {name}: {D.N_SIM} simulations in {time.perf_counter() - t0:.0f} s", flush=True)
    with np.load(path) as z:
        cuts = np.cumsum(z["sizes"])[:-1]
        return [PointPattern(a, b, sm.split.fit.vocab)
                for a, b in zip(np.split(z["xy"], cuts), np.split(z["mark"], cuts))]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    from smalti import pl

    sm = D.load("N", 0)
    fit = sm.split.fit
    curves, tests, counts = {}, [], []
    for label, (name, sweeps) in RUNS.items():
        sims = simulations(sm, name, sweeps, args.jobs)
        cv, ts = sm.envelope("G", [D.PAIR], simulated=sims)
        curves[label] = cv
        tests.append(ts.assign(run=label))
        per_block = {b: np.mean([(p.point_block == i).sum() for p in sims])
                     for i, b in enumerate(fit.blocks)}  # fmt: skip
        counts.append({"run": label} | {f"mean_n_{b}": v for b, v in per_block.items()})
    counts.append({"run": "observed fit part"} | {f"mean_n_{b}": float((fit.point_block == i).sum())
                                                   for i, b in enumerate(fit.blocks)})  # fmt: skip
    table = pd.concat(tests, ignore_index=True)[
        ["run", "p", "p_liberal", "p_conservative", "n_sim"]
    ]
    table = table.merge(pd.DataFrame(counts), on="run", how="outer")
    table.to_csv(D.OUT / "envelope_G_mesothel_ta_fixedsweep.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(table.round(3).to_string(index=False))
    fig = pl.envelope(curves, None, ncols=1)
    fig.set_size_inches(9, 5.8)
    fig.suptitle(f"G(r) {D.PAIR[0]} x {D.PAIR[1]}, configuration N (seed 0): {D.N_SIM} "
                 "simulations with the old and the fixed sweep", x=0.01, ha="left", fontsize=10)  # fmt: skip
    fig.savefig(D.OUT / "envelope_G_mesothel_ta_fixedsweep.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {D.OUT}")


if __name__ == "__main__":
    main()
