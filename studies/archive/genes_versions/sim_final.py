"""One birth-death simulation of the final gene-input model (seed-0 fit), cells and microbes.

`Smalti.simulate` (``birth_death`` with the model's defaults: 600 sweeps,
burn-in 400, numba engine, both blocks drawn) from the seed-0 fit of
``Genes_final``, random stream seed 0. Figures:

- ``sim_pattern_final.png``: the fit part (observed) and the simulation, by
  block (top) and with five cell types coloured (bottom);
- ``sim_trace_final.png``: the number of cells and microbes per sweep, with the
  observed numbers of the fit part and the end of the burn-in.

    caffeinate -i uv run python studies/genes/sim_final.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_final as RF

OUT = HERE / "out"
TYPES = [("cell", t) for t in ("Mesothelial cells", "TA cells", "Mature Enterocytes 2",
                               "Goblet cells", "B cells")]  # fmt: skip


def main() -> None:
    from smalti import pl, set_threads

    set_threads()
    sm = RF.load(150, 0)
    t0 = time.perf_counter()
    sim, trace = sm.simulate(rng=np.random.default_rng(0))
    print(f"simulation: {time.perf_counter() - t0:.0f} s, {sim.n} points")
    obs = sm.split.fit
    for name, p in (("observed (fit part)", obs), ("simulated", sim)):
        counts = {b: int((p.point_block == i).sum()) for i, b in enumerate(p.blocks)}
        print(f"  {name}: {counts}")
    np.savez(OUT / "sim_one_final.npz", xy=sim.xy, mark=sim.mark)
    trace.to_csv(OUT / "sim_trace_final.csv", index=False)

    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(2, 2, figsize=(17, 16), layout="constrained")
    for j, (name, p) in enumerate((("Observed (fit part)", obs), ("Simulated (birth-death)", sim))):
        pl.pattern(p, sm.domain, color_by="block", max_points=None, s=0.4, ax=axes[0, j])
        axes[0, j].set_title(f"{name}: cells and microbes", loc="left")
        pl.pattern(p, sm.domain, types=TYPES, block="cell", max_points=None, s=2.0, ax=axes[1, j])
        axes[1, j].set_title(f"{name}: cells, five types coloured", loc="left")
    fig.suptitle("Latent (genes, final), seed-0 fit: one simulation (600 sweeps, burn-in 400)",
                 fontsize=15)  # fmt: skip
    fig.savefig(OUT / "sim_pattern_final.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), layout="constrained")
    for ax, b in zip(axes, obs.blocks):
        ax.plot(trace.sweep, trace[f"n_{b}"], color="#5e35b1", lw=1.2, label="simulated")
        ax.axhline(int((obs.point_block == obs.blocks.index(b)).sum()), color="k", ls="--",
                   label="observed (fit part)")  # fmt: skip
        ax.axvline(400, color="0.5", ls=":", label="end of burn-in")
        ax.set_title(f"{b}s per sweep", loc="left")
        ax.set_xlabel("sweep")
        ax.set_ylabel("points")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    fig.savefig(OUT / "sim_trace_final.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
