"""Distance from a microbial read to the nearest segmented cell, on all ten sections.

As ``context_diagnostics`` of ``st-analysis/scripts/run_window_composition.py``
(notebook 27; there for three sections): the baseline of each section
(``run_baseline``), the microbial points (12 most frequent genera, at most
40,000 points, seed 0, unresolved reads dropped) and all segmented cells, both
restricted to the support; the distance of each read to its nearest cell.
Data only, independent of the model. Runs in the st-analysis environment:

    cd ~/Documents/PhD/Projects/st-analysis
    caffeinate -i .venv/bin/python ../smalti/studies/paper_regen/c_read_distance.py

Output ``smalti/studies/paper_regen/out/read_distance_sections.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ST = Path.home() / "Documents" / "PhD" / "Projects" / "st-analysis"
sys.path.insert(0, str(ST / "src"))
OUT = Path(__file__).resolve().parent / "out" / "read_distance_sections.csv"

from st_analysis import sivae as sv  # noqa: E402
from st_analysis.baseline import BaselineParams, run_baseline  # noqa: E402
from st_analysis.datasets import load_manifest  # noqa: E402
from st_analysis.neural_cox import microbe_points  # noqa: E402

BP = BaselineParams(px_um=2.0, radius_um=50.0, k_nn=8)


def main() -> None:
    manifest = load_manifest()
    rows = []
    for section in manifest.select(existing_only=True):
        gsm = section.name
        run = run_baseline(section, BP, verbose=False)
        cells = run.cells[np.isfinite(run.cells.x_um) & np.isfinite(run.cells.y_um)].copy()
        mic = microbe_points(run.micro, top_k=12, taxon_level="genus", n_max=40_000, seed=0,
                             drop_unresolved=True)  # fmt: skip
        cell_pts, _ = sv.filter_to_support(cells.assign(kind="cell"), run.geom)
        mic_pts, _ = sv.filter_to_support(mic.assign(kind="microbe"), run.geom)
        d, _ = cKDTree(cell_pts[["x_um", "y_um"]].to_numpy(float)).query(
            mic_pts[["x_um", "y_um"]].to_numpy(float), k=1)  # fmt: skip
        row = {"section": gsm, "n_reads": len(mic_pts), "n_cells": len(cell_pts),
               "median_um": float(np.median(d)), "p25_um": float(np.percentile(d, 25)),
               "p75_um": float(np.percentile(d, 75))}  # fmt: skip
        rows.append(row)
        print(row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(df.round(1).to_string(index=False))
    print(f"median distance: min {df.median_um.min():.0f} µm, max {df.median_um.max():.0f} µm")


if __name__ == "__main__":
    main()
