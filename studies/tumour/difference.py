"""Difference of the interactions: tumour section E514 minus the reference section.

Both sides with the final gene-input model (lumen kernel 800 µm, R = 90 µm),
seeds 0-2: E514 from ``run.py``, the reference GSM8516368 from
``studies/genes/run_final_l800.py``. ``I_rel`` over 1-2 contact diameters (the
short window; the long one does not fit into R = 90 µm for every pair), each
section with its own cell sizes (median radius of gyration per type, st-analysis
baseline) and microbes 2 µm; then `smalti.compare.difference` (Welch test over
the seeds, Benjamini-Hochberg) and `smalti.pl.interaction_heatmap` of the
deltas. The stars say that a difference is larger than the spread between the
refits, not that it is biological: one section per condition, so the condition
is not separated from the section.

Outputs ``out/difference_E514_minus_ref.csv``, ``out/difference_summary.csv``,
``out/difference_heatmap_E514_minus_ref.png``.

    uv run python studies/tumour/difference.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "studies" / "genes"))
import run_final_l800 as REF


def _load_module(name: str, file: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load_module("tumour_run", HERE / "run.py")  # studies/genes has a run.py as well

OUT = T.OUT
BASELINE = ROOT.parent / "st-analysis" / "results" / "baseline"
WINDOW = (1.0, 2.0)


def sizes(name: str) -> dict:
    r = (
        pd.read_parquet(BASELINE / name / "cells.parquet")
        .groupby("celltype", observed=True)
        .r_gyr.median()
    )
    return {("cell", str(k)): float(v) for k, v in r.items()} | {"microbe": 2.0}


def main() -> None:
    from smalti import compare, pl

    tum = [T.load(s) for s in T.SEEDS]
    ref = [REF.load(150, s) for s in (0, 1, 2)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = compare.interaction_strength(tum, sizes=sizes("GSM9456848_E514"), window=WINDOW,
                                         hard_core=tum[0].hard_core)  # fmt: skip
        b = compare.interaction_strength(ref, sizes=sizes("GSM8516368"), window=WINDOW,
                                         hard_core=ref[0].hard_core)  # fmt: skip
    diff = compare.difference(a, b, labels=("E514", "reference"))
    diff.to_csv(OUT / "difference_E514_minus_ref.csv", index=False)
    summ = compare.difference_summary(diff)
    summ.to_csv(OUT / "difference_summary.csv")
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string())
    print(
        "types only in E514:",
        diff.attrs.get("only_a"),
        "| only in the reference:",
        diff.attrs.get("only_b"),
    )
    print("stars:", diff.stars.value_counts().to_dict())
    cols = ["mark_a", "mark_b", "mean_E514", "mean_reference", "delta", "q", "stars"]
    print("largest increases:\n", diff.nlargest(8, "delta")[cols].round(3).to_string(index=False))
    print("largest decreases:\n", diff.nsmallest(8, "delta")[cols].round(3).to_string(index=False))
    ax = pl.interaction_heatmap(diff, value="delta")
    ax.set_title("Delta I_rel (1-2 contact diameters): tumour E514 minus reference GSM8516368 "
                 "(latent, genes; 3 seeds each)", loc="left", fontsize=12, pad=24)  # fmt: skip
    ax.figure.savefig(OUT / "difference_heatmap_E514_minus_ref.png", dpi=170, bbox_inches="tight")
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
