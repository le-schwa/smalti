"""Interaction heatmap of the reference fit in the style of the difference heatmaps.

The final gene-input model with the 800 µm lumen kernel, seeds 0-4
(``run_final_l800.py --seeds 5``): ``I_rel`` over 1-2 contact diameters (cell sizes of
the reference section, microbes 2 µm), mean over the seeds with the stars of
`smalti.compare.interaction_strength`; drawn without a heading, with thick
block separators, the blocks named "Host cells" and "Microbes", and the pooled
genera shown as "other"; types with fewer than 50 fit points (glandular epithelial
cells, Mature Enterocytes 1) are left out, as in the difference heatmaps. Output ``out/interaction_heatmap_ref_styled.png`` and
``.pdf``.

    uv run python studies/genes/heatmap_ref_styled.py
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run_final_l800 as RF

OUT = HERE / "out"
WINDOW = (1.0, 2.0)
MIN_FIT = 50
SEEDS = range(5)


def _module(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    from smalti import compare, pl

    DC = _module("tumour_difference_common", ROOT / "studies" / "tumour" / "difference_common.py")
    sms = [RF.load(150, s) for s in SEEDS]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = compare.interaction_strength(sms, sizes=DC.sizes("GSM8516368"), window=WINDOW,
                                           hard_core=sms[0].hard_core)  # fmt: skip
    # types with fewer than MIN_FIT fit points are left out entirely (as in the
    # difference heatmaps): their curves are hardly identified
    fit = sms[0].split.fit
    counts = pd.Series([fit.vocab[k] for k in fit.mark]).value_counts()
    few = {t for t in fit.vocab if counts.get(t, 0) < MIN_FIT}
    keep = [(ba, ma) not in few and (bb, mb) not in few
            for ba, ma, bb, mb in zip(tab.block_a, tab.mark_a, tab.block_b, tab.mark_b)]  # fmt: skip
    print("left out:", sorted(m for _, m in few))
    shown = tab[keep].reset_index(drop=True)
    shown.attrs = dict(tab.attrs)
    for c in ("mark_a", "mark_b"):
        shown[c] = shown[c].replace({"andere": "other"})
    ax = pl.interaction_heatmap(shown)
    DC.style_blocks(ax)
    for loc in ("left", "center", "right"):
        ax.set_title("", loc=loc)
    for ext in ("png", "pdf"):
        ax.figure.savefig(
            OUT / f"interaction_heatmap_ref_styled.{ext}", dpi=300, bbox_inches="tight"
        )
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
