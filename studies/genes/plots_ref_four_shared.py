"""The trends lambda_c of four types of the reference section on one colour scale.

Final gene-input model with the 800 µm lumen kernel (seed 0); log10 lambda of
Mesothelial cells, TA cells, Duncaniella and Cryptobacterium, all four maps with the
same colour limits (the 1st and 99.9th percentile of log10 lambda over the four
types, each at the nodes where it is allowed), so the levels are comparable.
Output ``out/ref_four_trends_crypto_shared_scale.png`` and ``.pdf``.

    uv run python studies/genes/plots_ref_four_shared.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_final_l800 as RF

OUT = HERE / "out"
TYPES = (
    "cell:Mesothelial cells",
    "cell:TA cells",
    "microbe:Duncaniella",
    "microbe:Cryptobacterium",
)


def main() -> None:
    from smalti import pl

    sm = RF.load(150, 0)
    f = sm.fields()
    cols = [f"log_lambda:{t}" for t in TYPES]
    v = np.concatenate([f[c].to_numpy() for c in cols]) / np.log(10)
    v = v[np.isfinite(v)]
    vmin, vmax = np.quantile(v, [0.01, 0.999])
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(2, 2, figsize=(14, 13), layout="constrained")
    for ax, c, t in zip(axes.ravel(), cols, TYPES):
        pl.field(f, c, domain=sm.domain, vmin=vmin, vmax=vmax, ax=ax)
        ax.set_title(t.split(":", 1)[1], loc="left")
    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"ref_four_trends_crypto_shared_scale.{ext}", dpi=300, bbox_inches="tight"
        )
    plt.close(fig)
    print(f"shared scale: log10 lambda from {vmin:.2f} to {vmax:.2f}")


if __name__ == "__main__":
    main()
