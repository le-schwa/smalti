"""C1 (fig:encoder_input, ``input_maps_final.png``): three gene channels of the encoder input.

As ``input_maps()`` of ``studies/archive/genes_versions/analyse_final.py``, but
on the input of the final model (``studies/genes/out/covariates_genes_final_l800.npz``:
kernel sd 150 µm in the tissue, 800 µm in the lumen).

    uv run python studies/paper_regen/c1_input_maps.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C

MAP_GENES = ("REG3B", "LYPD8", "FABP2")


def main() -> None:
    with np.load(C.GENES / "out" / "covariates_genes_final_l800.npz") as z:
        values, xy, names = z["values"], z["xy"], [str(n) for n in z["names"]]
    plt.rcParams.update({"font.size": 16})
    fig, axes = plt.subplots(1, 3, figsize=(20, 7), layout="constrained")
    for ax, g in zip(axes, MAP_GENES):
        v = values[:, names.index(f"g:{g}")]
        lim = np.quantile(np.abs(v), 0.99)
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=v, s=0.5, marker="s", cmap="RdBu_r", vmin=-lim,
                        vmax=lim, rasterized=True)  # fmt: skip
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{g} (type-corrected)")
        fig.colorbar(sc, ax=ax, shrink=0.75, label="standardised per region")
    fig.suptitle("Encoder input: type-corrected expression, kernel means (tissue 150 µm, "
                 "lumen 800 µm)", fontsize=17)  # fmt: skip
    print(C.save(fig, "input_maps_final.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
