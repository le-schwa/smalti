"""Copy the tanh renderings of the existing figure scripts into the paper's figures/.

The old file goes to figures/_submitted_backup/ first: under its own name, or with
a ``_siren`` suffix if a file of that name is already there.

    uv run python studies/paper_regen/publish.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import common as C

T = C.OUT / "tanh"
MAP = {
    "curves_ref_examples.png": T / "curves_ref_examples" / "curves_ref_examples.png",
    "curves_ref_blocks.png": T / "curves_ref_blocks" / "curves_ref_blocks.png",
    "host_curves_relative_final_l800.png": T / "curves_final_l800" / "host_curves_relative_final_l800.png",
    "trends_final_l800.png": T / "plots_final_l800" / "trends_final_l800.png",
    "latent_clusters_final_l800.png": T / "plots_final_l800" / "latent_clusters_final_l800.png",
    "curves_g511_lactobacillus.png": T / "curves_g511" / "curves_g511_lactobacillus.png",
    "s3_zones.png": T / "make_figures" / "s3_zones.png",
    "trends_four_types_shared_scale.png": T / "make_figures" / "s3_trends.png",
    "s4_heatmap.png": T / "make_figures" / "s4_heatmap.png",
    "s5_heatmap.png": T / "make_figures" / "s5_heatmap.png",
    "s6_cells.png": T / "make_figures" / "s6_cells.png",
    "s6_microbes.png": T / "make_figures" / "s6_microbes.png",
}


def backup(name: str) -> None:
    target = C.FIG / name
    if not target.exists():
        return
    C.BACKUP.mkdir(exist_ok=True)
    dest = C.BACKUP / name
    if dest.exists():
        if dest.read_bytes() == target.read_bytes():
            return
        dest = C.BACKUP / f"{Path(name).stem}_siren{Path(name).suffix}"
        if dest.exists():
            return
    shutil.copy2(target, dest)


def main() -> None:
    import sys

    names = sys.argv[1:] or list(MAP)
    for name in names:
        src = MAP[name]
        if (C.FIG / name).exists() and (C.FIG / name).read_bytes() == src.read_bytes():
            continue
        backup(name)
        shutil.copy2(src, C.FIG / name)
        print(name, "<-", src.relative_to(C.ROOT))


if __name__ == "__main__":
    main()
