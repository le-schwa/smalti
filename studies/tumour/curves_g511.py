"""Interaction curves of three microbe pairs, tumour E514 against healthy G511.

phi against the distance in contact diameters ``x = r / (rho_a + rho_b)``
(microbes 2 µm each, so ``rho_a + rho_b = 4`` µm), from 0 to 5; line: mean
over the 5 seed fits of ``run_common.py`` (``--tag _g511``), band: ± 1 sd over
the seeds; red E514, blue G511. Titles: the pair only. Output
``out/curves_g511_lactobacillus.png`` and ``.pdf``.

    uv run python studies/tumour/curves_g511.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def _module(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RC = _module("tumour_run_common", HERE / "run_common.py")
OUT = RC.OUT
TAG = "_g511"
SEEDS = range(5)
SECTIONS = {"GSM9456848": ("E514", "#a4232b"), "GSM9247063": ("G511", "#2f5f98")}
PAIRS = (("Lactobacillus", "Lactobacillus"), ("Lactobacillus", "Clostridium"),
         ("Lactobacillus", "Faecalibaculum"))  # fmt: skip
SIZE_UM = 2.0 + 2.0
X_MAX = 5.0


def curves(gsm: str, r: np.ndarray) -> dict:
    """phi(r) of every pair for every seed: {pair: (seeds, len(r))}."""
    out = {p: [] for p in PAIRS}
    for s in SEEDS:
        sm = RC.load(gsm, s, TAG)
        vocab = list(sm.split.fit.vocab)
        with torch.no_grad():
            phi = np.asarray(sm.model.interaction.profile(r))
        for a, b in PAIRS:
            out[(a, b)].append(phi[:, vocab.index(("microbe", a)), vocab.index(("microbe", b))])
    return {p: np.array(v) for p, v in out.items()}


def main() -> None:
    x = np.linspace(0.0, X_MAX, 201)
    r = x * SIZE_UM
    data = {gsm: curves(gsm, r) for gsm in SECTIONS}
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    for ax, pair in zip(axes, PAIRS):
        for gsm, (name, color) in SECTIONS.items():
            v = data[gsm][pair]
            m, sd = v.mean(axis=0), v.std(axis=0)
            ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.22, lw=0)
            ax.plot(x, m, color=color, lw=2.4, label=name)
        ax.axhline(0, color="0.35", lw=0.9)
        ax.set_title(f"{pair[0]} × {pair[1]}", fontsize=15)
        ax.set_xlim(0, X_MAX)
        ax.set_xlabel(r"$r\,/\,(\rho_a + \rho_b)$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(r"$\varphi$")
    axes[0].legend(frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"curves_g511_lactobacillus.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
