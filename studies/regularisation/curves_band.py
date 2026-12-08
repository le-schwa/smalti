"""Mean fitted curve over the 10 patterns with a band of the spread, per variant.

For a few variants of the study, every pattern is refitted and ``phi_hat(r)``
of every pair kept (``out/curves_all.npz``, cached). The figure
``out/curves_band_<kind>.png`` shows per pair the truth and, per variant, the
mean over the patterns with a band of ± 1 sd (the spread between the
patterns), from r0 on:

    a  early stopping (default)
    c  no penalty, last epoch
    e  group 3.16, last epoch            (best fixed strength without mask)
    j  hard-core mask, last epoch
    k  hard-core mask + group 3.16, last epoch

    uv run python studies/regularisation/curves_band.py --jobs 8
"""

from __future__ import annotations

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from run import KINDS, OUT, R_ALL, T, pattern, read_fits

from smalti import Smalti
from smalti.pl import CATEGORICAL, TEXT

LAST = {"early_stopping": False}
VARIANTS = {
    "a": ("early stopping (default)", {}, {}),
    "c": ("no penalty, last epoch", {}, LAST),
    "e": ("group 3.16", {"group": 3.162}, LAST),
    "j": ("hard-core mask", {"mask_hard_core": "centre"}, LAST),
    "k": ("mask + group 3.16", {"mask_hard_core": "centre", "group": 3.162}, LAST),
}
COLORS = dict(zip(VARIANTS, CATEGORICAL))
CACHE = OUT / "curves_all.npz"


def _curves(seed: int, kind: str, variant: str) -> np.ndarray:
    """(r, T, T) phi_hat of one fit."""

    from smalti import set_threads

    set_threads(default=1)  # SMALTI_THREADS, if set
    _, strengths, opts = VARIANTS[variant]
    sim, _, _ = pattern(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti(sim, T.domain, support=T.SUPPORT, hard_core={"cell": T.R0},
                    interaction=kind, basis=T.basis,  # the basis of the truth
                    **strengths)  # fmt: skip
    sm.fit(**opts)
    return sm.model.interaction.profile(R_ALL)


def all_curves(seeds: list[int], jobs: int) -> dict:
    """``{(kind, variant): (patterns, r, T, T)}``, from the cache if it has every fit."""
    keys = [(k, v) for k in KINDS for v in VARIANTS]
    if CACHE.exists():
        with np.load(CACHE) as z:
            if list(z["seeds"]) == seeds and all(f"{k}__{v}" in z for k, v in keys):
                return {(k, v): z[f"{k}__{v}"] for k, v in keys}
    tasks = [(s, k, v) for k, v in keys for s in seeds]
    with ProcessPoolExecutor(max(jobs, 1)) as ex:
        res = list(ex.map(_curves, *zip(*tasks)))
    out = {}
    for n, key in enumerate(keys):
        out[key] = np.stack(res[n * len(seeds) : (n + 1) * len(seeds)])
    np.savez(CACHE, seeds=seeds, **{f"{k}__{v}": a for (k, v), a in out.items()})
    return out


def plot(curves: dict, kind: str) -> None:
    """One row per variant, one column per pair (signal pairs first), y shared per column."""
    truth = T.make_truth().profile(R_ALL)
    idx = {m: i for i, m in enumerate(T.MARKS)}
    pairs = T.SIGNAL + T.NULL
    n_pat = next(iter(curves.values())).shape[0]
    fig, axes = plt.subplots(len(VARIANTS), len(pairs), figsize=(2.6 * len(pairs), 2.0 * len(VARIANTS)),
                             layout="constrained", sharex=True, sharey="col")  # fmt: skip
    for row, (v, (label, _, _)) in enumerate(VARIANTS.items()):
        for col, (a, b) in enumerate(pairs):
            ax = axes[row, col]
            i, j = idx[a], idx[b]
            phi = curves[(kind, v)][:, :, i, j]  # (patterns, r)
            mean, sd = phi.mean(axis=0), phi.std(axis=0, ddof=1)
            ax.axhline(0, color="0.7", lw=0.6)
            ax.fill_between(R_ALL, mean - sd, mean + sd, color=COLORS[v], alpha=0.25, lw=0)
            ax.plot(R_ALL, mean, color=COLORS[v], lw=1.6)
            ax.plot(R_ALL, truth[:, i, j], color=TEXT, lw=1.3, ls="--")
            ax.grid(alpha=0.3, lw=0.5)
            ax.tick_params(labelsize=7)
            if row == 0:
                kind_of = "signal" if (a, b) in T.SIGNAL else "null"
                ax.set_title(f"{a} × {b} ({kind_of})", fontsize=9)
            if col == 0:
                ax.set_ylabel(label, fontsize=8, color=COLORS[v])
            if row == len(VARIANTS) - 1:
                ax.set_xlabel("r (µm)", fontsize=8)
    fig.suptitle(f"{kind}: mean fitted φ(r) over {n_pat} simulated patterns (line), ± 1 sd between "
                 "the patterns (band), truth dashed; from r0 = 6 µm on", fontsize=10)  # fmt: skip
    fig.savefig(OUT / f"curves_band_{kind}.png", dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    seeds = sorted(int(s) for s in read_fits().pattern.unique())
    curves = all_curves(seeds, args.jobs)
    for kind in KINDS:
        plot(curves, kind)
    print(f"wrote {OUT / 'curves_band_<kind>.png'}")


if __name__ == "__main__":
    main()
