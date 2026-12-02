"""Reference fits that a faster fit must reproduce, and the profiling of a training step.

Two short fits on the Ntekas section (reference split, seed 0), as the scale
study builds them (``studies/scales/run.py``):

- ``latent``: Latent-rec without the density channels, ``LATENT_DEFAULTS``,
  ``trend_scale_um=150``, ``R = 90`` µm;
- ``region``: Region, ``R = 90`` µm.

Each runs 30 epochs with a shortened PNLL ramp (``Ramp(5, 10, 1.0)``, the same
in every run) and without early stopping, so the PNLL acts within the 30
steps. ``--write`` stores the trace (``nll_fit`` or the loss terms, and
``nll_val``, per epoch) and the final parameters in ``benchmarks/out/fit_regression/``;
``tests/test_fit_regression.py`` (slow) refits and compares: the PNLL per
epoch (``nll_fit`` or ``pnll``, and ``nll_val``) to 1e-8 relative, the other
loss terms to 1e-6 absolute, the parameters to 1e-6.

    uv run python benchmarks/fit_regression.py --write
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out" / "fit_regression"
sys.path.insert(0, str(ROOT / "studies" / "scales"))
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))

EPOCHS = 30
KINDS = ("latent", "region")


def build(kind: str):
    import run as scales  # studies/scales/run.py

    return scales.build("L" if kind == "latent" else "R", 90.0, 0,
                        150.0 if kind == "latent" else None)  # fmt: skip


def reference_fit(kind: str):
    """``(trace, state_dict, seconds)`` of the reference fit."""
    from smalti.model import Ramp

    sm = build(kind)
    kw = {"early_stopping": False}
    if kind == "latent":
        kw |= {"pp_weight": Ramp(warmup=5, ramp=10, weight=1.0), "select_from": 15}
    t0 = time.perf_counter()
    trace = sm.fit(EPOCHS, **kw)
    sec = time.perf_counter() - t0
    state = {k: v.detach().clone() for k, v in sm.model.state_dict().items()}
    return trace, state, sec


def path(kind: str) -> Path:
    return OUT / f"{kind}.pt"


def write() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        trace, state, sec = reference_fit(kind)
        torch.save({"trace": trace.to_dict("list"), "state": state, "seconds": sec}, path(kind))
        print(f"{kind}: {EPOCHS} epochs in {sec:.1f} s, final nll_val {trace.nll_val.iloc[-1]:.6f}")


def compare(kind: str) -> dict:
    """Refit and compare with the stored reference; the largest deviations."""
    ref = torch.load(path(kind), weights_only=False)
    trace, state, sec = reference_fit(kind)
    rt = pd.DataFrame(ref["trace"])
    out = {"seconds": sec, "seconds_ref": ref["seconds"]}
    # the PNLL per epoch (nll_fit or pnll, and nll_val) relative; the other loss
    # terms absolute (calib and smooth_lambda pass close to 0, where a relative
    # difference says nothing)
    pnll_cols = [c for c in ("nll_fit", "pnll", "nll_val") if c in rt]
    other = [c for c in rt.columns if c not in (*pnll_cols, "epoch", "best", "alpha")]
    out["trace_rel"] = max(float(np.max(np.abs(trace[c].to_numpy(float) - rt[c].to_numpy(float))
                                        / np.abs(rt[c].to_numpy(float)))) for c in pnll_cols)  # fmt: skip
    out["other_terms_abs"] = max((float(np.max(np.abs(trace[c].to_numpy(float)
                                                       - rt[c].to_numpy(float))))
                                  for c in other), default=0.0)  # fmt: skip
    out["param_abs"] = max(float((state[k] - v).abs().max()) for k, v in ref["state"].items()
                           if v.dtype.is_floating_point)  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if args.write:
        write()
    else:
        for kind in KINDS:
            print(kind, compare(kind))


if __name__ == "__main__":
    main()
