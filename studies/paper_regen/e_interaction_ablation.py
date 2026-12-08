"""Interaction ablation (app:ablation-study) on top of the tanh main model.

Three arms, refitted from scratch on the reference section, seeds 0-2:

- ``full``: the main model (the fits of ``run_final_l800_tanh.py``, not refitted);
- ``no-phi``: phi frozen at 0 throughout fitting (an `EmbeddingInteraction` with an
  all-False ``coef_mask``), hard core kept (8.4 µm for cells);
- ``no-interaction``: phi = 0 and no hard core.

Per fit: PNLL on fit/val/test, the fit-test gap, and the type prediction on the
test part (accuracy, balanced accuracy, cross entropy per block). The ablation
fits are not saved (disk), only ``out/interaction_ablation.csv``.

    caffeinate -i uv run python studies/paper_regen/e_interaction_ablation.py --jobs 3
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import common as C

SEEDS = (0, 1, 2)
ARMS = ("no-phi", "no-interaction")


def metrics(sm) -> dict:
    p = sm.pnll(["fit", "val", "test"])
    out = {f"pnll_{k}": v for k, v in p.items()} | {"gap_fit_test": p["test"] - p["fit"]}
    acc = sm.mark_accuracy("test")
    for block in ("cell", "microbe"):
        for pred in ("model", "base rate"):
            row = acc.loc[(block, "all", pred)]
            tag = block if pred == "model" else f"{block}_base"
            out |= {f"{tag}_acc": float(row.accuracy), f"{tag}_bacc": float(row.balanced_accuracy),
                    f"{tag}_ce": float(row.cross_entropy)}  # fmt: skip
    return out


def fit_arm(arm: str, seed: int) -> dict:
    from evaluate import SUPPORT, load_data
    from run_final_l800_tanh import GeneCovariates

    from smalti import Smalti, set_threads
    from smalti.model import RadialBasis, Saturation
    from smalti.model.interaction import EmbeddingInteraction

    set_threads()
    t0 = time.perf_counter()
    pp, domain, split = load_data()
    basis = RadialBasis.quadratic(90.0, 8)
    vocab = list(pp.vocab)
    mask = np.zeros((basis.n_basis, len(vocab), len(vocab)), dtype=bool)
    inter = EmbeddingInteraction(vocab, basis, saturation=Saturation(3.0, "soft"), coef_mask=mask)
    kw = {"hard_core": None} if arm == "no-interaction" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti(pp, domain, SUPPORT, covariates=GeneCovariates(), split=split, seed=seed,
                    interaction=inter, basis=basis, **kw)  # fmt: skip
        sm.fit()
        out = metrics(sm)
    return {"arm": arm, "seed": seed, "seconds": time.perf_counter() - t0} | out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(args.jobs)))
    C.quiet()
    rows = []
    for s in SEEDS:  # the full model: the saved tanh fits
        sm = C.ref_fits(seeds=(s,))[0]
        rows.append({"arm": "full", "seed": s} | metrics(sm))
    with ProcessPoolExecutor(args.jobs) as ex:
        futs = [ex.submit(fit_arm, a, s) for a in ARMS for s in SEEDS]
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            print(f"  {r['arm']} seed {r['seed']}: {r['seconds']:.0f} s, test {r['pnll_test']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / "interaction_ablation.csv", index=False)
    full = df[df.arm == "full"].set_index("seed")
    for arm in ARMS:
        d = df[df.arm == arm].set_index("seed")
        delta = d.pnll_test - full.pnll_test
        print(f"{arm}: delta test PNLL {delta.mean():+.4f} +- {delta.std():.4f}; "
              f"microbe acc {d.microbe_acc.mean():.3f} (base {full.microbe_base_acc.mean():.3f}), "
              f"delta microbe bacc {(d.microbe_bacc - full.microbe_bacc).mean():+.4f} +- "
              f"{(d.microbe_bacc - full.microbe_bacc).std():.4f}; cell acc {d.cell_acc.mean():.3f}; "
              f"gap {d.gap_fit_test.mean():.3f}")  # fmt: skip
    print(f"full: gap {full.gap_fit_test.mean():.3f}, microbe acc {full.microbe_acc.mean():.3f}, "
          f"cell acc {full.cell_acc.mean():.3f}")  # fmt: skip
    a = (df[df.arm == "no-phi"].set_index("seed").pnll_test - full.pnll_test).mean()
    b = (df[df.arm == "no-interaction"].set_index("seed").pnll_test - full.pnll_test).mean()
    print(f"share of the effect carried by phi: {a / b:.1%}")


if __name__ == "__main__":
    main()
