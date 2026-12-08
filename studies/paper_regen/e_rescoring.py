"""Rescoring control of the interaction ablation (app_ablation).

The full tanh fit (seeds 0-2) scored with the interaction switched off at
evaluation only, no refit: every pair pinned to 0 at all basis centres
(`Smalti.pin`), so phi = 0 and the interaction sum S = 0; the hard core stays.
Type prediction on the test part (cells, microbes) and the test PNLL, next to
the refitted phi = 0 arm of ``e_interaction_ablation.py``. Table
``out/rescoring_control.csv``.

    uv run python studies/paper_regen/e_rescoring.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import common as C

SEEDS = (0, 1, 2)


def scores(sm) -> dict:
    acc = sm.mark_accuracy("test")
    out = {"pnll_test": sm.pnll(["test"])["test"]}
    for block in ("cell", "microbe"):
        row = acc.loc[(block, "all", "model")]
        out |= {f"{block}_acc": float(row.accuracy), f"{block}_bacc": float(row.balanced_accuracy),
                f"{block}_ce": float(row.cross_entropy)}  # fmt: skip
    return out


def main() -> None:
    C.quiet()
    rows = []
    for s in SEEDS:
        sm = C.ref_fits(seeds=(s,))[0]
        rows.append({"arm": "full", "seed": s} | scores(sm))
        vocab = list(sm.split.fit.vocab)
        centres = [float(c) for c in sm.basis.centres]
        pins = [(a, b, c, 0.0) for i, a in enumerate(vocab) for b in vocab[i:] for c in centres]
        sm.pin(pins)
        theta = sm.model.interaction.theta()
        assert float(theta.abs().max()) < 1e-6, "phi is not 0 after pinning"
        rows.append({"arm": "rescored (S = 0 at evaluation)", "seed": s} | scores(sm))
        print(f"seed {s} done", flush=True)
    df = pd.DataFrame(rows)
    abl = pd.read_csv(C.OUT / "interaction_ablation.csv")
    abl = abl[abl.arm == "no-phi"].assign(arm="refit (phi = 0 throughout fitting)")
    cols = ["arm", "seed", "pnll_test", "cell_acc", "cell_bacc", "cell_ce", "microbe_acc", "microbe_bacc",
            "microbe_ce"]  # fmt: skip
    df = pd.concat([df, abl[[c for c in cols if c in abl]]], ignore_index=True)
    df.to_csv(C.OUT / "rescoring_control.csv", index=False)
    print(df.groupby("arm", sort=False)[cols[2:]].agg(["mean", "std"]).round(4).T.to_string())


if __name__ == "__main__":
    main()
