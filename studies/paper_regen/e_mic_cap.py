"""Microbial cap (app_scope): the tanh main model with 100,000 instead of 40,000 microbes.

Data: ``data/ntekas/GSM8516368_points_cap100k.parquet`` (st-analysis
``export_points.py --tag cap100k --mic-max 100000``: the cells of the reference,
the 12 most frequent genera + pooled class thinned to 100,000 microbes before
the support filter, 81,784 after). This export has no reference split, so the
split is smalti's random thinning (0.5 / 0.2 / 0.3, seed 0). Model: as
``studies/genes/run_final_l800_tanh.py`` (gene input of the fit cells, tanh
mark net, hard core 8.4 µm), seeds 0-2. Fits are not saved (disk); per fit the
PNLL and I_rel over 1-2 contact diameters of every pair go to
``out/mic_cap100k_strength_seed<k>.csv``. ``--compare`` compares with the
40,000 cap (the tanh reference fits, seeds 0-2) per block: Spearman of the seed
means, share of pairs with the same sign, ratio of median |I_rel|, and pairs at
q < 0.05 over the seeds out of the block total (``out/mic_cap_compare.csv``).

    caffeinate -i uv run python studies/paper_regen/e_mic_cap.py --jobs 3
    uv run python studies/paper_regen/e_mic_cap.py --compare
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import common as C

SEEDS = (0, 1, 2)
DATA = C.ROOT / "data" / "ntekas"
FRACS = {"fit": 0.5, "val": 0.2, "test": 0.3}
WINDOW = (1.0, 2.0)


def load_cap():
    from smalti import Domain, PointPattern
    from smalti.pp import thin

    df = pd.read_parquet(DATA / "GSM8516368_points_cap100k.parquet")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = PointPattern.from_dataframe(df, "x_um", "y_um", "mark", block="block", name="GSM8516368")
        split = thin(pp, FRACS, seed=0)
    with np.load(DATA / "GSM8516368_domain.npz") as z:
        domain = Domain.from_labels(z["labels"], px_um=float(z["px_um"]), origin=tuple(z["origin"]),
                                    names={int(k): v for k, v in json.loads(str(z["names"])).items()},
                                    name="GSM8516368")  # fmt: skip
    return pp, domain, split


def strength(sms) -> pd.DataFrame:
    from smalti import compare

    cells = C.cell_radii()
    vocab = list(sms[0].split.fit.vocab)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compare.interaction_strength(sms, window=WINDOW, sizes=C.sizes_of(vocab, cells),
                                            hard_core=sms[0].hard_core)  # fmt: skip


def fit_one(seed: int) -> dict:
    from evaluate import SUPPORT
    from run_final_l800_tanh import GeneCovariates

    from smalti import Smalti, set_threads

    set_threads()
    t0 = time.perf_counter()
    pp, domain, split = load_cap()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti(pp, domain, SUPPORT, covariates=GeneCovariates(), split=split, seed=seed,
                    hard_core={"cell": C.HARD_CORE_UM})  # fmt: skip
        sm.fit()
    t = strength([sm])
    t.to_csv(C.OUT / f"mic_cap100k_strength_seed{seed}.csv", index=False)
    p = sm.pnll(["fit", "val", "test"])
    return {"seed": seed, "seconds": time.perf_counter() - t0, "n_fit": sm.split.fit.n} | {
        f"pnll_{k}": v for k, v in p.items()}


def compare_caps() -> None:
    from scipy import stats

    from smalti import compare

    C.quiet()
    t40 = strength(C.ref_fits(seeds=SEEDS))
    per = [pd.read_csv(C.OUT / f"mic_cap100k_strength_seed{s}.csv") for s in SEEDS]
    key = ["block_a", "mark_a", "block_b", "mark_b"]
    m100 = pd.concat([p.set_index(key)["mean"] for p in per], axis=1)
    # reproducibility over the seeds of the 100k fits: the same t test as interaction_strength
    mean, sd = m100.mean(axis=1), m100.std(axis=1, ddof=1)
    tval = mean / (sd / np.sqrt(len(SEEDS)))
    p = 2 * stats.t.sf(np.abs(tval), df=len(SEEDS) - 1)
    q = compare._bh(np.asarray(p))
    t100 = pd.DataFrame({"mean_100k": mean, "q_100k": q})
    t40 = t40.set_index(key)[["mean", "q"]].rename(columns={"mean": "mean_40k", "q": "q_40k"})
    j = t40.join(t100, how="inner")
    cnt = C.ref_fits(seeds=(0,))[0].split.fit.counts()
    ok = [cnt.get((ba, ma), 0) >= C.MIN_FIT and cnt.get((bb, mb), 0) >= C.MIN_FIT
          for ba, ma, bb, mb in j.index]  # fmt: skip
    j = j[ok]
    j["kind"] = [f"{ba}-{bb}" for ba, _, bb, _ in j.index]
    rows = []
    for kind, g in j.groupby("kind"):
        rows.append({"block": kind, "n_pairs": len(g),
                     "spearman": stats.spearmanr(g.mean_40k, g.mean_100k).statistic,
                     "pearson": stats.pearsonr(g.mean_40k, g.mean_100k).statistic,
                     "same_sign": float((np.sign(g.mean_40k) == np.sign(g.mean_100k)).mean()),
                     "median_abs_ratio_100k_over_40k": float(g.mean_100k.abs().median() / g.mean_40k.abs().median()),
                     "q<0.05_40k": int((g.q_40k < 0.05).sum()), "q<0.05_100k": int((g.q_100k < 0.05).sum())})  # fmt: skip
    out = pd.DataFrame(rows)
    out.to_csv(C.OUT / "mic_cap_compare.csv", index=False)
    j.reset_index().to_csv(C.OUT / "mic_cap_pairs.csv", index=False)
    print(out.round(3).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    if args.compare:
        compare_caps()
        return
    from smalti import threads_per_process

    os.environ.setdefault("SMALTI_THREADS", str(threads_per_process(args.jobs)))
    rows = []
    todo = [s for s in SEEDS if not (C.OUT / f"mic_cap100k_strength_seed{s}.csv").exists()]
    with ProcessPoolExecutor(max(1, min(args.jobs, len(todo) or 1))) as ex:
        for f in as_completed([ex.submit(fit_one, s) for s in todo]):
            r = f.result()
            rows.append(r)
            print(r, flush=True)
    if rows:
        out = C.OUT / "mic_cap100k_pnll.csv"
        old = pd.read_csv(out) if out.exists() else None
        pd.concat([old, pd.DataFrame(rows)]).to_csv(out, index=False)
    compare_caps()


if __name__ == "__main__":
    main()
