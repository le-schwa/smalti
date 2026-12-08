"""sat = 3: metrics and curves of the existing main fits, in the format of ``fits.py``.

E514 / G511: ``studies/tumour/out/fits_common_tanh/`` (seeds 0-4); reference:
``studies/genes/out/fits_final_l800_tanh/`` (seeds 0-4). Nothing is refitted.

    uv run python studies/sat_sweep/sat3.py
"""

from __future__ import annotations

import warnings

import pandas as pd

import fits as F


def path(sec: str, seed: int):
    if sec == "ref":
        return F.ROOT / "studies" / "genes" / "out" / "fits_final_l800_tanh" / f"Genes_final_l800_tanh_seed{seed}.pt"
    return F.ROOT / "studies" / "tumour" / "out" / "fits_common_tanh" / f"{F.GSM[sec]}_common_g511_seed{seed}.pt"


def main() -> None:
    from smalti import Smalti, compare

    rows = []
    F.FITS.mkdir(parents=True, exist_ok=True)
    for sec in F.SECTIONS:
        for seed in F.SEEDS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sm = Smalti.load(path(sec, seed))
            out = F.FITS / f"{F.tag(sec, 3.0, seed)}_curves.parquet"
            if not out.exists():
                compare.curves(sm).to_parquet(out)
            rows.append({"section": sec, "sat": 3.0, "seed": seed,
                         "best_epoch": int(sm.trace_.epoch[sm.trace_.best].iloc[0])} | F.metrics(sm))  # fmt: skip
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(F.HERE / "out" / "fits_sat3.csv", index=False)


if __name__ == "__main__":
    main()
