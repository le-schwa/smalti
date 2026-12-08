"""Encoder input from host genes only, version 4 (sigma = 150 µm only).

As version 3 (``build_v3.py``), but the neighbourhood correction works on the
scale of the input: the type shares of the fit cells are smoothed onto the
tissue nodes with the same Gaussian kernel (sd 150 µm, Nadaraya-Watson, cut
at 3 sd) and every channel is regressed (Ridge, alpha 1) on these smoothed
shares only; no shares in 30/60/90 µm discs as predictors. The lumen channels
are built as in version 3 from the corrected cell values (each fit cell
corrected with the same coefficients and its own smoothed shares). The disc
shares (30, 60, 90 µm) are kept in ``aux_v4_s150.npz`` for the checks only.
Outputs ``out/covariates_genes_v4_s150.npz``, ``out/aux_v4_s150.npz``,
``out/build_summary_v4.json``.

    caffeinate -i uv run python studies/genes/build_v4.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B
import build_v2 as B2
import build_v3 as B3

OUT = B.OUT
SIGMA = 150.0


def main() -> None:
    from sklearn.linear_model import Ridge

    t_all = time.perf_counter()
    with np.load(B.REFERENCE) as z:
        xy_nodes = z["xy"]
    adata, rows, cell_xy, types, domain = B.fit_cells()
    names = pd.Index(adata.var_names)
    removed = B.artefact_genes(names)
    for k, pat in B2.EXTRA_ARTEFACTS.items():
        removed[k] = list(names[names.str.contains(pat, regex=True)])
    removed["long (lumen check v1)"] = [g for g in B2.LONG_GENES if g in names]
    drop = set().union(*removed.values())
    keep = np.array([g not in drop for g in names])
    sub = adata[rows][:, keep]
    counts = sub.X.tocsc()
    total = np.asarray(counts.sum(axis=1)).ravel()
    expressed = np.asarray((counts > 0).mean(axis=0)).ravel() >= B2.MIN_SHARE
    genes = list(np.asarray(sub.var_names)[expressed])
    c = counts[:, expressed].toarray().astype(np.float64)
    del adata, sub, counts
    x = np.log1p(1e4 * c / total[:, None])
    r = x - pd.DataFrame(x).groupby(types).transform("mean").to_numpy()
    print(f"{len(rows)} fit cells, {len(genes)} genes", flush=True)

    code = {v: k for k, v in domain.names.items()}
    lab = domain.label_at(xy_nodes)
    tissue, lumen = lab == code["tissue"], lab == code["lumen"]
    kinds = np.unique(types)
    onehot = (types[:, None] == kinds[None, :]).astype(float)
    # features: type shares smoothed with the input's own kernel (Nadaraya-Watson)
    f_nodes, _ = B.tissue_values(xy_nodes[tissue], cell_xy, onehot, SIGMA)
    f_cells, _ = B.tissue_values(cell_xy, cell_xy, onehot, SIGMA)
    f_disc = B3.type_shares(xy_nodes[tissue], cell_xy, onehot)  # 30/60/90 µm, for the checks
    num, den = B3.kernel_mean(xy_nodes[lumen], cell_xy, np.ones((len(cell_xy), 1)), B3.SIGMA_LUMEN)
    with np.load(B.ROOT / "examples" / "ntekas" / "out" / "covariates_geometry.npz") as z:
        gnames = [str(n) for n in z["names"]]
        d_tissue = -z["raw"][:, gnames.index("d_signed")][lumen]
    c_soft = B3.C_SHARE * float(np.median(den[d_tissue <= 20.0]))
    tw = np.log(den + B3.EPS)
    summary = {"genes": genes, "n_genes": len(genes), "removed": {k: len(v) for k, v in removed.items()},
               "c": c_soft, "kernel_sum_lumen_median_near_tissue": c_soft / B3.C_SHARE,
               "n_tissue_nodes": int(tissue.sum()), "n_lumen_nodes": int(lumen.sum())}  # fmt: skip
    for sigma in (SIGMA,):
        t0 = time.perf_counter()
        before, _ = B.tissue_values(xy_nodes[tissue], cell_xy, r, sigma)
        ridge = Ridge(alpha=B3.ALPHA).fit(f_nodes, before)
        after = before - ridge.predict(f_nodes)
        r_clean = r - (f_cells @ ridge.coef_.T)  # per cell: the same coefficients, no intercept
        num, den_l = B3.kernel_mean(xy_nodes[lumen], cell_xy, r_clean, B3.SIGMA_LUMEN)
        lum = num / (den_l + c_soft)[:, None]
        values = np.zeros((len(xy_nodes), len(genes) + 2))
        values[tissue, : len(genes)] = B3.std(after)
        values[lumen, : len(genes)] = B3.std(lum)
        values[lumen, len(genes)] = B3.std(tw)
        values[lumen, len(genes) + 1] = 1.0
        names_out = [f"g:{g}" for g in genes] + ["tissue_weight", "is_lumen"]
        if not np.isfinite(values).all():
            raise ValueError("non-finite values")
        tag = f"s{int(sigma)}"
        path = OUT / f"covariates_genes_v4_{tag}.npz"
        if path.exists():
            raise FileExistsError(f"{path} exists; not overwritten")
        np.savez(path, values=values, names=np.array(names_out), xy=xy_nodes)
        np.savez(OUT / f"aux_v4_{tag}.npz", tissue=tissue, lumen=lumen, before=before, after=after,
                 lumen_raw=lum, f_nodes=f_nodes, f_disc=f_disc, tissue_weight=tw, genes=np.array(genes))  # fmt: skip
        sd_ratio = after.std(axis=0) / np.maximum(before.std(axis=0), 1e-12)
        summary[tag] = {"n_channels": int(values.shape[1]),
                        "sd_after_over_before_median": float(np.median(sd_ratio)),
                        "sd_after_over_before_q10_q90": [float(np.quantile(sd_ratio, 0.1)),
                                                         float(np.quantile(sd_ratio, 0.9))],
                        "r2_in_sample_mean": float(1 - (after.var(axis=0) / before.var(axis=0)).mean())}  # fmt: skip
        print(f"sigma {sigma:g}: {values.shape[1]} channels; sd kept (median) "
              f"{np.median(sd_ratio):.2f}; {time.perf_counter() - t0:.0f} s", flush=True)  # fmt: skip
    (OUT / "build_summary_v4.json").write_text(json.dumps(summary, indent=1))
    print(f"c = {c_soft:.2f}; total {time.perf_counter() - t_all:.0f} s")


if __name__ == "__main__":
    main()
