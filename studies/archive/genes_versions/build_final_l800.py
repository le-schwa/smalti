"""Final gene input with a wider lumen kernel, sd 800 µm (``_final_l800``).

The encoder input of the poster model, as it was built for the poster; it is
the reference for `smalti.pp.expression_field` (``examples/ntekas/genes.py``
gives the same values bit for bit, ``tests/test_release_equivalence.py``).

1. Genes: the filter of versions 3 and 4 (mitochondrial, rRNA including 5S,
   snoRNAs, pseudogenes ``GM<n>`` and ``*-PS<n>``, vault RNAs, miRNAs, the 9
   lumen-capture genes and the 10 long genes of the lumen check), then all
   genes expressed in at least 5 % of the fit cells (114); no further
   selection. ``total_i`` is taken after the filter, before the 5 % step.
2. Per fit cell ``x_ig = log(1 + 1e4 count_ig / total_i)`` and the
   type-corrected ``r_ig = x_ig - mean_{fit cells of type c_i} x_g``.
3. At every node the same computation, ``X_g(u) = sum_i K(u - x_i) r_ig /
   sum_i K(u - x_i)`` over all fit cells (all are tissue cells), a Gaussian
   kernel without a cut-off: sd 150 µm at the tissue nodes, 800 µm at the
   lumen nodes. No lumen bins, no constant, no neighbourhood correction.
4. Input: the 114 gene channels, every gene standardised separately per
   region (mean 0, sd 1). No further channels.

Outputs ``out/covariates_genes_final_l800.npz`` (format of the earlier
covariate files), ``out/aux_final_l800.npz`` and
``out/build_summary_final_l800.json``; an existing covariate file is not
overwritten.

    caffeinate -i uv run python studies/genes/build_final_l800.py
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
SIGMA_TISSUE = 150.0
SIGMA_LUMEN = 800.0


def main() -> None:
    t0 = time.perf_counter()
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

    code = {v: k for k, v in domain.names.items()}
    lab = domain.label_at(xy_nodes)
    tissue, lumen = lab == code["tissue"], lab == code["lumen"]
    num_t, den_t = B3.kernel_mean(xy_nodes[tissue], cell_xy, r, SIGMA_TISSUE)
    num_l, den_l = B3.kernel_mean(xy_nodes[lumen], cell_xy, r, SIGMA_LUMEN)
    if (den_t <= 0).any() or (den_l <= 0).any():
        raise ValueError("a node has zero kernel weight (underflow)")
    xt, xl = num_t / den_t[:, None], num_l / den_l[:, None]
    values = np.zeros((len(xy_nodes), len(genes)))
    values[tissue] = B3.std(xt)
    values[lumen] = B3.std(xl)
    if not np.isfinite(values).all():
        raise ValueError("non-finite values")
    path = OUT / "covariates_genes_final_l800.npz"
    if path.exists():
        raise FileExistsError(f"{path} exists; not overwritten")
    np.savez(path, values=values, names=np.array([f"g:{g}" for g in genes]), xy=xy_nodes)
    np.savez(OUT / "aux_final_l800.npz", tissue=tissue, lumen=lumen, x_tissue=xt, x_lumen=xl,
             weight_tissue=den_t, weight_lumen=den_l, genes=np.array(genes))  # fmt: skip
    summary = {"genes": genes, "n_genes": len(genes), "removed": {k: len(v) for k, v in removed.items()},
               "n_tissue_nodes": int(tissue.sum()), "n_lumen_nodes": int(lumen.sum()),
               "min_kernel_weight_tissue": float(den_t.min()),
               "min_kernel_weight_lumen": float(den_l.min())}  # fmt: skip
    (OUT / "build_summary_final_l800.json").write_text(json.dumps(summary, indent=1))
    print(f"{len(genes)} genes, {int(tissue.sum())} tissue and {int(lumen.sum())} lumen nodes; "
          f"smallest kernel weight: tissue {den_t.min():.3g}, lumen {den_l.min():.3g}; "
          f"{time.perf_counter() - t0:.0f} s")  # fmt: skip


if __name__ == "__main__":
    main()
