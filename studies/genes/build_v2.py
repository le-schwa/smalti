"""Encoder input from host genes only, version 2 (section 1).

Everything comes from segmented tissue cells (fit cells of the reference
split only), type-corrected and averaged (not summed). No lumen bins, no read
totals. Outputs with the suffix ``_v2`` in ``out/`` (the files of
``build.py``, version 1, stay as they are).

1a. Genes: the artefact filter of ``build.py`` (mitochondrial, rRNA, snoRNA,
    pseudogenes ``GM<n>`` and ``*-PS<n>``, the 9 lumen-capture genes), the
    small RNAs it missed (`EXTRA_ARTEFACTS`: 5S rRNA ``N-R5S<n>``, vault RNA,
    miRNA), and the
    long genes of axes 1 and 3 of the lumen check of version 1 (`LONG_GENES`);
    then only genes expressed (count > 0) in at least 5 % of the fit cells.
1b. Per fit cell ``x_ig = log(1 + 1e4 count_ig / total_i)`` (``total_i`` over
    the genes after the artefact filter), type-corrected ``r_ig = x_ig -
    mean_{fit cells of type c_i} x_g``.
1c. Tissue nodes: Nadaraya-Watson mean of ``r_i`` over the fit cells,
    Gaussian kernel sd sigma in {100, 150} µm, cut at 3 sigma.
1d. Selection: for sigma = 100 µm, Moran's I of every gene's smoothed values
    at the tissue nodes (rook neighbours on the 20 µm node grid, binary
    weights) and its spatial sd; the 100 genes with the largest Moran's I are
    kept, the same for sigma = 150 µm.
1e. Lumen nodes, the state of the nearby tissue: the same 100 type-corrected
    channels as Nadaraya-Watson means over the fit cells with sd sigma_L =
    300 µm (cut at 3 sigma_L), 0 without a cell in reach; ``tissue_weight =
    log(sum_i K(u - x_i) + 1e-3)`` (``K(0) = 1``) at the lumen nodes, 0 at the
    tissue nodes.
1f. Assembly: every gene channel standardised per region, ``tissue_weight``
    standardised over the lumen nodes (0 in the tissue); channels: the 100
    genes (``g:<gene>``), ``tissue_weight``, ``is_lumen`` (0/1). One file per
    sigma: ``out/covariates_genes_v2_s100.npz``, ``..._s150.npz``.

    caffeinate -i uv run python studies/genes/build_v2.py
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

OUT = B.OUT
SIGMAS = (100.0, 150.0)
SIGMA_LUMEN = 300.0
N_GENES = 100
MIN_SHARE = 0.05
EPS = 1e-3
CHUNK = 1500
#: small RNAs the pattern filter of version 1 missed (5S rRNA genes are named N-R5S<n>)
EXTRA_ARTEFACTS = {"rRNA 5S": r"^N-R5S", "vault RNA": r"^VAULTRC", "miRNA": r"^MIR\d"}
LONG_GENES = ("SGCD", "BLNK", "TTLL7", "SETBP1", "CTNNA3", "NEU2", "TET1", "HIRIP3", "UMPS", "APOH")


def rook_pairs(xy: np.ndarray, spacing: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (i, j), i < j, of nodes that are rook neighbours on the node grid."""
    ij = np.rint((xy - xy.min(axis=0)) / spacing).astype(np.int64)
    key = {(int(a), int(b)): k for k, (a, b) in enumerate(ij)}
    i0, i1 = [], []
    for k, (a, b) in enumerate(ij):
        for da, db in ((1, 0), (0, 1)):
            j = key.get((int(a + da), int(b + db)))
            if j is not None:
                i0.append(k)
                i1.append(j)
    return np.array(i0), np.array(i1)


def morans_i(v: np.ndarray, i0: np.ndarray, i1: np.ndarray) -> np.ndarray:
    """Moran's I per column of ``v`` with binary symmetric weights on the pairs."""
    z = v - v.mean(axis=0)
    n, w_sum = len(v), 2.0 * len(i0)
    num = 2.0 * (z[i0] * z[i1]).sum(axis=0)
    return (n / w_sum) * num / np.maximum((z * z).sum(axis=0), 1e-300)


def main() -> None:
    t_all = time.perf_counter()
    with np.load(B.REFERENCE) as z:
        xy_nodes = z["xy"]
    adata, rows, cell_xy, types, domain = B.fit_cells()
    names = pd.Index(adata.var_names)
    removed = B.artefact_genes(names)
    for k, pat in EXTRA_ARTEFACTS.items():
        removed[k] = list(names[names.str.contains(pat, regex=True)])
    removed["long (lumen check v1)"] = [g for g in LONG_GENES if g in names]
    drop = set().union(*removed.values())
    keep = np.array([g not in drop for g in names])
    sub = adata[rows][:, keep]
    counts = sub.X.tocsc() if hasattr(sub.X, "tocsc") else sub.X
    total = np.asarray(counts.sum(axis=1)).ravel()
    share = np.asarray((counts > 0).mean(axis=0)).ravel()
    expressed = share >= MIN_SHARE
    genes_all = np.asarray(sub.var_names)[expressed]
    counts = counts[:, expressed]
    del adata, sub
    print(f"{len(rows)} fit cells; removed " + ", ".join(f"{k} {len(v)}" for k, v in removed.items())
          + f"; {int(keep.sum())} genes left, {int(expressed.sum())} in >= 5 % of the fit cells",
          flush=True)  # fmt: skip

    code = {v: k for k, v in domain.names.items()}
    lab = domain.label_at(xy_nodes)
    tissue, lumen = lab == code["tissue"], lab == code["lumen"]
    i0, i1 = rook_pairs(xy_nodes[tissue])
    stats = []
    for a in range(0, len(genes_all), CHUNK):  # chunks of genes: the node x gene matrix is large
        c = counts[:, a : a + CHUNK].toarray().astype(np.float64)
        x = np.log1p(1e4 * c / total[:, None])
        r = x - pd.DataFrame(x).groupby(types).transform("mean").to_numpy()
        sm, _ = B.tissue_values(xy_nodes[tissue], cell_xy, r, 100.0)
        stats.append(pd.DataFrame({"gene": genes_all[a : a + CHUNK],
                                   "morans_i": morans_i(sm, i0, i1),
                                   "spatial_sd": sm.std(axis=0)}))  # fmt: skip
        print(f"  Moran's I: {min(a + CHUNK, len(genes_all))} / {len(genes_all)} genes", flush=True)
    stats = pd.concat(stats, ignore_index=True).sort_values("morans_i", ascending=False)
    stats.to_csv(OUT / "morans_i_v2.csv", index=False)
    top = stats.head(N_GENES).reset_index(drop=True)
    genes = list(top.gene)
    cols = [int(np.flatnonzero(genes_all == g)[0]) for g in genes]
    c = counts[:, cols].toarray().astype(np.float64)
    x = np.log1p(1e4 * c / total[:, None])
    r = x - pd.DataFrame(x).groupby(types).transform("mean").to_numpy()

    lumen_r, lumen_w = B.tissue_values(xy_nodes[lumen], cell_xy, r, SIGMA_LUMEN)
    lumen_x, _ = B.tissue_values(xy_nodes[lumen], cell_xy, x, SIGMA_LUMEN)
    tw = np.log(lumen_w + EPS)
    summary = {"removed": {k: len(v) for k, v in removed.items()},
               "genes_after_filter": int(keep.sum()), "genes_expressed_5pct": int(expressed.sum()),
               "n_tissue_nodes": int(tissue.sum()), "n_lumen_nodes": int(lumen.sum()),
               "lumen_nodes_without_cell": int((lumen_w == 0).sum()),
               "top": top.to_dict("records")}  # fmt: skip

    def std(v):
        return (v - v.mean(axis=0)) / np.maximum(v.std(axis=0), 1e-8)

    for sigma in SIGMAS:
        r_nodes, w = B.tissue_values(xy_nodes[tissue], cell_xy, r, sigma)
        x_nodes, _ = B.tissue_values(xy_nodes[tissue], cell_xy, x, sigma)
        values = np.zeros((len(xy_nodes), N_GENES + 2))
        values[tissue, :N_GENES] = std(r_nodes)
        values[lumen, :N_GENES] = std(lumen_r)
        values[lumen, N_GENES] = std(tw)
        values[lumen, N_GENES + 1] = 1.0
        names_out = [f"g:{g}" for g in genes] + ["tissue_weight", "is_lumen"]
        if not np.isfinite(values).all():
            raise ValueError("non-finite values")
        tag = f"s{int(sigma)}"
        path = OUT / f"covariates_genes_v2_{tag}.npz"
        if path.exists():
            raise FileExistsError(f"{path} exists; not overwritten")
        np.savez(path, values=values, names=np.array(names_out), xy=xy_nodes)
        np.savez(OUT / f"aux_v2_{tag}.npz", tissue=tissue, lumen=lumen, r_tissue=r_nodes,
                 x_tissue=x_nodes, r_lumen=lumen_r, x_lumen=lumen_x, tissue_weight=tw,
                 lumen_weight=lumen_w, genes=np.array(genes))  # fmt: skip
        summary[tag] = {"tissue_nodes_without_cell": int((w == 0).sum()),
                        "n_channels": int(values.shape[1])}  # fmt: skip
        print(f"sigma {sigma:g}: {values.shape[1]} channels, {int((w == 0).sum())} tissue nodes "
              f"without a cell; lumen nodes without a cell within {3 * SIGMA_LUMEN:g} µm: "
              f"{int((lumen_w == 0).sum())}", flush=True)  # fmt: skip
    (OUT / "build_summary_v2.json").write_text(json.dumps(summary, indent=1))
    print(top.head(20).round(4).to_string())
    print(f"total {time.perf_counter() - t_all:.0f} s")


if __name__ == "__main__":
    main()
