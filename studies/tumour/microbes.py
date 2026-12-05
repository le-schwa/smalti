"""Microbe points with one vocabulary for both sections, built from the raw unmapped reads.

The st-analysis export gives each section its own 12 most frequent genera (the
rest pooled as ``andere``), so genera that dominate one section (Clostridium,
Turicibacter, ... in E514; Duncaniella, Muribaculum, ... in the reference) were
missing from the other side and dropped from the difference. Here, for the
reference GSM8516368 and the tumour section E514 (GSM9456848):

1. Vocabulary: bacterial genera only (``superkingdom == "Bacteria"``; Mus,
   Homo, archaea and viruses are left out) whose share of the bacterial reads
   in the tissue and lumen masks is at least `MIN_SHARE` (1 %) in at least one
   of the two sections; every other bacterial read is ``andere`` (so
   ``andere`` means the same in both sections).
2. Points: one point per (bin, mark) with at least one read, at the bin's
   position, for the bins whose pixel lies in the tissue or the lumen of the
   section's domain (as the support filter of the export).
3. Split: every bin goes to fit / val / test with probabilities 0.5 / 0.2 /
   0.3 (seed 0), all marks of a bin together.
4. Stratified thinning: at most `CAP` points per mark and section, drawn
   uniformly (seed 0); a mark with fewer points is kept completely, so rare
   genera are not lost. The keep probability of every mark is recorded; the
   points carry no weights (the pseudolikelihood does not use them), so the
   trend of a thinned genus is that of its thinned density and its interaction
   is estimated on the thinned pattern.

The cells are those of ``data/ntekas/<gsm>_points_ref.parquet`` (with their
``part_ref``), unchanged. Outputs per section ``out/points_common<tag>_<gsm>.parquet``
(columns as the export: ``x_um, y_um, block, mark, part_ref``) and
``out/microbe_marks<tag>_<gsm>.csv`` (raw points, kept points, keep probability,
reads per mark), and ``out/common_genera<tag>.csv`` (reads and shares of every
genus of the vocabulary in both sections).

    caffeinate -i uv run python studies/tumour/microbes.py
    caffeinate -i uv run python studies/tumour/microbes.py --sections GSM9247063 GSM9456848 --tag _g511
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
DATA = ROOT / "data" / "ntekas"
UNMAP = {"GSM8516368": ROOT / "data" / "raw" / "GSE277197" / "GSM8516368_adata_unmap.h5ad",
         "GSM9456848": ROOT.parent / "st-analysis" / "data" / "raw" / "GSE316608"
         / "GSM9456848_E514_unmap.h5ad",
         "GSM9247063": ROOT.parent / "st-analysis" / "data" / "raw" / "GSE308507"
         / "GSM9247063_G511_adata_unmap.h5ad"}  # fmt: skip
#: the default comparison: reference GSM8516368 and tumour E514 (tag ""); the
#: workshop comparison is ``--sections GSM9247063 GSM9456848 --tag _g511`` (healthy G511)
SECTIONS = ("GSM8516368", "GSM9456848")
MIN_SHARE = 0.01
CAP = 3000
OTHER = "andere"
PARTS = ("fit", "val", "test")
FRACS = (0.5, 0.2, 0.3)


def domain(gsm: str):
    from smalti import Domain

    with np.load(DATA / f"{gsm}_domain.npz") as z:
        return Domain.from_labels(z["labels"], px_um=float(z["px_um"]), origin=tuple(z["origin"]),
                                  names={int(k): v for k, v in json.loads(str(z["names"])).items()},
                                  name=gsm)  # fmt: skip


def raw(gsm: str):
    """Bins in tissue or lumen: coordinates, CSR rows of reads, and the taxa table."""
    import anndata
    import h5py
    from scipy import sparse

    a = anndata.read_h5ad(UNMAP[gsm], backed="r")
    var = a.var[["superkingdom", "genus"]].astype(str).reset_index(drop=True)
    xy = np.asarray(a.obsm["spatial"], dtype=np.float64)
    with h5py.File(UNMAP[gsm], "r") as h:
        x = h["X"]
        if x.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("expected a CSR matrix")
        m = sparse.csr_matrix((x["data"][:], x["indices"][:], x["indptr"][:]),
                              shape=tuple(x.attrs["shape"]))  # fmt: skip
    dom = domain(gsm)
    code = {v: k for k, v in dom.names.items()}
    lab = dom.label_at(xy)
    keep = np.isin(lab, [code["tissue"], code["lumen"]])
    return xy[keep], m[keep], var


def vocabulary(raws: dict) -> pd.DataFrame:
    rows = {}
    for gsm, (_, m, var) in raws.items():
        reads = np.asarray(m.sum(axis=0)).ravel()
        bac = var.superkingdom.eq("Bacteria") & ~var.genus.isin(["nan", "", "None"])
        rows[gsm] = pd.Series(reads[bac.to_numpy()], index=var.genus[bac]).groupby(level=0).sum()
    tab = pd.DataFrame(rows).fillna(0).astype(int)
    share = tab / tab.sum()
    tab = tab.join(share.add_prefix("share_"))
    tab["in_vocabulary"] = (share >= MIN_SHARE).any(axis=1)
    return tab.sort_values(f"share_{list(raws)[-1]}", ascending=False)


def points(
    gsm: str, xy, m, var, genera: list[str], seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One point per (bin, mark), split by bin, thinned to at most CAP per mark."""
    from scipy import sparse

    marks = list(genera) + [OTHER]
    col_mark = np.full(len(var), -1)
    is_bac = var.superkingdom.eq("Bacteria").to_numpy()
    lookup = {g: k for k, g in enumerate(genera)}
    for j, (bac, g) in enumerate(zip(is_bac, var.genus)):
        if bac:
            col_mark[j] = lookup.get(g, len(genera))
    keep_cols = np.flatnonzero(col_mark >= 0)
    onehot = sparse.csr_matrix((np.ones(len(keep_cols)), (keep_cols, col_mark[keep_cols])),
                               shape=(len(var), len(marks)))  # fmt: skip
    per_mark = (m @ onehot).tocoo()  # bins x marks, reads
    rng = np.random.default_rng(seed)
    part_of_bin = rng.choice(len(PARTS), size=m.shape[0], p=FRACS)
    df = pd.DataFrame({"x_um": xy[per_mark.row, 0], "y_um": xy[per_mark.row, 1], "block": "microbe",
                       "mark": np.array(marks)[per_mark.col], "reads": per_mark.data,
                       "part_ref": np.array(PARTS)[part_of_bin[per_mark.row]]})  # fmt: skip
    stats, kept = [], []
    thin = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    for mark, g in df.groupby("mark", sort=False):
        n = len(g)
        take = g if n <= CAP else g.iloc[np.sort(thin.choice(n, CAP, replace=False))]
        kept.append(take)
        stats.append({"mark": mark, "points_raw": n, "points_kept": len(take),
                      "keep_prob": len(take) / n, "reads": int(g.reads.sum())})  # fmt: skip
    mic = pd.concat(kept).drop(columns="reads")
    stats = pd.DataFrame(stats).set_index("mark").reindex(marks).fillna(0)
    return mic, stats


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sections", nargs=2, default=list(SECTIONS))
    ap.add_argument("--tag", default="", help="suffix of the output names, e.g. _g511")
    args = ap.parse_args()
    sections, tag = tuple(args.sections), args.tag
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    raws = {gsm: raw(gsm) for gsm in sections}
    vocab = vocabulary(raws)
    vocab.to_csv(OUT / f"common_genera{tag}.csv")
    genera = list(vocab.index[vocab.in_vocabulary])
    print(f"{len(genera)} genera with a share >= {MIN_SHARE:.0%} in at least one section: {genera}")
    for gsm, (xy, m, var) in raws.items():
        mic, stats = points(gsm, xy, m, var, genera)
        cells = pd.read_parquet(DATA / f"{gsm}_points_ref.parquet")
        cells = cells[cells.block == "cell"][["x_um", "y_um", "block", "mark", "part_ref"]]
        out = pd.concat([cells, mic], ignore_index=True)
        path = OUT / f"points_common{tag}_{gsm}.parquet"
        if path.exists():
            raise FileExistsError(f"{path} exists; not overwritten")
        out.to_parquet(path, index=False)
        stats.to_csv(OUT / f"microbe_marks{tag}_{gsm}.csv")
        print(f"{gsm}: {len(cells)} cells, {len(mic)} microbe points "
              f"({int(stats.points_raw.sum())} before thinning)")  # fmt: skip
        print(
            stats.astype({"points_raw": int, "points_kept": int, "reads": int}).round(3).to_string()
        )
    print(f"{time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
