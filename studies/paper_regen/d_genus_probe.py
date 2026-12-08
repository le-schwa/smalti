"""D (app_ablation, after tab:genus_knn): genus probes on smalti's tanh reference fits.

Where does genus information sit, if anywhere? Probes on the test part of the
reference section, microbe reads only, 13 classes (12 genera + ``andere``),
trained on the fit part, model selection / early stopping on the val part.
Port of st-analysis ``scripts/run_mark_ablation.py`` (rungs ``x-direct``,
``reads-only``, ``depth-only``, ``x+reads`` and the label-permuted null) to the
reference data of smalti (``examples/ntekas/evaluate.py`` ``load_data``) and to
the tanh fits ``studies/genes/out/fits_final_l800_tanh`` (seeds 0-2).

(i)   z probe: multinomial logistic regression on the posterior mean of the
      latent field at the read's node, shared and microbe-private columns (the
      32 columns the microbe mark head reads), per fit seed.
(ii)  logistic regression on the encoder input X at the read's node (the
      covariates the encoder reads, ``Latent.x``), without z.
(iii) MLP (2 x 64, ReLU, dropout 0.2, Adam, best epoch on val CE; the MLP of
      ``d_genus_baselines.py``) on X, seeds 0-2.
(iv)  read-level features, definitions of ``read_features`` in
      ``run_mark_ablation.py``, recomputed from the raw Kraken2 unmap object of
      st-analysis: ``log1p_n_reads`` (reads of the point's (bin, taxon) pair),
      ``log1p_bin_reads`` (microbial reads of the 2-µm bin), ``log1p_bin_taxa``
      (number of distinct microbial taxa in the bin, Kraken2 taxon ids),
      ``rel_abund``, ``log1p_bin_umi`` (total counts of the bin) and
      ``mic_frac``. Also the three named ones alone, and with the bin richness
      counted in distinct resolved genera instead of taxon ids.
(v)   sequencing depth: ``depth-only`` of the old script (n_reads, bin_reads,
      bin_umi), and bin_umi / bin_reads / n_reads alone.
(vi)  (iv) + X.
(vii) class-balanced logistic regression on (vi): C chosen on val balanced
      accuracy, then refitted on 20 permutations of the fit labels.

Logistic regressions: standardised features (fit part), C from
{1e-3, 1e-2, 1e-1, 1, 10} by val CE (val balanced accuracy for the balanced
ones). Nothing is selected on the test part.

    cd smalti && OMP_NUM_THREADS=2 caffeinate -i uv run python studies/paper_regen/d_genus_probe.py
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from anndata.io import read_elem
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from d_genus_baselines import (  # noqa: E402
    EPS, FITS, MLP, OUT, ROOT, SEEDS, Params, fit, microbe_data, scores, test_proba)

from smalti import Smalti  # noqa: E402
from smalti.tl import _latent_term  # noqa: E402

CSV = OUT / "genus_probe.csv"
UNMAP = (ROOT.parent / "st-analysis" / "data" / "raw" / "GSE277197"
         / "GSM8516368_adata_unmap.h5ad")  # fmt: skip
TOP_GENERA, N_MIC_MAX, MIC_SEED = 12, 40_000, 0  # GSM8516368_meta_ref.json
KINGDOMS = ("Bacteria", "Archaea")
C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
N_PERM = 20


# -- read-level features ---------------------------------------------------------- #
def read_features(xy: np.ndarray, labels: list[str]) -> pd.DataFrame:
    """Read-level features of the reference microbe reads, in their order.

    Rebuilds ``st_analysis.neural_cox.microbe_points(top_k=12,
    taxon_level="genus", n_max=40000, seed=0, drop_unresolved=True,
    reads_mode="weighted")`` from the unmap object (same pair order and draw),
    so every point keeps the read count of its own (bin, taxon id) pair, and
    matches the reference reads (a support-filtered subset, order kept) as a
    subsequence on (x, y, genus).
    """
    with h5py.File(UNMAP, "r") as f:
        bxy = f["obsm/spatial"][:].astype(np.int32)
        umi = f["obs/total_counts"][:].astype(np.float64)
        var = read_elem(f["var"])
        shape = tuple(int(v) for v in f["X"].attrs["shape"])
        X = sp.csr_matrix((f["X/data"][:].astype(np.float32), f["X/indices"][:].astype(np.int32),
                           f["X/indptr"][:].astype(np.int64)), shape=shape)  # fmt: skip
    is_mic = var["superkingdom"].astype(str).isin(KINGDOMS).to_numpy()
    Xm = X[:, is_mic].tocsc()
    del X
    tax = var[is_mic].reset_index(drop=True)
    per_taxon = np.diff(Xm.indptr)

    # missing genus -> "nan" as in st-analysis (pandas' str dtype would keep it missing)
    raw = np.array([str(v) if pd.notna(v) else "nan" for v in tax["genus"]], dtype=object)
    resolved = ~np.isin(raw, ("nan", "None", ""))
    label_of_taxon = np.where(resolved, raw, "andere")
    counts = pd.Series(per_taxon[resolved], index=label_of_taxon[resolved]).groupby(level=0).sum()
    keep = set(counts.sort_values(ascending=False).head(TOP_GENERA).index)
    taxon_of_pair = np.repeat(np.arange(Xm.shape[1]), per_taxon)
    label = np.where(np.isin(label_of_taxon[taxon_of_pair], list(keep)),
                     label_of_taxon[taxon_of_pair], "andere")  # fmt: skip
    bin_idx, reads = Xm.indices, Xm.data.astype(np.float64)
    ok = resolved[taxon_of_pair]
    bin_idx, label, reads = bin_idx[ok], label[ok], reads[ok]
    sel = np.random.default_rng(MIC_SEED).choice(len(bin_idx), size=N_MIC_MAX, replace=False)
    bin_idx, label, reads = bin_idx[sel], label[sel], reads[sel]

    # bin-level channels (all microbial taxa of the bin)
    bin_reads = np.asarray(Xm.sum(axis=1)).ravel()
    bin_taxa = np.asarray((Xm > 0).sum(axis=1)).ravel().astype(float)
    pair_bin = Xm.indices[resolved[taxon_of_pair]]
    pair_genus = pd.factorize(raw[taxon_of_pair][resolved[taxon_of_pair]])[0].astype(np.int64)
    uniq = np.unique(pair_bin.astype(np.int64) * (pair_genus.max() + 1) + pair_genus)
    bin_genera = np.bincount(uniq // (pair_genus.max() + 1), minlength=Xm.shape[0]).astype(float)

    # match the reference reads as a subsequence of the 40,000 drawn pairs
    pxy = bxy[bin_idx].astype(float)
    take, j = np.empty(len(xy), dtype=np.int64), 0
    for i in range(len(xy)):
        while j < len(sel) and not (pxy[j, 0] == xy[i, 0] and pxy[j, 1] == xy[i, 1]
                                    and label[j] == labels[i]):  # fmt: skip
            j += 1
        if j == len(sel):
            raise RuntimeError(f"reference read {i} not found in the rebuilt microbe points")
        take[i], j = j, j + 1
    b, n = bin_idx[take], reads[take]
    br = bin_reads[b]
    print(f"read features: {len(take):,} reads matched of {len(sel):,} drawn; "
          f"{100 * np.mean(n <= 1):.1f}% single-read pairs", flush=True)
    return pd.DataFrame({
        "log1p_n_reads": np.log1p(n),
        "log1p_bin_reads": np.log1p(br),
        "log1p_bin_taxa": np.log1p(bin_taxa[b]),
        "rel_abund": n / np.maximum(br, 1.0),
        "log1p_bin_umi": np.log1p(umi[b]),
        "mic_frac": br / np.maximum(umi[b], 1.0),
        "log1p_bin_genera": np.log1p(bin_genera[b]),
    })  # fmt: skip


# -- probes ----------------------------------------------------------------------- #
def _proba(m, X, n_types) -> np.ndarray:
    q = np.zeros((len(X), n_types))
    q[:, m.classes_] = m.predict_proba(X)
    return q


def _n_pred(prob) -> int:
    return int(len(np.unique(prob.argmax(axis=1))))


def logreg(F, y, parts, n_types, balanced=False, perms=0):
    """Logistic regression, C by val CE (val balanced accuracy if ``balanced``)."""
    fm, vm, tm = (parts == k for k in ("fit", "val", "test"))
    sc = StandardScaler().fit(F[fm])
    Xf, Xv, Xt = sc.transform(F[fm]), sc.transform(F[vm]), sc.transform(F[tm])
    cw = "balanced" if balanced else None
    best = None
    for C in C_GRID:
        m = LogisticRegression(C=C, max_iter=3000, class_weight=cw).fit(Xf, y[fm])
        sv = scores(_proba(m, Xv, n_types), y[vm], n_types)
        key = -sv["balanced_accuracy"] if balanced else sv["ce_test"]
        if best is None or key < best[0]:
            best = (key, C, m)
    _, C, m = best
    p = _proba(m, Xt, n_types)
    out = {**scores(p, y[tm], n_types), "n_pred_classes": _n_pred(p), "C": C}
    null = []
    for rep in range(perms):
        yp = np.random.default_rng(rep).permutation(y[fm])
        mp = LogisticRegression(C=C, max_iter=3000, class_weight=cw).fit(Xf, yp)
        pp = _proba(mp, Xt, n_types)
        null.append({**scores(pp, y[tm], n_types), "n_pred_classes": _n_pred(pp), "rep": rep})
    return out, null


def mlp(F, y, parts, n_types, seed):
    fm = parts == "fit"
    mu, sd = F[fm].mean(axis=0), F[fm].std(axis=0)
    x = torch.as_tensor(((F - mu) / np.maximum(sd, 1e-9)).astype(np.float32))
    yt = torch.as_tensor(y, dtype=torch.long)
    masks = {k: torch.as_tensor(parts == k) for k in ("fit", "val", "test")}
    p = replace(Params(), seed=seed)
    model = MLP(x.shape[1], n_types, p)
    ep = fit(model, x, yt, None, masks, p)
    prob = test_proba(model, x, None, masks["test"])
    return {**scores(prob, y[parts == "test"], n_types), "n_pred_classes": _n_pred(prob),
            "best_epoch": ep}  # fmt: skip


# -- fits ------------------------------------------------------------------------- #
@torch.no_grad()
def fit_inputs(xy):
    """Per seed: z (posterior mean at the read's node, shared + private); X (seed 0)."""
    zs, x_enc, names = {}, None, None
    for s in SEEDS:
        sm = Smalti.load(FITS / f"Genes_final_l800_tanh_seed{s}.pt")
        sm.model.eval()
        term = _latent_term(sm)
        node = term.provide(None, xy)["node"]
        mu = term.posterior_mean()
        lo, hi = term._private_cols["microbe"]
        assert (lo, hi) == (term.latent_dim, mu.shape[1]), (lo, hi, mu.shape)
        zs[s] = mu[node]
        x = term.x.cpu().numpy()[node]
        if x_enc is None:
            x_enc, names = x, list(term.covariates.names)
            assert np.allclose(term.covariates.values, term.x.cpu().numpy())
        elif not np.array_equal(x, x_enc):
            raise RuntimeError(f"encoder input of seed {s} differs from seed {SEEDS[0]}")
        print(f"seed {s}: z {mu.shape[1]} columns ({term.latent_dim} shared, "
              f"{hi - lo} microbe-private), X {x.shape[1]} channels", flush=True)
        del sm
    return zs, x_enc, names


def main() -> None:
    warnings.simplefilter("ignore")
    t0 = time.perf_counter()
    xy, y, parts, types, _, _ = microbe_data()
    n_types = len(types)
    print(f"{len(y):,} reads, {n_types} classes; "
          + "  ".join(f"{k}: {int((parts == k).sum()):,}" for k in ("fit", "val", "test")), flush=True)

    yt = y[parts == "test"]
    freq = np.bincount(y[parts == "fit"], minlength=n_types) / (parts == "fit").sum()
    base = scores(np.tile(np.maximum(freq, EPS), (len(yt), 1)), yt, n_types)
    print(f"base rate: CE {base['ce_test']:.4f} acc {base['accuracy']:.4f}", flush=True)

    rf = read_features(xy, [types[c] for c in y])
    zs, X, xnames = fit_inputs(xy)

    rows = [{"model": "base rate (fit part)", "seed": -1, **base, "n_pred_classes": 1,
             "features": "-"}]  # fmt: skip
    # the fits' own mark predictions, from d_genus_baselines (tab:genus_knn)
    ref = pd.read_csv(OUT / "genus_baselines_per_seed.csv")
    for name, new in (("joint point process, p(c|u)", "mark head of the fit, p(c|u)"),
                      ("joint point process, p(c|u,x)", "full model, p(c|u,x)")):
        for _, r in ref[ref.model == name].iterrows():
            rows.append({"model": new, "seed": int(r.seed), "ce_test": r.ce_test,
                         "accuracy": r.accuracy, "balanced_accuracy": r.balanced_accuracy,
                         "n_test": int(r.n_test), "features": "from genus_baselines_per_seed.csv"})  # fmt: skip

    def log(row):
        print(f"{row['model']:44s} seed {row['seed']:>2}  CE {row['ce_test']:.4f} "
              f"(d {base['ce_test'] - row['ce_test']:+.4f})  acc {row['accuracy']:.4f}  "
              f"bal {row['balanced_accuracy']:.4f}  classes {row.get('n_pred_classes')}  "
              f"[{time.perf_counter() - t0:.0f} s]", flush=True)  # fmt: skip
        rows.append(row)

    # (i) linear read-out of z
    for s in SEEDS:
        z = zs[s]
        d = z.shape[1] // 2
        r, _ = logreg(z, y, parts, n_types)
        log({"model": "(i) LR on z (shared + microbe-private)", "seed": s, **r,
             "features": f"z, {z.shape[1]} columns"})  # fmt: skip
        r, _ = logreg(z[:, :d], y, parts, n_types)
        log({"model": "(i') LR on z shared only", "seed": s, **r, "features": f"z, {d} columns"})

    R = rf.to_numpy()
    rcols = list(rf.columns)
    six = [rcols.index(c) for c in ("log1p_n_reads", "log1p_bin_reads", "log1p_bin_taxa",
                                    "rel_abund", "log1p_bin_umi", "mic_frac")]  # fmt: skip
    sets = {
        "(ii) LR on encoder input X": (X, f"X ({X.shape[1]} channels: {', '.join(xnames[:3])}, ...)"),
        "(iv) LR on read features (6, old set)": (R[:, six], ", ".join(rcols[i] for i in six)),
        "(iv') LR on n_reads, bin_reads, bin_taxa": (
            rf[["log1p_n_reads", "log1p_bin_reads", "log1p_bin_taxa"]].to_numpy(),
            "log1p_n_reads, log1p_bin_reads, log1p_bin_taxa"),
        "(iv'') LR on n_reads, bin_reads, bin_genera": (
            rf[["log1p_n_reads", "log1p_bin_reads", "log1p_bin_genera"]].to_numpy(),
            "log1p_n_reads, log1p_bin_reads, log1p_bin_genera"),
        "(v) LR on depth (n_reads, bin_reads, bin_umi)": (
            rf[["log1p_n_reads", "log1p_bin_reads", "log1p_bin_umi"]].to_numpy(),
            "log1p_n_reads, log1p_bin_reads, log1p_bin_umi"),
        "(v') LR on bin_umi alone": (rf[["log1p_bin_umi"]].to_numpy(), "log1p_bin_umi"),
        "(v'') LR on bin_reads alone": (rf[["log1p_bin_reads"]].to_numpy(), "log1p_bin_reads"),
        "(v''') LR on n_reads alone": (rf[["log1p_n_reads"]].to_numpy(), "log1p_n_reads"),
        "(vi) LR on read features + X": (np.column_stack([R[:, six], X]), "6 read features + X"),
    }  # fmt: skip
    for name, (F, desc) in sets.items():
        r, _ = logreg(F, y, parts, n_types)
        log({"model": name, "seed": -1, **r, "features": desc})

    # (iii) MLPs
    for name, F, desc in (("(iii) MLP on encoder input X", X, "X"),
                          ("(iv-mlp) MLP on read features (6)", R[:, six], "6 read features"),
                          ("(vi-mlp) MLP on read features + X", np.column_stack([R[:, six], X]),
                           "6 read features + X")):  # fmt: skip
        for s in SEEDS:
            log({"model": name, "seed": s, **mlp(F, y, parts, n_types, s), "features": desc})

    # (vii) class-balanced LR on (vi) and its label-permuted null
    F = np.column_stack([R[:, six], X])
    r, null = logreg(F, y, parts, n_types, balanced=True, perms=N_PERM)
    log({"model": "(vii) balanced LR on read features + X", "seed": -1, **r,
         "features": "6 read features + X"})  # fmt: skip
    nd = pd.DataFrame(null)
    perm = {"model": f"(vii) balanced LR on read features + X, {N_PERM} label permutations",
            "seed": -1, "ce_test": nd.ce_test.mean(), "accuracy": nd.accuracy.mean(),
            "balanced_accuracy": nd.balanced_accuracy.mean(), "n_test": int(nd.n_test.iloc[0]),
            "n_pred_classes": nd.n_pred_classes.mean(), "C": r["C"],
            "balanced_accuracy_sd": nd.balanced_accuracy.std(),
            "balanced_accuracy_min": nd.balanced_accuracy.min(),
            "balanced_accuracy_max": nd.balanced_accuracy.max(),
            "features": "6 read features + X, fit labels permuted"}  # fmt: skip
    print(f"permutation null: bal {perm['balanced_accuracy']:.4f} "
          f"[{perm['balanced_accuracy_min']:.4f}, {perm['balanced_accuracy_max']:.4f}] "
          f"(1/13 = {1 / 13:.4f})", flush=True)

    per = pd.DataFrame(rows)
    g = per.groupby("model", sort=False)
    order = list(dict.fromkeys(per.model))
    tab = pd.DataFrame({
        "model": order,
        "ce_test": g.ce_test.mean()[order].values,
        "accuracy": g.accuracy.mean()[order].values,
        "balanced_accuracy": g.balanced_accuracy.mean()[order].values,
        "n_test": g.n_test.first()[order].values,
        "seeds": [",".join(str(int(s)) for s in g.seed.unique()[m] if s >= 0) or "-" for m in order],
        "ce_test_sd": g.ce_test.std()[order].values,
        "accuracy_sd": g.accuracy.std()[order].values,
        "balanced_accuracy_sd": g.balanced_accuracy.std()[order].values,
        "n_pred_classes": g.n_pred_classes.mean()[order].values,
        "C": g.C.first()[order].values if "C" in per else np.nan,
        "features": g.features.first()[order].values,
    })  # fmt: skip
    tab.insert(2, "delta_ce", base["ce_test"] - tab.ce_test)  # > 0: better than the base rate
    tab["balanced_accuracy_min"] = np.nan
    tab["balanced_accuracy_max"] = np.nan
    prow = pd.DataFrame([perm])[[c for c in tab.columns if c in perm]]
    prow.insert(2, "delta_ce", base["ce_test"] - perm["ce_test"])
    prow["seeds"] = "-"
    tab = pd.concat([tab, prow[tab.columns.intersection(prow.columns)]], ignore_index=True)[tab.columns]
    tab.to_csv(CSV, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20,
                           "display.max_colwidth", 50):  # fmt: skip
        print(tab.drop(columns="features").round(4).to_string(index=False))
    print(f"wrote {CSV}  ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
