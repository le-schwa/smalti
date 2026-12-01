"""The fitted trend and the latent field of the saved Ntekas models (`smalti.tl`).

The saved Region (embedding) and Latent-rec (embedding) models of
``fit_latent.py`` (loaded as in ``evaluate.py``, no refit):

1. ``out/plots/field_lambda.png``: ``lambda_c(u)`` of two cell types and two
   genera, both models side by side, one colour scale per block;
   ``out/plots/field_total.png``: the total intensity per block;
   ``out/plots/field_dominant_cell.png``: the most likely cell type.
2. Latent-rec: UMAP of ``z`` at the nodes, k = 8 k-means clusters on it,
   numbered and coloured along the latent PC1, and the clusters on the section,
   as Fig. 1b / the appendix of the workshop paper
   (``out/plots/latent_umap_clusters.png``, ``out/plots/latent_clusters_section.png``).
   UMAP is run twice to check that it is reproducible; the partition is
   compared with k-means and a GMM on the live dimensions of ``z`` and with the
   paper's clusters (k-means on st-analysis' cached UMAP of another fit, mapped
   to our nodes by position; only roughly comparable).

    uv run python examples/ntekas/latent_fields.py
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from evaluate import SECTION, load_data, load_models
from scipy.spatial import cKDTree

from smalti import pl, tl

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "out" / "plots"
ST = HERE.parents[2] / "st-analysis"
ST_UMAP = ST / "results" / "sat3_vs_original" / "umap" / "umap_seed0_rep0.npy"
ST_FIELDS = ST / "results" / "nb68" / "latent_fields.npz"
TYPES = {"cell": ["Mesothelial cells", "TA cells"], "microbe": ["Duncaniella", "Barnesiella"]}
K = 8


def shared_limits(frames, columns, q=(0.01, 0.99)) -> tuple[float, float]:
    """log10 limits over several maps (natural-log columns), robust quantiles."""
    v = np.concatenate([f[c].to_numpy() / np.log(10) for f in frames for c in columns])
    v = v[np.isfinite(v)]
    return float(np.quantile(v, q[0])), float(np.quantile(v, q[1]))


def trend_maps(models, fields, domain) -> None:
    labels = list(models)
    # lambda_c(u) of four types
    rows = [(b, m) for b, ms in TYPES.items() for m in ms]
    fig, axes = plt.subplots(len(rows), 2, figsize=(11, 4.3 * len(rows)), layout="constrained")
    for b, ms in TYPES.items():
        cols = [f"log_lambda:{b}:{m}" for m in ms]
        lim = shared_limits(list(fields.values()), cols)
        for i, (bb, m) in enumerate(rows):
            if bb != b:
                continue
            for j, label in enumerate(labels):
                ax = pl.field(fields[label], f"log_lambda:{b}:{m}", domain=domain,
                              vmin=lim[0], vmax=lim[1], ax=axes[i, j])  # fmt: skip
                ax.set_title(f"{label}: λ of {m}", loc="left", fontsize=10)
    fig.suptitle(f"{SECTION}: trend λ_c(u) (no interaction), whole section scale; "
                 "one colour scale per block", x=0.01, ha="left")  # fmt: skip
    fig.savefig(PLOTS / "field_lambda.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.6), layout="constrained")
    for i, b in enumerate(TYPES):
        col = f"total:{b}"
        v = np.concatenate([np.log10(f[col].to_numpy()) for f in fields.values()])
        v = v[np.isfinite(v)]
        lo, hi = np.quantile(v, [0.01, 0.99])
        for j, label in enumerate(labels):
            ax = pl.field(fields[label], col, domain=domain, vmin=lo, vmax=hi, ax=axes[i, j])
            ax.set_title(f"{label}: total intensity of the {b}s", loc="left", fontsize=10)
    fig.suptitle(f"{SECTION}: Σ_c λ_c(u) per block (points / µm², log10)", x=0.01, ha="left")
    fig.savefig(PLOTS / "field_total.png", dpi=130)
    plt.close(fig)

    # one colour per type in both maps: the 8 types most often dominant in either
    counts = pd.concat([f["dominant:cell"] for f in fields.values()]).value_counts()
    top = list(counts.index[:8])
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5), layout="constrained")
    for ax, label in zip(axes, labels):
        pl.dominant(fields[label], "cell", types=top, domain=domain, ax=ax)
        ax.set_title(f"{label}: most likely cell type of the trend", loc="left", fontsize=10)
    fig.savefig(PLOTS / "field_dominant_cell.png", dpi=130)
    plt.close(fig)


def paper_clusters(f: pd.DataFrame) -> np.ndarray | None:
    """The paper's k = 8 clusters (k-means on st-analysis' cached UMAP) at our nodes, or None."""
    if not (ST_UMAP.exists() and ST_FIELDS.exists()):
        return None
    from sklearn.cluster import KMeans

    em = np.load(ST_UMAP)
    with np.load(ST_FIELDS) as z:
        xy, zz = z["seed0__xy"], z["seed0__z"]
    if len(xy) != len(em):
        return None
    raw = KMeans(K, n_init=10, random_state=0).fit_predict(em)
    alive = zz.std(axis=0) > tl.ALIVE_SD
    pc1 = tl._pc1(zz[:, alive])
    order = np.argsort([pc1[raw == c].mean() for c in range(K)])
    cl = np.empty(K, dtype=np.int64)
    cl[order] = np.arange(K)
    d, j = cKDTree(xy).query(f[["x", "y"]].to_numpy())
    out = cl[raw][j]
    out[d > 10.0] = -1  # no paper node within half a node spacing
    return out


def latent_maps(sm, f, domain) -> None:
    t0 = time.perf_counter()
    emb = tl.latent_umap(f, seed=0)
    t1 = time.perf_counter()
    emb2 = tl.latent_umap(f, seed=0)
    same = np.array_equal(emb, emb2)
    print(f"UMAP on {len(f):,} nodes x {sum(c.startswith('z_') for c in f.columns)} dims: "
          f"{t1 - t0:.0f} s; a second run with the same seed is "
          f"{'identical' if same else f'different (max |diff| {np.abs(emb - emb2).max():.3g})'}")  # fmt: skip
    labels, table = tl.latent_clusters(f, k=K, embedding=emb)
    lab_z, _ = tl.latent_clusters(f, k=K, on="z")
    lab_g, _ = tl.latent_clusters(f, k=K, on="gmm")
    print(f"\n{K} clusters on the UMAP, ordered by the latent PC1")
    print(table.round(3).to_string(index=False))
    print("\nadjusted Rand index")
    print(f"  UMAP k-means vs k-means on z : {tl.cluster_agreement(labels, lab_z):.3f}")
    print(f"  UMAP k-means vs GMM on z     : {tl.cluster_agreement(labels, lab_g):.3f}")
    print(f"  k-means on z vs GMM on z     : {tl.cluster_agreement(lab_z, lab_g):.3f}")
    paper = paper_clusters(f)
    if paper is not None:
        n = int((paper >= 0).sum())
        print(f"  UMAP k-means vs the paper's clusters (another fit; {n:,} of {len(f):,} "
              f"nodes matched by position): {tl.cluster_agreement(labels, paper):.3f}")  # fmt: skip
        cross = pd.crosstab(pd.Series(labels, name="smalti"), pd.Series(paper, name="paper"))
        print(cross.drop(columns=-1, errors="ignore").to_string())
    pd.DataFrame({"x": f.x, "y": f.y, "cluster": labels, "umap_1": emb[:, 0],
                  "umap_2": emb[:, 1]}).to_csv(HERE / "out" / "latent_clusters.csv", index=False)  # fmt: skip

    # Fig. 1b layout: UMAP above, the same clusters on the section below
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 13.0), layout="constrained")
    pl.latent_umap(emb, labels, ax=axes[0])
    axes[0].set_title(f"{SECTION}, Latent-rec (embedding): latent field → UMAP, {K} k-means "
                      "clusters", loc="left", fontsize=10)  # fmt: skip
    pl.clusters_on_section(f, labels, domain=domain, ax=axes[1])
    axes[1].invert_yaxis()  # the paper's orientation (image rows down)
    axes[1].set_title("the same clusters on the section (colour = rank along the latent PC1; "
                      "y down as in the paper)", loc="left", fontsize=10)  # fmt: skip
    fig.savefig(PLOTS / "latent_umap_clusters.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 6.6), layout="constrained")
    pl.clusters_on_section(f, labels, ax=ax)
    ax.invert_yaxis()
    ax.get_legend().remove()
    ax.set_title("")
    fig.savefig(PLOTS / "latent_clusters_section.png", dpi=140)
    plt.close(fig)
    if paper is not None:
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), layout="constrained")
        for ax, lab, name in ((axes[0], labels, "smalti"), (axes[1], paper, "paper (st-analysis)")):
            pl.clusters_on_section(f, lab, ax=ax)
            ax.invert_yaxis()
            ax.set_title(f"{name}: {K} clusters by rank along the latent PC1", loc="left",
                         fontsize=10)  # fmt: skip
        fig.savefig(PLOTS / "latent_clusters_vs_paper.png", dpi=130)
        plt.close(fig)


def main() -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    pp, domain, split = load_data()
    models = load_models(pp, domain, split)
    fields = {label: sm.fields(scale="full") for label, sm in models.items()}
    for label, f in fields.items():
        print(f"{label}: {len(f):,} nodes, {f.shape[1]} columns")
    trend_maps(models, fields, domain)
    latent_maps(models["Latent-rec (embedding)"], fields["Latent-rec (embedding)"], domain)
    print(f"\nwrote {PLOTS}/field_*.png and latent_*.png")


if __name__ == "__main__":
    main()
