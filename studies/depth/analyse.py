"""Does the latent field order by lumen depth without seeing it? Analysis.

Fits of ``run.py`` (``N_nodepth``: 8 expression PCs) against the latent fits
of the scale study (``N_depth``: the same 8 plus the lumen depth), seeds 0-2.

1. Depth from features, at the tissue nodes (the lumen has no expression).
   Depth is the distance to the lumen in µm (``signed_distance``, unstandardised,
   sign flipped so that it is > 0 in the tissue). Features per node:

   - ``z_nodepth`` / ``z_depth``: the posterior mean ``mu`` of the shared latent
     dimensions of N_nodepth / N_depth (per seed);
   - ``expr``: the 8 smoothed expression PCs (no model);
   - ``typ``: the local type composition, the shares of the cell types of the
     fit points smoothed with a Gaussian kernel, sd 50 µm (cut at 3 sd).

   Regression depth ~ features with spatial cross-validation: the tissue is cut
   into square tiles of 500 µm, the tiles go to 5 folds at random (seed 0),
   fit on 4 folds, R^2 on the fifth. Ridge (on standardised features) and
   ``HistGradientBoostingRegressor`` (default parameters, seed 0).

2. N_nodepth against N_depth: val and test PNLL, cell accuracy; seed-vs-seed
   Spearman of ``I_rel`` (595 pairs) in the short (1-2) and long (2-5 contact
   diameters) window, cut at R; Spearman of the seed means N_nodepth against
   N_depth; the G envelope of Mesothelial x TA cells (39 simulations of the
   seed-0 fit, all cores). N_depth's simulations are those of Part D
   (``studies/scales/out/d_sims/L_R90_ellNone_s0.npz``, read only).

3. Figures for a poster (font >= 14 pt, PNG at 300 dpi and PDF): the R^2 bars,
   UMAPs of the latent field (seed 0, tissue nodes) coloured by depth for
   N_nodepth and N_depth, and the map of the first principal component of
   ``z_nodepth`` next to the map of depth.

    caffeinate -i uv run python studies/depth/analyse.py
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCALES = ROOT / "studies" / "scales"


def _load(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


D = _load("depth_run", HERE / "run.py")
_load("run", SCALES / "run.py")  # the scale study's analyse imports it as ``run``
S = _load("scales_analyse", SCALES / "analyse.py")

OUT = D.OUT
TILE_UM = 500.0
N_FOLDS = 5
TYPE_SD_UM = 50.0
N_DEPTH_SIMS = SCALES / "out" / "d_sims" / "L_R90_ellNone_s0.npz"
MODELS = {"N_nodepth": False, "N_depth": True}
FEATURE_ORDER = ("typ", "expr", "z_nodepth", "z_depth")
FEATURE_NAME = {"typ": "type composition", "expr": "expression PCs",
                "z_nodepth": "z (depth not input)", "z_depth": "z (depth input)"}  # fmt: skip
plt.rcParams.update({"font.size": 16, "axes.titlesize": 17, "axes.labelsize": 16,
                     "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14})  # fmt: skip


# --------------------------------------------------------------------------
# features at the tissue nodes


def tissue(sm) -> np.ndarray:
    gm = sm.model.intensity
    return gm.region_index(sm.quad.xy) == gm.regions.index("tissue")


def depth_um(sm) -> np.ndarray:
    from smalti.pp import signed_distance

    return -signed_distance(sm.domain, sm.quad, "lumen").values[:, 0]  # > 0 in the tissue


def latent_mu(sm) -> np.ndarray:
    """(M, D) posterior mean of the shared latent dimensions at the nodes."""
    lat = next(t for t in sm.model.intensity.terms if type(t).__name__ == "Latent")
    if lat.n_nodes != len(sm.quad.xy):
        raise ValueError("the latent field is not on the quadrature nodes")
    with torch.no_grad():
        mu, _ = lat.encode()
    return mu[:, : lat.latent_dim].numpy()


def type_composition(sm) -> np.ndarray:
    """(M, C) shares of the cell types of the fit points, Gaussian sd 50 µm (cut at 3 sd)."""
    fit = sm.split.fit
    cell = fit.point_block == fit.blocks.index("cell")
    types = sorted(set(fit.mark[cell]))
    onehot = (fit.mark[cell][:, None] == np.array(types)[None, :]).astype(float)
    tree_nodes, tree_cells = cKDTree(sm.quad.xy), cKDTree(fit.xy[cell])
    dist = tree_nodes.sparse_distance_matrix(tree_cells, 3 * TYPE_SD_UM, output_type="coo_matrix")
    w = dist.copy()
    w.data = np.exp(-0.5 * (dist.data / TYPE_SD_UM) ** 2)
    w = w.tocsr()
    num, den = w @ onehot, np.asarray(w.sum(axis=1)).ravel()
    return np.divide(num, den[:, None], out=np.zeros_like(num), where=den[:, None] > 0)


def folds(xy: np.ndarray) -> np.ndarray:
    """Fold 0-4 per location: 500 µm tiles assigned to folds at random (seed 0)."""
    tile = np.floor((xy - xy.min(axis=0)) / TILE_UM).astype(np.int64)
    _, tile_id = np.unique(tile, axis=0, return_inverse=True)
    n_tiles = int(tile_id.max()) + 1
    assign = np.random.default_rng(0).permutation(np.arange(n_tiles) % N_FOLDS)
    return assign[tile_id.ravel()]


def cv_r2(x: np.ndarray, y: np.ndarray, fold: np.ndarray) -> pd.DataFrame:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    regs = {"Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "Boosting": lambda: HistGradientBoostingRegressor(random_state=0)}  # fmt: skip
    rows = []
    for name, make in regs.items():
        for k in range(N_FOLDS):
            test = fold == k
            model = make().fit(x[~test], y[~test])
            rows.append(
                {"regressor": name, "fold": k, "r2": r2_score(y[test], model.predict(x[test]))}
            )
    return pd.DataFrame(rows)


def part_depth() -> tuple[pd.DataFrame, dict]:
    ref = D.load(0, depth=True)
    on = tissue(ref)
    xy, y = ref.quad.xy[on], depth_um(ref)[on]
    fold = folds(xy)
    expr_cols = [i for i, n in enumerate(ref.covariates.names) if n.startswith("expr_pc")]
    feats = {("typ", None): type_composition(ref)[on],
             ("expr", None): ref.covariates.values[on][:, expr_cols]}  # fmt: skip
    keep = {"xy": xy, "depth": y}
    for label, depth in MODELS.items():
        for s in D.SEEDS:
            sm = D.load(s, depth=depth)
            if not np.array_equal(sm.quad.xy, ref.quad.xy):
                raise ValueError("the fits are on different quadratures")
            mu = latent_mu(sm)[on]
            feats[("z_depth" if depth else "z_nodepth", s)] = mu
            if s == 0:
                keep[label] = mu
    rows = []
    for (feat, seed), x in feats.items():
        rows.append(cv_r2(x, y, fold).assign(feature=feat, seed=seed, n_features=x.shape[1]))
        print(f"  R^2 {feat} seed {seed} done", flush=True)
    keep["n_nodes"], keep["n_tiles_per_fold"] = len(y), np.bincount(fold)
    return pd.concat(rows, ignore_index=True), keep


def r2_table(r2: pd.DataFrame) -> pd.DataFrame:
    """Mean ± sd over folds (z: of the 3 seeds' fold means ± sd over seeds, and over all)."""
    rows = []
    for (feat, reg), g in r2.groupby(["feature", "regressor"], sort=False):
        row = {"feature": feat, "regressor": reg, "mean": g.r2.mean(), "sd_all": g.r2.std()}
        if g.seed.notna().any():
            per_seed = g.groupby("seed").r2.mean()
            row |= {"sd_folds_mean_over_seeds": g.groupby("seed").r2.std().mean(),
                    "sd_seeds": per_seed.std(),
                    **{f"seed{int(s)}": v for s, v in per_seed.items()}}  # fmt: skip
        else:
            row["sd_folds"] = g.r2.std()
        rows.append(row)
    t = pd.DataFrame(rows)
    t["feature"] = pd.Categorical(t.feature, FEATURE_ORDER, ordered=True)
    return t.sort_values(["regressor", "feature"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# PNLL, interactions, envelope


def part_model() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sz = S.sizes()
    rows, strength, curves = [], {}, {}
    for label, depth in MODELS.items():
        for s in D.SEEDS:
            sm = D.load(s, depth=depth)
            pn = sm.pnll(["val", "test"])
            acc = sm.mark_accuracy("test").loc[("cell", "all", "model"), "accuracy"]
            row = {"model": label, "seed": s, "pnll_val": pn["val"], "pnll_test": pn["test"],
                   "cell_acc": float(acc)}  # fmt: skip
            strength[(label, s)] = S.strengths(sm, sz, D.R_MAX)
            if s == 0:
                cache = N_DEPTH_SIMS if depth else OUT / "sims_N_nodepth_s0.npz"
                cv, p, sims = S.d_envelope(sm, None, cache)
                curves[label] = cv
                row["envelope_p"] = p
                fit = sm.split.fit
                for i, b in enumerate(fit.blocks):
                    row[f"obs_n_{b}"] = int((fit.point_block == i).sum())
                    row[f"sim_n_{b}"] = float(np.mean([(q.point_block == i).sum() for q in sims]))
            rows.append(row)
        print(f"  {label} done", flush=True)
    per = pd.DataFrame(rows)
    rho = []
    for w in S.D_WINDOWS:
        for label in MODELS:
            r = []
            for i, j in combinations(D.SEEDS, 2):
                a, b = strength[(label, i)][w], strength[(label, j)][w]
                ok = a.notna() & b.notna()
                r.append(stats.spearmanr(a[ok], b[ok]).statistic)
            rho.append({"window": w, "comparison": f"{label}: seed vs seed (mean of 3 pairs)",
                        "rho": float(np.mean(r)), "n_pairs": int(ok.sum())})  # fmt: skip
        means = {lab: pd.concat([strength[(lab, s)][w] for s in D.SEEDS], axis=1).mean(axis=1)
                 for lab in MODELS}  # fmt: skip
        ok = means["N_nodepth"].notna() & means["N_depth"].notna()
        rho.append({"window": w, "comparison": "N_nodepth vs N_depth (seed means)",
                    "rho": stats.spearmanr(means["N_nodepth"][ok], means["N_depth"][ok]).statistic,
                    "n_pairs": int(ok.sum())})  # fmt: skip
    return per, pd.DataFrame(rho), curves


# --------------------------------------------------------------------------
# figures


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_r2(table: pd.DataFrame) -> None:
    colors = {"typ": "#9b9b9b", "expr": "#6a9fd4", "z_nodepth": "#2a78d6", "z_depth": "#eb6834"}
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    width = 0.2
    regs = ["Ridge", "Boosting"]
    for k, feat in enumerate(FEATURE_ORDER):
        t = table[table.feature == feat].set_index("regressor").loc[regs]
        x = np.arange(len(regs)) + (k - 1.5) * width
        ax.bar(x, t["mean"], width, yerr=t["sd_all"], capsize=5, color=colors[feat],
               label=FEATURE_NAME[feat])  # fmt: skip
    ax.set_xticks(np.arange(len(regs)), ["Ridge (linear)", "Gradient boosting"])
    ax.set_ylabel("cross-validated $R^2$ of depth")
    ax.set_ylim(min(0.0, float((table["mean"] - table.sd_all).min()) - 0.05), 1.0)
    ax.axhline(0, color="0.3", lw=1)
    ax.set_title("Lumen depth predicted from node features\n(500 µm tiles, 5 spatial folds)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=2)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "r2_depth")


def fig_umap(keep: dict) -> None:
    import umap

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), layout="constrained")
    for ax, label, title in zip(axes, MODELS, ("depth not input (N_nodepth)",
                                               "depth input (N_depth)")):  # fmt: skip
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            emb = umap.UMAP(random_state=0).fit_transform(keep[label])
        order = np.argsort(keep["depth"])
        sc = ax.scatter(emb[order, 0], emb[order, 1], c=keep["depth"][order], s=2,
                        cmap="viridis", rasterized=True)  # fmt: skip
        ax.set_title(f"Latent field, {title}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    fig.colorbar(sc, ax=axes, shrink=0.8, label="distance to lumen (µm)")
    save(fig, "umap_latent_depth")


def fig_maps(keep: dict) -> None:
    from sklearn.decomposition import PCA

    pc1 = PCA(1, random_state=0).fit_transform(keep["N_nodepth"])[:, 0]
    if np.corrcoef(pc1, keep["depth"])[0, 1] < 0:
        pc1 = -pc1  # the sign of a PC is arbitrary: positive with depth
    xy = keep["xy"]
    span = np.ptp(xy, axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(16, 16 * span[1] / span[0] / 2 + 0.8),
                             layout="constrained")  # fmt: skip
    for ax, v, title, label in ((axes[0], keep["depth"], "Distance to lumen", "µm"),
                                (axes[1], pc1, "PC1 of z (depth not input)", "PC1")):  # fmt: skip
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=v, s=1.5, marker="s", cmap="viridis",
                        rasterized=True)  # fmt: skip
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
        fig.colorbar(sc, ax=ax, shrink=0.7, label=label)
    rho = stats.spearmanr(pc1, keep["depth"]).statistic
    fig.suptitle(f"Tissue nodes; Spearman(PC1, depth) = {rho:.2f}", fontsize=16)
    save(fig, "map_pc1_depth")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(D.check_columns(), flush=True)
    r2, keep = part_depth()
    r2.to_csv(OUT / "r2_folds.csv", index=False)
    table = r2_table(r2)
    table.to_csv(OUT / "r2_summary.csv", index=False)
    print(f"{keep['n_nodes']} tissue nodes; per fold: {keep['n_tiles_per_fold']}")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.round(3).to_string(index=False))
    fig_r2(table)
    fig_maps(keep)
    fig_umap(keep)
    per, rho, curves = part_model()
    per.to_csv(OUT / "per_fit.csv", index=False)
    rho.to_csv(OUT / "spearman.csv", index=False)
    summary = per.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"])
    summary.to_csv(OUT / "summary.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(4).T.to_string())
        print(rho.round(3).to_string(index=False))
    from smalti import pl

    fig = pl.envelope(curves, None, ncols=1)
    fig.set_size_inches(10, 6)
    fig.suptitle(f"G(r) {S.PAIR[0]} x {S.PAIR[1]}: fit part against {S.N_SIM} simulations "
                 "of the seed-0 fit", x=0.01, ha="left")  # fmt: skip
    save(fig, "envelope_mesothel_ta")


if __name__ == "__main__":
    main()
