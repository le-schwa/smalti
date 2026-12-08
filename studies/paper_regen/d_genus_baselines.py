"""D (tab:genus_knn): genus prediction on the test part by discriminative
classifiers against the point process, on smalti's 13-genus vocabulary.

Port of st-analysis ``notebooks/11_gnn_vs_joint_taxa.ipynb`` with
``st_analysis.gnn_marks`` (MLP, SAGE, features, fit and score rules unchanged)
to the reference data of smalti (``examples/ntekas/evaluate.py`` ``load_data``):
the microbe block only (12 most frequent genera + pooled ``andere``), with the
fixed reference split fit/val/test.

Features of a read (as in ``gnn_marks``):

* pos: x, y scaled to [-1, 1] on the bounding box of the section's points, and
  the signed depth ``t`` (distance in µm to the lumen boundary, positive in
  the lumen, as `smalti.pp.signed_distance`) / 100 µm. This replaces
  ``sample_depth`` on the crypt-axis depth field of the st-analysis baseline
  geometry; the ``depth`` of the old pipeline is this spatial depth, not a
  sequencing depth.
* nbhd: log1p of the radial-basis weighted counts of every genus among the
  reads of the fit part within r_max, with smalti's default basis
  ``RadialBasis.quadratic(90, 8)``; a fit read's own entry is dropped (other
  co-located reads are kept), held-out reads' genera never enter.

Graph: symmetric 8-NN graph of all microbial reads; ``inductive`` keeps only
edges out of fit reads. GraphSAGE (mean aggregation, ``lin_l(mean_j x_j) +
lin_r(x_i)`` as ``torch_geometric.nn.SAGEConv``, written out in torch because
smalti's venv has no torch_geometric). 2 layers, width 64, dropout 0.2, Adam
lr 0.01, weight decay 5e-4, 300 full-batch epochs, best epoch on val CE.

Point process: the tanh fits ``studies/genes/out/fits_final_l800_tanh``, seeds
0-2. p(c|u,x): ``sm.mark_accuracy("test", within="block")``, block microbe.
p(c|u): the same softmax over the microbial genera allowed at u, of the trend
``log lambda_c(u)`` alone (interaction sum S_c(u) dropped).

    OMP_NUM_THREADS=2 caffeinate -i uv run python studies/paper_regen/d_genus_baselines.py
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import sys
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.spatial import cKDTree
from torch import Tensor, nn

torch.set_num_threads(2)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))

from evaluate import load_data  # noqa: E402

from smalti import Smalti  # noqa: E402
from smalti.model import RadialBasis  # noqa: E402

OUT = HERE / "out"
CSV = OUT / "genus_baselines.csv"
FITS = ROOT / "studies" / "genes" / "out" / "fits_final_l800_tanh"
SEEDS = (0, 1, 2)
BASIS = RadialBasis.quadratic(90.0, 8)
T_SCALE = 100.0
EPS = 1e-12


@dataclass
class Params:
    k: int = 8
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.2
    epochs: int = 300
    lr: float = 0.01
    weight_decay: float = 5e-4
    seed: int = 0
    restrict_graph_to_fit: bool = False


# -- data ------------------------------------------------------------------------- #
def microbe_data():
    """Reads of the microbe block: xy, label index, part, genus names, depth t."""
    pp, domain, split = load_data()
    mb = pp.blocks.index("microbe")
    keep = pp.point_block == mb
    vocab = list(pp.vocab)
    types = [m for b, m in vocab if b == "microbe"]
    code = {i: types.index(m) for i, (b, m) in enumerate(vocab) if b == "microbe"}
    y = np.array([code[int(c)] for c in pp.mark[keep]])
    parts = np.asarray(split.names, dtype=object)[np.asarray(split.assignment)[keep]]
    xy = np.asarray(pp.xy, dtype=float)[keep]

    inside = domain.mask("lumen")
    t_img = np.where(inside, ndimage.distance_transform_edt(inside),
                     -ndimage.distance_transform_edt(~inside)) * float(domain.px_um)  # fmt: skip
    row, col, on = domain.to_pixels(xy)
    if not on.all():
        raise ValueError(f"{int((~on).sum())} reads off the domain raster")
    t = t_img[row, col]
    lo, hi = pp.xy.min(axis=0), pp.xy.max(axis=0)  # frame of all points of the section
    return xy, y, parts, types, t, (lo, hi)


def position_features(xy, t, frame) -> np.ndarray:
    lo, hi = frame
    centre, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-9)
    return np.column_stack([(xy - centre) / half, t / T_SCALE]).astype(np.float32)


def neighbour_features(xy, y, parts, n_types) -> np.ndarray:
    """(N, n_basis * C) log1p of radial-basis counts of fit reads per genus."""
    is_fit = parts == "fit"
    cond_xy, code = xy[is_fit], y[is_fit]
    self_index = np.full(len(xy), -1, dtype=np.int64)
    self_index[is_fit] = np.arange(is_fit.sum())
    pairs = cKDTree(cond_xy).query_ball_point(xy, BASIS.r_max)
    rows = np.repeat(np.arange(len(xy)), [len(p) for p in pairs])
    cols = np.fromiter((j for p in pairs for j in p), dtype=np.int64, count=len(rows))
    drop = cols == self_index[rows]
    rows, cols = rows[~drop], cols[~drop]
    r = np.linalg.norm(xy[rows] - cond_xy[cols], axis=1)
    b = np.asarray(BASIS(r), dtype=np.float32)
    out = np.zeros((len(xy), BASIS.n_basis, n_types), dtype=np.float32)
    np.add.at(out, (rows, slice(None), code[cols]), b)
    return np.log1p(out).reshape(len(xy), -1)


def knn_edges(xy, k, source_mask=None) -> Tensor:
    _, idx = cKDTree(xy).query(xy, k=k + 1)
    src = np.repeat(np.arange(len(xy)), k)
    dst = idx[:, 1:].reshape(-1)
    e = np.concatenate([np.stack([src, dst]), np.stack([dst, src])], axis=1)
    e = e[:, e[0] != e[1]]
    if source_mask is not None:
        e = e[:, source_mask[e[0]]]
    return torch.as_tensor(e, dtype=torch.long)


# -- models ----------------------------------------------------------------------- #
class SAGEConv(nn.Module):
    """``torch_geometric.nn.SAGEConv`` (mean aggregation, root weight, no normalisation)."""

    def __init__(self, a: int, b: int):
        super().__init__()
        self.lin_l = nn.Linear(a, b, bias=True)
        self.lin_r = nn.Linear(a, b, bias=False)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        src, dst = edge_index
        agg = torch.zeros_like(x).index_add_(0, dst, x[src])
        deg = torch.zeros(len(x), dtype=x.dtype).index_add_(0, dst, torch.ones(len(dst), dtype=x.dtype))
        return self.lin_l(agg / deg.clamp_min(1).unsqueeze(1)) + self.lin_r(x)


class SAGE(nn.Module):
    def __init__(self, in_dim, n_types, p: Params):
        super().__init__()
        torch.manual_seed(p.seed)
        dims = [in_dim] + [p.hidden] * p.layers
        self.convs = nn.ModuleList(SAGEConv(a, b) for a, b in zip(dims, dims[1:]))
        self.head = nn.Linear(p.hidden, n_types)
        self.dropout = p.dropout

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.dropout(F.relu(conv(x, edge_index)), p=self.dropout, training=self.training)
        return self.head(x)


class MLP(nn.Module):
    def __init__(self, in_dim, n_types, p: Params):
        super().__init__()
        torch.manual_seed(p.seed)
        dims = [in_dim] + [p.hidden] * p.layers
        self.fcs = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.head = nn.Linear(p.hidden, n_types)
        self.dropout = p.dropout

    def forward(self, x, edge_index=None):
        for fc in self.fcs:
            x = F.dropout(F.relu(fc(x)), p=self.dropout, training=self.training)
        return self.head(x)


def fit(model, x, y, edges, masks, p: Params) -> int:
    opt = torch.optim.Adam(model.parameters(), lr=p.lr, weight_decay=p.weight_decay)
    fm, vm = masks["fit"], masks["val"]
    best, best_state, best_epoch = np.inf, None, -1
    for epoch in range(p.epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, edges)[fm], y[fm])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            ce_val = float(F.cross_entropy(model(x, edges)[vm], y[vm]))
        if ce_val < best:
            best, best_epoch = ce_val, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_epoch


# -- scores ----------------------------------------------------------------------- #
def scores(prob: np.ndarray, y: np.ndarray, n_types: int) -> dict:
    """CE (nats/point), accuracy, balanced accuracy (mean recall over the genera in y)."""
    pred = prob.argmax(axis=1)
    rec = [np.mean(pred[y == c] == c) for c in range(n_types) if (y == c).any()]
    return {"ce_test": float(-np.log(np.maximum(prob[np.arange(len(y)), y], EPS)).mean()),
            "accuracy": float(np.mean(pred == y)), "balanced_accuracy": float(np.mean(rec)),
            "n_test": int(len(y))}  # fmt: skip


@torch.no_grad()
def test_proba(model, x, edges, test_mask) -> np.ndarray:
    model.eval()
    return torch.softmax(model(x, edges)[test_mask], dim=-1).double().numpy()


def discriminative(xy, y, parts, types, t, frame, seeds) -> list[dict]:
    n_types = len(types)
    pos = position_features(xy, t, frame)
    nbhd = neighbour_features(xy, y, parts, n_types)
    feats = {"pos": torch.as_tensor(pos), "pos+nbhd": torch.as_tensor(np.column_stack([pos, nbhd]))}
    graphs = {"transductive": knn_edges(xy, Params.k),
              "inductive": knn_edges(xy, Params.k, source_mask=parts == "fit")}  # fmt: skip
    yt = torch.as_tensor(y, dtype=torch.long)
    masks = {k: torch.as_tensor(parts == k) for k in ("fit", "val", "test")}
    runs = [("MLP [pos]", MLP, "pos", "transductive"),
            ("MLP [pos+nbhd]", MLP, "pos+nbhd", "transductive"),
            ("SAGE [pos]", SAGE, "pos", "transductive"),
            ("SAGE [pos+nbhd]", SAGE, "pos+nbhd", "transductive"),
            ("SAGE [pos+nbhd], inductive", SAGE, "pos+nbhd", "inductive")]  # fmt: skip
    rows = []
    for name, cls, f, g in runs:
        for s in seeds:
            p = replace(Params(), seed=s)
            t0 = time.perf_counter()
            model = cls(feats[f].shape[1], n_types, p)
            ep = fit(model, feats[f], yt, graphs[g], masks, p)
            sc = scores(test_proba(model, feats[f], graphs[g], masks["test"]), y[parts == "test"], n_types)
            rows.append({"model": name, "seed": s, "best_epoch": ep, **sc})
            print(f"{name:28s} seed {s}  CE {sc['ce_test']:.4f}  acc {sc['accuracy']:.4f}  "
                  f"bal {sc['balanced_accuracy']:.4f}  epoch {ep}  {time.perf_counter() - t0:.0f} s",
                  flush=True)  # fmt: skip
    return rows


# -- point process ---------------------------------------------------------------- #
@torch.no_grad()
def point_process(seed: int) -> list[dict]:
    from smalti.evaluate.marks import _predict
    from smalti.model.likelihood import _unwrap

    sm = Smalti.load(FITS / f"Genes_final_l800_tanh_seed{seed}.pt")
    acc = sm.mark_accuracy("test", within="block").xs("microbe", level="block")
    row = acc.xs("model", level="predictor").iloc[0]
    design = sm.design("test")
    r = _predict(sm.model, design, "block")  # candidates: genera allowed at u (microbe block)
    mic = np.array(r["blocks"])[r["type_block"][r["y"]]] == "microbe"
    _, intensity = _unwrap(sm.model)
    sm.model.eval()
    both = {k: torch.cat([design.inputs_pts[k], design.inputs_quad[k]]) for k in design.inputs_pts}
    log_lam = intensity.log_lambda_inputs(both)[: design.n_points].double().numpy()
    out = []
    for name, ll in (("joint point process, p(c|u)", log_lam), ("joint point process, p(c|u,x)", r["ll"])):
        cand = r["cand"][mic]
        z = np.where(cand, ll[mic], -np.inf)
        z = z - z.max(axis=1, keepdims=True)
        p = np.where(cand, np.exp(z), 0.0)
        p /= p.sum(axis=1, keepdims=True)
        cols = np.flatnonzero(r["type_block"] == r["blocks"].index("microbe"))
        yy = np.searchsorted(cols, r["y"][mic])
        out.append({"model": name, "seed": seed, **scores(p[:, cols], yy, len(cols))})
    # check: our p(c|u,x) equals smalti's mark_accuracy
    assert abs(out[1]["ce_test"] - row["cross_entropy"]) < 1e-6, (out[1], row)
    assert abs(out[1]["accuracy"] - row["accuracy"]) < 1e-9, (out[1], row)
    if "balanced_accuracy" in row:
        out[1]["balanced_accuracy_smalti"] = float(row["balanced_accuracy"])
    print(f"PP seed {seed}: " + "  ".join(f"{o['model'][-8:]} CE {o['ce_test']:.4f} acc {o['accuracy']:.4f}"
                                          for o in out), flush=True)  # fmt: skip
    return out


def main() -> None:
    warnings.simplefilter("ignore")
    OUT.mkdir(exist_ok=True)
    xy, y, parts, types, t, frame = microbe_data()
    n_types = len(types)
    print(f"{len(y):,} reads, {n_types} genera: " + ", ".join(types))
    print("  ".join(f"{k}: {int((parts == k).sum()):,}" for k in ("fit", "val", "test")))

    yt = y[parts == "test"]
    freq = np.bincount(y[parts == "fit"], minlength=n_types) / (parts == "fit").sum()
    base = scores(np.tile(np.maximum(freq, EPS), (len(yt), 1)), yt, n_types)
    rows = [{"model": "base rate (fit part)", "seed": -1, **base}]
    print(f"base rate: CE {base['ce_test']:.4f}  acc {base['accuracy']:.4f}", flush=True)

    for s in SEEDS:
        rows += point_process(s)
    rows += discriminative(xy, y, parts, types, t, frame, SEEDS)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "genus_baselines_per_seed.csv", index=False)
    order = list(dict.fromkeys(per_seed.model))
    g = per_seed.groupby("model", sort=False)
    tab = pd.DataFrame({
        "model": order,
        "ce_test": g.ce_test.mean()[order].values,
        "ce_test_sd": g.ce_test.std()[order].values,
        "accuracy": g.accuracy.mean()[order].values,
        "accuracy_sd": g.accuracy.std()[order].values,
        "balanced_accuracy": g.balanced_accuracy.mean()[order].values,
        "n_test": g.n_test.first()[order].values,
        "n_classes": n_types,
        "seeds": [",".join(str(s) for s in g.seed.unique()[m] if s >= 0) or "-" for m in order],
    })  # fmt: skip
    tab.insert(3, "delta_ce", tab.ce_test - base["ce_test"])
    tab = tab[["model", "ce_test", "delta_ce", "accuracy", "balanced_accuracy", "n_test",
               "n_classes", "seeds", "ce_test_sd", "accuracy_sd"]]  # fmt: skip
    tab.to_csv(CSV, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
