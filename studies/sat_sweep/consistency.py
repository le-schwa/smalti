"""Step 0: the conditional intensity of the training and of the birth-death sampler agree?

The E514 tanh case-study fit (sat = 3, seed 0). 1000 random locations u (a
random node with the support, uniform within its square) and a random type c
allowed there; configuration x = the fit part. Two paths:

- training: `gibbs_design` of the 1000 (u, c) as a scored part conditioned on
  the fit part (as for a val/test part, offset 0), then the arithmetic of the
  pseudolikelihood: log lambda_c(u) + sat(S(u, c)) - penalty * h(u, c);
- sampler: the birth-death chain (`_NumbaChain` and the Python `_Chain`)
  holding the fit part as its live points; log lambda_c(node(u)) (the proposal
  intensity of the node) + `s_at(u, c, node)` (sat(S) - penalty * h).

Reports the maximal absolute difference of log lambda*, and its parts
(trend, interaction), and checks saturation, hard core and range separately.
Output ``out/consistency.csv`` and the printed summary.

    uv run python studies/sat_sweep/consistency.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "studies" / "paper_regen"))
import common as C  # noqa: E402

OUT = HERE / "out"
N = 1000


@torch.no_grad()
def main() -> None:
    from smalti import PointPattern, Smalti
    from smalti.model.likelihood import _scatter, _unwrap, gibbs_design
    from smalti.model.simulate import _Chain, _NumbaChain

    C.quiet()
    OUT.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti.load(C.TUMOUR / "out" / "fits_common_tanh" / "GSM9456848_common_g511_seed0.pt")
    sm.model.eval()
    fit, quad = sm.split.fit, sm.quad
    inter, intensity = _unwrap(sm.model)
    rng = np.random.default_rng(0)
    support = quad.type_support(fit)  # (M, T)
    nodes_ok = np.flatnonzero(support.any(axis=1))
    node = rng.choice(nodes_ok, 3 * N)
    half = quad.spacing_um / 2
    u = quad.xy[node] + rng.uniform(-half, half, size=(3 * N, 2))
    c = np.array([rng.choice(np.flatnonzero(support[k])) for k in node])
    # keep the (u, c) whose location lies in the support of the block of c
    names = dict(sm.domain.names)
    region = np.array([names.get(int(k), "") for k in sm.domain.label_at(u)])
    allowed = {b: {v} if isinstance(v, str) else set(v) for b, v in sm.support.items()}
    ok = np.array([region[i] in allowed[fit.vocab[c[i]][0]] for i in range(len(c))])
    keep = np.flatnonzero(ok)[:N]
    node, u, c = node[keep], u[keep], c[keep]
    pts = PointPattern(u, c, fit.vocab)

    # training path
    # the design without hard core (it refuses scored points inside a hard core); the
    # hard-core term with the same `HardCore.counts` and penalty the design uses
    d = gibbs_design(pts, fit, quad, sm.basis, intensity, offset=0.0, domain=sm.domain,
                     support=sm.support, hard_core=None)  # fmt: skip
    dtype = next(inter.parameters()).dtype
    s_raw = _scatter(inter.raw(d.nb_pts_values.to(dtype)), d.nb_pts_active, d.n_points, d.n_types)
    s_sat = _scatter(inter(d.nb_pts_values.to(dtype)), d.nb_pts_active, d.n_points, d.n_types)
    hc_pts = torch.as_tensor(np.asarray(sm.hard_core.counts(pts.xy, fit), dtype=np.float32))
    pen = float(sm.hard_core.penalty) * hc_pts[:, torch.as_tensor(np.asarray(pts.type_block))].to(dtype)
    log_lam = intensity.log_lambda_inputs(d.inputs_pts)
    idx = torch.as_tensor(c)[:, None]
    tr_trend = log_lam.gather(1, idx).squeeze(1).double().numpy()
    tr_s = (s_sat - pen).gather(1, idx).squeeze(1).double().numpy()
    tr_raw = s_raw.gather(1, idx).squeeze(1).double().numpy()
    tr_h = (pen.gather(1, idx).squeeze(1) / float(sm.hard_core.penalty)).double().numpy()

    # sampler path: the chain holding the fit part as live points
    node_of_fit = np.asarray(quad.nearest(fit.xy)) if hasattr(quad, "nearest") else None
    if node_of_fit is None:
        from scipy.spatial import cKDTree

        node_of_fit = cKDTree(quad.xy).query(fit.xy)[1]
    lam_node = np.asarray(intensity.log_lambda(quad.xy), dtype=np.float64)
    rows = {}
    for name, cls in (("numba", _NumbaChain), ("python", _Chain)):
        ch = cls(inter, intensity, quad, fit, resample=None, hard_core=sm.hard_core,
                 saturate_frozen_separately=False)  # fmt: skip
        for (x, y), k, nd in zip(fit.xy, fit.mark, node_of_fit):
            ch.add(float(x), float(y), int(k), int(nd))
        s = np.array([ch.s_at(float(x), float(y), int(k), int(nd)) for (x, y), k, nd in zip(u, c, node)])
        rows[name] = s
        # the chain's hard-core settings and range
        print(f"{name}: r_max {ch.r_max}, sat {ch.sat_bound} (mode {ch.sat_mode}), penalty {ch.penalty}, "
              f"r0 per block {dict(zip(fit.blocks, [ch.r0_type[fit.type_block == i].max() for i in range(len(fit.blocks))]))}")  # fmt: skip
    sa_trend = lam_node[node, c]
    df = pd.DataFrame({"x": u[:, 0], "y": u[:, 1], "type": [fit.vocab[k][1] for k in c],
                       "block": [fit.vocab[k][0] for k in c], "node": node,
                       "train_trend": tr_trend, "train_S": tr_s, "train_S_raw": tr_raw, "train_h": tr_h,
                       "sampler_trend": sa_trend, "sampler_S_numba": rows["numba"], "sampler_S_python": rows["python"]})  # fmt: skip
    df["train_log_lambda"] = df.train_trend + df.train_S
    df["sampler_log_lambda"] = df.sampler_trend + df.sampler_S_numba
    df["diff"] = df.sampler_log_lambda - df.train_log_lambda
    df["diff_trend"] = df.sampler_trend - df.train_trend
    df["diff_S"] = df.sampler_S_numba - df.train_S
    df["diff_numba_python"] = df.sampler_S_numba - df.sampler_S_python
    df.to_csv(OUT / "consistency.csv", index=False)
    print(f"training: hard core {dict(sm.hard_core.r0)}, penalty {sm.hard_core.penalty}; saturation "
          f"{inter.saturation}; r_max {sm.basis.r_max}")  # fmt: skip
    for col in ("diff", "diff_trend", "diff_S", "diff_numba_python"):
        a = df[col].abs()
        print(f"max |{col}| = {a.max():.3e} (median {a.median():.2e}; > 1e-4 at {(a > 1e-4).sum()} of {N})")
    big = df.loc[df["diff"].abs().nlargest(5).index,
                 ["type", "block", "train_trend", "sampler_trend", "train_S", "sampler_S_numba", "train_h", "diff"]]  # fmt: skip
    print(big.round(5).to_string(index=False))
    print(f"S range at the test points: raw {df.train_S_raw.min():.2f} to {df.train_S_raw.max():.2f}; "
          f"points with hard-core overlap: {(df.train_h > 0).sum()}")  # fmt: skip


if __name__ == "__main__":
    main()
