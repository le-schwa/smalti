"""Lumen kernel 300 µm (``Genes_final``) against 800 µm (``Genes_final_l800``), from the saved fits.

No fit. For seeds 0, 1, 2 of both versions (``out/fits_final/`` and
``out/fits_final_l800/``; the 300 µm fits are those of the archived
``studies/archive/genes_versions/run_final.py``):

1. The validation and test PNLL, in total and split by block (cell, microbe)
   and by region of the location (tissue, lumen). The PNLL is a sum over the
   scored points (``-log lambda*`` at the point) and over the nodes and types
   (the integral term), divided by the number of points; both sums split
   exactly by the type's block and by the region of the point or node. A part
   is reported per point of that part (``sum / n_points in it``), so the parts
   are on the scale of the total; the total is checked against `Smalti.pnll`.
2. ``I_rel`` over 1-2 contact diameters (`smalti.compare.interaction_strength`,
   the sizes of ``studies/tumour/difference_common.sizes``: median radius of
   gyration per cell type, 2 µm for microbes), mean over the three seeds of each
   version, and the correlation (Pearson, Spearman) of the two versions over
   the type pairs of each block pair.

Outputs ``out/lumen_kernel_pnll.csv`` (per seed), ``out/lumen_kernel_pnll_summary.csv``
(mean and sd over the seeds), ``out/lumen_kernel_irel.csv`` and
``out/lumen_kernel_irel_corr.csv``.

    caffeinate -i uv run python studies/genes/compare_lumen_kernel.py
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "out"
SEEDS = (0, 1, 2)
VERSIONS = {"300 µm": OUT / "fits_final" / "Genes_final_seed{}.pt",
            "800 µm": OUT / "fits_final_l800" / "Genes_final_l800_seed{}.pt"}  # fmt: skip
WINDOW = (1.0, 2.0)


def _module(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def pnll_parts(sm, part: str) -> pd.DataFrame:
    """Point and integral sums of the PNLL of ``part`` by (block, region); the same
    arithmetic as `smalti.model.likelihood._pnll`, kept per point and per node."""
    from smalti.model.likelihood import EXP_CLIP, _scatter, _unwrap, pseudo_nll

    sm.model.eval()
    d = sm.design(part)
    inter, intensity = _unwrap(sm.model)
    dtype = next(inter.parameters()).dtype
    s_pts = _scatter(inter(d.nb_pts_values.to(dtype)), d.nb_pts_active, d.n_points, d.n_types)
    s_quad = _scatter(inter(d.nb_quad_values.to(dtype)), d.nb_quad_active, d.n_nodes, d.n_types)
    if d.has_hard_core:
        s_pts = s_pts - d.hc_penalty * d.hc_pts[:, d.type_block].to(dtype)
        s_quad = s_quad - d.hc_penalty * d.hc_quad[:, d.type_block].to(dtype)
    n = d.n_points
    both = {k: torch.cat([d.inputs_pts[k], d.inputs_quad[k]]) for k in d.inputs_pts}
    log_lam = intensity.log_lambda_inputs(both)
    mark = d.mark[:, None]
    point = (log_lam[:n].gather(1, mark).squeeze(1) + d.offset
             + s_pts.gather(1, mark).squeeze(1)).double()  # fmt: skip
    expo = torch.clamp(log_lam[n:] + d.offset + s_quad, max=EXP_CLIP)
    expo = torch.where(d.support, expo.double(), -torch.inf)
    integral = d.weight * torch.exp(expo)  # (M, T)
    check = pseudo_nll(sm.model, d).item()
    total = (-(point.sum() - integral.sum()) / n).item()
    if not np.isclose(total, check, rtol=1e-10, atol=0):
        raise ValueError(f"the split PNLL {total} differs from pseudo_nll {check}")

    vocab = sm.split.fit.vocab
    blocks = np.array([b for b, _ in vocab])
    names = dict(sm.domain.names)
    reg_pts = np.array([names.get(int(k), "other") for k in sm.domain.label_at(sm.split[part].xy)])
    reg_quad = np.array([names.get(int(k), "other") for k in sm.domain.label_at(sm.quad.xy)])
    pt_block = blocks[d.mark.numpy()]
    point, integral = point.numpy(), integral.numpy()
    rows = []
    for block in (None, "cell", "microbe"):
        for region in (None, "tissue", "lumen"):
            sel_p = np.ones(n, bool) if block is None else pt_block == block
            if region is not None:
                sel_p &= reg_pts == region
            sel_t = np.ones(len(vocab), bool) if block is None else blocks == block
            sel_q = np.ones(len(reg_quad), bool) if region is None else reg_quad == region
            n_sel = int(sel_p.sum())
            value = (-point[sel_p].sum() + integral[np.ix_(sel_q, sel_t)].sum()) / max(n_sel, 1)
            rows.append({"part": part, "block": block or "all", "region": region or "all",
                         "n_points": n_sel, "pnll": value})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    from smalti import Smalti, compare

    DC = _module("tumour_difference_common", ROOT / "studies" / "tumour" / "difference_common.py")
    sizes = DC.sizes("GSM8516368")
    rows, irel = [], {}
    for version, pattern in VERSIONS.items():
        fits = []
        for seed in SEEDS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sm = Smalti.load(str(pattern).format(seed))
            for part in ("val", "test"):
                rows.append(pnll_parts(sm, part).assign(version=version, seed=seed))
            fits.append(sm)
            print(f"{version} seed {seed}: {sm.pnll(['val', 'test'])}", flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            irel[version] = compare.interaction_strength(fits, window=WINDOW, sizes=sizes)
    per_seed = pd.concat(rows, ignore_index=True)
    per_seed.to_csv(OUT / "lumen_kernel_pnll.csv", index=False)
    summary = (per_seed.groupby(["part", "block", "region", "version"], sort=False)
               .pnll.agg(["mean", "std"]).unstack("version"))  # fmt: skip
    summary.columns = [f"{v} {s}" for s, v in summary.columns]
    summary["800 - 300"] = summary["800 µm mean"] - summary["300 µm mean"]
    summary.to_csv(OUT / "lumen_kernel_pnll_summary.csv")
    print(summary.round(4).to_string())

    keys = ["block_a", "mark_a", "block_b", "mark_b"]
    a, b = irel["300 µm"], irel["800 µm"]
    both = a[keys + ["mean"]].merge(b[keys + ["mean"]], on=keys, suffixes=(" 300", " 800"))
    both["block_pair"] = [
        "-".join(sorted((x, y))) for x, y in zip(both.block_a, both.block_b, strict=True)
    ]
    both.to_csv(OUT / "lumen_kernel_irel.csv", index=False)
    corr = []
    for pair, g in [("all", both), *both.groupby("block_pair")]:
        corr.append({"block_pair": pair, "n_pairs": len(g),
                     "pearson": stats.pearsonr(g["mean 300"], g["mean 800"]).statistic,
                     "spearman": stats.spearmanr(g["mean 300"], g["mean 800"]).statistic})  # fmt: skip
    corr = pd.DataFrame(corr)
    corr.to_csv(OUT / "lumen_kernel_irel_corr.csv", index=False)
    print(corr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
