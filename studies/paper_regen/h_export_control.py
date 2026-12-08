"""Export control: G511 and E514 exported like the reference section, seed-0 fits and simulations.

Data: ``data/ntekas/<gsm>_points_ref.parquet`` (st-analysis ``export_points.py``,
reference settings: the 12 most frequent genera of the section + pooled class,
microbes subsampled at random to 40,000 with one keep probability, support
filter, split ``assign_parts`` seed 0 as column ``part_ref``). The host cells are
the same as in the case-study export. Model: as ``run_common.py --tanh`` (gene
input of the section's own fit cells, 150 µm tissue / 800 µm lumen, hard core
7.6 µm, R = 90 µm, tanh mark net), seed 0, saved to
``studies/tumour/out/fits_refexport_tanh/``.

``--jitter``: step 4, the current case-study export of E514 with every
microbial read that shares its position with another microbial read moved
uniformly within its 2 µm bin (seed 0), saved to
``fits_jitter_tanh/``.

Then 39 simulations per fit and the diagnostics of ``g_lumen_analyse.py``
(counts, envelopes, S at microbial points, genus clustering, map), next to the
case-study fits and the reference, in ``out/export_control/``.

    caffeinate -i uv run python studies/paper_regen/h_export_control.py fit
    caffeinate -i uv run python studies/paper_regen/h_export_control.py diag
"""

from __future__ import annotations

import json
import sys
import warnings
from functools import partial

import numpy as np
import pandas as pd

import common as C
import g_lumen_analyse as G

EC = C.OUT / "export_control"
DATA = C.ROOT / "data" / "ntekas"
SECTIONS = {"G511": "GSM9247063", "E514": "GSM9456848"}
FRACS = {"fit": 0.5, "val": 0.2, "test": 0.3}
HARD_CORE = {"cell": 7.6}


def fits_dir(kind: str):
    return C.TUMOUR / "out" / ("fits_refexport_tanh" if kind == "refexport" else "fits_jitter_tanh")


def load_points(name: str, kind: str):
    from smalti import Domain, PointPattern
    from smalti.pp import Split

    gsm = SECTIONS[name]
    if kind == "refexport":
        df = pd.read_parquet(DATA / f"{gsm}_points_ref.parquet")
        split_col = df.part_ref.map({s: k for k, s in enumerate(FRACS)}).to_numpy()
    else:  # jitter: the case-study export, microbes moved within their 2 µm bin
        df = pd.read_parquet(C.TUMOUR / "out" / f"points_common_g511_{gsm}.parquet").copy()
        rng = np.random.default_rng(0)
        mic = (df.block == "microbe").to_numpy()
        coincident = mic & df.duplicated(["x_um", "y_um"], keep=False).to_numpy()
        coincident &= (df.loc[:, ["x_um", "y_um"]].assign(m=mic).groupby(["x_um", "y_um"]).m.transform("sum") > 1).to_numpy()
        df.loc[coincident, ["x_um", "y_um"]] += rng.uniform(-1.0, 1.0, size=(int(coincident.sum()), 2))
        split_col = df.part_ref.map({s: k for k, s in enumerate(FRACS)}).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = PointPattern.from_dataframe(df, "x_um", "y_um", "mark", block="block", name=gsm)
    with np.load(DATA / f"{gsm}_domain.npz") as z:
        domain = Domain.from_labels(z["labels"], px_um=float(z["px_um"]), origin=tuple(z["origin"]),
                                    names={int(k): v for k, v in json.loads(str(z["names"])).items()},
                                    name=gsm)  # fmt: skip
    split = Split(pp, split_col, tuple(FRACS), FRACS, seed=None)
    return pp, domain, split


def gene_cov(quad, split, name: str, kind: str):
    import anndata
    from genes import gene_input

    from smalti.pp import Covariates

    cache = EC / f"covariates_{kind}_{name}.npz"
    if cache.exists():
        with np.load(cache) as z:
            if np.array_equal(z["xy"], quad.xy):
                return Covariates(z["values"], tuple(str(n) for n in z["names"]), quad)
    _, dom, _ = load_points(name, kind)
    adata = anndata.read_h5ad(C.ROOT.parent / "st-analysis" / "data" / "processed" / f"{SECTIONS[name]}_cell_host.h5ad")
    cov = gene_input(adata, quad, dom, split.fit)
    np.savez(cache, values=cov.values, names=np.array(cov.names), xy=quad.xy)
    return cov


def fit(name: str, kind: str) -> dict:
    import shutil

    from evaluate import SUPPORT

    from smalti import Smalti, set_threads

    set_threads()
    if shutil.disk_usage(C.ROOT).free / 1e9 < 1.0:
        raise RuntimeError("less than 1 GB free; stopped")
    EC.mkdir(parents=True, exist_ok=True)
    pp, dom, split = load_points(name, kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti(pp, dom, SUPPORT, covariates=partial(gene_cov, name=name, kind=kind), split=split, seed=0,
                    hard_core=HARD_CORE)  # fmt: skip
        sm.fit()
    out = fits_dir(kind)
    out.mkdir(parents=True, exist_ok=True)
    sm.save(out / f"{SECTIONS[name]}_{kind}_seed0.pt")
    p = sm.pnll(["fit", "val", "test"])
    return {"section": name, "kind": kind, "n_points": pp.n, "n_fit": sm.split.fit.n} | {f"pnll_{k}": v for k, v in p.items()}


def diagnose(name: str, kind: str) -> dict:
    from smalti import Smalti

    if kind == "casestudy":
        sm = G.load_fit(name, 800)
        cache = C.OUT / "sims_e514_tanh_seed0.npz" if name == "E514" else G.LC / "L800" / "sims_G511.npz"
    elif kind == "reference":
        sm = C.ref_fits(seeds=(0,))[0]
        cache = C.SIMS_REF
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sm = Smalti.load(fits_dir(kind) / f"{SECTIONS[name]}_{kind}_seed0.pt")
        cache = EC / f"sims_{kind}_{name}.npz"
    sims = C.ref_sims(sm, G.N_SIM, cache=cache)
    fitp = sm.split.fit
    out = {"section": name, "export": kind} | {f"pnll_{k}": v for k, v in sm.pnll(["val", "test"]).items()}
    obs, sim = G.counts(sm, fitp), pd.DataFrame([G.counts(sm, q) for q in sims]).mean()
    for k, v in obs.items():
        out[f"obs_{k}"], out[f"sim_{k}"] = v, float(sim[k])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, tests = sm.envelope("G", G.BLOCK_PAIRS, simulated=sims)
    for (a, b), p, q in zip(G.BLOCK_PAIRS, tests.p, tests.p_bh):
        tag = f"{a.split(':')[1]}-{b.split(':')[1]}"
        out[f"p_{tag}"], out[f"p_bh_{tag}"] = float(p), float(q)
    s_obs = G.s_at_microbes(sm, fitp)
    s_sim = np.concatenate([G.s_at_microbes(sm, q) for q in sims])
    for thr in (2.0, 2.9):
        out[f"S>{thr}_obs"], out[f"S>{thr}_sim"] = float((s_obs > thr).mean()), float((s_sim > thr).mean())
    g_obs = G.genus_stats(fitp).set_index("genus")
    g_sim = pd.concat([G.genus_stats(q).set_index("genus") for q in sims]).groupby(level=0).mean()
    gen = g_obs.join(g_sim, lsuffix="_obs", rsuffix="_sim")
    gen["excess_share5"] = gen.share5_sim - gen.share5_obs
    gen.to_csv(EC / f"genus_{kind}_{name}.csv")
    out["share5_obs_all"] = float((g_obs.share5 * g_obs.n).sum() / g_obs.n.sum())
    out["share5_sim_all"] = float((g_sim.share5 * g_sim.n).sum() / g_sim.n.sum())
    top = gen.excess_share5.sort_values(ascending=False).head(5)
    out["top5_excess"] = ", ".join(f"{C.short(g)} {v:+.2f}" for g, v in top.items())
    if kind in ("refexport", "jitter"):
        G.section_map(sm, sims, C.OUT / f"{name.lower()}_sim_map_{kind}.png",
                      f"{name}, {'exported like the reference' if kind == 'refexport' else 'coincident reads jittered'}: "
                      "observed vs one simulation of the seed-0 fit")  # fmt: skip
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
    return out


if __name__ == "__main__":
    C.quiet()
    EC.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1]
    if what == "fit":
        kinds = ["jitter"] if "--jitter" in sys.argv else ["refexport"]
        names = ["E514"] if kinds == ["jitter"] else list(SECTIONS)
        rows = [fit(n, k) for k in kinds for n in names]
        print(pd.DataFrame(rows).to_string(index=False))
        log = EC / "fits.csv"
        old = pd.read_csv(log) if log.exists() else None
        pd.concat([old, pd.DataFrame(rows)]).to_csv(log, index=False)
    elif what == "diag":
        kinds = sys.argv[2:] or ["refexport", "casestudy", "reference"]
        rows = []
        for k in kinds:
            for n in (["E514"] if k == "jitter" else ["ref"] if k == "reference" else list(SECTIONS)):
                rows.append(diagnose(n, k))
        out = EC / "diagnostics.csv"
        old = pd.read_csv(out) if out.exists() else None
        new = pd.DataFrame(rows)
        if old is not None:
            old = old[~old.set_index(["section", "export"]).index.isin(new.set_index(["section", "export"]).index)]
        pd.concat([old, new]).to_csv(out, index=False)
