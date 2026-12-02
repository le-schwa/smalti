"""How runtime and memory of every smalti step grow with the number of points.

Measures, per configuration and model, in a fresh subprocess each:

1. ``PointPattern.from_dataframe``;
2. ``thin`` (split) and ``quadrature``;
3. ``gibbs_design`` of fit, val and test, with the neighbour sums at the points
   and at the nodes and the hard-core counts timed separately (by wrapping the
   package functions at run time; nothing in ``src/`` changes);
4. building the model (`GibbsModel` as `Smalti` builds it);
5. one training epoch (forward, backward, gradient clipping, Adam step): 2
   warm-up epochs, then the median of 10, extrapolated to a 500-epoch fit;
6. ``pseudo_nll`` on every part;
7. with ``--simulate``: one ``birth_death`` sweep, the median of 5 sweeps after
   the chain has (nearly) reached its plateau.

Series:

- ``A``: Ntekas section GSM8516368, more microbes on the same area;
- ``B``: synthetic, one block of 10 types, larger area at the same density;
- ``C``: as B at L = 2000 µm, more types;
- ``D``: Ntekas with 40k microbes, other quadrature spacings.

Every configuration runs ``--repeats`` times; the CSV holds the medians. A
configuration whose step takes longer than 15 min or whose process uses more
than 75 % of the RAM is killed and recorded as not feasible; larger
configurations of that series and model are then skipped. Raw results are
appended to ``benchmarks/out/raw.jsonl``, so an interrupted run resumes.

    uv run python benchmarks/scaling.py --quick
    uv run python benchmarks/scaling.py --series A B C D --repeats 3
    uv run python benchmarks/scaling.py --profile      # cProfile at the largest A
    uv run python benchmarks/scaling.py --analyse      # CSV, exponents, plots only
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import math
import os
import platform
import pstats
import resource
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "ntekas"
REF_OUT = ROOT / "examples" / "ntekas" / "out"
OUT = HERE / "out"
CACHE = OUT / "cache"
RAW = OUT / "raw.jsonl"
SECTION = "GSM8516368"

FRACS = {"fit": 0.5, "val": 0.2, "test": 0.3}
SUPPORT_A = {"cell": "tissue", "microbe": ["tissue", "lumen"]}
HARD_CORE_A = {"cell": 8.4}
LATENT_KW = {"private_dims": {"microbe": 16}, "private_hidden": (32,)}
R0_SYN = 5.0  # hard core of the synthetic series, µm
DENSITY_SYN = 0.01  # points per µm² after the hard core
MAX_STEP_S = 15 * 60
MAX_RAM_FRAC = 0.75
N_WARMUP, N_EPOCHS = 2, 10
N_SWEEPS = 5

SERIES = {
    "A": ["10k", "20k", "40k", "100k", "200k", "500k", "1M", "2M", "all"],
    "B": [500, 1000, 2000, 4000, 8000],
    "C": [5, 10, 20, 40, 80],
    "D": [10, 20, 40],
}
QUICK = {"A": ["10k", "20k", "40k"], "B": [500, 1000], "C": [5, 10], "D": [40, 20]}
MODELS = {
    "A": ["region_emb", "region_lin", "latent_emb"],
    "B": ["region_emb", "region_lin"],
    "C": ["region_emb", "region_lin"],
    "D": ["region_emb", "region_lin", "latent_emb"],
}
MODEL_LABEL = {
    "region_emb": "Region + Embedding",
    "region_lin": "Region + Linear",
    "latent_emb": "Latent-rec + Embedding",
}
N_MIC = {"10k": 10_000, "20k": 20_000, "40k": 40_000, "100k": 100_000, "200k": 200_000,
         "500k": 500_000, "1M": 1_000_000, "2M": 2_000_000, "all": None}  # fmt: skip

#: steps in the order they run; the time of each is recorded as ``t_<step>``
STEPS = [
    "pattern",
    "hardcore_check",
    "split",
    "quadrature",
    "design_fit",
    "design_val",
    "design_test",
    "model",
    "epoch",
    "val_eval",
    "pnll",
    "sim_setup",
    "sim_sweep",
]


# ----------------------------------------------------------------------
# helpers shared by parent and child


def peak_rss_bytes() -> int:
    """Peak resident set size of this process in bytes (macOS: bytes, Linux: KB)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def total_ram_bytes() -> int:
    """Physical memory of the machine in bytes."""
    if sys.platform == "darwin":
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip())
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def environment() -> dict:
    """CPU, cores, threads, versions and device."""
    import torch

    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode()
    else:
        cpu = platform.processor()
    return {
        "cpu": cpu.strip(),
        "cores": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "ram_gb": total_ram_bytes() / 2**30,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": "cpu",
        "mps_available": bool(torch.backends.mps.is_available()),
        "platform": platform.platform(),
    }


def run_key(cfg: dict) -> str:
    q = "quick" if cfg.get("quick") else "full"
    return f"{q}|{cfg['series']}|{cfg['config']}|{cfg['model']}|{cfg['rep']}"


# ----------------------------------------------------------------------
# data


def ntekas_domain():
    """The label raster of GSM8516368, as in ``examples/ntekas/fit_smalti.py``."""
    from smalti import Domain

    with np.load(DATA / f"{SECTION}_domain.npz") as z:
        return Domain.from_labels(
            z["labels"],
            px_um=float(z["px_um"]),
            origin=tuple(z["origin"]),
            names={int(k): v for k, v in json.loads(str(z["names"])).items()},
            name=SECTION,
        )


def prepare_ntekas(sizes: list[str]) -> None:
    """Write the support-filtered, subsampled Ntekas points per size to the cache.

    All points of ``points_full`` inside the support of their block (as
    ``fit_latent.py``), then ``pp.subsample`` of the microbes with seed 0; every
    cell in the support is kept. The vocabulary of the whole filtered pattern is
    stored with every file, so T is the same for every size.
    """
    from smalti import PointPattern
    from smalti.pp import subsample, support_mask

    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [s for s in sizes if not (CACHE / f"ntekas_{s}.parquet").exists()]
    if not todo:
        return
    df = pd.read_parquet(
        DATA / f"{SECTION}_points_full.parquet", columns=["x_um", "y_um", "block", "mark"]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = PointPattern.from_dataframe(df, "x_um", "y_um", "mark", block="block", name=SECTION)
    domain = ntekas_domain()
    keep = support_mask(full, domain, SUPPORT_A)
    full = full.subset(keep)
    vocab = [list(t) for t in full.vocab]
    (CACHE / "ntekas_vocab.json").write_text(json.dumps(vocab))
    for s in todo:
        n = N_MIC[s]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sub = full if n is None else subsample(full, n={"microbe": n}, seed=0)
        names = np.array([f"{b}\t{m}" for b, m in sub.vocab])[sub.mark]
        block, mark = np.char.partition(names.astype(str), "\t")[:, [0, 2]].T
        out = pd.DataFrame({"x_um": sub.xy[:, 0], "y_um": sub.xy[:, 1],
                            "block": pd.Categorical(block), "mark": pd.Categorical(mark)})  # fmt: skip
        out.to_parquet(CACHE / f"ntekas_{s}.parquet")
        print(f"cache: {s}: {sub.n:,} points ({(out.block == 'microbe').sum():,} microbes)")


def synthetic(side_um: float, n_types: int, seed: int) -> pd.DataFrame:
    """Uniform points on ``[0, L]²`` at ~`DENSITY_SYN` after a Matérn-II hard core.

    Poisson at ``lambda0`` with ``(1 - exp(-lambda0 a)) / a = DENSITY_SYN``,
    ``a = pi r0²``; of every pair closer than `R0_SYN` the point with the larger
    index is dropped, so no two kept points are within ``r0``. Marks are uniform
    over ``n_types`` types of the single block ``"cell"``.
    """
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    a = math.pi * R0_SYN**2
    lam0 = -math.log(1.0 - DENSITY_SYN * a) / a
    n0 = rng.poisson(lam0 * side_um**2)
    xy = rng.uniform(0.0, side_um, size=(n0, 2))
    pairs = cKDTree(xy).query_pairs(R0_SYN * (1 + 1e-9), output_type="ndarray")
    drop = np.zeros(n0, dtype=bool)
    drop[pairs.max(axis=1)] = True
    xy = xy[~drop]
    marks = rng.integers(n_types, size=len(xy))
    names = [f"t{k:02d}" for k in range(n_types)]
    return pd.DataFrame({"x_um": xy[:, 0], "y_um": xy[:, 1], "block": "cell",
                         "mark": pd.Categorical.from_codes(marks, names)})  # fmt: skip


# ----------------------------------------------------------------------
# child: one configuration, one model, one repeat


class Recorder:
    """Times the steps, writes the status file the parent watches and the result."""

    def __init__(self, status: Path, result: Path) -> None:
        self.status, self.result = status, result
        self.row: dict = {}

    def start(self, step: str) -> float:
        self.status.write_text(json.dumps({"step": step, "t0": time.monotonic()}))
        return time.perf_counter()

    def stop(self, step: str, t0: float) -> None:
        self.row[f"t_{step}"] = time.perf_counter() - t0
        self.row[f"rss_{step}"] = peak_rss_bytes()
        self.flush()

    def flush(self) -> None:
        self.result.write_text(json.dumps(self.row, default=float))


def design_bytes(d) -> int:
    """``numel * element_size`` over every tensor of a `GibbsDesign`."""
    import torch

    total = 0
    for v in vars(d).values():
        if isinstance(v, torch.Tensor):
            total += v.numel() * v.element_size()
        elif isinstance(v, np.ndarray):
            total += v.nbytes
        elif hasattr(v, "values") and callable(v.values):  # inputs mappings
            for t in v.values():
                if isinstance(t, torch.Tensor):
                    total += t.numel() * t.element_size()
    return int(total)


def mean_neighbours(where: np.ndarray, xy: np.ndarray, r: float, rng, self_pairs: bool) -> float:
    """Mean number of points of ``xy`` within ``r`` of ``where``, on a sample of 2000."""
    from scipy.spatial import cKDTree

    if len(where) == 0 or len(xy) == 0:
        return 0.0
    idx = rng.choice(len(where), size=min(2000, len(where)), replace=False)
    counts = cKDTree(xy).query_ball_point(where[idx], r, return_length=True)
    return float(np.mean(counts) - (1.0 if self_pairs else 0.0))


def child(cfg: dict, status: Path, result: Path) -> None:
    """Run every step of one configuration and write the result after each."""
    import torch

    import smalti.model.likelihood as lik
    from smalti import Domain, PointPattern
    from smalti._smalti import LATENT_NB68
    from smalti.model import (
        EmbeddingInteraction,
        GibbsModel,
        GroundMarkIntensity,
        HardCore,
        Latent,
        LinearInteraction,
        RadialBasis,
        Region,
        Saturation,
        gibbs_design,
        loss_terms,
        pseudo_nll,
        quadrature,
    )
    from smalti.model.simulate import _Chain
    from smalti.pp import Covariates, thin

    warnings.simplefilter("ignore")
    rec = Recorder(status, result)
    rec.row.update(cfg)
    rec.row.update(environment())
    rng = np.random.default_rng(1000 + cfg["rep"])
    series, model_kind = cfg["series"], cfg["model"]

    # -- input data (untimed) ---------------------------------------------------
    if series in ("A", "D"):
        size = cfg["config"] if series == "A" else "40k"
        df = pd.read_parquet(CACHE / f"ntekas_{size}.parquet")
        vocab = [tuple(t) for t in json.loads((CACHE / "ntekas_vocab.json").read_text())]
        domain = ntekas_domain()
        support, hc_spec = SUPPORT_A, HARD_CORE_A
        spacing = float(cfg["config"]) if series == "D" else 20.0
    else:
        side = float(cfg["config"]) if series == "B" else 2000.0
        n_types = int(cfg["config"]) if series == "C" else 10
        df = synthetic(side, n_types, seed=cfg["rep"])
        vocab = [("cell", f"t{k:02d}") for k in range(n_types)]
        domain = Domain.rectangle(side, side, px_um=10.0, name="synthetic")
        support, hc_spec = {"cell": "window"}, {"cell": R0_SYN}
        spacing = 20.0
    rec.row["rss_data"] = peak_rss_bytes()

    # -- 1. pattern ---------------------------------------------------------------
    t = rec.start("pattern")
    pattern = PointPattern.from_dataframe(df, "x_um", "y_um", "mark", block="block",
                                          name=series, vocab=vocab)  # fmt: skip
    rec.stop("pattern", t)
    del df
    hard_core = HardCore(hc_spec)
    t = rec.start("hardcore_check")
    hard_core.check(pattern)
    rec.stop("hardcore_check", t)

    # -- 2. split and quadrature --------------------------------------------------
    t = rec.start("split")
    split = thin(pattern, FRACS, seed=cfg["rep"])
    rec.stop("split", t)
    fit_pp = split.fit
    t = rec.start("quadrature")
    quad = quadrature(domain, fit_pp, support, spacing_um=spacing)
    rec.stop("quadrature", t)
    basis = RadialBasis.quadratic(120.0, 8)
    counts = {b: int((pattern.point_block == i).sum()) for i, b in enumerate(pattern.blocks)}
    rec.row.update(
        n=pattern.n,
        n_fit=fit_pp.n,
        n_val=split.val.n,
        n_test=split.test.n,
        **{f"n_{b}": c for b, c in counts.items()},
        n_nodes=quad.n_nodes,
        T=len(pattern.vocab),
        K=basis.n_basis,
        area_um2=quad.n_nodes * quad.weight,
        nb_per_point=mean_neighbours(fit_pp.xy, fit_pp.xy, basis.r_max, rng, True),
        nb_per_node=mean_neighbours(quad.xy, fit_pp.xy, basis.r_max, rng, False),
    )
    rec.row["pairs_est"] = (pattern.n * rec.row["nb_per_point"]
                            + 3 * quad.n_nodes * rec.row["nb_per_node"])  # fmt: skip
    rec.flush()

    # -- 4 (built first: gibbs_design needs the intensity). Model -----------------
    cov = None
    if model_kind == "latent_emb":
        # the 11 nb68 channels, as in the timings so far (the encoder cost hardly
        # depends on the 2 density channels)
        with np.load(REF_OUT / "covariates_ref_nb68.npz") as z:
            ref_xy, values, names = z["xy"], z["values"], tuple(str(n) for n in z["names"])
        if len(ref_xy) == quad.n_nodes and np.array_equal(ref_xy, quad.xy):
            cov = Covariates(values, names, quad)
        else:  # other spacing: the value of the nearest reference node (timing only)
            from scipy.spatial import cKDTree

            _, idx = cKDTree(ref_xy).query(quad.xy)
            cov = Covariates(values[idx], names, quad)
            rec.row["cov_nearest_node"] = True
    t = rec.start("model")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        if model_kind == "latent_emb":
            terms = [Latent(cov, seed=0, **(LATENT_NB68 | LATENT_KW))]
        else:
            terms = [Region()]
        sat = Saturation(3.0, "soft")
        cls = LinearInteraction if model_kind == "region_lin" else EmbeddingInteraction
        model = GibbsModel(
            cls(fit_pp.vocab, basis, saturation=sat),
            GroundMarkIntensity.from_pattern(
                fit_pp, domain, support, quad=quad, terms=terms,
                calib_weight=1.0 if model_kind == "latent_emb" else 0.0,
            ),
        )  # fmt: skip
    rec.stop("model", t)
    rec.row["n_params"] = sum(p.numel() for p in model.parameters())

    # -- 3. designs, with the neighbour sums and hard-core counts timed apart -----
    sub: dict[str, float] = {}
    orig_nb, orig_counts = lik.neighbour_sums, HardCore.counts

    def timed_nb(where, *a, **kw):
        t0 = time.perf_counter()
        out = orig_nb(where, *a, **kw)
        key = "nb_quad" if where is quad.xy else "nb_pts"
        sub[key] = sub.get(key, 0.0) + time.perf_counter() - t0
        return out

    def timed_counts(self, where, *a, **kw):
        t0 = time.perf_counter()
        out = orig_counts(self, where, *a, **kw)
        sub["hc"] = sub.get("hc", 0.0) + time.perf_counter() - t0
        return out

    lik.neighbour_sums = timed_nb
    HardCore.counts = timed_counts
    designs = {}
    for part in FRACS:
        sub.clear()
        t = rec.start(f"design_{part}")
        designs[part] = gibbs_design(
            split[part], fit_pp, quad, basis, model.intensity, offset=split.offset(part),
            domain=domain, support=support, hard_core=hard_core,
        )  # fmt: skip
        rec.stop(f"design_{part}", t)
        total = rec.row[f"t_design_{part}"]
        for k in ("nb_pts", "nb_quad", "hc"):
            rec.row[f"t_design_{part}_{k}"] = sub.get(k, 0.0)
        rec.row[f"t_design_{part}_rest"] = total - sum(sub.values())
        d = designs[part]
        rec.row[f"design_bytes_{part}"] = design_bytes(d)
        rec.row[f"n_act_pts_{part}"] = int(d.nb_pts_active.numel())
        rec.row[f"n_act_quad_{part}"] = int(d.nb_quad_active.numel())
        rec.flush()
    lik.neighbour_sums, HardCore.counts = orig_nb, orig_counts
    rec.row["design_bytes"] = sum(rec.row[f"design_bytes_{p}"] for p in FRACS)
    rec.row["t_design"] = sum(rec.row[f"t_design_{p}"] for p in FRACS)
    rec.row["rss_design"] = peak_rss_bytes()

    # -- 5. one epoch: as smalti.model.fit, at full PNLL weight -------------------
    d_fit, d_val = designs["fit"], designs["val"]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=0.01)
    weights = getattr(model, "loss_weights", {}) or {}

    def loss():
        if model_kind == "latent_emb":
            terms = loss_terms(model, d_fit)
            out = terms["pnll"]
            for k, v in terms.items():
                if k != "pnll":
                    out = out + weights.get(k, 1.0) * v
            return out
        return pseudo_nll(model, d_fit) + model.penalty()

    def epoch():
        model.train()
        opt.zero_grad()
        loss().backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

    t = rec.start("epoch")
    times = []
    for i in range(N_WARMUP + N_EPOCHS):
        t0 = time.perf_counter()
        epoch()
        if i >= N_WARMUP:
            times.append(time.perf_counter() - t0)
    rec.stop("epoch", t)
    rec.row["t_epoch"] = float(np.median(times))
    rec.row["t_epoch_min"] = float(np.min(times))

    t = rec.start("val_eval")
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        model.eval()
        with torch.no_grad():
            pseudo_nll(model, d_val).item()
        times.append(time.perf_counter() - t0)
    rec.stop("val_eval", t)
    rec.row["t_val_eval"] = float(np.median(times))
    # fit(epochs=500) takes 500 steps and records nll_val every 5 epochs (101 times)
    rec.row["t_fit500"] = 500 * rec.row["t_epoch"] + 101 * rec.row["t_val_eval"]
    rec.flush()

    # -- 6. pnll on all parts ------------------------------------------------------
    t = rec.start("pnll")
    model.eval()
    with torch.no_grad():
        for d in designs.values():
            pseudo_nll(model, d).item()
    rec.stop("pnll", t)

    rec.row["peak_rss"] = peak_rss_bytes()
    rec.row["status"] = "ok"
    rec.flush()

    # -- 7. simulation ---------------------------------------------------------------
    # The interaction is set to 0 first: an untrained interaction is far from a fitted
    # one and drives the chain to several times Z points, while a fitted model holds
    # about n_fit. With S = 0 the chain is Poisson and settles at n = Z ~ n_fit; a sweep
    # is ceil(Z) steps either way, as for a fitted model.
    if cfg.get("simulate") and model_kind != "latent_emb":
        with torch.no_grad():
            for p in model.interaction.parameters():
                p.zero_()
            rec.row["sim_theta_absmax"] = float(model.interaction.theta().abs().max())
        rec.row["sim_status"] = "started"
        t = rec.start("sim_setup")
        model.eval()
        chain = _Chain(model.interaction, model.intensity, quad, fit_pp, resample=None,
                       hard_core=hard_core, saturate_frozen_separately=False)  # fmt: skip
        rec.stop("sim_setup", t)
        sim_rng = np.random.default_rng(cfg["rep"])
        # burn in until the count stops growing by more than 5 % (at most 40 sweeps)
        rec.start("sim_burn")
        t_burn = time.perf_counter()
        prev, n_burn = 0, 0
        while n_burn < 40:
            chain.run(1, 1, None, sim_rng)
            n_burn += 1
            if chain.n > 100 and abs(chain.n - prev) < 0.05 * chain.n:
                break
            prev = chain.n
        rec.row["sim_burn_sweeps"] = n_burn
        rec.row["t_sim_burn"] = time.perf_counter() - t_burn
        rec.row["sim_n"] = chain.n
        rec.row["sim_Z"] = chain.Z
        t = rec.start("sim_sweep")
        times = []
        for _ in range(N_SWEEPS):
            t0 = time.perf_counter()
            chain.run(1, 1, None, sim_rng)
            times.append(time.perf_counter() - t0)
        rec.stop("sim_sweep", t)
        rec.row["t_sim_sweep"] = float(np.median(times))
        rec.row["t_per_proposal_us"] = 1e6 * rec.row["t_sim_sweep"] / max(chain.n, 1)
        rec.row["sim_status"] = "ok"
        rec.row["peak_rss"] = peak_rss_bytes()
        rec.flush()


# ----------------------------------------------------------------------
# parent: run the children under the step and memory limits


def run_one(cfg: dict, quick: bool) -> dict:
    """Run one child; kill it past `MAX_STEP_S` per step or `MAX_RAM_FRAC` of the RAM."""
    import psutil

    tmp = OUT / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    status, result = tmp / "status.json", tmp / "result.json"
    for f in (status, result):
        f.unlink(missing_ok=True)
    cmd = [sys.executable, __file__, "--child", json.dumps(cfg),
           "--status", str(status), "--result", str(result)]  # fmt: skip
    limit = MAX_RAM_FRAC * total_ram_bytes()
    t_start = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ps = psutil.Process(proc.pid)
    reason, max_rss_seen = None, 0
    while proc.poll() is None:
        time.sleep(0.25)
        try:
            rss = ps.memory_info().rss
        except psutil.NoSuchProcess:
            break
        max_rss_seen = max(max_rss_seen, rss)
        if rss > limit:
            reason = f"memory > {MAX_RAM_FRAC:.0%} of RAM"
        try:
            st = json.loads(status.read_text())
            if time.monotonic() - st["t0"] > MAX_STEP_S:
                reason = f"step {st['step']} > {MAX_STEP_S / 60:.0f} min"
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if reason:
            proc.kill()
            break
    out, _ = proc.communicate()
    row = {}
    if result.exists():
        try:
            row = json.loads(result.read_text())
        except json.JSONDecodeError:
            row = {}
    row.update({k: v for k, v in cfg.items() if k not in row})
    row["wall_s"] = time.monotonic() - t_start
    row["max_rss_seen"] = max_rss_seen
    if reason is None and proc.returncode == -9:
        reason = "killed by the OS (SIGKILL), out of memory"
    elif reason is None and proc.returncode != 0:
        tail = (out or "").strip().splitlines()[-3:]
        reason = f"error (exit {proc.returncode}): " + " | ".join(tail)
    if reason is not None and row.get("status") == "ok":
        # killed while simulating: everything else of the run is valid
        row["sim_status"] = f"not feasible: {reason}"
    elif reason is not None:
        row["status"] = "not feasible"
        row["reason"] = reason
        try:
            row["failed_step"] = json.loads(status.read_text())["step"]
        except (FileNotFoundError, json.JSONDecodeError):
            pass
    return row


def load_raw() -> list[dict]:
    if not RAW.exists():
        return []
    return [json.loads(line) for line in RAW.read_text().splitlines() if line.strip()]


def run_series(series: list[str], repeats: int, simulate: bool, quick: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if any(s in series for s in ("A", "D")):
        sizes = (QUICK if quick else SERIES)["A"] if "A" in series else []
        subprocess.run([sys.executable, __file__, "--prepare", *sorted(set(sizes) | {"40k"})],
                       check=True)  # fmt: skip
    done = {run_key(r): r for r in load_raw()}
    for s in series:
        configs = (QUICK if quick else SERIES)[s]
        stopped: set[str] = set()
        no_sim: set[str] = set()
        for config in configs:
            for model in MODELS[s]:
                if model in stopped:
                    continue
                # Latent only where Region (embedding) is still feasible
                if model == "latent_emb" and "region_emb" in stopped:
                    stopped.add(model)
                    continue
                failed = False
                for rep in range(repeats):
                    cfg = {"series": s, "config": config, "model": model, "rep": rep,
                           "simulate": simulate and model not in no_sim,
                           "quick": quick}  # fmt: skip
                    key = run_key(cfg)
                    if key in done and (done[key].get("simulate") or not cfg["simulate"]):
                        row = done[key]
                    else:
                        row = run_one(cfg, quick)
                        with RAW.open("a") as f:
                            f.write(json.dumps(row, default=float) + "\n")
                        done[key] = row
                    msg = (f"{s} {config!s:>5} {MODEL_LABEL[model]:<24} rep {rep}: "
                           f"{row.get('status')}")  # fmt: skip
                    if row.get("status") == "ok":
                        msg += (f"  n={row['n']:,}  design {row['t_design']:.1f} s  "
                                f"epoch {row['t_epoch']:.3f} s  fit500 {row['t_fit500']:.0f} s  "
                                f"peak {row['peak_rss'] / 2**30:.2f} GiB")  # fmt: skip
                        if "t_sim_sweep" in row:
                            msg += f"  sweep {row['t_sim_sweep']:.2f} s (n {row['sim_n']:,})"
                        if str(row.get("sim_status", "")).startswith("not feasible"):
                            msg += f"  simulation {row['sim_status']}"
                            no_sim.add(model)
                    else:
                        msg += f"  ({row.get('reason')})"
                        failed = True
                    print(msg, flush=True)
                    if failed:
                        break
                if failed:
                    stopped.add(model)


# ----------------------------------------------------------------------
# analysis: CSV, exponents, plots, extrapolation


def aggregate(raw: list[dict], quick: bool | None = None) -> pd.DataFrame:
    """Median over the repeats; one row per (series, config, model)."""
    df = pd.DataFrame(raw)
    if quick is not None and "quick" in df:
        df = df[df.quick.fillna(False) == quick]
    rows = []
    for (s, c, m), g in df.groupby(["series", "config", "model"], sort=False):
        ok = g[g.status == "ok"]
        if len(ok) == len(g):
            row = ok.median(numeric_only=True).to_dict()
            row["status"] = "ok"
            row["reason"] = ""
        else:
            bad = g[g.status != "ok"].iloc[0]
            row = g.median(numeric_only=True).to_dict()
            row["status"] = "not feasible"
            row["reason"] = f"{bad.get('reason')} (step {bad.get('failed_step')})"
        row.update(series=s, config=str(c), model=m, model_label=MODEL_LABEL[m],
                   repeats=len(g))  # fmt: skip
        for col in ("cpu", "torch", "numpy", "python", "device", "torch_threads", "cores"):
            if col in g:
                row[col] = g[col].iloc[0]
        rows.append(row)
    out = pd.DataFrame(rows)
    first = ["series", "config", "model", "model_label", "status", "reason", "repeats", "n",
             "n_cell", "n_microbe", "n_fit", "n_nodes", "T", "K", "nb_per_point",
             "nb_per_node", "pairs_est", "design_bytes", "peak_rss", "t_fit500"]  # fmt: skip
    cols = [c for c in first if c in out] + [c for c in out if c not in first]
    return out[cols]


#: steps of the exponent table and the plots (``t_<step>`` columns)
FIT_STEPS = ["pattern", "split", "quadrature", "design_fit_nb_pts", "design_fit_nb_quad",
             "design", "model", "epoch", "val_eval", "pnll", "sim_sweep",
             "peak_rss", "design_bytes"]  # fmt: skip


def exponents(table: pd.DataFrame) -> pd.DataFrame:
    """``b`` of ``y = a * x^b`` per series, model and step (x = n for A, B, D; T for C)."""
    rows = []
    for (s, m), g in table[table.status == "ok"].groupby(["series", "model"], sort=False):
        x = g["T"] if s == "C" else (g["n_nodes"] if s == "D" else g["n"])
        for step in FIT_STEPS:
            col = step if step in ("peak_rss", "design_bytes") else f"t_{step}"
            if col not in g:
                continue
            y = g[col]
            ok = (y > 0) & np.isfinite(y)
            if ok.sum() < 3:
                continue
            b, loga = np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)
            # exponent on the largest three sizes only: the asymptotic slope
            top = np.argsort(x[ok].to_numpy())[-3:]
            b_top = np.polyfit(np.log(x[ok].to_numpy()[top]), np.log(y[ok].to_numpy()[top]), 1)[0]
            rows.append({"series": s, "model": m, "x": "T" if s == "C" else
                         ("M" if s == "D" else "n"), "step": step, "b": b, "b_top3": b_top,
                         "a": math.exp(loga), "n_sizes": int(ok.sum())})  # fmt: skip
    return pd.DataFrame(rows)


def plots(table: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from smalti import pl
    from smalti.pl._style import _style

    ok = table[table.status == "ok"]
    steps = {"pattern": "from_dataframe", "split": "thin", "quadrature": "quadrature",
             "design": "gibbs_design (3 parts)", "model": "build model",
             "epoch": "1 epoch", "pnll": "pnll (3 parts)", "sim_sweep": "1 sweep"}  # fmt: skip
    colors = dict(zip(steps, pl.CATEGORICAL, strict=False))

    # time per step against n, A and B side by side (Region + Embedding)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, s, title in zip(axes, "AB", ("A: Ntekas, more microbes on the same area",
                                         "B: synthetic, larger area at the same density")):  # fmt: skip
        g = ok[(ok.series == s) & (ok.model == "region_emb")].sort_values("n")
        for step, label in steps.items():
            col = f"t_{step}"
            if col in g and g[col].notna().any():
                ax.plot(g.n, g[col], "o-", color=colors[step], lw=pl.LINE_WIDTH, ms=4, label=label)
        ax.set(xscale="log", yscale="log", xlabel="points n", ylabel="time (s)", title=title)
        _style(ax, grid=True)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Time per step, Region + Embedding (median of repeats)", color=pl.TEXT)
    fig.savefig(OUT / "time_per_step.png", dpi=150)
    plt.close(fig)

    # peak memory and design size against n
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    mcolors = dict(zip(MODEL_LABEL, pl.CATEGORICAL, strict=False))
    for ax, s in zip(axes, "AB"):
        for m in MODELS[s]:
            g = ok[(ok.series == s) & (ok.model == m)].sort_values("n")
            if g.empty:
                continue
            ax.plot(g.n, g.peak_rss / 2**30, "o-", color=mcolors[m], lw=pl.LINE_WIDTH, ms=4,
                    label=f"peak RSS, {MODEL_LABEL[m]}")  # fmt: skip
            ax.plot(g.n, g.design_bytes / 2**30, "s--", color=mcolors[m], lw=1, ms=3,
                    label=f"design size, {MODEL_LABEL[m]}")  # fmt: skip
        ram = total_ram_bytes() / 2**30
        ax.axhline(MAX_RAM_FRAC * ram, color=pl.TEXT_2, lw=0.8, ls=":")
        ax.text(0.02, MAX_RAM_FRAC * ram * 1.08, transform=ax.get_yaxis_transform(),
                s=
                f"{MAX_RAM_FRAC:.0%} of RAM", color=pl.TEXT_2, fontsize=8)  # fmt: skip
        ax.set(xscale="log", yscale="log", xlabel="points n", ylabel="GiB",
               title=f"Series {s}")  # fmt: skip
        _style(ax, grid=True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Peak memory and design size", color=pl.TEXT)
    fig.savefig(OUT / "memory.png", dpi=150)
    plt.close(fig)

    # epoch time against T
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    for m in MODELS["C"]:
        g = ok[(ok.series == "C") & (ok.model == m)].sort_values("T")
        if g.empty:
            continue
        ax.plot(g["T"], g.t_epoch, "o-", color=mcolors[m], lw=pl.LINE_WIDTH, ms=4,
                label=MODEL_LABEL[m])  # fmt: skip
    ax.set(xscale="log", yscale="log", xlabel="types T", ylabel="time per epoch (s)",
           title="C: synthetic, L = 2000 µm, more types")  # fmt: skip
    ax.set_xticks(SERIES["C"], [str(t) for t in SERIES["C"]])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    _style(ax, grid=True)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "epoch_vs_types.png", dpi=150)
    plt.close(fig)


def cost_model(table: pd.DataFrame) -> dict:
    """Per-pair and per-element costs, from the largest feasible Region runs of A and B.

    - design time per (location, point) pair within ``r_max``: ``t_design / pairs_est``;
    - peak memory per pair of the largest single `neighbour_sums` call (fit points
      against fit points, ``P_max = n_fit * nb_per_point``): ``(peak_rss - rss_data)
      / P_max``, over runs with ``P_max >= 3e7`` (below, the fixed costs dominate);
    - epoch time ``alpha * M + beta * n_fit`` per model, least squares (>= 0) over
      the Ntekas runs of A and D (T = 34); other T scale as ``T / 34`` (series C
      gives ~T^0.7, so this errs high);
    - simulation time per proposal, linear in the neighbours per point.
    """
    ok = table[(table.status == "ok") & table.series.isin(["A", "B"])].copy()
    ok["p_max"] = ok.n_fit * ok.nb_per_point
    ok["elements"] = (ok.n_act_pts_fit + ok.n_act_quad_fit) * ok.K * ok["T"]
    reg = ok[ok.model != "latent_emb"]
    big = reg[reg.p_max >= 3e7]
    ntekas = table[(table.status == "ok") & table.series.isin(["A", "D"])]
    epoch = {}
    for m, g in ntekas.groupby("model"):
        x = np.column_stack([g.n_nodes, g.n_fit]).astype(float)
        coef = np.linalg.lstsq(x, g.t_epoch.to_numpy(float), rcond=None)[0]
        if (coef < 0).any():  # one term only: keep the better of the two
            fits = [np.linalg.lstsq(x[:, [j]], g.t_epoch.to_numpy(float), rcond=None)
                    for j in (0, 1)]  # fmt: skip
            j = int(np.argmin([f[1][0] if len(f[1]) else np.inf for f in fits]))
            coef = np.zeros(2)
            coef[j] = fits[j][0][0]
        epoch[m] = (float(coef[0]), float(coef[1]))
    out = {
        "s_per_pair": float(np.median(reg.t_design / reg.pairs_est)),
        "bytes_per_pair": float(np.median((big.peak_rss - big.rss_data) / big.p_max)),
        "base_bytes": float(np.median(ok.rss_data)),
        "epoch_s_per_node_and_fit_point": epoch,
        "val_over_epoch": float(np.median(ok.t_val_eval / ok.t_epoch)),
    }
    sim = reg.dropna(subset=["t_per_proposal_us"])
    if len(sim) >= 2:
        slope, icpt = np.polyfit(sim.nb_per_point, sim.t_per_proposal_us, 1)
        out["proposal_us"] = (float(icpt), float(slope))
    a = ok[ok.series == "A"].sort_values("n_fit")
    if not a.empty:  # Ntekas: neighbours per point grow linearly with n_fit (same area)
        out["ntekas_nb_per_fit_point"] = float(a.nb_per_point.iloc[-1] / a.n_fit.iloc[-1])
        out["ntekas_nb_node_per_fit_point"] = float(a.nb_per_node.iloc[-1] / a.n_fit.iloc[-1])
        out["ntekas_nodes"] = float(a.n_nodes.iloc[-1])
        out["ntekas_cells"] = float(a.n_cell.iloc[-1])
    return out


def predict(cm: dict, n: float, n_fit: float, nb_point: float, nb_node: float,
            nodes: float, n_types: int, k: int = 8) -> dict:  # fmt: skip
    """Design time, peak memory, fit and sweep time from `cost_model`."""
    pairs = n * nb_point + 3 * nodes * nb_node
    p_max = n_fit * nb_point
    out = {
        "nb_per_point": nb_point,
        "pairs": pairs,
        "p_max": p_max,
        "design_gb": (n + 3 * nodes) * k * n_types * 4 / 1e9,
        "t_design_s": cm["s_per_pair"] * pairs,
        "peak_rss_gb": (cm["base_bytes"] + cm["bytes_per_pair"] * p_max) / 1e9,
    }
    for m, (alpha, beta) in cm["epoch_s_per_node_and_fit_point"].items():
        t_epoch = (alpha * nodes + beta * n_fit) * n_types / 34
        out[f"t_fit500_{m}_s"] = t_epoch * (500 + 101 * cm["val_over_epoch"])
    if "proposal_us" in cm:
        icpt, slope = cm["proposal_us"]
        out["t_sweep_s"] = (icpt + slope * nb_point) * 1e-6 * n_fit
    ram = total_ram_bytes()
    out["fits_ram"] = bool(out["peak_rss_gb"] * 1e9 <= MAX_RAM_FRAC * ram * 1.001)
    return out


def extrapolate(table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Ntekas with all points and a typical Xenium section, and the largest feasible n.

    Ntekas: the neighbours per point and per node are scaled linearly in n_fit from
    the largest feasible A run (same area; the microbes are clustered, so this is
    ~1.7 times the uniform value). Xenium: 500k cells, one block, 30 types, 10 mm²,
    uniform (``nb = density_fit * pi * r_max²``), a lower bound for clustered tissue.
    """
    cm = cost_model(table)
    r_max, rows = 120.0, []
    if "ntekas_nb_per_fit_point" in cm:
        n = 5_556_804
        n_fit = FRACS["fit"] * n
        rows.append({"case": "Ntekas GSM8516368, all 5.56 M points (21.3 mm²)", "n": n,
                     **predict(cm, n, n_fit, cm["ntekas_nb_per_fit_point"] * n_fit,
                               cm["ntekas_nb_node_per_fit_point"] * n_fit,
                               cm["ntekas_nodes"], 34)})  # fmt: skip
        n_in_support = 4_432_718  # 15,522 cells + 4,417,196 microbes in the support
        n_fit = FRACS["fit"] * n_in_support
        rows.append({"case": "Ntekas, all 4.43 M points in the support", "n": n_in_support,
                     **predict(cm, n_in_support, n_fit, cm["ntekas_nb_per_fit_point"] * n_fit,
                               cm["ntekas_nb_node_per_fit_point"] * n_fit,
                               cm["ntekas_nodes"], 34)})  # fmt: skip
        # largest n with peak < 75 % RAM: base + beta * c * n_fit² = limit
        limit = MAX_RAM_FRAC * total_ram_bytes()
        n_fit_max = math.sqrt((limit - cm["base_bytes"]) / cm["bytes_per_pair"]
                              / cm["ntekas_nb_per_fit_point"])  # fmt: skip
        n_max = n_fit_max / FRACS["fit"]
        rows.append({"case": f"Ntekas, largest feasible n ({n_max - cm['ntekas_cells']:,.0f} "
                     "microbes)", "n": n_max,
                     **predict(cm, n_max, n_fit_max, cm["ntekas_nb_per_fit_point"] * n_fit_max,
                               cm["ntekas_nb_node_per_fit_point"] * n_fit_max,
                               cm["ntekas_nodes"], 34)})  # fmt: skip
    area, n = 10e6, 500_000
    n_fit = FRACS["fit"] * n
    nb = n_fit / area * math.pi * r_max**2
    rows.append({"case": "Xenium, 500k cells, 1 block, 30 types, 10 mm² (uniform)", "n": n,
                 **predict(cm, n, n_fit, nb, nb, area / 400.0, 30)})  # fmt: skip
    # Xenium-like density (0.05 per µm²): largest area that fits
    dens_fit = FRACS["fit"] * 0.05
    nb = dens_fit * math.pi * r_max**2
    limit = MAX_RAM_FRAC * total_ram_bytes()
    n_fit_max = (limit - cm["base_bytes"]) / cm["bytes_per_pair"] / nb
    n_max = n_fit_max / FRACS["fit"]
    rows.append({"case": f"Xenium density, largest feasible n ({n_max / 0.05 / 1e6:.2f} mm²)",
                 "n": n_max, **predict(cm, n_max, n_fit_max, nb, nb,
                                       n_max / 0.05 / 400.0, 30)})  # fmt: skip
    return pd.DataFrame(rows), cm


def analyse(quick: bool) -> None:
    raw = load_raw()
    if not raw:
        raise SystemExit(f"no results in {RAW}")
    table = aggregate(raw, quick=quick)
    table.to_csv(OUT / "scaling.csv", index=False)
    exp = exponents(table)
    exp.to_csv(OUT / "exponents.csv", index=False)
    show = ["series", "config", "model", "status", "n", "n_nodes", "T", "nb_per_point",
            "nb_per_node", "t_pattern", "t_split", "t_quadrature", "t_design_fit_nb_pts",
            "t_design_fit_nb_quad", "t_design", "t_model", "t_epoch", "t_fit500", "t_pnll",
            "t_sim_sweep", "design_bytes", "peak_rss", "reason"]  # fmt: skip
    with pd.option_context("display.width", 250, "display.max_columns", 40,
                           "display.max_colwidth", 60):  # fmt: skip
        print(
            table[[c for c in show if c in table]].to_string(
                index=False, float_format="{:.4g}".format
            )
        )
        if not exp.empty:
            print("\nexponents b of y = a * x^b")
            piv = exp.pivot_table(index=["series", "model"], columns="step", values="b")
            print(piv.to_string(float_format="{:.2f}".format))
    try:
        ext, cm = extrapolate(table)
        ext.to_csv(OUT / "extrapolation.csv", index=False)
        (OUT / "cost_model.json").write_text(json.dumps(cm, indent=2))
        print("\ncost model", json.dumps(cm, indent=2))
        print("\nextrapolation")
        with pd.option_context("display.max_colwidth", 80):
            print(ext.set_index("case").T.to_string(float_format="{:.4g}".format))
    except (ValueError, TypeError, np.linalg.LinAlgError) as err:
        print(f"no extrapolation: {err}")
    plots(table)
    print(f"\nwrote {OUT / 'scaling.csv'}, exponents.csv, extrapolation.csv and the plots")


# ----------------------------------------------------------------------
# profile


def profile_child(cfg: dict, path: Path) -> None:
    """cProfile of ``gibbs_design`` (fit) and of one epoch; top 15 by own time."""
    import torch

    from smalti import PointPattern
    from smalti.model import (
        EmbeddingInteraction,
        GibbsModel,
        GroundMarkIntensity,
        HardCore,
        RadialBasis,
        Region,
        Saturation,
        gibbs_design,
        pseudo_nll,
        quadrature,
    )
    from smalti.pp import thin

    warnings.simplefilter("ignore")
    df = pd.read_parquet(CACHE / f"ntekas_{cfg['config']}.parquet")
    vocab = [tuple(t) for t in json.loads((CACHE / "ntekas_vocab.json").read_text())]
    pattern = PointPattern.from_dataframe(df, "x_um", "y_um", "mark", block="block", vocab=vocab)
    domain = ntekas_domain()
    split = thin(pattern, FRACS, seed=0)
    quad = quadrature(domain, split.fit, SUPPORT_A, spacing_um=20.0)
    basis = RadialBasis.quadratic(120.0, 8)
    torch.manual_seed(0)
    model = GibbsModel(
        EmbeddingInteraction(split.fit.vocab, basis, saturation=Saturation(3.0, "soft")),
        GroundMarkIntensity.from_pattern(split.fit, domain, SUPPORT_A, quad=quad, terms=[Region()]),
    )
    hc = HardCore(HARD_CORE_A)
    report = io.StringIO()
    prof = cProfile.Profile()
    prof.enable()
    d = gibbs_design(split.fit, split.fit, quad, basis, model.intensity, domain=domain,
                     support=SUPPORT_A, hard_core=hc)  # fmt: skip
    prof.disable()
    report.write(f"# gibbs_design (fit), Ntekas n_mic = {cfg['config']}, {pattern.n:,} points\n")
    pstats.Stats(prof, stream=report).sort_stats("tottime").print_stats(15)
    pstats.Stats(prof, stream=report).sort_stats("cumulative").print_stats(15)

    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=0.01)

    def epoch():
        model.train()
        opt.zero_grad()
        (pseudo_nll(model, d) + model.penalty()).backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

    for _ in range(2):
        epoch()
    prof = cProfile.Profile()
    prof.enable()
    epoch()
    prof.disable()
    report.write("\n# one epoch, Region + Embedding\n")
    pstats.Stats(prof, stream=report).sort_stats("tottime").print_stats(15)
    with torch.autograd.profiler.profile() as tp:
        epoch()
    report.write("\n# one epoch, torch.autograd.profiler (top 15 by self CPU time)\n")
    report.write(tp.key_averages().table(sort_by="self_cpu_time_total", row_limit=15))
    path.write_text(report.getvalue())


def run_profile() -> None:
    table = aggregate(load_raw(), quick=None)
    a = table[(table.series == "A") & (table.model == "region_emb") & (table.status == "ok")]
    if a.empty:
        raise SystemExit("no feasible A run to profile; run --series A first")
    config = a.sort_values("n").config.iloc[-1]
    path = OUT / f"profile_A_{config}.txt"
    subprocess.run([sys.executable, __file__, "--profile-child", json.dumps({"config": config}),
                    "--result", str(path)], check=True)  # fmt: skip
    print(path.read_text())


# ----------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--series", nargs="+", choices=list(SERIES), default=list(SERIES))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--simulate", action="store_true", help="also time birth_death sweeps")
    ap.add_argument("--quick", action="store_true", help="small sizes, one repeat")
    ap.add_argument("--analyse", action="store_true", help="only the CSV, exponents and plots")
    ap.add_argument("--profile", action="store_true", help="cProfile at the largest A size")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--profile-child", help=argparse.SUPPRESS)
    ap.add_argument("--prepare", nargs="*", help=argparse.SUPPRESS)
    ap.add_argument("--status", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        child(json.loads(args.child), args.status, args.result)
        return
    if args.profile_child:
        profile_child(json.loads(args.profile_child), args.result)
        return
    if args.prepare is not None:
        prepare_ntekas(args.prepare)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "environment.json").write_text(json.dumps(environment(), indent=2))
    if args.profile:
        run_profile()
        return
    if not args.analyse:
        repeats = 1 if args.quick else args.repeats
        run_series(args.series, repeats, args.simulate, args.quick)
    analyse(args.quick)


if __name__ == "__main__":
    main()
