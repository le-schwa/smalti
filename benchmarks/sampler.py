"""Speed of the birth-death sampler: the Python engine against the numba engine.

Two cases, as in the profiling that motivated the numba engine:

- ``ntekas``: the Region (embedding) fit of ``examples/ntekas/fit_latent.py``
  (``examples/ntekas/out/model_region_emb.pt``), cells and microbes, ~26,000
  points at the plateau, 300 sweeps (``examples/ntekas/evaluate.py``);
- ``zoned``: the true model of ``studies/identifiability`` S3 at L = 150 µm
  (zonation and four interaction curves), ~4,000 points, 400 sweeps.

Measured per case and engine, without compilation:

1. time per sweep at the plateau: the chain is brought to its plateau with the
   numba engine, its points are copied into a chain of each engine, and the
   median of 5 (Python) or 30 (numba) sweeps is taken;
2. time of one whole chain from the empty pattern (``birth_death``, same seed);
3. ``simulate_many(sm, 39)`` of the Ntekas fit, ``n_jobs`` processes (Python:
   ~20 min with 6 processes; ``--skip-python-many`` leaves it out).

The compilation is timed separately, in fresh processes: with an empty numba
cache (``NUMBA_CACHE_DIR`` set to a new folder: compile and write the cache)
and with the cache filled (load only). Results go to
``benchmarks/out/sampler.csv``:

    uv run python benchmarks/sampler.py --jobs 6
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))
sys.path.insert(0, str(ROOT / "studies" / "identifiability"))


def ntekas_smalti():
    from evaluate import load_data, load_models

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp, domain, split = load_data()
        return load_models(pp, domain, split)["Region (embedding)"]


def case(name: str):
    """``(model, intensity, quad, pattern, hard_core, n_sweeps)`` of a case."""
    if name == "ntekas":
        sm = ntekas_smalti()
        m = sm.model
        return m.interaction, m.intensity, sm.quad, sm.split.fit, sm.hard_core, 300
    import truth_zoned as Z

    return (Z.make_truth("S3"), Z.make_intensity("S3", 150.0), Z.T.quad, Z.T.empty,
            Z.T.HARD_CORE, 400)  # fmt: skip


def chain(cls, args, **kw):
    model, intensity, quad, pattern, hc, _ = args
    return cls(model, intensity, quad, pattern, resample=None, hard_core=hc,
               saturate_frozen_separately=False, **kw)  # fmt: skip


def per_sweep(name: str) -> list[dict]:
    from smalti.model.simulate import _Chain, _NumbaChain

    args = case(name)
    warm = chain(_NumbaChain, args)
    rng = np.random.default_rng(0)
    warm.run(150, 150, None, rng)
    live = np.sort(warm.live[: warm.n])
    rows = []
    for engine, cls, reps in (("python", _Chain, 5), ("numba", _NumbaChain, 30)):
        ch = chain(cls, args)
        for i in live:
            ch.add(*warm.xs[i], int(warm.cs[i]), int(warm.nodes[i]))
        r = np.random.default_rng(1)
        ch.run(1, 1, None, r)  # warm-up (and for numba: the compiled code is loaded)
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            ch.run(1, 1, None, r)
            times.append(time.perf_counter() - t0)
        rows.append({"case": name, "engine": engine, "measure": "seconds per sweep",
                     "value": float(np.median(times)), "n_points": ch.n})  # fmt: skip
    return rows


def per_chain(name: str) -> list[dict]:
    from smalti.model import birth_death

    model, intensity, quad, pattern, hc, n_sweeps = case(name)
    rows = []
    for engine in ("numba", "python"):
        t0 = time.perf_counter()
        pp, trace = birth_death(model, quad, pattern, intensity=intensity, hard_core=hc,
                                n_sweeps=n_sweeps, burn_in=n_sweeps // 2, record_every=10,
                                rng=np.random.default_rng(2), engine=engine)  # fmt: skip
        rows.append({"case": name, "engine": engine,
                     "measure": f"seconds per chain ({n_sweeps} sweeps)",
                     "value": time.perf_counter() - t0, "n_points": pp.n})  # fmt: skip
        print(f"  {name} {engine}: chain {rows[-1]['value']:.1f} s, n = {pp.n}, "
              f"violations {int(trace.n_violations.max())}", flush=True)  # fmt: skip
    return rows


def many(jobs: int, skip_python: bool) -> list[dict]:
    from evaluate import BURN_IN, N_SWEEPS

    from smalti.evaluate import simulate_many

    sm = ntekas_smalti()
    rows = []
    for engine in ("numba",) if skip_python else ("numba", "python"):
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sims = simulate_many(sm, 39, seed=0, n_jobs=jobs, n_sweeps=N_SWEEPS, burn_in=BURN_IN,
                                 engine=engine)  # fmt: skip
        rows.append({"case": "ntekas", "engine": engine,
                     "measure": f"simulate_many 39 chains, {jobs} processes",
                     "value": time.perf_counter() - t0,
                     "n_points": float(np.mean([p.n for p in sims]))})  # fmt: skip
        print(f"  simulate_many {engine}: {rows[-1]['value']:.0f} s", flush=True)
    return rows


_COMPILE = """
import time, numpy as np
t0 = time.perf_counter()
from smalti.model import _simulate_numba as nb
from smalti.model import RadialBasis
b = RadialBasis.quadratic(120.0, 8)
v, d, dr = nb.basis_table(b.centres, b.widths, b.r_max, 101)
xs = np.zeros((10, 2)); i8 = np.zeros(10, np.int64); head = np.full(4, -1, np.int64)
st = np.array([0, 10], np.int64); free = np.arange(9, -1, -1, dtype=np.int64)
nb.sweep(np.random.default_rng(0), np.array([1.0]), np.ones((1, 1)), np.zeros((1, 2)), 10.0,
         0.0, xs, i8.copy(), i8.copy(), i8.copy(), head, np.full(10, -1, np.int64),
         np.full(10, -1, np.int64), i8.copy(), i8.copy(), free, st, np.zeros(1, np.int64),
         np.zeros(1, np.int64), np.zeros(2), 60.0, 2, 2, 2, np.zeros((1, 1, 8)), b.centres,
         b.widths, v, d, dr, True, 120.0, np.zeros(1), 30.0, np.zeros((1, 1)), 3.0, 1, False)
print(time.perf_counter() - t0)
"""


def compile_time() -> list[dict]:
    rows = []
    with tempfile.TemporaryDirectory() as cache:
        env = os.environ | {"NUMBA_CACHE_DIR": cache}
        for what in ("compile (empty cache)", "load (cache filled)"):
            out = subprocess.run([sys.executable, "-c", _COMPILE], env=env, check=True,
                                 capture_output=True, text=True)  # fmt: skip
            rows.append({"case": "-", "engine": "numba", "measure": what,
                         "value": float(out.stdout.strip().splitlines()[-1]), "n_points": 0})  # fmt: skip
            print(f"  {what}: {rows[-1]['value']:.2f} s", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--skip-python-many", action="store_true")
    ap.add_argument("--no-many", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rows = compile_time()
    for name in ("zoned", "ntekas"):
        rows += per_sweep(name)
        print(pd.DataFrame(rows[-2:]).to_string(index=False), flush=True)
        rows += per_chain(name)
    if not args.no_many:
        rows += many(args.jobs, args.skip_python_many)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sampler.csv", index=False)
    wide = df.pivot_table(index=["case", "measure"], columns="engine", values="value", sort=False)
    if {"python", "numba"} <= set(wide.columns):
        wide["speed-up"] = wide["python"] / wide["numba"]
    with pd.option_context("display.width", 200):
        print(wide.round(3).to_string())
    print(f"wrote {OUT / 'sampler.csv'}")


if __name__ == "__main__":
    main()
