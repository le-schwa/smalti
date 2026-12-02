"""Throughput of parallel fits against torch threads per process.

The short latent reference fit of ``fit_regression.py`` (Ntekas, 30 epochs) is
run in separate processes: ``P`` at the same time with ``N`` torch threads
each. Reported: the wall time and fits per hour.

    uv run python benchmarks/threads.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

_ONE = """
import sys, time, torch
torch.set_num_threads(int(sys.argv[1]))
sys.path.insert(0, {here!r})
import fit_regression as F
t0 = time.perf_counter()
F.reference_fit("latent")
print(time.perf_counter() - t0)
"""


def run(processes: int, threads: int) -> dict:
    code = _ONE.format(here=str(HERE))
    env = os.environ | {"PYTHONWARNINGS": "ignore"}
    t0 = time.perf_counter()
    procs = [subprocess.Popen([sys.executable, "-c", code, str(threads)], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
             for _ in range(processes)]  # fmt: skip
    fits = [float(p.communicate()[0].strip().splitlines()[-1]) for p in procs]
    wall = time.perf_counter() - t0
    return {"processes": processes, "threads": threads, "wall_s": wall,
            "fit_s_mean": sum(fits) / len(fits), "fits_per_hour": processes * 3600 / wall}  # fmt: skip


def main() -> None:
    cores = os.cpu_count() or 1
    print(f"{cores} logical cores; torch default threads 8 (performance cores)")
    for p, n in ((5, 8), (5, max(1, cores // 5)), (1, 8), (1, cores)):
        r = run(p, n)
        print(f"{p} x {n:2d} threads: wall {r['wall_s']:6.1f} s, one fit {r['fit_s_mean']:6.1f} s, "
              f"{r['fits_per_hour']:6.1f} fits per hour", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
