"""smalti: Spatial Marked point processes with Analysis, Latent Trends and Interactions.

`Smalti`, the wrapper for the standard analysis, `pl`, the plots, `compare`,
the comparison of interaction curves, `evaluate`, the checks of a fitted model
against the data, and `tl`, the trend and the latent field of a fit, are
imported on first access (PEP 562), so ``import smalti`` loads neither torch
nor matplotlib. So are `LATENT_DEFAULTS` and `LATENT_NB68`, the defaults of the
latent field and the previous ones (to reproduce st-analysis nb68).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from smalti import io, model, pp
from smalti.data import Domain, PointPattern

if TYPE_CHECKING:
    from smalti import compare, evaluate, pl, tl
    from smalti._smalti import LATENT_DEFAULTS, LATENT_NB68, Smalti

__version__ = "0.2.0"

_LAZY = {"Smalti": "smalti._smalti", "LATENT_DEFAULTS": "smalti._smalti",
         "LATENT_NB68": "smalti._smalti"}  # fmt: skip
_LAZY_MODULES = ("compare", "evaluate", "pl", "tl")

__all__ = [
    "LATENT_DEFAULTS",
    "LATENT_NB68",
    "Domain",
    "PointPattern",
    "Smalti",
    "available_cores",
    "compare",
    "evaluate",
    "io",
    "model",
    "pl",
    "pp",
    "set_threads",
    "threads_per_process",
    "tl",
]


def set_threads(n: int | None = None, *, default: int | None = None) -> int:
    """Set the number of torch threads of this process; returns the number set.

    ``n``, else the environment variable ``SMALTI_THREADS``, else ``default``;
    with none of them torch keeps its own number. Fits that run in parallel
    processes should share the cores, ``max(1, cores // processes)`` threads
    each: on a 12-core machine (8 performance cores, 17 GB) 3 latent Ntekas
    fits with 4 threads each gave 386 fits per hour, 5 with 2 threads 143 and
    one fit with all threads 190 (``benchmarks/threads.py``); a latent Ntekas
    fit needs ~2 GB, so more parallel fits can run out of memory.
    """
    import os

    import torch

    if n is None:
        env = os.environ.get("SMALTI_THREADS")
        n = int(env) if env else default
    if n is not None:
        torch.set_num_threads(max(1, int(n)))
    return torch.get_num_threads()


def available_cores() -> int:
    """Cores this process may use.

    ``os.process_cpu_count()`` (Python 3.13+), else the CPU affinity
    (``len(os.sched_getaffinity(0))``, Linux), else ``os.cpu_count()``; at
    least 1.
    """
    import os

    if hasattr(os, "process_cpu_count"):
        n = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):
        n = len(os.sched_getaffinity(0))
    else:
        n = os.cpu_count()
    return max(1, int(n or 1))


def threads_per_process(processes: int) -> int:
    """``max(1, cores // processes)``: torch threads for each of ``processes`` parallel fits."""
    import os

    return max(1, (os.cpu_count() or 1) // max(1, int(processes)))


def __getattr__(name: str):
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value  # later accesses skip __getattr__
        return value
    if name in _LAZY_MODULES:
        return importlib.import_module(f"{__name__}.{name}")  # sets the attribute
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
