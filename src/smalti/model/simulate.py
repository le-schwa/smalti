"""Spatial birth-death sampler for the fitted marked Gibbs process.

`birth_death` draws point patterns from

    lambda*(u, c | x) = lambda_c(u) * exp(sat(S(u, c | x)) - penalty * h_b(u | x)),

the model the pseudolikelihood fits: ``S`` the linear interaction, ``sat`` its
optional `Saturation`, ``h_b`` the number of points of the block ``b`` of type
``c`` closer than ``r0_b`` (`HardCore`). By default all blocks are simulated
from scratch in one joint chain, so every interaction curve (cell-cell,
cell-microbe, microbe-microbe) acts on the whole pattern. With ``resample``,
only some blocks are simulated; the points of the others stay at their
observed positions (a conditional chain).

The chain
---------
Geyer-Møller birth-death Metropolis-Hastings (Møller & Waagepetersen 2004,
Algorithm 11.2), birth and death equally likely, starting from the empty
pattern. A birth proposes a quadrature node with probability proportional to
``w * sum_c lambda_c(u_j)`` over the simulated types allowed at the node, a
location uniform in the node's square and a type with probability proportional
to ``lambda_c(u_j)``. With ``Z = w * sum_j sum_c support * lambda_c(u_j)`` the
first-order intensity cancels:

    log alpha_birth = log Z + S*(xi, c | x) - log(n + 1)
    log alpha_death = log n - log Z - S*(eta, c | x \\ eta)

where ``S*`` is the exponent above. With ``S* == 0`` this is the birth-death
chain of a Poisson process with mean ``Z``.

``S*`` at a proposed or existing point is computed as follows. The pairs with
the current simulated points are summed exactly, at their true distances, with
a uniform spatial hash of side ``r_max``. The contribution of the frozen
points is read off the node the point was proposed in: it is computed once per
node, so it is constant within the node's square (the same approximation as
the integral of the pseudolikelihood). In a joint chain it is zero. The hard
core only acts within a block, as in `HardCore` and the likelihood. Since
``resample`` selects whole blocks, a frozen point is never in the same block
as a simulated one, so only simulated points can count towards ``h``.

Saturation of the frozen part
-----------------------------
The fitted model bounds the total sum, ``sat(S_live + S_frozen) - 30 h``. By
default (``saturate_frozen_separately=False``) the frozen field is stored raw
and the total is saturated, so the chain samples the fitted model. The
reference sampler (st-analysis, ``birth_death.py``) instead stores the frozen
field already saturated and saturates the live part on its own,
``sat(S_live) + sat(S_frozen) - 30 h``: a different density whose effective
bound is ``2 * bound``. For ``S_live = S_frozen = 2`` and
``Saturation(3, "soft")`` the fitted model has ``sat(4) = 1.71``, the
reference ``1.2 + 1.2 = 2.4``. ``saturate_frozen_separately=True`` reproduces
the reference. The switch has no effect in a joint chain (nothing is frozen)
or without saturation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from torch import nn

from smalti.data.pattern import PointPattern
from smalti.model.basis import neighbour_sums
from smalti.model.hardcore import HardCore
from smalti.model.intensity import Intensity
from smalti.model.quadrature import Quadrature

_SAT_NONE, _SAT_SOFT, _SAT_HARD = 0, 1, 2


def birth_death(
    model: nn.Module,
    quad: Quadrature,
    pattern: PointPattern,
    *,
    intensity: Intensity | None = None,
    resample: Sequence[str] | None = None,
    hard_core: HardCore | None = None,
    saturate_frozen_separately: bool = False,
    n_sweeps: int = 60,
    burn_in: int = 30,
    record_every: int = 1,
    stop_if_n_exceeds: int | None = None,
    rng: np.random.Generator,
) -> tuple[PointPattern, pd.DataFrame]:
    """Draw a point pattern from the fitted Gibbs process by birth-death MH.

    Parameters
    ----------
    model : nn.Module
        Interaction with ``vocab``, ``basis``, ``theta()``, ``raw(n)`` and
        ``saturation``, e.g. `LinearInteraction` or `EmbeddingInteraction`;
        or a `GibbsModel`, whose interaction is used and whose intensity is the
        default for ``intensity``.
    quad : Quadrature
        Nodes for the birth proposal and the frozen field.
    pattern : PointPattern
        The conditioning pattern (the fit part): gives the vocabulary and, in
        a conditional chain, the frozen points.
    intensity : Intensity, optional
        First-order intensity, read at the quadrature nodes (e.g. a
        `HomogeneousIntensity` or a fitted `GroundMarkIntensity`). Defaults
        to the intensity of a `GibbsModel`; required otherwise.
    resample : sequence of str, optional
        Blocks to simulate. None (default) simulates all blocks of
        ``pattern`` (joint chain); otherwise the points of all other blocks
        are frozen.
    hard_core : HardCore, optional
        Exclusion within a block; every ``r0`` must be below ``basis.r_max``.
    saturate_frozen_separately : bool
        False (default): saturate the total ``S_live + S_frozen``, as the
        fitted model does. True: ``sat(S_live) + sat(S_frozen)``, as the
        reference sampler does. See the module docstring.
    n_sweeps : int
        Number of sweeps, > 0; a sweep is ``max(n, 1)`` proposals.
    burn_in : int
        Sweeps before this index are burn-in; at least one recorded sweep must
        come at or after it. Only checked here, the trace has all sweeps.
    record_every : int
        Record every ``record_every``-th sweep (and always the last one).
    stop_if_n_exceeds : int, optional
        Stop the chain once it holds more points and set ``diverged``. A
        guard against a non-integrable density, not a cap on the pattern.
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    pattern : PointPattern
        Final configuration of the simulated blocks, with the vocabulary and
        name of ``pattern``.
    trace : pd.DataFrame
        One row per recorded sweep: ``sweep``, ``n``, ``n_<block>`` for every
        simulated block, ``birth_rate`` and ``death_rate`` (accepted /
        proposed), ``n_violations`` (same-block pairs closer than ``r0``;
        must be 0) and ``diverged`` (bool, the same in every row).
        ``trace.attrs["Z"]`` is the integrated proposal intensity.

    Raises
    ------
    ValueError
        If the vocabularies of ``model``, ``intensity`` and ``pattern``
        differ, ``resample`` is empty or names an unknown block, an ``r0`` is
        not below ``r_max``, ``Z <= 0``, or ``burn_in`` leaves no recorded
        sweep.

    TypeError
        If ``intensity`` is missing and ``model`` is not a `GibbsModel`.

    Notes
    -----
    Read the trace before the pattern: ``n`` should reach a plateau,
    ``n_violations`` must be 0 and ``diverged`` False.
    """
    from smalti.model.ground_mark import GibbsModel

    if isinstance(model, GibbsModel):
        if intensity is None:
            intensity = model.intensity
        model = model.interaction
    if intensity is None:
        raise TypeError("birth_death needs an intensity unless model is a GibbsModel")
    chain = _Chain(
        model,
        intensity,
        quad,
        pattern,
        resample=resample,
        hard_core=hard_core,
        saturate_frozen_separately=saturate_frozen_separately,
    )
    n_sweeps, burn_in, record_every = int(n_sweeps), int(burn_in), int(record_every)
    if n_sweeps < 1:
        raise ValueError(f"n_sweeps must be > 0, got {n_sweeps}")
    if record_every < 1:
        raise ValueError(f"record_every must be > 0, got {record_every}")
    if burn_in > n_sweeps - 1:  # the last sweep is always recorded
        raise ValueError(f"burn_in={burn_in} leaves no recorded sweep of {n_sweeps}")
    return chain.run(n_sweeps, record_every, stop_if_n_exceeds, rng)


class _Chain:
    """State and moves of one birth-death chain.

    Everything the inner loop touches is a numpy array or a Python scalar:
    point slots ``xs``/``cs``/``nodes``, a compact list ``live`` of occupied
    slots with the inverse ``live_pos``, a stack ``free`` of empty slots, and
    a uniform spatial hash (``bucket_items``/``bucket_count``, ``cell_of``,
    ``bucket_pos``) with O(1) insert and swap-remove.
    """

    def __init__(
        self,
        model: nn.Module,
        intensity: Intensity,
        quad: Quadrature,
        pattern: PointPattern,
        *,
        resample: Sequence[str] | None,
        hard_core: HardCore | None,
        saturate_frozen_separately: bool,
    ) -> None:
        if not (tuple(model.vocab) == tuple(intensity.vocab) == pattern.vocab):
            raise ValueError("model, intensity and pattern must have the same vocab")
        vocab, blocks = pattern.vocab, pattern.blocks
        if resample is None:
            resample = list(blocks)
        if isinstance(resample, str):
            resample = [resample]
        resample = list(dict.fromkeys(resample))
        if not resample:
            raise ValueError("resample selects no blocks; there is nothing to sample")
        unknown = [b for b in resample if b not in blocks]
        if unknown:
            raise ValueError(f"unknown blocks {unknown} in resample; blocks are {list(blocks)}")
        self.vocab = vocab
        self.blocks = blocks
        self.name = pattern.name
        self.sim_blocks = [b for b in blocks if b in resample]
        self.type_block = np.asarray(pattern.type_block, dtype=np.int64)
        sim_block = np.array([b in resample for b in blocks])
        self.sim_type = sim_block[self.type_block]

        basis = model.basis
        self.r_max = float(basis.r_max)
        self.centres = np.asarray(basis.centres, dtype=np.float64)
        self.widths = np.asarray(basis.widths, dtype=np.float64)
        with torch.no_grad():
            theta = model.theta().detach().double().cpu().numpy()  # (K, T, T)
        self.theta_ct = np.ascontiguousarray(theta.transpose(1, 2, 0))  # (T, T, K)

        sat = getattr(model, "saturation", None)
        if sat is None:
            self.sat_mode, self.sat_bound = _SAT_NONE, math.inf
        else:
            self.sat_mode = _SAT_SOFT if sat.mode == "soft" else _SAT_HARD
            self.sat_bound = float(sat.bound)
        self.separately = bool(saturate_frozen_separately)

        # hard core: r0 per type (0 = none), penalty
        self.r0_type = np.zeros(len(vocab))
        self.penalty = 0.0
        if hard_core is not None:
            hard_core._check_blocks(pattern)
            too_wide = {b: r for b, r in hard_core.r0.items() if r >= self.r_max}
            if too_wide:
                raise ValueError(
                    f"hard-core radii {too_wide} must be below r_max = {self.r_max:g} µm"
                )
            for i, (b, _) in enumerate(vocab):
                self.r0_type[i] = hard_core.r0.get(b, 0.0)
            self.penalty = float(hard_core.penalty)
        r0 = {} if hard_core is None else hard_core.r0
        self.r0_block = {b: r0[b] for b in self.sim_blocks if b in r0}

        # proposal: float64 inverse-CDF tables over nodes and, per node, over types
        support = quad.type_support(pattern) & self.sim_type[None, :]
        log_lam = np.asarray(intensity.log_lambda(quad.xy), dtype=np.float64)
        lam = np.where(support, np.exp(np.where(support, log_lam, 0.0)), 0.0)
        w = float(quad.weight)
        node_mass = lam.sum(axis=1) * w
        self.Z = float(node_mass.sum())
        if not (self.Z > 0 and math.isfinite(self.Z)):
            raise ValueError(f"the integrated intensity Z must be finite and > 0, got {self.Z}")
        self.log_Z = math.log(self.Z)
        self.node_cdf = np.cumsum(node_mass / self.Z)
        self.node_cdf[-1] = 1.0
        tot = lam.sum(axis=1, keepdims=True)
        # a node without mass is never proposed; give it a harmless uniform row
        mark_p = np.where(tot > 0, lam / np.maximum(tot, 1e-300), 1.0 / lam.shape[1])
        self.mark_cdf = np.cumsum(mark_p, axis=1)
        self.mark_cdf[:, -1] = 1.0
        self.node_xy = np.asarray(quad.xy, dtype=np.float64)
        self.half = quad.spacing_um / 2.0

        # frozen field per node: raw (default) or saturated (the reference)
        frozen = pattern.subset(~self.sim_type[pattern.mark])
        self.frozen = np.zeros((quad.n_nodes, len(vocab)))
        if frozen.n:
            nb = neighbour_sums(quad.xy, frozen, basis)
            if nb.n_active:
                dtype = next(model.parameters()).dtype
                values = torch.from_numpy(np.array(nb.values, copy=True)).to(dtype)
                with torch.no_grad():
                    s = model(values) if self.separately else model.raw(values)
                self.frozen[nb.active] = s.double().cpu().numpy()

        # spatial hash over the extent of all node squares
        lo = self.node_xy.min(axis=0) - self.half
        hi = self.node_xy.max(axis=0) + self.half
        self.grid_lo = lo
        self.nx = max(math.ceil((hi[0] - lo[0]) / self.r_max), 1)
        self.ny = max(math.ceil((hi[1] - lo[1]) / self.r_max), 1)
        self.bucket_items = np.zeros((self.nx * self.ny, 16), dtype=np.int64)
        self.bucket_count = np.zeros(self.nx * self.ny, dtype=np.int64)

        cap = max(1024, int(2 * self.Z))
        self.xs = np.zeros((cap, 2))
        self.cs = np.zeros(cap, dtype=np.int64)
        self.nodes = np.zeros(cap, dtype=np.int64)
        self.cell_of = np.zeros(cap, dtype=np.int64)
        self.bucket_pos = np.zeros(cap, dtype=np.int64)
        self.live_pos = np.zeros(cap, dtype=np.int64)
        self.live = np.zeros(cap, dtype=np.int64)
        self.free = np.arange(cap - 1, -1, -1, dtype=np.int64)  # stack, top at the end
        self.n_free = cap
        self.n = 0
        self.n_block = np.zeros(len(blocks), dtype=np.int64)

    # -- spatial hash and point slots ------------------------------------------ #

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        gx = min(max(int((x - self.grid_lo[0]) // self.r_max), 0), self.nx - 1)
        gy = min(max(int((y - self.grid_lo[1]) // self.r_max), 0), self.ny - 1)
        return gx, gy

    def near(self, x: float, y: float) -> np.ndarray:
        """Slots of the current points in the 3 x 3 hash cells around (x, y)."""
        gx, gy = self._cell(x, y)
        parts = []
        for ix in range(max(gx - 1, 0), min(gx + 2, self.nx)):
            for iy in range(max(gy - 1, 0), min(gy + 2, self.ny)):
                cell = ix * self.ny + iy
                count = self.bucket_count[cell]
                if count:
                    parts.append(self.bucket_items[cell, :count])
        if not parts:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate(parts)

    def add(self, x: float, y: float, c: int, node: int) -> int:
        """Insert a point; returns its slot."""
        if self.n_free == 0:
            self._grow_points()
        self.n_free -= 1
        i = int(self.free[self.n_free])
        self.xs[i, 0], self.xs[i, 1] = x, y
        self.cs[i], self.nodes[i] = c, node
        gx, gy = self._cell(x, y)
        cell = gx * self.ny + gy
        count = int(self.bucket_count[cell])
        if count == self.bucket_items.shape[1]:
            self._grow_buckets()
        self.bucket_items[cell, count] = i
        self.bucket_count[cell] = count + 1
        self.cell_of[i], self.bucket_pos[i] = cell, count
        self.live[self.n] = i
        self.live_pos[i] = self.n
        self.n += 1
        self.n_block[self.type_block[c]] += 1
        return i

    def remove(self, i: int) -> None:
        """Delete the point in slot ``i`` (swap-remove from bucket and live list)."""
        cell, pos = int(self.cell_of[i]), int(self.bucket_pos[i])
        last = int(self.bucket_count[cell]) - 1
        moved = int(self.bucket_items[cell, last])
        self.bucket_items[cell, pos] = moved
        self.bucket_pos[moved] = pos
        self.bucket_count[cell] = last
        k, last_live = int(self.live_pos[i]), self.n - 1
        moved = int(self.live[last_live])
        self.live[k] = moved
        self.live_pos[moved] = k
        self.n = last_live
        self.n_block[self.type_block[self.cs[i]]] -= 1
        self.free[self.n_free] = i
        self.n_free += 1

    def _grow_points(self) -> None:
        old = self.xs.shape[0]
        new = 2 * old

        def grow(a: np.ndarray) -> np.ndarray:
            out = np.zeros((new, *a.shape[1:]), dtype=a.dtype)
            out[:old] = a
            return out

        self.xs, self.cs, self.nodes = grow(self.xs), grow(self.cs), grow(self.nodes)
        self.cell_of, self.bucket_pos = grow(self.cell_of), grow(self.bucket_pos)
        self.live, self.live_pos = grow(self.live), grow(self.live_pos)
        self.free = grow(self.free)
        self.free[: new - old] = np.arange(new - 1, old - 1, -1)
        self.n_free = new - old

    def _grow_buckets(self) -> None:
        items = np.zeros((self.bucket_items.shape[0], 2 * self.bucket_items.shape[1]), np.int64)
        items[:, : self.bucket_items.shape[1]] = self.bucket_items
        self.bucket_items = items

    # -- the exponent S* ------------------------------------------------------- #

    def s_at(self, x: float, y: float, c: int, node: int, exclude: int = -1) -> float:
        """``sat(S) - penalty * h`` at (x, y) for type ``c``, born in ``node``.

        ``exclude`` is the slot of the point itself (for a death), or -1.
        """
        live, h = 0.0, 0
        cand = self.near(x, y)
        if exclude >= 0 and cand.size:
            cand = cand[cand != exclude]
        if cand.size:
            dx = self.xs[cand, 0] - x
            dy = self.xs[cand, 1] - y
            r = np.sqrt(dx * dx + dy * dy)
            keep = r <= self.r_max
            if keep.any():
                r, cj = r[keep], self.cs[cand[keep]]
                b = np.exp(-0.5 * ((r[:, None] - self.centres) / self.widths) ** 2)  # (n, K)
                live = float((b * self.theta_ct[c, cj]).sum())
                r0 = self.r0_type[c]
                if r0 > 0:
                    same = self.type_block[cj] == self.type_block[c]
                    h = int(np.count_nonzero(same & (r < r0)))
        frozen = float(self.frozen[node, c])
        if self.separately:
            s = _saturate_scalar(live, self.sat_bound, self.sat_mode) + frozen
        else:
            s = _saturate_scalar(live + frozen, self.sat_bound, self.sat_mode)
        return s - self.penalty * h

    # -- the chain -------------------------------------------------------------- #

    def run(
        self,
        n_sweeps: int,
        record_every: int,
        stop_if_n_exceeds: int | None,
        rng: np.random.Generator,
    ) -> tuple[PointPattern, pd.DataFrame]:
        rows = []
        diverged = False
        n_types = self.mark_cdf.shape[1]
        for sweep in range(n_sweeps):
            births = births_acc = deaths = deaths_acc = 0
            for _ in range(max(self.n, 1)):
                if rng.random() < 0.5 or self.n == 0:
                    births += 1
                    node = int(np.searchsorted(self.node_cdf, rng.random()))
                    x = self.node_xy[node, 0] + rng.uniform(-self.half, self.half)
                    y = self.node_xy[node, 1] + rng.uniform(-self.half, self.half)
                    c = min(int(np.searchsorted(self.mark_cdf[node], rng.random())), n_types - 1)
                    log_alpha = self.log_Z + self.s_at(x, y, c, node) - math.log(self.n + 1)
                    if log_alpha >= 0 or rng.random() < math.exp(log_alpha):
                        self.add(x, y, c, node)
                        births_acc += 1
                else:
                    deaths += 1
                    i = int(self.live[int(rng.integers(self.n))])
                    s = self.s_at(
                        self.xs[i, 0], self.xs[i, 1], int(self.cs[i]), int(self.nodes[i]), i
                    )
                    log_alpha = math.log(self.n) - self.log_Z - s
                    if log_alpha >= 0 or rng.random() < math.exp(log_alpha):
                        self.remove(i)
                        deaths_acc += 1
            hit = stop_if_n_exceeds is not None and self.n > int(stop_if_n_exceeds)
            if sweep % record_every == 0 or sweep == n_sweeps - 1 or hit:
                row = {"sweep": sweep, "n": self.n}
                for b in self.sim_blocks:
                    row[f"n_{b}"] = int(self.n_block[self.blocks.index(b)])
                row["birth_rate"] = births_acc / max(births, 1)
                row["death_rate"] = deaths_acc / max(deaths, 1)
                row["n_violations"] = self.violations()
                rows.append(row)
            if hit:
                diverged = True
                break
        trace = pd.DataFrame(rows)
        trace["diverged"] = diverged
        trace.attrs["Z"] = self.Z
        return self.pattern(), trace

    def violations(self) -> int:
        """Same-block pairs of current points closer than their ``r0``."""
        live = self.live[: self.n]
        total = 0
        for b, r0 in self.r0_block.items():
            idx = live[self.type_block[self.cs[live]] == self.blocks.index(b)]
            if len(idx) > 1:
                total += len(cKDTree(self.xs[idx]).query_pairs(np.nextafter(r0, 0.0)))
        return total

    def pattern(self) -> PointPattern:
        live = np.sort(self.live[: self.n])
        return PointPattern(self.xs[live].copy(), self.cs[live].copy(), self.vocab, name=self.name)


def _saturate_scalar(s: float, bound: float, mode: int) -> float:
    """`smalti.model.saturate` for one float; ``mode`` is one of the ``_SAT_*`` codes."""
    if mode == _SAT_NONE or s <= 0.0:
        return s
    if mode == _SAT_SOFT:
        return bound * s / (bound + s)
    return min(s, bound)
