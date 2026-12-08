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
Algorithm 11.2), starting from the empty pattern. Every step proposes a birth
or a death with probability 1/2 each; a death proposed in the empty pattern
leaves it unchanged (the step still counts), so the acceptance probabilities
below hold between 0 and 1 points too. A birth proposes a quadrature node with probability proportional to
``w * sum_c lambda_c(u_j)`` over the simulated types allowed at the node, a
location uniform in the node's square and a type with probability proportional
to ``lambda_c(u_j)``. With ``Z = w * sum_j sum_c support * lambda_c(u_j)`` the
first-order intensity cancels up to the difference between the intensity at
the point and at its node:

    log alpha_birth = log Z + S*(xi, c | x) - log(n + 1) + delta(xi, c)
    log alpha_death = log n - log Z - S*(eta, c | x \\ eta) - delta(eta, c)

where ``S*`` is the exponent above and ``delta(u, c) = log lambda_c(u) - log
lambda_c(node of u)``. For a `GroundMarkIntensity` the two differ where the
node's square straddles a compartment boundary (the region of the point sets
the base, the allowed types and the mark distribution, as in the
pseudolikelihood) and, with a trend scale, through the bilinear reading of the
smoothed trend; a birth of a type not allowed at the point is rejected. For
other intensities ``delta`` is 0. With ``S* == 0`` and ``delta == 0`` this is
the birth-death chain of a Poisson process with mean ``Z``.

A sweep is a fixed number ``m`` of steps, ``max(ceil(Z), 1)`` unless
``proposals_per_sweep`` says otherwise, set once before the chain starts. It
must not depend on the state: the one-step kernel ``P`` leaves the target
``pi`` invariant, so ``pi P^m = pi`` for a fixed ``m``, but a sweep of
``n(x)`` steps is the kernel ``Q(x, .) = P^{n(x)}(x, .)`` with ``pi Q != pi``
(the state is read at times that depend on it). With sweeps of ``max(n, 1)``
steps, as before, a Poisson chain ended at 0.978 Z on average instead of Z.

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
and the total is saturated, so the chain samples the fitted model. With
``saturate_frozen_separately=True`` the frozen field is stored already
saturated and the live part is saturated on its own,
``sat(S_live) + sat(S_frozen) - 30 h``: a different density whose effective
bound is ``2 * bound``. For ``S_live = S_frozen = 2`` and
``Saturation(3, "soft")`` the fitted model has ``sat(4) = 1.71``, the
separate saturation ``1.2 + 1.2 = 2.4``. The option is kept to compare with
chains run that way; it has no effect in a joint chain (nothing is frozen)
or without saturation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from torch import nn

from smalti.data.pattern import PointPattern
from smalti.model.basis import RadialBasis, neighbour_sums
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
    n_sweeps: int = 600,
    burn_in: int = 400,
    record_every: int = 1,
    stop_if_n_exceeds: int | None = None,
    rng: np.random.Generator,
    engine: Literal["numba", "python"] = "numba",
    proposals_per_sweep: int | None = None,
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
        fitted model does. True: ``sat(S_live) + sat(S_frozen)``, each part
        on its own. See the module docstring.
    n_sweeps : int
        Number of sweeps, > 0; a sweep is ``proposals_per_sweep`` steps.
        Default 600.
    burn_in : int
        Sweeps before this index are burn-in; at least one recorded sweep must
        come at or after it. Only checked here, the trace has all sweeps.
        Default 400: from the empty pattern, the Region fit of the Ntekas
        section (~27,000 points) needs ~400 sweeps of ``ceil(Z)`` steps until
        its cells reach their plateau (-16 % after 60, -1.8 % after 300); a
        synthetic pattern of 4,000 points needed ~30. Read the trace.
    record_every : int
        Record every ``record_every``-th sweep (and always the last one).
    stop_if_n_exceeds : int, optional
        Stop the chain once it holds more points and set ``diverged``. A
        guard against a non-integrable density, not a cap on the pattern.
    rng : np.random.Generator
        Source of randomness.
    engine : {"numba", "python"}
        ``"numba"`` (default): each sweep runs in one compiled call
        (`smalti.model._simulate_numba`), about 15 times faster. ``"python"``:
        the reference implementation in numpy, readable and slow, kept for
        tests (``tests/test_simulate_engines.py`` checks the numba engine
        against it) and debugging; not meant for analyses. Same model, proposal and
        acceptance probabilities; the numba engine reads the bumps of the
        basis from a cubic Hermite table (error below 1e-11 per bump). Both
        draw from ``rng`` in the same order, so the same seed gives the same
        chain in both, up to the rounding of the coordinates, until a rounding
        difference flips an acceptance decision. The first numba call in a
        fresh environment compiles the loop (~3 s; cached on disk afterwards).
    proposals_per_sweep : int, optional
        Steps (birth or death proposals) per sweep, fixed for the whole chain;
        default ``max(ceil(Z), 1)``, with ``Z`` the integrated proposal
        intensity of the simulated blocks (``trace.attrs["Z"]``). It must not
        depend on the current number of points: a fixed number of steps of a
        kernel that leaves the target invariant leaves it invariant too, a
        number that depends on the state does not (see the module docstring).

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
        ``trace.attrs["Z"]`` is the integrated proposal intensity and
        ``trace.attrs["proposals_per_sweep"]`` the steps per sweep. A step
        that leaves the empty pattern unchanged counts as neither a birth nor
        a death in the rates.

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
    if engine not in ("numba", "python"):
        raise ValueError(f"engine must be 'numba' or 'python', got {engine!r}")
    cls = _NumbaChain if engine == "numba" else _Chain
    chain = cls(
        model,
        intensity,
        quad,
        pattern,
        resample=resample,
        hard_core=hard_core,
        saturate_frozen_separately=saturate_frozen_separately,
    )
    if proposals_per_sweep is not None:
        if int(proposals_per_sweep) != proposals_per_sweep or proposals_per_sweep < 1:
            raise ValueError(
                f"proposals_per_sweep must be an integer >= 1, got {proposals_per_sweep!r}"
            )
        chain.proposals_per_sweep = int(proposals_per_sweep)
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
        if type(basis) is not RadialBasis:
            raise NotImplementedError(
                f"birth_death supports the Gaussian RadialBasis only, got {type(basis).__name__}"
            )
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
        # the trend at the point itself (Metropolis-Hastings correction of the proposal)
        self.node_log_lam = np.ascontiguousarray(np.where(support, log_lam, -np.inf))
        self.trend = _trend_tables(intensity, quad)
        w = float(quad.weight)
        node_mass = lam.sum(axis=1) * w
        self.Z = float(node_mass.sum())
        if not (self.Z > 0 and math.isfinite(self.Z)):
            raise ValueError(f"the integrated intensity Z must be finite and > 0, got {self.Z}")
        self.log_Z = math.log(self.Z)
        #: steps per sweep, fixed for the chain (see the module docstring)
        self.proposals_per_sweep = max(math.ceil(self.Z), 1)
        self.node_cdf = np.cumsum(node_mass / self.Z)
        self.node_cdf[-1] = 1.0
        tot = lam.sum(axis=1, keepdims=True)
        # a node without mass is never proposed; give it a harmless uniform row
        mark_p = np.where(tot > 0, lam / np.maximum(tot, 1e-300), 1.0 / lam.shape[1])
        self.mark_cdf = np.cumsum(mark_p, axis=1)
        self.mark_cdf[:, -1] = 1.0
        self.node_xy = np.asarray(quad.xy, dtype=np.float64)
        self.half = quad.spacing_um / 2.0

        # frozen field per node: raw (default) or saturated (saturate_frozen_separately)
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
        #: log lambda_c(point) - log lambda_c(node) of every live point (0 for the others)
        self.delta = np.zeros(cap)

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
        self.delta = grow(self.delta)
        self.free = grow(self.free)
        self.free[: new - old] = np.arange(new - 1, old - 1, -1)
        self.n_free = new - old

    def _grow_buckets(self) -> None:
        items = np.zeros((self.bucket_items.shape[0], 2 * self.bucket_items.shape[1]), np.int64)
        items[:, : self.bucket_items.shape[1]] = self.bucket_items
        self.bucket_items = items

    # -- the exponent S* ------------------------------------------------------- #

    def trend_delta(self, x: float, y: float, c: int, node: int) -> float:
        """``log lambda_c(x, y) - log lambda_c(node)``: the Metropolis-Hastings factor of a birth.

        The proposal draws (x, y) uniformly in the square of ``node`` with the
        intensity of the node; the target has the intensity at the point.
        ``-inf`` where ``c`` is not allowed at (x, y); 0 for an intensity
        without regions (see `_trend_tables`).
        """
        if self.trend["mode"] == _TREND_NONE:
            return 0.0
        return _trend_at(x, y, c, node, self.trend) - float(self.node_log_lam[node, c])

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
            for _ in range(self.proposals_per_sweep):
                u = rng.random()
                if u >= 0.5 and self.n == 0:
                    continue  # a death in the empty pattern: the state stays
                if u < 0.5:
                    births += 1
                    node = int(np.searchsorted(self.node_cdf, rng.random()))
                    x = self.node_xy[node, 0] + rng.uniform(-self.half, self.half)
                    y = self.node_xy[node, 1] + rng.uniform(-self.half, self.half)
                    c = min(int(np.searchsorted(self.mark_cdf[node], rng.random())), n_types - 1)
                    d = self.trend_delta(x, y, c, node)
                    if not math.isfinite(d):
                        continue  # c is not allowed at the point: target density 0
                    log_alpha = self.log_Z + self.s_at(x, y, c, node) - math.log(self.n + 1) + d
                    if log_alpha >= 0 or rng.random() < math.exp(log_alpha):
                        i = self.add(x, y, c, node)  # may grow the arrays, delta included
                        self.delta[i] = d
                        births_acc += 1
                else:
                    deaths += 1
                    i = int(self.live[int(rng.integers(self.n))])
                    s = self.s_at(
                        self.xs[i, 0], self.xs[i, 1], int(self.cs[i]), int(self.nodes[i]), i
                    )
                    log_alpha = math.log(self.n) - self.log_Z - s - self.delta[i]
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
        trace.attrs["proposals_per_sweep"] = self.proposals_per_sweep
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


_TREND_NONE, _TREND_TABLE, _TREND_SMOOTH = 0, 1, 2


def _trend_tables(intensity: Intensity, quad: Quadrature) -> dict:
    """What the sampler needs to evaluate ``log lambda_c`` at a point itself.

    The proposal draws a point uniformly in the square of a node with the
    intensity of the node; the target has the intensity at the point. The two
    differ where the square straddles a compartment boundary (the region of
    the point, not of the node, sets the base, the allowed types and the mark
    distribution) and, with a trend scale, through the bilinear reading of the
    smoothed trend. For a `GroundMarkIntensity` this gives:

    - ``mode = _TREND_TABLE`` (no trend scale): ``ltab[node, r, c]``, the trend
      with the inputs of the node and the region ``r``; a point reads the row
      of its node and its own region (a latent field reads its node anyway);
    - ``mode = _TREND_SMOOTH``: the smoothed trend per (region, type) pair on
      the smoothing raster, read bilinearly as `TrendSmoother.read`;

    plus the domain raster of regions (read as `Domain.label_at`). Any other
    intensity has no regions; it is evaluated at the node (``mode =
    _TREND_NONE``, no correction).
    """
    from smalti.model.ground_mark import GroundMarkIntensity

    if not isinstance(intensity, GroundMarkIntensity):
        return {"mode": _TREND_NONE}
    dom = intensity.domain
    lut = intensity._label_to_region
    labels = np.asarray(dom.labels, dtype=np.int64)
    raster = lut[np.clip(labels, -1, len(lut) - 2) + 1]
    out = {
        "region_raster": np.ascontiguousarray(raster, dtype=np.int64),
        "x0": float(dom.origin[0]),
        "y0": float(dom.origin[1]),
        "px": float(dom.px_um),
    }
    was_training = intensity.training
    intensity.eval()  # a latent field at its posterior mean, as `log_lambda`
    try:
        with torch.no_grad():
            if intensity._smoother is None:
                inputs = intensity.inputs(quad.xy)
                inside = np.asarray(inputs["region"]) >= 0
                n_regions, n_types = len(intensity.regions), len(intensity.vocab)
                ltab = np.full((len(quad.xy), n_regions, n_types), -np.inf)
                for r in range(n_regions):
                    sub = {k: np.asarray(v)[inside] for k, v in inputs.items()}
                    sub["region"] = np.full(int(inside.sum()), r, dtype=np.int64)
                    ltab[inside, r] = intensity.log_lambda_inputs(sub).double().cpu().numpy()
                out |= {"mode": _TREND_TABLE, "ltab": np.ascontiguousarray(ltab)}
            else:
                s = intensity._smoother
                nodes = intensity._raw_log_lambda(intensity._grid_inputs)
                out |= {
                    "mode": _TREND_SMOOTH,
                    "field": np.ascontiguousarray(s.smooth(nodes).double().cpu().numpy()),
                    "pair": np.ascontiguousarray(s.pair.cpu().numpy(), dtype=np.int64),
                    "allowed": np.ascontiguousarray(intensity.allowed_rt.cpu().numpy()),
                    "sx0": float(s.origin[0]),
                    "sy0": float(s.origin[1]),
                    "spacing": float(s.spacing),
                    "shape": (int(s.shape[0]), int(s.shape[1])),
                }
    finally:
        intensity.train(was_training)
    return out


def _region_at(x: float, y: float, t: dict) -> int:
    """Region of a point on the domain raster, as `Domain.label_at`; -1 outside every compartment."""
    col = math.floor((x - t["x0"]) / t["px"])
    row = math.floor((y - t["y0"]) / t["px"])
    h, w = t["region_raster"].shape
    if row < 0 or row >= h or col < 0 or col >= w:
        return -1
    return int(t["region_raster"][row, col])


def _trend_at(x: float, y: float, c: int, node: int, t: dict) -> float:
    """``log lambda_c`` at the point (x, y) in the square of ``node`` (see `_trend_tables`).

    ``-inf`` outside every compartment or where ``c`` is not allowed. Only for
    ``mode != _TREND_NONE``.
    """
    r = _region_at(x, y, t)
    if r < 0:
        return -math.inf
    if t["mode"] == _TREND_TABLE:
        return float(t["ltab"][node, r, c])
    if not t["allowed"][r, c]:
        return -math.inf
    h, w = t["shape"]
    gx, gy = (x - t["sx0"]) / t["spacing"], (y - t["sy0"]) / t["spacing"]
    fx, fy = math.floor(gx), math.floor(gy)
    tx, ty = gx - fx, gy - fy
    ch = int(t["pair"][r, c])
    v = 0.0
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):  # the corners of `TrendSmoother.locate`
        cx = min(max(fx + dx, 0), w - 1)
        cy = min(max(fy + dy, 0), h - 1)
        v += (tx if dx else 1.0 - tx) * (ty if dy else 1.0 - ty) * float(t["field"][ch, cy * w + cx])
    return v


def _trend_args(t: dict) -> tuple:
    """The trend tables as positional arguments of `_simulate_numba.sweep` (placeholders when unused)."""
    h, w = t.get("shape", (1, 1))
    return (
        int(t["mode"]),
        t.get("region_raster", np.zeros((1, 1), dtype=np.int64)),
        float(t.get("x0", 0.0)),
        float(t.get("y0", 0.0)),
        float(t.get("px", 1.0)),
        t.get("ltab", np.zeros((1, 1, 1))),
        t.get("field", np.zeros((1, 1))),
        t.get("pair", np.zeros((1, 1), dtype=np.int64)),
        t.get("allowed", np.zeros((1, 1), dtype=np.bool_)),
        float(t.get("sx0", 0.0)),
        float(t.get("sy0", 0.0)),
        float(t.get("spacing", 1.0)),
        int(h),
        int(w),
    )


def _saturate_scalar(s: float, bound: float, mode: int) -> float:
    """`smalti.model.saturate` for one float; ``mode`` is one of the ``_SAT_*`` codes."""
    if mode == _SAT_NONE or s <= 0.0:
        return s
    if mode == _SAT_SOFT:
        return bound * s / (bound + s)
    return min(s, bound)


class _NumbaChain(_Chain):
    """`_Chain` with the inner loop compiled (`smalti.model._simulate_numba`).

    The set-up (model, proposal tables, frozen field, hard core) is that of
    `_Chain`; the point store and the spatial hash are replaced by arrays the
    compiled functions work on: a doubly linked list per hash cell (``head``,
    ``nxt``, ``prv``) instead of fixed-width buckets, and ``state = [n,
    n_free]``. The hash cells have side ``r_max / CELL_SPLIT`` and a point
    looks at the cells within ``CELL_SPLIT`` cells of its own (3 x 3 for 1, 5 x
    5 for 2); both cover every point within ``r_max``.

    The bumps ``exp(-0.5 ((r - centre) / width)^2)`` are read from a cubic
    Hermite table of their values and derivatives (`_simulate_numba.basis_table`)
    instead of calling ``exp`` 8 times per neighbour: ``exp`` took 60-70 % of
    the compiled ``S*``, the table cuts the time per sweep by ~40 %. Its error
    is below 1e-11 per bump, far below the floating-point noise of the sums
    that matters for an acceptance probability; ``table_points=None`` computes
    the bumps exactly.
    """

    #: hash cells per r_max: 2 (side r_max / 2, 5 x 5 search) was 5-12 % faster than
    #: 1 (side r_max, 3 x 3) on the Ntekas fit and an identifiability pattern
    CELL_SPLIT = 2
    #: step of the bump table relative to the narrowest bump: the cubic Hermite error
    #: is then below (0.005)^4 * 3 / 384 = 5e-12 per bump (Ntekas: |S* - exact| < 1e-9)
    TABLE_STEP = 0.005

    def __init__(self, *args, cell_split: int | None = None, table_points: int | None = 0,
                 **kwargs) -> None:  # fmt: skip
        """``table_points``: 0 (default) sizes the bump table from `TABLE_STEP`,
        None computes every bump with ``exp`` (exact), n > 1 uses n points."""
        super().__init__(*args, **kwargs)
        from smalti.model import _simulate_numba as nb

        if table_points == 0:
            step = self.TABLE_STEP * float(np.min(self.widths))
            table_points = min(math.ceil(self.r_max / step) + 1, 1_000_000)
        self.use_table = table_points is not None
        if self.use_table:
            self.table_v, self.table_d, self.dr = nb.basis_table(
                self.centres, self.widths, self.r_max, int(table_points)
            )
        else:  # unused placeholders of the right type
            self.table_v = self.table_d = np.zeros((2, len(self.centres)))
            self.dr = 1.0

        self.reach = int(self.CELL_SPLIT if cell_split is None else cell_split)
        if self.reach < 1:
            raise ValueError(f"cell_split must be >= 1, got {cell_split!r}")
        self.side = self.r_max / self.reach
        lo = self.node_xy.min(axis=0) - self.half
        hi = self.node_xy.max(axis=0) + self.half
        self.grid_lo = np.asarray(lo, dtype=np.float64)
        self.nx = max(math.ceil((hi[0] - lo[0]) / self.side), 1)
        self.ny = max(math.ceil((hi[1] - lo[1]) / self.side), 1)
        self.head = np.full(self.nx * self.ny, -1, dtype=np.int64)
        cap = self.xs.shape[0]
        self.nxt = np.full(cap, -1, dtype=np.int64)
        self.prv = np.full(cap, -1, dtype=np.int64)
        self.state = np.array([0, cap], dtype=np.int64)  # n, n_free
        self.r0_type = np.ascontiguousarray(self.r0_type, dtype=np.float64)
        self.frozen = np.ascontiguousarray(self.frozen, dtype=np.float64)
        del self.bucket_items, self.bucket_count, self.bucket_pos

    # -- capacity ---------------------------------------------------------------- #

    def _ensure_capacity(self, extra: int) -> None:
        """Room for ``extra`` more points (a sweep adds at most ``proposals_per_sweep``)."""
        cap = self.xs.shape[0]
        need = int(self.state[0]) + extra
        if need <= cap:
            return
        new = max(2 * cap, need)

        def grow(a: np.ndarray, fill: int = 0) -> np.ndarray:
            out = np.full((new, *a.shape[1:]), fill, dtype=a.dtype)
            out[:cap] = a
            return out

        self.xs, self.cs, self.nodes = grow(self.xs), grow(self.cs), grow(self.nodes)
        self.cell_of, self.live, self.live_pos = (
            grow(self.cell_of),
            grow(self.live),
            grow(self.live_pos),
        )
        self.nxt, self.prv = grow(self.nxt, -1), grow(self.prv, -1)
        self.delta = grow(self.delta)
        n_free = int(self.state[1])
        free = np.zeros(new, dtype=np.int64)
        # new slots below the old free ones, so the old stack order is kept on top
        free[: new - cap] = np.arange(new - 1, cap - 1, -1)
        free[new - cap : new - cap + n_free] = self.free[:n_free]
        self.free = free
        self.state[1] = n_free + new - cap

    # -- the moves, one at a time (tests and diagnostics) ----------------------- #

    @property
    def n(self) -> int:  # the Python engine's attribute, read from the state
        return int(self.state[0]) if hasattr(self, "state") else self._n

    @n.setter
    def n(self, value: int) -> None:  # only _Chain.__init__ sets it (to 0)
        self._n = int(value)

    def add(self, x: float, y: float, c: int, node: int) -> int:
        from smalti.model import _simulate_numba as nb

        self._ensure_capacity(1)
        return int(nb.add_point(float(x), float(y), int(c), int(node), self.xs, self.cs,
                                self.nodes, self.cell_of, self.head, self.nxt, self.prv,
                                self.live, self.live_pos, self.free, self.state, self.n_block,
                                self.type_block, self.grid_lo, self.side, self.nx, self.ny))  # fmt: skip

    def remove(self, i: int) -> None:
        from smalti.model import _simulate_numba as nb

        nb.remove_point(int(i), self.cs, self.cell_of, self.head, self.nxt, self.prv, self.live,
                        self.live_pos, self.free, self.state, self.n_block, self.type_block)  # fmt: skip

    def s_at(self, x: float, y: float, c: int, node: int, exclude: int = -1) -> float:
        from smalti.model import _simulate_numba as nb

        return float(nb.s_star(float(x), float(y), int(c), int(node), int(exclude), self.xs,
                               self.cs, self.head, self.nxt, self.grid_lo, self.side, self.nx,
                               self.ny, self.reach, self.theta_ct, self.centres, self.widths,
                               self.table_v, self.table_d, self.dr, self.use_table, self.r_max,
                               self.type_block, self.r0_type, self.penalty, self.frozen,
                               self.sat_bound, self.sat_mode, self.separately))  # fmt: skip

    def near(self, x: float, y: float) -> np.ndarray:
        """Slots of the current points in the hash cells searched around (x, y)."""
        gx = min(max(int((x - self.grid_lo[0]) // self.side), 0), self.nx - 1)
        gy = min(max(int((y - self.grid_lo[1]) // self.side), 0), self.ny - 1)
        out = []
        for ix in range(max(gx - self.reach, 0), min(gx + self.reach + 1, self.nx)):
            for iy in range(max(gy - self.reach, 0), min(gy + self.reach + 1, self.ny)):
                j = int(self.head[ix * self.ny + iy])
                while j >= 0:
                    out.append(j)
                    j = int(self.nxt[j])
        return np.array(out, dtype=np.int64)

    # -- the chain -------------------------------------------------------------- #

    def run(
        self,
        n_sweeps: int,
        record_every: int,
        stop_if_n_exceeds: int | None,
        rng: np.random.Generator,
    ) -> tuple[PointPattern, pd.DataFrame]:
        from smalti.model import _simulate_numba as nb

        rows = []
        diverged = False
        for sweep in range(n_sweeps):
            self._ensure_capacity(self.proposals_per_sweep)
            births, births_acc, deaths, deaths_acc = nb.sweep(
                rng, self.proposals_per_sweep, self.node_cdf, self.mark_cdf, self.node_xy, self.half, self.log_Z,
                self.xs, self.cs, self.nodes, self.cell_of, self.head, self.nxt, self.prv,
                self.live, self.live_pos, self.free, self.state, self.n_block, self.type_block,
                self.grid_lo, self.side, self.nx, self.ny, self.reach, self.theta_ct,
                self.centres, self.widths, self.table_v, self.table_d, self.dr, self.use_table,
                self.r_max, self.r0_type, self.penalty, self.frozen, self.sat_bound,
                self.sat_mode, self.separately, self.delta, self.node_log_lam,
                *_trend_args(self.trend),
            )  # fmt: skip
            n = int(self.state[0])
            hit = stop_if_n_exceeds is not None and n > int(stop_if_n_exceeds)
            if sweep % record_every == 0 or sweep == n_sweeps - 1 or hit:
                row = {"sweep": sweep, "n": n}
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
        trace.attrs["proposals_per_sweep"] = self.proposals_per_sweep
        return self.pattern(), trace
