"""A corrected copy of smalti's numba birth-death sampler (the default is unchanged).

Step 0 (``consistency.py``) found one difference between the conditional
intensity of the training and of the sampler. The interaction part is the
same, but the sampler proposes a point uniformly in the square of a
quadrature node with the trend of the *node*, and never corrects for the
trend at the point itself. Where a node square straddles the tissue/lumen
boundary (0.8 % of random locations in E514), a point gets the trend of the
wrong region (up to 1.3 in log lambda), and a type that is not allowed in the
point's own region can be born there.

The correction is an exact Metropolis-Hastings factor: with the proposal
density proportional to lambda_c(node(u)) on the node square and the target
lambda_c(u) exp(s(u, c)), a birth is accepted with

    log alpha = log Z + s - log(n + 1) + delta,  delta = log lambda_c(u) - log lambda_c(node),

and a death with ``- delta`` of the removed point. ``log lambda_c(u)`` is the
trend with the latent inputs of the node and the region of ``u``
(``-inf`` where ``c`` is not allowed: the birth is rejected). This matches
the training exactly (see ``consistency.py``).

    from sampler_corrected import simulate_many_corrected
    sims = simulate_many_corrected(sm, 39, seed=0)
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import torch
from numba import njit

from smalti.model import _simulate_numba as nb
from smalti.model.simulate import _NumbaChain


@njit(cache=True)
def _region_at(x, y, region_raster, x0, y0, px):
    col = math.floor((x - x0) / px)
    row = math.floor((y - y0) / px)
    h, w = region_raster.shape
    if row < 0 or row >= h or col < 0 or col >= w:
        return -1
    return region_raster[row, col]


@njit(cache=True)
def sweep_corrected(rng, m, node_cdf, mark_cdf, node_xy, half, log_Z, xs, cs, nodes, cell_of, head, nxt,
                    prv, live, live_pos, free, state, n_block, type_block, grid_lo, side, nx, ny,
                    reach, theta_ct, centres, widths, table_v, table_d, dr, use_table, r_max, r0_type,
                    penalty, frozen, sat_bound, sat_mode, separately,
                    delta, ltab, node_region, region_raster, x0, y0, px):  # fmt: skip
    """`smalti.model._simulate_numba.sweep` with the trend correction ``delta``."""
    n_types = mark_cdf.shape[1]
    births = births_acc = deaths = deaths_acc = 0
    for _ in range(m):
        n = state[0]
        u = rng.random()
        if u >= 0.5 and n == 0:
            continue
        if u < 0.5:
            births += 1
            node = np.searchsorted(node_cdf, rng.random())
            x = node_xy[node, 0] - half + 2.0 * half * rng.random()
            y = node_xy[node, 1] - half + 2.0 * half * rng.random()
            c = min(np.searchsorted(mark_cdf[node], rng.random()), n_types - 1)
            r_u = _region_at(x, y, region_raster, x0, y0, px)
            if r_u < 0:
                continue  # outside every compartment: target density 0
            d = ltab[node, r_u, c] - ltab[node, node_region[node], c]
            if not math.isfinite(d):
                continue  # type not allowed at u: target density 0
            s = nb.s_star(x, y, c, node, -1, xs, cs, head, nxt, grid_lo, side, nx, ny, reach,
                          theta_ct, centres, widths, table_v, table_d, dr, use_table, r_max,
                          type_block, r0_type, penalty, frozen, sat_bound, sat_mode, separately)  # fmt: skip
            log_alpha = log_Z + s - math.log(n + 1) + d
            if log_alpha >= 0.0 or rng.random() < math.exp(log_alpha):
                i = nb.add_point(x, y, c, node, xs, cs, nodes, cell_of, head, nxt, prv, live,
                                 live_pos, free, state, n_block, type_block, grid_lo, side, nx, ny)  # fmt: skip
                delta[i] = d
                births_acc += 1
        else:
            deaths += 1
            i = live[rng.integers(0, n)]
            s = nb.s_star(xs[i, 0], xs[i, 1], cs[i], nodes[i], i, xs, cs, head, nxt, grid_lo,
                          side, nx, ny, reach, theta_ct, centres, widths, table_v, table_d, dr,
                          use_table, r_max, type_block, r0_type, penalty, frozen, sat_bound,
                          sat_mode, separately)  # fmt: skip
            log_alpha = math.log(n) - log_Z - s - delta[i]
            if log_alpha >= 0.0 or rng.random() < math.exp(log_alpha):
                nb.remove_point(i, cs, cell_of, head, nxt, prv, live, live_pos, free, state,
                                n_block, type_block)  # fmt: skip
                deaths_acc += 1
    return births, births_acc, deaths, deaths_acc


class CorrectedChain(_NumbaChain):
    """`_NumbaChain` with the trend at the point (``sweep_corrected``)."""

    def __init__(self, model, intensity, quad, pattern, *, domain, **kw):
        super().__init__(model, intensity, quad, pattern, **kw)
        inputs = intensity.inputs(quad.xy)
        self.node_region = np.asarray(inputs["region"], dtype=np.int64)
        R = len(intensity.regions)
        ltab = np.full((quad.n_nodes, R, len(self.vocab)), -np.inf)
        was = intensity.training
        intensity.eval()
        with torch.no_grad():
            for r in range(R):
                inp = dict(inputs)
                inp["region"] = np.full(quad.n_nodes, r, dtype=np.int64)
                ok = self.node_region >= 0
                sub = {k: v[ok] for k, v in inp.items()}
                ltab[ok, r] = np.asarray(intensity.log_lambda_inputs(sub).double().cpu().numpy())
        intensity.train(was)
        self.ltab = ltab
        labels = np.asarray(domain.labels)
        self.region_raster = intensity._label_to_region[np.clip(labels, -1, len(intensity._label_to_region) - 2) + 1]
        self.region_raster = np.ascontiguousarray(self.region_raster.astype(np.int64))
        self.x0, self.y0 = (float(v) for v in domain.origin)
        self.px = float(domain.px_um)
        self.delta = np.zeros(self.xs.shape[0])
        # the trend of the node must equal ltab at the node's own region (proposal check)
        own = ltab[np.arange(quad.n_nodes), np.maximum(self.node_region, 0)]
        ref = np.asarray(intensity.log_lambda(quad.xy), dtype=np.float64)
        fin = np.isfinite(ref) & (self.node_region[:, None] >= 0)
        if fin.any() and np.abs(own[fin] - ref[fin]).max() > 1e-6:
            raise ValueError("the per-region trend table does not reproduce the node trend")

    def _ensure_capacity(self, extra: int) -> None:
        cap = self.xs.shape[0]
        super()._ensure_capacity(extra)
        if hasattr(self, "delta") and self.xs.shape[0] > cap:
            d = np.zeros(self.xs.shape[0])
            d[:cap] = self.delta
            self.delta = d

    def run(self, n_sweeps, record_every, stop_if_n_exceeds, rng):
        rows = []
        diverged = False
        for sweep in range(n_sweeps):
            self._ensure_capacity(self.proposals_per_sweep)
            births, births_acc, deaths, deaths_acc = sweep_corrected(
                rng, self.proposals_per_sweep, self.node_cdf, self.mark_cdf, self.node_xy, self.half, self.log_Z,
                self.xs, self.cs, self.nodes, self.cell_of, self.head, self.nxt, self.prv,
                self.live, self.live_pos, self.free, self.state, self.n_block, self.type_block,
                self.grid_lo, self.side, self.nx, self.ny, self.reach, self.theta_ct,
                self.centres, self.widths, self.table_v, self.table_d, self.dr, self.use_table,
                self.r_max, self.r0_type, self.penalty, self.frozen, self.sat_bound,
                self.sat_mode, self.separately,
                self.delta, self.ltab, self.node_region, self.region_raster, self.x0, self.y0, self.px,
            )  # fmt: skip
            n = int(self.state[0])
            hit = stop_if_n_exceeds is not None and n > int(stop_if_n_exceeds)
            if sweep % record_every == 0 or sweep == n_sweeps - 1 or hit:
                row = {"sweep": sweep, "n": n}
                for b in self.sim_blocks:
                    row[f"n_{b}"] = int(self.n_block[self.blocks.index(b)])
                row["birth_rate"] = births_acc / max(births, 1)
                row["death_rate"] = deaths_acc / max(deaths, 1)
                rows.append(row)
            if hit:
                diverged = True
                break
        trace = pd.DataFrame(rows)
        trace["diverged"] = diverged
        return self.pattern(), trace


def simulate_corrected(sm, rng, n_sweeps: int = 600, burn_in: int = 400):
    """One chain of `CorrectedChain` with the defaults of `Smalti.simulate`."""
    from smalti.model.likelihood import _unwrap

    sm.model.eval()
    inter, intensity = _unwrap(sm.model)
    chain = CorrectedChain(inter, intensity, sm.quad, sm.split.fit, domain=sm.domain, resample=None,
                           hard_core=sm.hard_core, saturate_frozen_separately=False)  # fmt: skip
    return chain.run(int(n_sweeps), 1, None, rng)


def _one(args):
    path, seed_seq = args
    from smalti import Smalti, set_threads

    set_threads(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm = Smalti.load(path)
    return simulate_corrected(sm, np.random.default_rng(seed_seq))[0]


def simulate_many_corrected(sm_path, n: int, seed: int = 0, jobs: int = 10):
    """``n`` corrected chains of the fit saved at ``sm_path``, streams ``SeedSequence(seed).spawn(n)``."""
    from concurrent.futures import ProcessPoolExecutor

    seqs = np.random.SeedSequence(seed).spawn(n)
    with ProcessPoolExecutor(min(jobs, n)) as ex:
        return list(ex.map(_one, [(str(sm_path), s) for s in seqs]))
