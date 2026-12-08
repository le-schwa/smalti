"""Compiled inner loop of the birth-death sampler (numba).

The functions here are the moves of `smalti.model.simulate._Chain` on plain
arrays, compiled with ``numba.njit(cache=True)``: one call of `sweep` runs a
whole sweep (``proposals_per_sweep`` steps), so the Python wrapper is entered once
per sweep. The model, the proposal and the acceptance probabilities are those
of the Python engine (see `smalti.model.simulate`); only the bookkeeping
differs.

State
-----
Point slots ``xs`` (cap, 2), ``cs`` (type), ``nodes`` (birth node) and
``cell_of`` (hash cell); a compact list ``live`` of occupied slots with the
inverse ``live_pos``; a stack ``free`` of empty slots; ``state = [n,
n_free]``; ``n_block`` per block. The spatial hash is a doubly linked list
per cell (``head``, ``nxt``, ``prv``; -1 ends a list), so inserting and
removing are O(1) and a cell never runs full. Capacity is checked by the
caller before every sweep (a sweep adds at most ``m`` points).

Random numbers
--------------
`sweep` takes the caller's `numpy.random.Generator` itself: numba supports
Generator objects as arguments and advances their state, so the same
generator gives the same chain, and the generator continues afterwards as
if the draws had been made in Python. The draws come in the order of the
Python engine (``integers(0, n)`` gives the index ``integers(n)`` gives, a
uniform on the node square is ``lo + 2 * half * u`` from the same ``u``), so
one seed gives the same chain in both engines up to the rounding of the
coordinates, until a rounding difference flips an acceptance decision.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

_SAT_NONE, _SAT_SOFT, _SAT_HARD = 0, 1, 2


def basis_table(centres: np.ndarray, widths: np.ndarray, r_max: float, n: int):
    """Values and derivatives of the Gaussian bumps on ``n`` points of ``[0, r_max]``.

    Returns ``(values, derivatives, dr)``, both (n, K): ``B_k(r_i)`` and the
    derivative at ``r_i = i * dr``. Cubic Hermite interpolation between the
    nodes is off by at most ``dr^4 / 384`` times the largest fourth
    derivative, ``3 / width^4`` for a Gaussian bump.
    """
    r = np.linspace(0.0, r_max, n)
    z = (r[:, None] - centres[None, :]) / widths[None, :]
    v = np.exp(-0.5 * z * z)
    d = -z / widths[None, :] * v
    return np.ascontiguousarray(v), np.ascontiguousarray(d), float(r[1] - r[0])


@njit(cache=True)
def saturate(s, bound, mode):
    """`smalti.model.saturate` for one float (the ``_SAT_*`` codes)."""
    if mode == _SAT_NONE or s <= 0.0:
        return s
    if mode == _SAT_SOFT:
        return bound * s / (bound + s)
    return min(s, bound)


@njit(cache=True)
def cell_index(x, y, grid_lo, side, nx, ny):
    gx = int(math.floor((x - grid_lo[0]) / side))  # noqa: RUF046 (an int in numba too)
    gy = int(math.floor((y - grid_lo[1]) / side))  # noqa: RUF046
    gx = min(max(gx, 0), nx - 1)
    gy = min(max(gy, 0), ny - 1)
    return gx, gy


@njit(cache=True)
def s_star(x, y, c, node, exclude, xs, cs, head, nxt, grid_lo, side, nx, ny, reach,
           theta_ct, centres, widths, table_v, table_d, dr, use_table, r_max, type_block,
           r0_type, penalty, frozen, sat_bound, sat_mode, separately):  # fmt: skip
    """``sat(S) - penalty * h`` at (x, y) for type ``c`` born in ``node``.

    ``exclude`` is the slot of the point itself (a death), or -1. Every pair
    with a current point within ``r_max`` enters: the hash cells within
    ``reach`` cells of the point's cell are searched, ``reach * side >= r_max``.
    The bumps are ``exp(-0.5 ((r - centre) / width)^2)``, computed directly or,
    with ``use_table``, read from the table of `basis_table` (cubic Hermite
    interpolation on a grid of step ``dr``).
    """
    gx, gy = cell_index(x, y, grid_lo, side, nx, ny)
    r_max2 = r_max * r_max
    r0 = r0_type[c]
    bc = type_block[c]
    n_k = centres.shape[0]
    live = 0.0
    h = 0
    for ix in range(max(gx - reach, 0), min(gx + reach + 1, nx)):
        for iy in range(max(gy - reach, 0), min(gy + reach + 1, ny)):
            j = head[ix * ny + iy]
            while j >= 0:
                if j != exclude:
                    dx = xs[j, 0] - x
                    dy = xs[j, 1] - y
                    d2 = dx * dx + dy * dy
                    if d2 <= r_max2:
                        r = math.sqrt(d2)
                        cj = cs[j]
                        if use_table:
                            t = r / dr
                            i0 = min(int(t), table_v.shape[0] - 2)
                            u = t - i0
                            u2 = u * u
                            u3 = u2 * u
                            h00 = 2.0 * u3 - 3.0 * u2 + 1.0
                            h10 = (u3 - 2.0 * u2 + u) * dr
                            h01 = 3.0 * u2 - 2.0 * u3
                            h11 = (u3 - u2) * dr
                            for k in range(n_k):
                                b = (h00 * table_v[i0, k] + h10 * table_d[i0, k]
                                     + h01 * table_v[i0 + 1, k] + h11 * table_d[i0 + 1, k])  # fmt: skip
                                live += theta_ct[c, cj, k] * b
                        else:
                            for k in range(n_k):
                                z = (r - centres[k]) / widths[k]
                                live += theta_ct[c, cj, k] * math.exp(-0.5 * z * z)
                        if r0 > 0.0 and r < r0 and type_block[cj] == bc:
                            h += 1
                j = nxt[j]
    fz = frozen[node, c]
    if separately:
        s = saturate(live, sat_bound, sat_mode) + fz
    else:
        s = saturate(live + fz, sat_bound, sat_mode)
    return s - penalty * h


@njit(cache=True)
def add_point(x, y, c, node, xs, cs, nodes, cell_of, head, nxt, prv, live, live_pos, free,
              state, n_block, type_block, grid_lo, side, nx, ny):  # fmt: skip
    """Insert a point (the caller has checked the capacity); returns its slot."""
    state[1] -= 1
    i = free[state[1]]
    xs[i, 0] = x
    xs[i, 1] = y
    cs[i] = c
    nodes[i] = node
    gx, gy = cell_index(x, y, grid_lo, side, nx, ny)
    cell = gx * ny + gy
    cell_of[i] = cell
    first = head[cell]
    nxt[i] = first
    prv[i] = -1
    if first >= 0:
        prv[first] = i
    head[cell] = i
    n = state[0]
    live[n] = i
    live_pos[i] = n
    state[0] = n + 1
    n_block[type_block[c]] += 1
    return i


@njit(cache=True)
def remove_point(i, cs, cell_of, head, nxt, prv, live, live_pos, free, state, n_block,
                 type_block):  # fmt: skip
    """Delete the point in slot ``i``."""
    a, b = prv[i], nxt[i]
    if a >= 0:
        nxt[a] = b
    else:
        head[cell_of[i]] = b
    if b >= 0:
        prv[b] = a
    k = live_pos[i]
    last = state[0] - 1
    moved = live[last]
    live[k] = moved
    live_pos[moved] = k
    state[0] = last
    n_block[type_block[cs[i]]] -= 1
    free[state[1]] = i
    state[1] += 1


@njit(cache=True)
def trend_delta(x, y, c, node, node_log_lam, mode, raster, x0, y0, px, ltab, field, pair, allowed,
                sx0, sy0, spacing, h, w):  # fmt: skip
    """``log lambda_c(x, y) - log lambda_c(node)``, as `smalti.model.simulate._Chain.trend_delta`.

    ``mode`` 0: no regions, 0; 1: the per-(node, region) table ``ltab``; 2: the
    smoothed trend ``field`` read bilinearly. ``-inf`` where ``c`` is not
    allowed at the point.
    """
    if mode == 0:
        return 0.0
    col = math.floor((x - x0) / px)
    row = math.floor((y - y0) / px)
    if row < 0 or row >= raster.shape[0] or col < 0 or col >= raster.shape[1]:
        return -math.inf
    r = raster[row, col]
    if r < 0:
        return -math.inf
    if mode == 1:
        v = ltab[node, r, c]
    else:
        if not allowed[r, c]:
            return -math.inf
        gx = (x - sx0) / spacing
        gy = (y - sy0) / spacing
        fx = math.floor(gx)
        fy = math.floor(gy)
        tx = gx - fx
        ty = gy - fy
        ch = pair[r, c]
        v = 0.0
        for k in range(4):
            dx = k % 2
            dy = k // 2
            cx = min(max(fx + dx, 0), w - 1)
            cy = min(max(fy + dy, 0), h - 1)
            wt = (tx if dx else 1.0 - tx) * (ty if dy else 1.0 - ty)
            v += wt * field[ch, cy * w + cx]
    return v - node_log_lam[node, c]


@njit(cache=True)
def sweep(rng, m, node_cdf, mark_cdf, node_xy, half, log_Z, xs, cs, nodes, cell_of, head, nxt,
          prv, live, live_pos, free, state, n_block, type_block, grid_lo, side, nx, ny,
          reach, theta_ct, centres, widths, table_v, table_d, dr, use_table, r_max, r0_type,
          penalty, frozen, sat_bound, sat_mode, separately, delta, node_log_lam, t_mode,
          t_raster, t_x0, t_y0, t_px, t_ltab, t_field, t_pair, t_allowed, t_sx0, t_sy0,
          t_spacing, t_h, t_w):  # fmt: skip
    """One sweep: ``m`` steps, each a birth or a death proposal with probability 1/2.

    A death proposed in the empty pattern leaves it unchanged (and is counted
    as neither); ``m`` is fixed for the chain, see `smalti.model.simulate`.
    A birth carries the Metropolis-Hastings factor ``exp(delta)`` of the trend
    at the point against the trend of its node (`trend_delta`; rejected where
    the type is not allowed at the point), its death divides by it.

    Returns ``(births, births accepted, deaths, deaths accepted)``.
    """
    n_types = mark_cdf.shape[1]
    births = births_acc = deaths = deaths_acc = 0
    for _ in range(m):
        n = state[0]
        u = rng.random()
        if u >= 0.5 and n == 0:
            continue  # a death in the empty pattern: the state stays
        if u < 0.5:
            births += 1
            node = np.searchsorted(node_cdf, rng.random())
            x = node_xy[node, 0] - half + 2.0 * half * rng.random()
            y = node_xy[node, 1] - half + 2.0 * half * rng.random()
            c = min(np.searchsorted(mark_cdf[node], rng.random()), n_types - 1)
            d = trend_delta(x, y, c, node, node_log_lam, t_mode, t_raster, t_x0, t_y0, t_px,
                            t_ltab, t_field, t_pair, t_allowed, t_sx0, t_sy0, t_spacing, t_h, t_w)  # fmt: skip
            if not math.isfinite(d):
                continue  # c is not allowed at the point: target density 0
            s = s_star(x, y, c, node, -1, xs, cs, head, nxt, grid_lo, side, nx, ny, reach,
                       theta_ct, centres, widths, table_v, table_d, dr, use_table, r_max,
                       type_block, r0_type, penalty, frozen, sat_bound, sat_mode, separately)  # fmt: skip
            log_alpha = log_Z + s - math.log(n + 1) + d
            if log_alpha >= 0.0 or rng.random() < math.exp(log_alpha):
                i = add_point(x, y, c, node, xs, cs, nodes, cell_of, head, nxt, prv, live,
                              live_pos, free, state, n_block, type_block, grid_lo, side, nx, ny)  # fmt: skip
                delta[i] = d
                births_acc += 1
        else:
            deaths += 1
            i = live[rng.integers(0, n)]
            s = s_star(xs[i, 0], xs[i, 1], cs[i], nodes[i], i, xs, cs, head, nxt, grid_lo,
                       side, nx, ny, reach, theta_ct, centres, widths, table_v, table_d, dr,
                       use_table, r_max, type_block, r0_type, penalty, frozen, sat_bound,
                       sat_mode, separately)  # fmt: skip
            log_alpha = math.log(n) - log_Z - s - delta[i]
            if log_alpha >= 0.0 or rng.random() < math.exp(log_alpha):
                remove_point(i, cs, cell_of, head, nxt, prv, live, live_pos, free, state,
                             n_block, type_block)  # fmt: skip
                deaths_acc += 1
    return births, births_acc, deaths, deaths_acc
