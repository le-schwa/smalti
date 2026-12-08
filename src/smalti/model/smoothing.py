"""Gaussian smoothing of a first-order trend on the quadrature grid, within regions.

`TrendSmoother` fixes the spatial scale of a trend: the final ``log
lambda_c`` of every type, evaluated at the quadrature nodes, is convolved with
a Gaussian kernel of standard deviation ``scale_um`` on the node raster,
separately within every region of the domain and with an edge correction,

    L_{c,r} = (G * (f_c M_{c,r})) / (G * M_{c,r}),

``f_c`` the unsmoothed ``log lambda_c`` at the nodes and ``M_{c,r}`` the
nodes of region ``r`` where type ``c`` is allowed (its block's support). A
location in region ``r`` reads ``L_{c,r}``. The boundaries of the domain stay
sharp: they are given (e.g. lumen and tissue), and the density of a type can
jump there by orders of magnitude, so smoothing across them would put a
multiple of the points of one side into the other. Values of other regions
never enter, a trend constant within a region keeps that constant up to the
boundary, and so the region's level (``base[r]``) is kept exactly; only the
learned part is smoothed.

Every location (a data point or a node) reads ``L_{c,r}`` of its own region
by bilinear interpolation on the raster; the field ``L_{c,r}`` is defined
(edge-corrected) beyond the region's nodes up to the kernel's reach, so the
four raster cells around a location near a boundary also give values of its
own region. A node reads its own value. The convolution is separable (kernel
cut at 4 sd), computed by FFT for all (region, type) pairs at once, and
differentiable in torch.

The smoother holds no parameters, and nothing it holds is saved with the
model: it is rebuilt from the quadrature and the scale.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from smalti.model.quadrature import Quadrature

_TINY = 1e-12


def _fast_length(n: int) -> int:
    """The smallest ``m >= n`` whose prime factors are 2, 3 and 5."""
    m = max(int(n), 1)
    while True:
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


class TrendSmoother:
    """Smoothing of ``log lambda_c`` within regions on the raster of the quadrature nodes.

    Parameters
    ----------
    quad : Quadrature
        The nodes; they lie on a regular grid of ``quad.spacing_um``.
    scale_um : float
        Standard deviation of the Gaussian kernel in µm, > 0.
    allowed : np.ndarray
        (M, T) bool, whether type ``c`` is allowed at node ``j``.
    region : np.ndarray, optional
        (M,) int region index ``>= 0`` of every node (the regions of the
        intensity, as for ``base[r]``). None: one region (smoothing across
        every boundary of the supports' compartments).

    Raises
    ------
    ValueError
        If ``scale_um`` is not finite and > 0, the nodes are not on a grid,
        or ``region`` does not fit.
    """

    def __init__(
        self,
        quad: Quadrature,
        scale_um: float,
        allowed: np.ndarray,
        region: np.ndarray | None = None,
    ) -> None:
        scale_um = float(scale_um)
        if not (math.isfinite(scale_um) and scale_um > 0):
            raise ValueError(f"trend_scale_um must be finite and > 0, got {scale_um!r}")
        xy = np.asarray(quad.xy, dtype=np.float64)
        allowed = np.asarray(allowed, dtype=bool)
        region = (np.zeros(len(xy), dtype=np.int64) if region is None
                  else np.asarray(region, dtype=np.int64))  # fmt: skip
        if region.shape != (len(xy),) or (region < 0).any():
            raise ValueError(f"region must be ({len(xy)},) indices >= 0")
        self.scale_um = scale_um
        self.spacing = float(quad.spacing_um)
        self.origin = xy.min(axis=0)
        ij = np.rint((xy - self.origin) / self.spacing).astype(np.int64)
        if not np.allclose(self.origin + ij * self.spacing, xy, atol=1e-6 * self.spacing):
            raise ValueError("the quadrature nodes are not on a regular grid")
        self.shape = (int(ij[:, 1].max()) + 1, int(ij[:, 0].max()) + 1)  # (rows = y, cols = x)
        self.node_cell = torch.as_tensor(ij[:, 1] * self.shape[1] + ij[:, 0])  # (M,) flat
        self.n_nodes, self.n_types = allowed.shape
        self.n_regions = int(region.max()) + 1 if len(region) else 1
        half = max(1, math.ceil(4.0 * scale_um / self.spacing))
        k = np.arange(-half, half + 1) * self.spacing / scale_um
        self.kernel = torch.as_tensor(np.exp(-0.5 * k * k), dtype=torch.float64)
        # the 2-D kernel in Fourier space, on the raster padded by at least the
        # half-width (zero padding: no wrap-around), for the FFT convolution; the
        # padded size is rounded up to a product of 2, 3 and 5, where the FFT is fast
        # (Ntekas, 150 µm: 336 x 320 instead of 332 x 309, whose 103 made it 3.7x
        # slower); more zero padding does not change the result
        self._half = half
        self._padded = (_fast_length(self.shape[0] + 2 * half),
                        _fast_length(self.shape[1] + 2 * half))  # fmt: skip
        k2 = torch.zeros(self._padded, dtype=torch.float64)
        ker = self.kernel[:, None] * self.kernel[None, :]
        k2[: 2 * half + 1, : 2 * half + 1] = ker
        self._kernel_f = torch.fft.rfft2(torch.roll(k2, (-half, -half), dims=(0, 1)))
        # the (region, type) pairs with nodes: one channel of the batched FFT each
        present = np.zeros((self.n_regions, self.n_types), dtype=bool)
        np.logical_or.at(present, region, allowed)
        pair_r, pair_c = np.nonzero(present)
        self.n_pairs = len(pair_r)
        # channel of (r, c); n_pairs (a zero channel) where the pair has no node
        pair = np.full((self.n_regions, self.n_types), self.n_pairs, dtype=np.int64)
        pair[pair_r, pair_c] = np.arange(self.n_pairs)
        self.pair = torch.as_tensor(pair)
        self.pair_type = torch.as_tensor(pair_c)  # (P,) type of every channel
        hw = self.shape[0] * self.shape[1]
        on = allowed[:, pair_c] & (region[:, None] == pair_r[None, :])  # (M, P)
        mask = torch.zeros(self.n_pairs, hw, dtype=torch.float64)
        mask[:, self.node_cell] = torch.as_tensor(on.T, dtype=torch.float64)
        self.mask = mask.reshape(self.n_pairs, *self.shape)
        self.den = self._convolve(self.mask)  # (P, H, W), fixed

    def _convolve(self, x: Tensor) -> Tensor:
        """(P, H, W) convolved with the kernel (cut at 4 sd), zero outside the raster.

        By FFT on the raster padded by the kernel's half-width, so the cost does
        not grow with the scale; the same as the direct (separable) convolution
        up to rounding.
        """
        h, w = self.shape
        padded = F.pad(x, (0, self._padded[1] - w, 0, self._padded[0] - h))
        y = torch.fft.irfft2(torch.fft.rfft2(padded) * self._kernel_f, s=self._padded)
        return y[:, :h, :w]

    def _convolve_direct(self, x: Tensor) -> Tensor:
        """The direct separable convolution: the reference implementation of `_convolve`.

        Used only by ``tests/test_smoothing.py``, which checks the FFT convolution
        against it.
        """
        k = self.kernel.to(x.dtype)
        n = len(k)
        y = F.conv2d(x[:, None], k.view(1, 1, 1, n), padding=(0, n // 2))
        y = F.conv2d(y, k.view(1, 1, n, 1), padding=(n // 2, 0))
        return y[:, 0]

    def smooth(self, log_lam_nodes: Tensor) -> Tensor:
        """(P + 1, H * W) smoothed ``log lambda_c`` per (region, type) pair from (M, T) node values.

        Channel ``pair[r, c]`` holds ``L_{c,r}``; the last channel is zero (for
        pairs without nodes, never read where the type is allowed). Entries
        where a type is not allowed may be ``-inf`` (they are masked). Raster
        cells farther than the kernel from a region are 0 for its pairs; they
        are never read by a location of that region.
        """
        f = torch.where(torch.isfinite(log_lam_nodes), log_lam_nodes,
                        torch.zeros_like(log_lam_nodes))  # fmt: skip
        raster = torch.zeros(self.n_types, self.shape[0] * self.shape[1], dtype=f.dtype)
        raster = raster.index_copy(1, self.node_cell, f.T.contiguous())
        per_pair = raster[self.pair_type].reshape(self.n_pairs, *self.shape)
        num = self._convolve(per_pair * self.mask.to(f.dtype))
        den = self.den.to(f.dtype)
        out = torch.where(den > _TINY, num / den.clamp_min(_TINY), torch.zeros_like(num))
        zero = torch.zeros(1, out.shape[1] * out.shape[2], dtype=out.dtype)
        return torch.cat([out.reshape(self.n_pairs, -1), zero])

    def locate(self, xy: np.ndarray) -> dict[str, np.ndarray]:
        """Bilinear weights of locations on the raster: ``trend_cell``, ``trend_w`` (n, 4).

        A location on a node gets weight 1 on its own cell; corners outside
        the raster are clamped to its edge.
        """
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        g = (xy - self.origin) / self.spacing  # (n, 2) in cells, (x, y)
        g0 = np.floor(g)
        t = g - g0
        g0 = g0.astype(np.int64)
        cells, weights = [], []
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            cx = np.clip(g0[:, 0] + dx, 0, self.shape[1] - 1)
            cy = np.clip(g0[:, 1] + dy, 0, self.shape[0] - 1)
            wx = t[:, 0] if dx else 1.0 - t[:, 0]
            wy = t[:, 1] if dy else 1.0 - t[:, 1]
            cells.append(cy * self.shape[1] + cx)
            weights.append(wx * wy)
        return {"trend_cell": np.stack(cells, axis=1), "trend_w": np.stack(weights, axis=1)}

    def read(self, smoothed: Tensor, cell: Tensor, w: Tensor, region: Tensor) -> Tensor:
        """(n, T) values at locations from `smooth` and their (n, 4) cells and weights.

        A location in region ``r`` reads the channels ``pair[r, :]``, so the
        four cells around it give values of its own region only, also next to
        a boundary of the domain.
        """
        cell = torch.as_tensor(cell).to(torch.int64)
        w = torch.as_tensor(w).to(smoothed.dtype)
        region = torch.as_tensor(region).to(torch.int64)
        n_ch = smoothed.shape[0]
        # rows of the transposed raster: the values of a cell lie next to each
        # other, so the gather and its backward (index_add) are ~2x faster than
        # gathering columns; the same numbers
        flat = smoothed.T.reshape(-1)  # (H * W * (P + 1),)
        idx = cell[:, :, None] * n_ch + self.pair[region][:, None, :]  # (n, 4, T)
        vals = flat[idx]
        return (vals * w[..., None]).sum(1)
