"""Geometric covariates of the Ntekas section: the latent field from geometry only.

Every channel is computed from the domain raster (labels tissue, lumen,
neither; 2 µm pixels) and read at the nodes of the reference quadrature (the
pixel of each node), as the earlier covariates. Distances are in µm, from
``scipy.ndimage.distance_transform_edt`` (pixel centres, times ``px_um``). No
channel uses the points, the expression or raw coordinates.

========================  =====================================================
``d_signed``              distance to the lumen/tissue boundary: in the tissue
                          the distance to the nearest lumen pixel (> 0), in the
                          lumen minus the distance to the nearest tissue pixel
``d_out``                 tissue: distance to the nearest pixel that is
                          neither tissue nor lumen (outer tissue boundary);
                          lumen: 0
``wall``                  tissue: ``d_lumen + d_out`` (local wall thickness);
                          lumen: 0
``t_rel``                 tissue: ``d_lumen / wall`` in [0, 1]; lumen: 0
``lumen_frac_50``,        share of lumen pixels in a disc of radius 50 / 150
``lumen_frac_150``        µm (FFT convolution, divided by the number of disc
                          pixels on the raster)
``lumen_rel``             lumen: distance to the tissue over the largest such
                          distance within 300 µm (local lumen width), in
                          [0, 1]; tissue: 0
``is_lumen``              1 in the lumen, 0 in the tissue
========================  =====================================================

``lumen_rel``: the maximum over the disc is taken on a 10 µm raster (block
maxima of 5 x 5 pixels, then a disc of radius 30 cells as 61 one-dimensional
running maxima), so the disc radius is exact to 10 µm.

Each channel is standardised over the nodes (`Covariates.standardise`) and
saved to ``examples/ntekas/out/covariates_geometry.npz`` (values, names, xy of
the nodes, plus the raw values as ``raw``). A control map of every channel
goes to ``out/geometry_channels.png``.

    uv run python studies/geometry/covariates.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, signal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))

OUT = HERE / "out"
FILE = ROOT / "examples" / "ntekas" / "out" / "covariates_geometry.npz"
REFERENCE = ROOT / "examples" / "ntekas" / "out" / "covariates_ref_nodens.npz"
NAMES = ("d_signed", "d_out", "wall", "t_rel", "lumen_frac_50", "lumen_frac_150",
         "lumen_rel", "is_lumen")  # fmt: skip
COARSE = 5  # pixels per cell of the raster of lumen_rel (10 µm)


def disc(radius_px: int) -> np.ndarray:
    r = np.arange(-radius_px, radius_px + 1)
    return (r[:, None] ** 2 + r[None, :] ** 2 <= radius_px**2).astype(np.float64)


def disc_share(indicator: np.ndarray, radius_px: int) -> np.ndarray:
    """Share of ``indicator`` in a disc, over the disc's pixels on the raster."""
    k = disc(radius_px)
    num = signal.fftconvolve(indicator.astype(np.float64), k, mode="same")
    den = signal.fftconvolve(np.ones(indicator.shape), k, mode="same")
    return np.clip(num / np.maximum(den, 1.0), 0.0, 1.0)


def disc_max(values: np.ndarray, radius: int) -> np.ndarray:
    """Maximum over a disc of ``radius`` cells, as running maxima of rows."""
    out = np.full(values.shape, -np.inf)
    for dy in range(-radius, radius + 1):
        half = int(np.floor(np.sqrt(radius**2 - dy**2)))
        rows = ndimage.maximum_filter1d(values, 2 * half + 1, axis=1, mode="constant",
                                        cval=-np.inf)  # fmt: skip
        shifted = np.full(values.shape, -np.inf)
        if dy >= 0:
            shifted[: values.shape[0] - dy] = rows[dy:]
        else:
            shifted[-dy:] = rows[: values.shape[0] + dy]
        out = np.maximum(out, shifted)
    return out


def rasters(domain) -> dict[str, np.ndarray]:
    code = {v: k for k, v in domain.names.items()}
    labels = domain.labels
    tissue, lumen = labels == code["tissue"], labels == code["lumen"]
    px = domain.px_um
    d_lumen = ndimage.distance_transform_edt(~lumen) * px  # to the nearest lumen pixel
    d_tissue = ndimage.distance_transform_edt(~tissue) * px  # to the nearest tissue pixel
    d_out = ndimage.distance_transform_edt(tissue | lumen) * px  # to neither
    wall = d_lumen + d_out
    out = {
        "d_signed": np.where(tissue, d_lumen, np.where(lumen, -d_tissue, 0.0)),
        "d_out": np.where(tissue, d_out, 0.0),
        "wall": np.where(tissue, wall, 0.0),
        "t_rel": np.where(tissue, np.clip(d_lumen / np.maximum(wall, px), 0, 1), 0.0),
        "lumen_frac_50": disc_share(lumen, round(50 / px)),
        "lumen_frac_150": disc_share(lumen, round(150 / px)),
        "is_lumen": lumen.astype(np.float64),
    }
    # lumen_rel on a 10 µm raster of block maxima
    h, w = labels.shape
    hc, wc = -(-h // COARSE), -(-w // COARSE)
    pad = np.zeros((hc * COARSE, wc * COARSE))
    pad[:h, :w] = np.where(lumen, d_tissue, 0.0)
    block = pad.reshape(hc, COARSE, wc, COARSE).max(axis=(1, 3))
    local = disc_max(block, round(300 / (px * COARSE)))
    local_px = np.repeat(np.repeat(local, COARSE, 0), COARSE, 1)[:h, :w]
    rel = np.where(lumen, d_tissue / np.maximum(local_px, px), 0.0)
    out["lumen_rel"] = np.clip(rel, 0.0, 1.0)
    return out


def main() -> None:
    from evaluate import load_data

    from smalti.pp import Covariates
    from smalti.pp.covariates import signed_distance

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, domain, _ = load_data()
    with np.load(REFERENCE) as z:
        xy = z["xy"]
    ras = rasters(domain)
    row, col, inside = domain.to_pixels(xy)
    if not inside.all():
        raise ValueError("a node lies off the raster")
    raw = np.column_stack([ras[n][row, col] for n in NAMES])
    if not np.isfinite(raw).all():
        raise ValueError("non-finite values at the nodes")
    lab = domain.labels[row, col]
    code = {v: k for k, v in domain.names.items()}
    print(f"{len(xy)} nodes: {int((lab == code['tissue']).sum())} tissue, "
          f"{int((lab == code['lumen']).sum())} lumen, {int((~np.isin(lab, list(code.values()))).sum())} other")  # fmt: skip

    class _Quad:  # the nodes only: signed_distance reads quad.xy
        def __init__(self, xy):
            self.xy = xy

    ref = -signed_distance(domain, _Quad(xy), "lumen").values[:, 0]
    tissue = lab == code["tissue"]
    print("d_signed equals -signed_distance(lumen) in the tissue:",
          bool(np.allclose(raw[tissue, 0], ref[tissue])))  # fmt: skip
    for k, n in enumerate(NAMES):
        v = raw[:, k]
        print(f"  {n:15s} tissue [{v[tissue].min():9.2f}, {v[tissue].max():9.2f}]  "
              f"lumen [{v[~tissue].min():9.2f}, {v[~tissue].max():9.2f}]")  # fmt: skip

    values = Covariates(raw, NAMES, _Quad(xy)).standardise().values
    FILE.parent.mkdir(parents=True, exist_ok=True)
    if FILE.exists():
        raise FileExistsError(f"{FILE} exists; not overwritten")
    np.savez(FILE, values=values, names=np.array(NAMES), xy=xy, raw=raw)
    print(f"saved {FILE} ({values.shape[0]} nodes x {values.shape[1]} channels), "
          f"{time.perf_counter() - t0:.0f} s")  # fmt: skip

    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10.5), layout="constrained")
    for ax, k, n in zip(axes.ravel(), range(len(NAMES)), NAMES):
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=raw[:, k], s=0.6, marker="s", cmap="viridis",
                        rasterized=True)  # fmt: skip
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(n, fontsize=14)
        fig.colorbar(sc, ax=ax, shrink=0.8)
    fig.suptitle("Geometric covariates at the quadrature nodes (raw values; µm or share)",
                 fontsize=15)  # fmt: skip
    fig.savefig(OUT / "geometry_channels.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
