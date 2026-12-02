"""Compare the smalti covariate channels with the reference encoder input.

Reads ``out/covariates_ref_nb68.npz`` (``covariates.py``, the 11 nb68 channels) and
``out/covariates_ref_st_analysis.npz`` (``export_reference_covariates.py``),
matches the nodes by coordinates and reports per channel the correlation, its
sign (PCs are defined up to sign) and the max absolute difference. Both sides
are standardised over their own nodes: the reference over its whole
bounding-box window (68,774 nodes), smalti over the support nodes only, so
the stored values differ by a per-channel affine map even where the
underlying fields agree. The table therefore also gives the max difference
after re-standardising the reference over the matched nodes and aligning its
sign. Writes ``out/covariates_compare.png``:

    uv run python examples/ntekas/compare_covariates.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SECTION = "GSM8516368"
SPACING = 20.0

ours = np.load(OUT / "covariates_ref_nb68.npz")
ref = np.load(OUT / "covariates_ref_st_analysis.npz")
names = [str(n) for n in ours["names"]]
assert names == [str(n) for n in ref["names"]], "channel names or order differ"


def keys(xy: np.ndarray) -> np.ndarray:
    """Integer node index on the 20 µm grid (nodes sit at (k + 0.5) * 20 µm)."""
    k = xy / SPACING - 0.5
    assert np.allclose(k, np.rint(k), atol=1e-6), "nodes are not on the 20 µm grid"
    k = np.rint(k).astype(np.int64)
    return k[:, 0] * 1_000_003 + k[:, 1]


k_ours, k_ref = keys(ours["xy"]), keys(ref["xy"])
pos_ref = pd.Series(np.arange(len(k_ref)), index=k_ref)
matched = np.isin(k_ours, k_ref)
i_ours = np.flatnonzero(matched)
i_ref = pos_ref.loc[k_ours[matched]].to_numpy()
print(
    f"nodes: smalti {len(k_ours):,}, reference {len(k_ref):,}; matched {matched.sum():,}, "
    f"smalti nodes without a reference node {int((~matched).sum()):,}, reference nodes "
    f"without a smalti node {len(k_ref) - matched.sum():,} (outside the smalti support)"
)

a = ours["values"][i_ours]
b = ref["values"][i_ref]
rows = []
aligned = np.empty_like(b)
for j, name in enumerate(names):
    r = np.corrcoef(a[:, j], b[:, j])[0, 1]
    sign = 1.0 if r >= 0 else -1.0
    bz = (b[:, j] - b[:, j].mean()) / max(b[:, j].std(), 1e-8) * sign
    aligned[:, j] = bz
    rows.append(
        {
            "channel": name,
            "corr": r,
            "|corr|": abs(r),
            "sign": "+" if sign > 0 else "-",
            "max |diff| stored": np.abs(a[:, j] - b[:, j]).max(),
            "max |diff| restd": np.abs(a[:, j] - bz).max(),
            "mean |diff| restd": np.abs(a[:, j] - bz).mean(),
        }
    )
table = pd.DataFrame(rows).set_index("channel")
print("\nper channel, on the matched nodes")
fmt = {c: "{:.8f}".format for c in ("corr", "|corr|")}
fmt.update({c: "{:.2e}".format for c in table.columns if "diff" in c})
print(table.to_string(formatters=fmt))

expected = {n: 0.999 for n in ("mic:logdens", "cell:logdens", "depth_t")}
expected.update({n: 0.99 for n in names if n.startswith("expr_pc")})
failed = [n for n, lim in expected.items() if table.loc[n, "|corr|"] <= lim]
print(
    "\nexpected |corr|: depth and densities > 0.999, PCs > 0.99: "
    + ("all met" if not failed else f"NOT met for {failed}")
)

# cell and microbe sets of the fit split
if "cell_fit_xy" in ref.files:
    print(f"reference fit cells {len(ref['cell_fit_xy']):,}, microbes {len(ref['mic_fit_xy']):,}")

# -- maps --------------------------------------------------------------------- #
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888888"})
k = np.rint(ours["xy"][i_ours] / SPACING - 0.5).astype(np.int64)
k -= k.min(axis=0)
shape = (int(k[:, 1].max()) + 1, int(k[:, 0].max()) + 1)
x0, y0 = ours["xy"][i_ours].min(axis=0) - SPACING / 2
extent = (x0, x0 + shape[1] * SPACING, y0 + shape[0] * SPACING, y0)


def image(v: np.ndarray) -> np.ndarray:
    img = np.full(shape, np.nan)
    img[k[:, 1], k[:, 0]] = v
    return img


n_cols = 4  # two pairs per row
n_rows = int(np.ceil(len(names) / 2))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.3 * n_rows), sharex=True, sharey=True)
for j, name in enumerate(names):
    lo, hi = np.percentile(np.concatenate([a[:, j], aligned[:, j]]), [1, 99])
    row, col = divmod(j, 2)
    sign = table.loc[name, "sign"]
    for side, (label, v) in enumerate(
        (("smalti", a[:, j]), (f"reference{' × (−1)' if sign == '-' else ''}", aligned[:, j]))
    ):
        ax = axes[row, 2 * col + side]
        im = ax.imshow(image(v), extent=extent, cmap="viridis", vmin=lo, vmax=hi)
        ax.set_title(f"{name}, {label}", loc="left", fontsize=9)
        ax.set_aspect("equal")
        if side == 1:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
for ax in axes.flat[len(names) * 2 :]:
    ax.set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel("x (µm)")
for ax in axes[:, 0]:
    ax.set_ylabel("y (µm)")
fig.suptitle(
    f"{SECTION}: encoder channels, smalti vs st-analysis reference "
    "(standardised over the matched nodes, reference sign-aligned)",
    x=0.01,
    ha="left",
)
fig.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(OUT / "covariates_compare.png", dpi=130)
plt.close(fig)
print(f"\nsaved {OUT / 'covariates_compare.png'}")
