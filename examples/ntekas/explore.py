"""Read the exported Ntekas section into smalti and look at it.

Run cell by cell in VS Code ("Run Cell" above each `# %%`), or as a whole:

    uv run python examples/ntekas/explore.py

The data come from `scripts/export_points.py` in st-analysis, see README.md.
"""

# %% Setup: imports and paths
import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from smalti import PointPattern
from smalti.pp import subsample, thin


def repo_root() -> Path:
    """Folder that contains pyproject.toml (works in a script and in the Interactive Window)."""
    start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    for p in (start, *start.parents):
        if (p / "pyproject.toml").exists():
            return p
    raise FileNotFoundError("pyproject.toml not found above " + str(start))


DATA_DIR = repo_root() / "data" / "ntekas"
SECTION = "GSM8516368"
TAG = "full"  # "full": all points; "ref": the 48,272 points of the reference fits
SEED = 1

# %% Load the export
t = time.perf_counter()
df = pd.read_parquet(DATA_DIR / f"{SECTION}_points_{TAG}.parquet")
meta = json.loads((DATA_DIR / f"{SECTION}_meta_{TAG}.json").read_text())
print(f"read {len(df):,} points in {time.perf_counter() - t:.1f} s")
print("columns:", list(df.columns))
print("st-analysis commit:", meta.get("st_analysis_commit", "?")[:8])
df.head()

# %% Extent, support share and read counts per block
print(df.groupby("block")[["x_um", "y_um"]].agg(["min", "max"]).round(1))
if "in_support_ref" in df:
    print("\nshare inside the reference support:")
    print(df.groupby("block")["in_support_ref"].mean().round(3))
mic = df[df["block"] == "microbe"]
if "n_reads" in df:
    print("\nreads per microbe point:")
    print(mic["n_reads"].quantile([0.5, 0.9, 0.99, 1.0]))
shared = mic.duplicated(["x_um", "y_um"], keep=False).mean()
print(f"\nmicrobe points sharing their bin with another genus: {shared:.1%}")

# %% Points per type
counts = df.groupby(["block", "mark"]).size().rename("n").reset_index()
counts["share_in_block"] = counts["n"] / counts.groupby("block")["n"].transform("sum")
counts.sort_values(["block", "n"], ascending=[True, False]).round(3)

# %% Overview figure: microbe density and cells
bin_um = 50.0
hi = float(np.ceil(df[["x_um", "y_um"]].to_numpy().max() / bin_um) * bin_um)
edges = np.arange(0.0, hi + bin_um, bin_um)
H = np.histogram2d(mic["x_um"], mic["y_um"], bins=[edges, edges])[0]
cel = df[df["block"] == "cell"]
inside = (
    cel["in_support_ref"].to_numpy(bool) if "in_support_ref" in cel else np.ones(len(cel), bool)
)

fig, ax = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
im = ax[0].imshow(H.T, origin="lower", extent=[0, hi, 0, hi], norm=LogNorm(vmin=1), cmap="viridis")
fig.colorbar(im, ax=ax[0], label=f"microbe points per {bin_um:g} µm × {bin_um:g} µm")
ax[0].set_title(f"Microbe points ({len(mic):,})")
ax[1].scatter(cel["x_um"][inside], cel["y_um"][inside], s=0.3, c="k", label="inside support")
ax[1].scatter(
    cel["x_um"][~inside], cel["y_um"][~inside], s=0.5, c="#e6550d", label="outside support"
)
ax[1].set_title(f"Cells ({len(cel):,})")
ax[1].legend(loc="upper right", markerscale=10, fontsize=8)
for a in ax:
    a.set_xlim(0, hi)
    a.set_ylim(0, hi)
    a.set_aspect("equal")
    a.set_xlabel("x (µm)")
    a.set_ylabel("y (µm)")
plt.show()

# %% Build the PointPattern
# n_reads is not passed as weight yet: it is NaN for cells.
t = time.perf_counter()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    pp = PointPattern.from_dataframe(
        df, x="x_um", y="y_um", mark="mark", block="block", name=SECTION
    )
print(f"{pp}  (built in {time.perf_counter() - t:.1f} s)")
for w in caught:
    print("warning:", w.message)

# %% Subsample the microbes; points in the same bin are kept or dropped together
t = time.perf_counter()
small = subsample(pp, n={"microbe": 40_000}, seed=0, groups="xy")
print(f"{small}  (subsampled in {time.perf_counter() - t:.1f} s)")
small.counts().groupby(level=0).sum()

# %% Split: points in the same bin stay in the same part
t = time.perf_counter()
sp = thin(small, seed=SEED, groups="xy")
print(f"{sp}  (split in {time.perf_counter() - t:.1f} s)")
sp.counts().groupby(level=0).sum()

# %%
