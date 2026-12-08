"""Covariate channels tabulated on the quadrature nodes.

A `Covariates` holds per-node channels, the encoder input of the latent field.
The default model reads `smalti.pp.expression_field` (type-corrected gene
expression, kernel means per region); `signed_distance` gives the signed depth
relative to a compartment boundary, and `expression_pcs` (deprecated since
0.2.0) smoothed principal components of host expression.

`log_density`, the log of a smoothed point count of one block, is kept for
diagnostics and studies only. Built from the points the model is fitted on,
it gives the trend a self-signal (double dipping): the field rises where the
fitted points are, and the interaction is biased at every distance
(``studies/identifiability``: latent fits on density channels against fits on
the depth or on densities of another part). The workshop paper (Schwarzmeier
& Müller, 2026) and st-analysis nb68 used two such channels; they are no
longer part of any default.

**Builders that smooth points must be given the fit split only.** Every such
channel is a function of the points it is built from; built from the whole
pattern it carries the held-out points into the model's input, and every
held-out score becomes optimistic by an unknown amount. This is a correctness
requirement, not a modelling preference.

The builders return raw values; `Covariates.standardise` scales each channel
to mean 0 and sd 1 over the nodes, once on all channels together, so that
channels of different units enter the encoder on one scale.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.model.quadrature import Quadrature

if TYPE_CHECKING:
    import anndata

_SD_FLOOR = 1e-8


@dataclass(frozen=True, eq=False)
class Covariates:
    """Per-node covariate channels.

    Parameters
    ----------
    values : np.ndarray
        (M, F) float64 values at the M nodes of ``quad``.
    names : sequence of str
        F distinct channel names.
    quad : Quadrature
        The nodes the values belong to.

    Raises
    ------
    ValueError
        If the shapes do not fit, names repeat or a value is not finite.
    """

    values: np.ndarray
    names: tuple[str, ...]
    quad: Quadrature

    def __post_init__(self) -> None:
        values = np.array(self.values, dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        names = tuple(str(n) for n in self.names)
        if values.ndim != 2 or values.shape != (len(self.quad.xy), len(names)):
            raise ValueError(
                f"values must have shape ({len(self.quad.xy)}, {len(names)}), got {values.shape}"
            )
        if len(set(names)) != len(names):
            raise ValueError(f"channel names must be distinct, got {list(names)}")
        if not np.isfinite(values).all():
            raise ValueError("values contain non-finite entries")
        values.setflags(write=False)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "names", names)

    @property
    def n_channels(self) -> int:
        """Number of channels F."""
        return len(self.names)

    def standardise(self) -> Covariates:
        """Every channel to mean 0 and sd 1 over the nodes.

        The sd is the population sd (``ddof=0``) floored at 1e-8, so a
        constant channel becomes 0 instead of NaN.
        """
        mu, sd = self.values.mean(axis=0), self.values.std(axis=0)
        return Covariates((self.values - mu) / np.maximum(sd, _SD_FLOOR), self.names, self.quad)

    def at(self, xy: np.ndarray) -> np.ndarray:
        """(n, F) values of the nearest node at each location.

        For a location inside the cell of a node this is that node. A
        location in a cell without a node gets the nearest node, so every
        location has the values of an actual node.
        """
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        _, idx = cKDTree(self.quad.xy).query(xy)
        return self.values[idx]

    @classmethod
    def concat(cls, *covs: Covariates) -> Covariates:
        """The channels of several `Covariates` on the same nodes, in order.

        Raises
        ------
        ValueError
            If none are given, or they live on different nodes.
        """
        if not covs:
            raise ValueError("concat needs at least one Covariates")
        quad = covs[0].quad
        for c in covs[1:]:
            if c.quad is not quad and not np.array_equal(c.quad.xy, quad.xy):
                raise ValueError("all Covariates must live on the same quadrature nodes")
        values = np.concatenate([c.values for c in covs], axis=1)
        names = tuple(n for c in covs for n in c.names)
        return cls(values, names, quad)


# ----------------------------------------------------------------------
# Node raster


def _raster(quad: Quadrature, xy: np.ndarray):
    """The node raster, extended to cover ``xy``.

    Cells are ``spacing_um`` wide and aligned with the nodes (a node sits at
    the centre of its cell). Returns the cell (row, col) of every node and of
    every point and the raster shape.
    """
    s = quad.spacing_um
    origin = quad.xy.min(axis=0) - s / 2
    node = np.rint((quad.xy - origin) / s - 0.5).astype(np.int64)  # (M, 2) as (col, row)
    pts = np.floor((xy - origin) / s).astype(np.int64)
    low = np.minimum(node.min(axis=0), pts.min(axis=0) if len(pts) else 0)
    node, pts = node - low, pts - low
    high = np.maximum(node.max(axis=0), pts.max(axis=0) if len(pts) else 0)
    shape = (int(high[1]) + 1, int(high[0]) + 1)
    return (node[:, 1], node[:, 0]), (pts[:, 1], pts[:, 0]), shape


# ----------------------------------------------------------------------
# Builders


def log_density(
    pattern: PointPattern,
    quad: Quadrature,
    *,
    block: str,
    bandwidth_um: float = 30.0,
    name: str | None = None,
    warn: bool = True,
) -> Covariates:
    """``log1p`` of the Gaussian-smoothed point count of one block at the nodes.

    .. warning::
       For diagnostics only, not as a trend covariate for statements about the
       interaction. A density built from the points the model is fitted on
       gives the trend a self-signal: a single point raises the smoothed
       density of its own neighbourhood (by ~40 % of the mean at a 30 µm
       bandwidth and 1,000 points per mm²), the field learns where the fitted
       points are, and the interaction is biased at every distance. In
       ``studies/identifiability`` latent fits on such channels found 80-100 %
       of the null pairs "significant" up to 50 µm; the same fits on the true
       depth did not. A `UserWarning` says so on every call (``warn=False``
       turns it off, e.g. in a study that uses the channel on purpose).

    The block's points are binned into the raster of the nodes
    (cells of ``quad.spacing_um`` centred on the nodes), the counts are
    blurred with ``scipy.ndimage.gaussian_filter`` (``sigma = bandwidth_um /
    spacing``, ``mode="constant"``) on the full raster, summed over the types
    and read at the nodes. Every point counts 1, point weights are ignored.

    The raster is the bounding box of the nodes extended to every point,
    so no point is ever clipped; a raster of the nodes alone would clip
    points whose cell has no node (its centre outside the support) onto the
    edge and move them. With ``mode="constant"`` the extent of the raster
    does not change the result otherwise. The filter is linear, so blurring
    the total count is the same as blurring every type and summing
    afterwards.

    **Pass the fit split only** (see the module docstring).

    Parameters
    ----------
    pattern : PointPattern
        Fit-split points.
    quad : Quadrature
        Nodes.
    block : str
        Block whose points are counted.
    bandwidth_um : float
        Kernel sd in µm, > 0.
    name : str, optional
        Channel name, ``"<block>:logdens"`` by default (e.g.
        ``"mic:logdens"`` for a shorter microbe channel).
    warn : bool
        Warn about the self-signal (default); False for a deliberate use.

    Returns
    -------
    Covariates
        One channel.

    Raises
    ------
    ValueError
        If ``block`` is unknown or ``bandwidth_um`` is not > 0.
    """
    if block not in pattern.blocks:
        raise ValueError(f"unknown block {block!r}; blocks are {list(pattern.blocks)}")
    if not bandwidth_um > 0:
        raise ValueError(f"bandwidth_um must be > 0, got {bandwidth_um!r}")
    if warn:
        import warnings

        warnings.warn(
            "log_density builds a covariate from the points: as a trend covariate of a "
            "model fitted on the same points it gives the trend a self-signal and biases "
            "the interaction at every distance (studies/identifiability). Use it for "
            "diagnostics only; warn=False silences this.",
            UserWarning,
            stacklevel=2,
        )
    xy = pattern.xy[pattern.point_block == pattern.blocks.index(block)]
    node, cell, shape = _raster(quad, xy)
    counts = np.zeros(shape, dtype=np.float64)
    np.add.at(counts, cell, 1.0)
    blurred = ndimage.gaussian_filter(counts, sigma=bandwidth_um / quad.spacing_um, mode="constant")
    name = f"{block}:logdens" if name is None else name
    return Covariates(np.log1p(blurred[node]), (name,), quad)


def signed_distance(
    domain: Domain,
    quad: Quadrature,
    compartment: str,
    *,
    name: str = "depth_t",
) -> Covariates:
    """Signed distance in µm to the boundary of a compartment, at the nodes.

    The depth ``t = EDT(inside)`` on the compartment's pixels and ``-EDT(outside)``
    elsewhere (``scipy.ndimage.distance_transform_edt`` on the domain
    raster), times ``px_um``; positive inside (``t > 0`` in the lumen).

    There is no halo: a smalti quadrature has nodes on the support only,
    so ``t`` is needed only on the observed body, and every node must lie on
    a pixel of it (``domain.mask()``); this is checked.

    The transform runs on the domain raster. Nodes are read by pixel lookup
    (`Domain` conventions).

    Parameters
    ----------
    domain : Domain
        Label raster.
    quad : Quadrature
        Nodes, all on the observed body.
    compartment : str
        Compartment whose boundary defines the distance.
    name : str
        Channel name; ``"depth_t"``.

    Returns
    -------
    Covariates

    Raises
    ------
    ValueError
        If ``compartment`` is unknown, empty or the whole raster, or a node
        lies off the raster or on a pixel outside the observed body.
    """
    if compartment not in domain.compartments:
        raise ValueError(
            f"unknown compartment {compartment!r}; compartments are {list(domain.compartments)}"
        )
    inside = domain.mask(compartment)
    if not inside.any() or inside.all():
        raise ValueError(f"compartment {compartment!r} must be non-empty and not the whole raster")
    row, col, on_raster = domain.to_pixels(quad.xy)
    off = int((~on_raster).sum())
    outside = int((~domain.mask()[row[on_raster], col[on_raster]]).sum())
    if off or outside:
        raise ValueError(
            f"{off} quadrature nodes lie off the domain raster and {outside} on pixels "
            "outside the observed body; every node must lie on the observed body"
        )
    t = np.where(
        inside, ndimage.distance_transform_edt(inside), -ndimage.distance_transform_edt(~inside)
    ) * float(domain.px_um)
    return Covariates(t[row, col], (name,), quad)


def _kernel_smooth(
    where: np.ndarray, x: np.ndarray, values: np.ndarray, bandwidth_um: float, cutoff: float = 3.0
) -> np.ndarray:
    """Nadaraya-Watson smoothing of ``values`` (n, D) at ``x`` onto ``where`` (M, 2).

    Gaussian weights, truncated at ``cutoff`` sds; a location with no point in
    reach gets the global mean of ``values``.
    """
    out = np.tile(values.mean(axis=0), (len(where), 1))
    pairs = cKDTree(x).query_ball_point(where, bandwidth_um * cutoff)
    counts = np.fromiter((len(p) for p in pairs), dtype=np.int64, count=len(pairs))
    if counts.sum() == 0:
        return out
    rows = np.repeat(np.arange(len(where)), counts)
    cols = np.fromiter((j for p in pairs for j in p), dtype=np.int64, count=int(counts.sum()))
    d = np.linalg.norm(where[rows] - x[cols], axis=1)
    w = np.exp(-0.5 * (d / bandwidth_um) ** 2)
    num = np.zeros((len(where), values.shape[1]))
    den = np.zeros(len(where))
    np.add.at(num, rows, w[:, None] * values[cols])
    np.add.at(den, rows, w)
    covered = den > 1e-12
    out[covered] = num[covered] / den[covered, None]
    return out


def _import_scanpy():
    try:
        import scanpy as sc
    except ImportError as err:
        raise ImportError(
            "expression_pcs needs scanpy, an optional dependency of smalti; install the "
            "'expression' extra, e.g. `uv sync --extra expression` or "
            "`pip install 'smalti[expression]'`"
        ) from err
    return sc


def expression_pcs(
    adata: anndata.AnnData,
    cells: PointPattern,
    quad: Quadrature,
    *,
    n_components: int = 8,
    bandwidth_um: float = 50.0,
    n_top_genes: int = 2000,
    seed: int = 0,
) -> Covariates:
    """Principal components of host gene expression, smoothed onto the nodes.

    .. deprecated:: 0.2.0
        Superseded by `smalti.pp.expression_field`, the encoder input of the
        default model (type-corrected genes, kernel means per region); to be
        removed in 0.3.

    The standard scanpy preprocessing, on the rows of ``adata`` that are the
    points of ``cells``
    (``adata[cells.point_id]``, in the order of ``cells``):
    ``normalize_total(target_sum=1e4)``, ``log1p``,
    ``highly_variable_genes(n_top_genes, flavor="seurat")``, the highly
    variable genes only, ``scale(max_value=10)``,
    ``pca(svd_solver="arpack", random_state=seed)``. The PC scores of the
    cells are then smoothed onto the nodes by a Nadaraya-Watson average with
    a Gaussian kernel of sd ``bandwidth_um``, truncated at 3 sd; a node with
    no cell in reach gets the mean score of all cells. Unsupervised: no cell
    type enters.

    **Pass the fit split only** (see the module docstring): the PCA and the
    smoothing both see every cell given here.

    Parameters
    ----------
    adata : anndata.AnnData
        Cell-by-gene counts; ``obs_names`` hold the ids in ``cells.point_id``.
    cells : PointPattern
        Fit-split cells with ``point_id`` set.
    quad : Quadrature
        Nodes.
    n_components : int
        Number of components (capped at ``n_genes - 1`` and ``n_cells - 1``).
    bandwidth_um : float
        Kernel sd in µm.
    n_top_genes : int
        Number of highly variable genes (capped at the number of genes).
    seed : int
        ``random_state`` of the PCA.

    Returns
    -------
    Covariates
        Channels ``"expr_pc1"``, ``"expr_pc2"``, ..., not standardised.

    Raises
    ------
    ImportError
        If scanpy is not installed.
    ValueError
        If ``cells`` has no ``point_id`` or an id is not in ``adata``.
    """
    warnings.warn(
        "expression_pcs is deprecated since smalti 0.2.0 and will be removed in 0.3; "
        "use smalti.pp.expression_field",
        DeprecationWarning,
        stacklevel=2,
    )
    sc = _import_scanpy()
    if cells.point_id is None:
        raise ValueError("cells must carry point_id, the obs_names of their rows in adata")
    ids = np.asarray(cells.point_id).astype(str)
    missing = ~np.isin(ids, np.asarray(adata.obs_names).astype(str))
    if missing.any():
        raise ValueError(
            f"{int(missing.sum()):,} cells have no row in adata, e.g. {ids[missing][:3]}"
        )
    ad = adata[ids].copy()
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    sc.pp.highly_variable_genes(ad, n_top_genes=min(n_top_genes, ad.n_vars), flavor="seurat")
    ad = ad[:, ad.var.highly_variable].copy()
    sc.pp.scale(ad, max_value=10)
    sc.pp.pca(
        ad,
        n_comps=min(n_components, ad.n_vars - 1, ad.n_obs - 1),
        svd_solver="arpack",
        random_state=seed,
    )
    pcs = np.asarray(ad.obsm["X_pca"], dtype=np.float64)
    raw = _kernel_smooth(quad.xy, cells.xy, pcs, bandwidth_um)
    return Covariates(raw, tuple(f"expr_pc{i + 1}" for i in range(pcs.shape[1])), quad)
