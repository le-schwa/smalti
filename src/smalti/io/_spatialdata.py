"""SpatialData readers: `points_from_spatialdata` and `domain_from_spatialdata`.

Coordinates are taken in one coordinate system of the SpatialData object,
through the transformation stored with each element, as an affine matrix on
the axes x and y; ``um_per_unit`` then converts to µm (SpatialData stores no
units).

Pixel convention: in SpatialData the pixel at row ``i``, column ``j`` of a
raster covers ``[j, j + 1) x [i, i + 1)`` in the element's intrinsic
coordinates, with its centre at ``(j + 0.5, i + 0.5)``: the ``x`` / ``y``
coordinates of a parsed raster are ``arange(n) + 0.5``, `get_extent` is
``[0, W] x [0, H]``, and the pyramid levels are related by a pure `Scale`.
That is the convention of `Domain` (rows follow y, columns x, pixel
``[0, 0]`` has its corner at ``origin``), so ``origin`` is the image of the
intrinsic point ``(0, 0)``. (`spatialdata.to_polygons` traces label contours
through the pixel centres instead, half a pixel off; it is not used here.)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern
from smalti.io._anndata import _check_unit, _pattern

if TYPE_CHECKING:
    import spatialdata

_TOL = 1e-9  # relative tolerance for "no rotation / shear" and "equal scale"


def _import_spatialdata():
    try:
        import spatialdata
        import spatialdata.transformations
    except ImportError as err:
        raise ImportError(
            "smalti.io needs spatialdata for SpatialData objects, an optional dependency of "
            "smalti; install the 'spatialdata' extra, e.g. `uv sync --extra spatialdata` or "
            "`pip install 'smalti[spatialdata]'`"
        ) from err
    return spatialdata


def _affine(element, coordinate_system: str, what: str) -> np.ndarray:
    """(3, 3) affine matrix from the element's intrinsic (x, y) to ``coordinate_system``."""
    from spatialdata.transformations import get_transformation

    systems = get_transformation(element, get_all=True)
    if coordinate_system not in systems:
        raise ValueError(
            f"{what} has no transformation to coordinate system {coordinate_system!r}; "
            f"it has {sorted(systems)}"
        )
    t = systems[coordinate_system]
    return np.asarray(
        t.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), dtype=np.float64
    )


def _apply(m: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return xy @ m[:2, :2].T + m[:2, 2]


def _shape_xy(gdf, what: str) -> np.ndarray:
    """Circles: centre; polygons and multipolygons: centroid."""
    geom = gdf.geometry
    kinds = set(geom.geom_type)
    if not kinds <= {"Point", "Polygon", "MultiPolygon"}:
        raise ValueError(f"{what}: unsupported geometries {sorted(kinds)}")
    c = geom.centroid  # a Point's centroid is the point itself
    return np.column_stack([c.x.to_numpy(), c.y.to_numpy()]).astype(np.float64)


def _region_xy(sdata, region: str, coordinate_system: str) -> pd.DataFrame:
    """(x, y) of every instance of a Shapes or Points element, indexed by instance id."""
    if region in sdata.shapes:
        el = sdata.shapes[region]
        xy = _shape_xy(el, f"shapes {region!r}")
        ids = el.index
    elif region in sdata.points:
        el = sdata.points[region]
        df = el.compute()
        attrs = el.attrs.get("spatialdata_attrs", {})
        key = attrs.get("instance_key")
        ids = pd.Index(df[key]) if key in df.columns else df.index
        xy = df[["x", "y"]].to_numpy(dtype=np.float64)
    elif region in sdata.labels:
        raise ValueError(f"region {region!r} is a Labels element; only Shapes and Points are read")
    else:
        raise ValueError(f"region {region!r} is not a Shapes or Points element of sdata")
    m = _affine(el, coordinate_system, f"element {region!r}")
    out = pd.DataFrame(_apply(m, xy), columns=["x", "y"], index=pd.Index(ids))
    if not out.index.is_unique:
        raise ValueError(f"element {region!r} has duplicate instance ids")
    return out


def points_from_spatialdata(
    sdata: spatialdata.SpatialData,
    *,
    table: str | None = None,
    points: str | None = None,
    mark: str,
    block: str | None = None,
    default_block: str | None = None,
    weight: str | None = None,
    coordinate_system: str = "global",
    um_per_unit: float = 1.0,
    vocab: Sequence[tuple[str, str]] | None = None,
    name: str | None = None,
) -> PointPattern:
    """A `PointPattern` from a table or a Points element of a SpatialData object.

    Parameters
    ----------
    sdata : SpatialData
    table : str, optional
        Key in ``sdata.tables``: marks (and block, weight) from ``table.obs``,
        positions from the annotated regions (``region``, ``region_key`` and
        ``instance_key`` of ``table.uns["spatialdata_attrs"]``). Shapes give
        their centres (circles) or centroids (polygons), Points their x and
        y. Rows are matched to instances by ``instance_key``, not by order.
    points : str, optional
        Key in ``sdata.points``, read directly (e.g. transcripts); mark,
        block and weight are its columns.
    mark : str
        Column with the mark of each point.
    block, default_block : str, optional
        Column with the block, or the block of every point.
    weight : str, optional
        Column with the non-negative multiplicity of each point.
    coordinate_system : str
        The coordinate system the positions are taken in; any affine
        transformation is applied.
    um_per_unit : float
        Factor from the unit of ``coordinate_system`` to µm, finite and > 0.
    vocab : sequence of (str, str), optional
        Vocabulary to use exactly; see `PointPattern.from_arrays`.
    name : str, optional
        Section name.

    Returns
    -------
    PointPattern
        ``point_id`` is ``table.obs_names``, or the index of the Points
        element.

    Raises
    ------
    ValueError
        If not exactly one of ``table`` / ``points`` is given, an element or
        column is missing, an element has no transformation to
        ``coordinate_system``, table rows have no position (with their
        number), a region is a Labels element, a mark is NaN, or as
        `PointPattern.from_dataframe`.
    ImportError
        If spatialdata is not installed.
    """
    _import_spatialdata()
    unit = _check_unit(um_per_unit)
    if (table is None) == (points is None):
        raise ValueError("pass exactly one of table= and points=")
    kw = {"block": block, "default_block": default_block, "weight": weight}
    if points is not None:
        if points not in sdata.points:
            raise ValueError(f"sdata has no Points element {points!r}; it has {list(sdata.points)}")
        el = sdata.points[points]
        df = el.compute()
        xy = _apply(
            _affine(el, coordinate_system, f"points {points!r}"),
            df[["x", "y"]].to_numpy(dtype=np.float64),
        )
        return _pattern(
            xy * unit,
            df,
            np.asarray(df.index).astype(object),
            mark,
            vocab=vocab,
            name=name,
            what=f"points {points!r}",
            **kw,
        )

    if table not in sdata.tables:
        raise ValueError(f"sdata has no table {table!r}; it has {list(sdata.tables)}")
    tab = sdata.tables[table]
    attrs = tab.uns.get("spatialdata_attrs")
    if not attrs or "region" not in attrs:
        raise ValueError(f"table {table!r} annotates no region (no uns['spatialdata_attrs'])")
    regions = attrs["region"]
    regions = [regions] if isinstance(regions, str) else list(regions)
    region_key, instance_key = attrs["region_key"], attrs["instance_key"]
    obs = tab.obs
    region_of = obs[region_key].astype(str).to_numpy()
    xy = np.full((len(obs), 2), np.nan)
    for region in regions:
        rows = np.flatnonzero(region_of == region)
        if not rows.size:
            continue
        pos = _region_xy(sdata, region, coordinate_system)
        at = pos.index.get_indexer(pd.Index(obs[instance_key].to_numpy()[rows]))
        ok = at >= 0
        xy[rows[ok]] = pos.to_numpy()[at[ok]]
    missing = np.isnan(xy[:, 0])
    if missing.any():
        raise ValueError(
            f"{int(missing.sum()):,} of {len(obs):,} rows of table {table!r} have no position "
            f"in the annotated regions {regions} (no instance with their {instance_key!r})"
        )
    return _pattern(
        xy * unit,
        obs,
        np.asarray(tab.obs_names).astype(object),
        mark,
        vocab=vocab,
        name=name,
        what=f"table {table!r} obs",
        **kw,
    )


def domain_from_spatialdata(
    sdata: spatialdata.SpatialData,
    labels: str,
    *,
    names: Mapping[int, str] | None = None,
    background: Literal["unobserved", "empty"] = "unobserved",
    coordinate_system: str = "global",
    um_per_unit: float = 1.0,
    name: str | None = None,
) -> Domain:
    """A `Domain` from a Labels element (an integer raster of compartments).

    Parameters
    ----------
    sdata : SpatialData
    labels : str
        Key in ``sdata.labels``; of a multiscale element the highest
        resolution (``scale0``) is read.
    names : mapping of int to str, optional
        Compartment name of each label value >= 1; by default ``"1"``,
        ``"2"``, ... for the values that occur.
    background : {"unobserved", "empty"}
        What label 0 becomes: -1 (not observed) or 0 (observed, empty).
    coordinate_system : str
        The coordinate system to place the raster in. Its transformation must
        be a scale, equal in x and y and positive, plus a translation:
        `Domain` has square, axis-parallel pixels.
    um_per_unit : float
        Factor from the unit of ``coordinate_system`` to µm, finite and > 0.
    name : str, optional
        Section name.

    Returns
    -------
    Domain
        ``px_um = scale * um_per_unit`` and ``origin`` the corner of pixel
        ``[0, 0]`` in µm. SpatialData's pixel ``(i, j)`` covers
        ``[j, j + 1) x [i, i + 1)`` intrinsically (see the module docstring),
        the convention of `Domain`, so a point on a SpatialData label pixel
        gets that label from `Domain.label_at`.

    Raises
    ------
    ValueError
        If the element is missing or not 2-D (y, x), its values are not
        integers or negative, the transformation has a rotation, shear,
        unequal scales or a flip, ``background`` is invalid, or as `Domain`.
    ImportError
        If spatialdata is not installed.
    """
    _import_spatialdata()
    unit = _check_unit(um_per_unit)
    if background not in ("unobserved", "empty"):
        raise ValueError(f"background must be 'unobserved' or 'empty', got {background!r}")
    if labels not in sdata.labels:
        raise ValueError(f"sdata has no Labels element {labels!r}; it has {list(sdata.labels)}")
    el = sdata.labels[labels]
    if "scale0" in getattr(el, "children", {}):  # multiscale (DataTree)
        el = next(iter(el["scale0"].values()))
    if tuple(el.dims) != ("y", "x"):
        raise ValueError(f"labels {labels!r} must have dims ('y', 'x'), got {tuple(el.dims)}")
    raster = np.asarray(el.data)
    if not np.issubdtype(raster.dtype, np.integer):
        raise ValueError(f"labels {labels!r} must be integers, got {raster.dtype}")
    if raster.size and raster.min() < 0:
        raise ValueError(f"labels {labels!r} has negative values; label values must be >= 0")

    m = _affine(el, coordinate_system, f"labels {labels!r}")
    a = m[:2, :2]
    s = max(abs(a[0, 0]), abs(a[1, 1]), np.abs(a).max())
    if abs(a[0, 1]) > _TOL * s or abs(a[1, 0]) > _TOL * s:
        raise ValueError(
            f"the transformation of labels {labels!r} to {coordinate_system!r} rotates or "
            f"shears (matrix {a.tolist()}); a Domain needs axis-parallel pixels, so only a "
            "scale and a translation are supported"
        )
    if a[0, 0] <= 0 or a[1, 1] <= 0:
        raise ValueError(
            f"the transformation of labels {labels!r} to {coordinate_system!r} flips an axis "
            f"(scales {a[0, 0]:g}, {a[1, 1]:g}); only positive scales are supported"
        )
    if abs(a[0, 0] - a[1, 1]) > _TOL * s:
        raise ValueError(
            f"the transformation of labels {labels!r} to {coordinate_system!r} scales x and y "
            f"differently ({a[0, 0]:g}, {a[1, 1]:g}); a Domain needs square pixels"
        )

    out = raster.astype(np.int64)
    if background == "unobserved":
        out[raster == 0] = -1
    if names is None:
        names = {int(v): str(int(v)) for v in np.unique(raster[raster > 0])}
    return Domain(
        out,
        px_um=float(a[0, 0]) * unit,
        origin=(float(m[0, 2]) * unit, float(m[1, 2]) * unit),
        names=dict(names),
        name=name,
    )
