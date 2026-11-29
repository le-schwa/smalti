from __future__ import annotations

import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from smalti import Domain, PointPattern
from smalti.io import domain_from_spatialdata, from_anndata, points_from_spatialdata

ad = pytest.importorskip("anndata")


def same(a: PointPattern, b: PointPattern) -> None:
    np.testing.assert_array_equal(a.xy, b.xy)
    np.testing.assert_array_equal(a.mark, b.mark)
    assert a.vocab == b.vocab and a.name == b.name
    for attr in ("weight", "point_id"):
        x, y = getattr(a, attr), getattr(b, attr)
        assert (x is None) == (y is None), attr
        if x is not None:
            np.testing.assert_array_equal(x, y)


def quiet(f, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # quality warnings of tiny patterns
        return f(*args, **kw)


# ----------------------------------------------------------------------
# AnnData


def cells(n=5, seed=0, names=None, spatial=3):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame(
        {
            "ct": pd.Categorical(rng.choice(["T", "B", "Mac"], n)),
            "kind": ["host"] * (n - 2) + ["immune"] * 2,
            "reads": rng.integers(1, 5, n).astype(float),
        },
        index=names or [f"c{i}" for i in range(n)],
    )
    return ad.AnnData(obs=obs, obsm={"spatial": rng.uniform(0, 100, (n, spatial))})


def by_hand(a, block=None, default_block=None, unit=1.0, weight=None, ids=None, name=None):
    df = a.obs.copy()
    df["x"], df["y"] = a.obsm["spatial"][:, 0] * unit, a.obsm["spatial"][:, 1] * unit
    df["pid"] = list(a.obs_names) if ids is None else ids
    return quiet(
        PointPattern.from_dataframe,
        df,
        "x",
        "y",
        "ct",
        block=block,
        weight=weight,
        point_id="pid",
        name=name,
        default_block=default_block,
    )


def test_single_anndata_with_block_column():
    a = cells()
    got = quiet(from_anndata, a, "ct", block="kind", name="s1")
    same(got, by_hand(a, block="kind", name="s1"))
    assert got.blocks == ("host", "immune")
    np.testing.assert_array_equal(got.point_id, a.obs_names)


def test_units_weight_and_obsm_frame():
    a = cells()
    want = by_hand(a, default_block="cell", unit=0.5, weight="reads")
    got = quiet(from_anndata, a, "ct", default_block="cell", um_per_unit=0.5, weight="reads")
    same(got, want)
    a.obsm["spatial"] = pd.DataFrame(a.obsm["spatial"], index=a.obs_names, columns=list("xyz"))
    same(quiet(from_anndata, a, "ct", default_block="cell", um_per_unit=0.5, weight="reads"), want)


def test_mapping_of_blocks():
    host, mic = cells(4, 1), cells(3, 2, names=["m0", "m1", "m2"])
    got = quiet(from_anndata, {"cell": host, "microbe": mic}, "ct")
    want = by_hand(host, default_block="cell") + by_hand(mic, default_block="microbe")
    same(got, want)
    assert got.blocks == ("cell", "microbe")
    vocab = [("microbe", m) for m in ("B", "Mac", "T")] + [("cell", m) for m in ("B", "Mac", "T")]
    with_vocab = quiet(from_anndata, {"cell": host, "microbe": mic}, "ct", vocab=vocab)
    assert with_vocab.vocab == tuple(vocab)


def test_mapping_prefixes_duplicate_obs_names():
    host, mic = cells(3, 1), cells(3, 2)  # both c0, c1, c2
    got = quiet(from_anndata, {"cell": host, "microbe": mic}, "ct")
    assert list(got.point_id) == [f"{b}:c{i}" for b in ("cell", "microbe") for i in range(3)]
    want = by_hand(host, default_block="cell", ids=[f"cell:c{i}" for i in range(3)]) + by_hand(
        mic, default_block="microbe", ids=[f"microbe:c{i}" for i in range(3)]
    )
    same(got, want)


def test_anndata_errors():
    a = cells()
    with pytest.raises(ValueError, match="no key 'xy'"):
        from_anndata(a, "ct", spatial_key="xy")
    b = cells(spatial=1)
    with pytest.raises(ValueError, match=r"\(n, >= 2\)"):
        from_anndata(b, "ct")
    c = cells()
    c.obs["ct"] = c.obs["ct"].astype(object)
    c.obs.iloc[[0, 2], 0] = np.nan
    with pytest.raises(ValueError, match="2 of 5 .*no mark.*filter"):
        from_anndata(c, "ct")
    with pytest.raises(ValueError, match="keys are the blocks"):
        from_anndata({"cell": a}, "ct", block="kind")
    with pytest.raises(ValueError, match="keys are the blocks"):
        from_anndata({"cell": a}, "ct", default_block="x")
    for bad in (0.0, -1.0, float("inf"), float("nan"), "a"):
        with pytest.raises(ValueError, match="um_per_unit"):
            from_anndata(a, "ct", um_per_unit=bad)
    with pytest.raises(ValueError, match="no column 'nope'"):
        from_anndata(a, "nope")


# ----------------------------------------------------------------------
# SpatialData


@pytest.fixture
def sdm():
    sd = pytest.importorskip("spatialdata")
    import geopandas as gpd
    from shapely import Point, Polygon
    from spatialdata import models, transformations

    return {"sd": sd, "gpd": gpd, "Point": Point, "Polygon": Polygon, "m": models,
            "t": transformations}  # fmt: skip


def scale_shift(t, s=2.0, dx=10.0, dy=-4.0):
    return t.Sequence([t.Scale([s, s], axes=("x", "y")), t.Translation([dx, dy], axes=("x", "y"))])


def table_on(sdm, region, ids, marks, names=None):
    obs = pd.DataFrame(
        {
            "region": pd.Categorical([region] * len(ids)),
            "cid": ids,
            "ct": pd.Categorical(marks),
            "n": np.arange(1.0, len(ids) + 1),
        },
        index=names or [f"cell{i}" for i in range(len(ids))],
    )
    return sdm["m"].TableModel.parse(
        ad.AnnData(obs=obs), region=region, region_key="region", instance_key="cid"
    )


def test_table_on_circles_matched_by_instance_key(sdm):
    gdf = sdm["gpd"].GeoDataFrame(
        {"radius": [1.0, 2.0, 3.0]},
        geometry=[sdm["Point"](1, 2), sdm["Point"](3, 4), sdm["Point"](5, 6)],
        index=[10, 11, 12],
    )
    shapes = sdm["m"].ShapesModel.parse(gdf, transformations={"global": scale_shift(sdm["t"])})
    table = table_on(sdm, "cells", [12, 10, 11], ["a", "b", "a"])  # not in shape order
    sdata = sdm["sd"].SpatialData(shapes={"cells": shapes}, tables={"t": table})
    pp = quiet(
        points_from_spatialdata, sdata, table="t", mark="ct", default_block="cell",
        weight="n", um_per_unit=0.5,
    )  # fmt: skip
    xy = np.array([[5, 6], [1, 2], [3, 4]], dtype=float) * 2 + [10, -4]
    np.testing.assert_allclose(pp.xy, xy * 0.5)
    np.testing.assert_array_equal(pp.point_id, ["cell0", "cell1", "cell2"])
    np.testing.assert_array_equal(pp.weight, [1.0, 2.0, 3.0])
    df = pd.DataFrame({"x": xy[:, 0] * 0.5, "y": xy[:, 1] * 0.5, "ct": table.obs.ct.to_numpy()})
    df["n"], df["pid"] = table.obs.n.to_numpy(), list(table.obs_names)
    same(pp, quiet(PointPattern.from_dataframe, df, "x", "y", "ct", weight="n", point_id="pid",
                   default_block="cell"))  # fmt: skip


def test_table_on_polygons_uses_centroids(sdm):
    sq = sdm["Polygon"]([(0, 0), (2, 0), (2, 2), (0, 2)])
    tri = sdm["Polygon"]([(10, 0), (13, 0), (10, 3)])
    shapes = sdm["m"].ShapesModel.parse(sdm["gpd"].GeoDataFrame(geometry=[sq, tri], index=[1, 2]))
    table = table_on(sdm, "cells", [2, 1], ["a", "b"])
    sdata = sdm["sd"].SpatialData(shapes={"cells": shapes}, tables={"t": table})
    pp = quiet(points_from_spatialdata, sdata, table="t", mark="ct", default_block="cell")
    np.testing.assert_allclose(pp.xy, [[11.0, 1.0], [1.0, 1.0]])


def test_points_element_with_rotation(sdm):
    df = pd.DataFrame(
        {"x": [1.0, 2.0, 0.0], "y": [0.0, 1.0, 3.0], "gene": ["g1", "g2", "g1"],
         "kind": ["rna", "rna", "dna"]},
        index=[7, 8, 9],
    )  # fmt: skip
    rot = np.array([[0.0, -2.0, 5.0], [2.0, 0.0, 1.0], [0.0, 0.0, 1.0]])  # 90°, scale 2, shift
    aff = sdm["t"].Affine(rot, input_axes=("x", "y"), output_axes=("x", "y"))
    pts = sdm["m"].PointsModel.parse(df, transformations={"global": aff})
    sdata = sdm["sd"].SpatialData(points={"tx": pts})
    pp = quiet(points_from_spatialdata, sdata, points="tx", mark="gene", block="kind")
    want = df[["x", "y"]].to_numpy() @ rot[:2, :2].T + rot[:2, 2]
    np.testing.assert_allclose(pp.xy, want)
    np.testing.assert_array_equal(pp.point_id, [7, 8, 9])
    assert set(pp.blocks) == {"rna", "dna"}


RASTER = np.array([[0, 1, 1, 2], [1, 1, 2, 2], [0, 0, 2, 3]], dtype=np.int32)


def labels_sdata(sdm, transform, **kw):
    lab = sdm["m"].Labels2DModel.parse(
        RASTER, dims=("y", "x"), transformations={"global": transform}, **kw
    )
    return sdm["sd"].SpatialData(labels={"comp": lab})


def test_domain_scale_shift_and_pixel_convention(sdm):
    s, dx, dy, unit = 2.0, 10.0, -4.0, 3.0
    sdata = labels_sdata(sdm, scale_shift(sdm["t"], s, dx, dy))
    dom = domain_from_spatialdata(sdata, "comp", um_per_unit=unit, name="sec")
    assert isinstance(dom, Domain) and dom.name == "sec"
    assert dom.px_um == s * unit and dom.origin == (dx * unit, dy * unit)
    assert dict(dom.names) == {1: "1", 2: "2", 3: "3"}
    want = np.where(RASTER == 0, -1, RASTER)
    np.testing.assert_array_equal(dom.labels, want)

    # SpatialData's own pixel coordinates (centres at j + 0.5) land on their pixel
    el = sdata.labels["comp"]
    gx, gy = np.meshgrid(el.x.values, el.y.values)
    centres = np.column_stack([gx.ravel(), gy.ravel()])
    to_um = (centres * s + [dx, dy]) * unit
    np.testing.assert_array_equal(dom.label_at(to_um), want.ravel())

    # pixel (i, j) covers [j, j + 1) x [i, i + 1): the corner and the far side
    i, j = 1, 1  # label 1; its right neighbour (1, 2) is 2, the one below (2, 1) is 0
    for (x, y), lab in [
        ((j, i), 1),  # corner of the pixel: inside
        ((j + 0.999, i + 0.999), 1),  # in the centre convention this would be pixel (2, 2)
        ((j + 1, i + 0.5), 2),  # right edge: the next pixel
        ((j + 0.5, i + 1), -1),  # bottom edge: the pixel below (0 -> unobserved)
        ((j - 0.4, i), 1),  # centre convention would also give (1, 1); here (1, 0), also 1
        ((j + 0.6, i + 0.5), 1),  # centre convention: pixel (1, 2) = 2
    ]:
        um = (np.array([[x, y]]) * s + [dx, dy]) * unit
        assert dom.label_at(um)[0] == lab, (x, y)


def test_points_and_domain_line_up(sdm):
    t = scale_shift(sdm["t"], 2.0, 10.0, -4.0)
    # one circle on the intrinsic centre of every pixel with label 2
    rows, cols = np.nonzero(RASTER == 2)
    pts = [sdm["Point"](c + 0.5, r + 0.5) for r, c in zip(rows, cols)]
    gdf = sdm["gpd"].GeoDataFrame({"radius": 0.1}, geometry=pts, index=np.arange(len(pts)))
    shapes = sdm["m"].ShapesModel.parse(gdf, transformations={"global": t})
    lab = sdm["m"].Labels2DModel.parse(RASTER, dims=("y", "x"), transformations={"global": t})
    table = table_on(sdm, "cells", list(range(len(pts))), ["a"] * len(pts))
    sdata = sdm["sd"].SpatialData(
        labels={"comp": lab}, shapes={"cells": shapes}, tables={"t": table}
    )
    pp = quiet(points_from_spatialdata, sdata, table="t", mark="ct", um_per_unit=1.5,
               default_block="cell")  # fmt: skip
    dom = domain_from_spatialdata(sdata, "comp", um_per_unit=1.5)
    assert (dom.label_at(pp.xy) == 2).all()


def test_domain_multiscale_background_and_names(sdm):
    sdata = labels_sdata(sdm, sdm["t"].Scale([2.0, 2.0], axes=("x", "y")), scale_factors=[2])
    assert "scale0" in sdata.labels["comp"].children
    dom = domain_from_spatialdata(
        sdata, "comp", background="empty", names={1: "tissue", 2: "lumen", 3: "x"}
    )
    np.testing.assert_array_equal(dom.labels, RASTER)
    assert dom.px_um == 2.0 and dom.origin == (0.0, 0.0)
    assert dom.names[1] == "tissue"


def test_domain_rejects_non_square_transformations(sdm):
    t = sdm["t"]
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for transform, msg in [
        (t.Affine(rot, input_axes=("x", "y"), output_axes=("x", "y")), "rotates or shears"),
        (t.Scale([2.0, 3.0], axes=("x", "y")), "differently"),
        (t.Scale([-2.0, 2.0], axes=("x", "y")), "flips"),
    ]:
        with pytest.raises(ValueError, match=msg):
            domain_from_spatialdata(labels_sdata(sdm, transform), "comp")


def test_spatialdata_errors(sdm):
    sdata = labels_sdata(sdm, sdm["t"].Identity())
    with pytest.raises(ValueError, match="coordinate system 'aligned'"):
        domain_from_spatialdata(sdata, "comp", coordinate_system="aligned")
    with pytest.raises(ValueError, match="no Labels element"):
        domain_from_spatialdata(sdata, "nope")
    with pytest.raises(ValueError, match="background"):
        domain_from_spatialdata(sdata, "comp", background="none")
    with pytest.raises(ValueError, match="without a name"):
        domain_from_spatialdata(sdata, "comp", names={1: "a"})
    neg = sdm["m"].Labels2DModel.parse(-RASTER, dims=("y", "x"))
    with pytest.raises(ValueError, match="negative"):
        domain_from_spatialdata(sdm["sd"].SpatialData(labels={"comp": neg}), "comp")
    with pytest.raises(ValueError, match="exactly one"):
        points_from_spatialdata(sdata, mark="ct")
    gdf = sdm["gpd"].GeoDataFrame({"radius": [1.0]}, geometry=[sdm["Point"](0, 0)], index=[1])
    shapes = sdm["m"].ShapesModel.parse(gdf)
    table = table_on(sdm, "cells", [1, 5, 6], ["a", "b", "a"])
    s2 = sdm["sd"].SpatialData(shapes={"cells": shapes}, tables={"t": table})
    with pytest.raises(ValueError, match="2 of 3 rows .*no position"):
        points_from_spatialdata(s2, table="t", mark="ct", default_block="cell")
    t_lab = table_on(sdm, "comp", [1, 2], ["a", "b"])
    s3 = sdm["sd"].SpatialData(labels={"comp": sdata.labels["comp"]}, tables={"t": t_lab})
    with pytest.raises(ValueError, match="Labels element"):
        points_from_spatialdata(s3, table="t", mark="ct", default_block="cell")


# ----------------------------------------------------------------------


def test_import_smalti_loads_neither():
    code = (
        "import sys, smalti, smalti.io\n"
        "bad = [m for m in ('anndata', 'spatialdata') if m in sys.modules]\n"
        "assert not bad, bad\n"
        "smalti.io.from_anndata\n"
        "assert 'smalti.io._anndata' in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
