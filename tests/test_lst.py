"""Warstwa temperatury powierzchni (LST): odczyt w punktach, kryterium i analiza na syntetycznym rastrze."""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

pyproj = pytest.importorskip("pyproj")

from heatflow import lst  # noqa: E402
from heatflow.analysis import Analysis, AnalysisError  # noqa: E402
from heatflow.criteria import CriterionError, parse_criterion  # noqa: E402

from .test_region import LAT0, LON0, test_region  # noqa: E402,F401

PIXEL = 30.0
TO_UTM = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32633", always_xy=True)
TO_LL = pyproj.Transformer.from_crs("EPSG:32633", "EPSG:4326", always_xy=True)


def make_layer(field, measurable=None, margin=1500.0):
    """Raster 30 m (UTM 33N) wokół regionu testowego; `field(x, y)` daje anomalię w środkach pikseli."""
    x0, y0 = TO_UTM.transform(LON0, LAT0)
    x1, y1 = TO_UTM.transform(LON0 + 0.02, LAT0 + 0.02)
    c = np.floor((min(x0, x1) - margin) / PIXEL) * PIXEL + 15
    f = np.ceil((max(y0, y1) + margin) / PIXEL) * PIXEL + 15
    w = int((max(x0, x1) + margin - c) // PIXEL)
    h = int((f - min(y0, y1) + margin) // PIXEL)
    xc = c + (np.arange(w) + 0.5) * PIXEL
    yc = f - (np.arange(h) + 0.5) * PIXEL
    X, Y = np.meshgrid(xc, yc)
    m = np.ones((h, w), bool) if measurable is None else measurable(X, Y)
    a = np.where(m, field(X, Y), np.nan).astype("float32")
    return lst.LstLayer(anomaly=a, measurable=m, transform=(PIXEL, 0.0, c, 0.0, -PIXEL, f), epsg=32633,
                        level_c=30.0, meta={"scenes_used": 40, "first_date": "2019-06-01",
                                            "last_date": "2025-08-31", "limitations": ["test"]})


def ll(x, y):
    lon, lat = TO_LL.transform(np.atleast_1d(x), np.atleast_1d(y))
    return np.asarray(lon), np.asarray(lat)


def centre():
    x0, y0 = TO_UTM.transform(LON0 + 0.01, LAT0 + 0.01)
    return x0, y0


# ---------------------------------------------------------------------------- odczyt w punkcie
def test_sample_follows_field_and_orientation():
    cx, cy = centre()
    east = make_layer(lambda X, Y: (X - cx) / 100)     # +1 °C na 100 m na wschód
    north = make_layer(lambda X, Y: (Y - cy) / 100)    # +1 °C na 100 m na północ
    xs, ys = np.meshgrid(cx + np.arange(-3, 4) * 300.0, cy + np.arange(-3, 4) * 300.0)
    lon, lat = ll(xs.ravel(), ys.ravel())
    ve, n_e = lst.sample(east, lon, lat, 300)
    vn, _ = lst.sample(north, lon, lat, 300)
    # pole liniowe: mediana symetrycznej komórki = wartość w punkcie (z dokładnością do pół piksela)
    assert np.allclose(ve, (xs.ravel() - cx) / 100, atol=0.2)
    assert np.allclose(vn, (ys.ravel() - cy) / 100, atol=0.2)  # oś y nie jest odwrócona
    assert set(np.unique(n_e)) <= {100, 110, 121}             # komórka 300 m = 10–11 pikseli na bok


def test_dense_grid_uses_150_m_floor():
    cx, cy = centre()
    layer = make_layer(lambda X, Y: np.sin(X / 70) + np.cos(Y / 90))
    lon, lat = ll(cx + np.arange(5) * 40.0, np.full(5, cy))
    v25, n25 = lst.sample(layer, lon, lat, 25)
    v150, n150 = lst.sample(layer, lon, lat, 150)
    assert np.array_equal(v25, v150) and (n25 == 25).all()


def test_water_is_not_missing_data_but_clouds_are():
    cx, cy = centre()
    west_of = cx + 30  # granica: piksele na zachód od niej są wodą (albo chmurą)
    water = make_layer(lambda X, Y: np.full_like(X, 2.0), measurable=lambda X, Y: X > west_of)
    cloud = make_layer(lambda X, Y: np.where(X > west_of, 2.0, np.nan))
    lon, lat = ll(cx, cy)  # komórka 300 m: ok. 40% na wschód od granicy
    v_water, n_w = lst.sample(water, lon, lat, 300)
    v_cloud, n_c = lst.sample(cloud, lon, lat, 300)
    assert n_w[0] == n_c[0] and 0.3 < n_w[0] / 100 < 0.5
    assert v_water[0] == pytest.approx(2.0)   # cały mierzalny ląd komórki ma dane
    assert np.isnan(v_cloud[0])               # < 50% komórki: chmura zabrała większość


def test_too_few_land_pixels_gives_nan():
    cx, cy = centre()
    layer = make_layer(lambda X, Y: np.full_like(X, 1.0), measurable=lambda X, Y: X > cx + 30)
    lon, lat = ll(cx, cy)  # komórka 150 m: 1–2 kolumny lądu = 5–10 pikseli < 13
    v, n = lst.sample(layer, lon, lat, 150)
    assert n[0] < lst.MIN_PX and np.isnan(v[0])


def test_save_load_and_summary(tmp_path):
    layer = make_layer(lambda X, Y: X * 0 + 1.5)
    assert lst.summary(tmp_path) is None and lst.load(tmp_path) is None
    layer.save(tmp_path)
    back = lst.load(tmp_path)
    assert back.epsg == 32633 and back.level_c == 30.0 and back.transform == layer.transform
    assert np.array_equal(back.measurable, layer.measurable)
    assert lst.summary(tmp_path)["scenes_used"] == 40


# ---------------------------------------------------------------------------- kryterium
def test_parse_lst_criterion():
    c = parse_criterion({"name": "Upał", "source": {"type": "lst"}, "method": "distance"}, 0)
    assert c.method == "raster" and c.direction == "cost" and c.unit == "°C" and c.fetch_buffer() == 0
    assert "Landsat" in c.describe() and "chłodniej" in c.describe()
    with pytest.raises(CriterionError):
        parse_criterion({"name": "X", "source": {"type": "osm", "key": "shop"}, "method": "raster"}, 0)


# ---------------------------------------------------------------------------- import: wybór scen i siatka
def _item(day, platform="landsat-9", month=7, cover=1.0, cloud=10.0, crs="EPSG:32633", corner=(276885.0, 6006315.0),
          category="T1"):
    import shapely
    b = shapely.box(LON0 - 0.5, LAT0 - 0.5, LON0 + 0.5 * cover, LAT0 + 0.5)
    return SimpleNamespace(datetime=datetime(2024, month, day, 10), geometry=shapely.geometry.mapping(b),
                           properties={"platform": platform, "eo:cloud_cover": cloud, "proj:code": crs,
                                       "landsat:collection_category": category,
                                       "proj:transform": [30.0, 0.0, corner[0], 0.0, -30.0, corner[1]]})


def test_select_scenes():
    import shapely
    from heatflow.lst_import import select_scenes
    boundary = shapely.box(LON0, LAT0, LON0 + 0.02, LAT0 + 0.02)
    items = [_item(1), _item(1, cloud=5.0), _item(1, cloud=1.0, crs="EPSG:32634"),
             _item(2, platform="landsat-7"), _item(3, month=5), _item(4, cover=-0.9),
             _item(5, cloud=None), _item(6, crs="EPSG:32634"), _item(7, category="T2", cloud=0.0)]
    got = select_scenes(items, boundary)
    # 1 dzień = 1 scena, tylko L8/9, lato, Tier 1, całe pokrycie, dominujący CRS (przed deduplikacją dnia)
    assert [i.datetime.day for i in got] == [1, 5]
    assert got[0].properties["eo:cloud_cover"] == 5.0               # z dwóch scen dnia w EPSG:32633 ta mniej zachmurzona


def test_static_mask_without_water():
    pytest.importorskip("rasterio")
    import shapely
    from heatflow.lst_import import _deps, reference_grid, static_mask
    boundary = shapely.box(LON0, LAT0, LON0 + 0.02, LAT0 + 0.02)
    d = _deps()
    transform, shape, _, tr = reference_grid(boundary, _item(1), d)
    fake_region = SimpleNamespace(boundary=boundary, layer_geoms=lambda *a, **kw: [])
    meas = static_mask(fake_region, transform, shape, tr, d)
    inside = d["rasterize"]([(shapely.transform(boundary, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1]))), 1)],
                            out_shape=shape, transform=transform, fill=0, dtype="uint8").astype(bool)
    assert np.array_equal(meas, inside)                             # brak wody nie może wycinać pikseli w rogu siatki


def test_static_mask_water_buffer():
    pytest.importorskip("rasterio")
    import shapely
    from heatflow.lst_import import BUFFER_M, PIXEL, _deps, reference_grid, static_mask
    boundary = shapely.box(LON0, LAT0, LON0 + 0.02, LAT0 + 0.02)
    water_poly = shapely.box(LON0 + 0.008, LAT0 + 0.008, LON0 + 0.012, LAT0 + 0.012)
    d = _deps()
    transform, shape, _, tr = reference_grid(boundary, _item(1), d)
    fake_region = SimpleNamespace(
        boundary=boundary,
        layer_geoms=lambda key, *a, **kw: [water_poly] if key == "natural" else [],
    )
    meas = static_mask(fake_region, transform, shape, tr, d)
    water_utm = shapely.transform(water_poly, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])))
    w_mask = d["rasterize"]([(water_utm, 1)], out_shape=shape, transform=transform, fill=0, dtype="uint8").astype(bool)
    dist = d["edt"](~w_mask) * PIXEL
    assert BUFFER_M == 30.0
    assert not meas[w_mask].any()                                   # sama woda zamaskowana
    assert not meas[(dist > 0) & (dist <= BUFFER_M)].any()          # bufor 30 m zamaskowany
    assert meas[(dist > BUFFER_M + 1) & (dist <= BUFFER_M + 40)].all()  # ląd za buforem mierzalny


def test_reference_grid_aligned_to_scene_pixels():
    pytest.importorskip("rasterio")
    import shapely
    from heatflow.lst_import import _deps, reference_grid
    boundary = shapely.box(LON0, LAT0, LON0 + 0.02, LAT0 + 0.02)
    transform, (h, w), epsg, _ = reference_grid(boundary, _item(1), _deps())
    assert epsg == 32633 and transform.a == 30 and transform.e == -30
    assert (transform.c - 276885.0) % 30 == 0 and (transform.f - 6006315.0) % 30 == 0
    assert h * 30 >= 2200 and w * 30 >= 1300


# ---------------------------------------------------------------------------- analiza w regionie
def lst_cfg(spacing=100, extra=()):
    area = {"bbox": [LON0 + 0.002, LAT0 + 0.002, LON0 + 0.018, LAT0 + 0.018]}
    return {"name": "T", "area": area, "grid": {"spacing": spacing}, "exclude": [], "criteria": [
        {"id": "t", "name": "Temperatura", "source": {"type": "lst"}}, *extra]}


def test_analysis_requires_lst_layer(test_region, fake_overpass):  # noqa: F811
    with pytest.raises(AnalysisError, match="import-lst"):
        Analysis(lst_cfg(), client=fake_overpass)


def test_analysis_with_lst(test_region, fake_overpass):  # noqa: F811
    cx, _ = TO_UTM.transform(LON0 + 0.01, LAT0 + 0.01)
    gap_x, _ = TO_UTM.transform(LON0 + 0.016, LAT0)
    layer = make_layer(lambda X, Y: (X - cx) / 100, measurable=lambda X, Y: X < gap_x)  # wschód: brak danych
    layer.save(test_region.path)
    a = Analysis(lst_cfg(extra=[{"id": "sh", "name": "Sklepy", "source": {"type": "osm", "key": "shop"},
                                 "method": "count", "radius": 300, "direction": "benefit"}]), client=fake_overpass)
    a.run()
    lon, _ = a.grid.node_lonlat()
    vals = a.matrix[:, 0]
    miss = np.array(a.missing["t"])
    ok = np.setdiff1d(np.arange(len(lon)), miss)
    assert len(miss) and (lon[miss] > LON0 + 0.015).all()              # braki tylko w luce danych
    assert np.allclose(vals[miss], np.median(vals[ok]))                # wartość neutralna = mediana obszaru
    assert np.corrcoef(lon[ok], vals[ok])[0, 1] > 0.99                  # na wschód cieplej
    assert any("bez danych satelitarnych" in w for w in a.warnings)
    res = a.result_json()
    assert res["missing"]["t"] == miss.tolist() and res["lst"]["scenes_used"] == 40
    assert res["criteria"][0]["unit"] == "°C"
    ev = a.evaluate("spotis", {"mode": "manual", "values": [1, 0]})
    ranks = np.array(ev["ranks"])
    assert ranks[ok][np.argmin(lon[ok])] < ranks[ok][np.argmax(lon[ok])]  # chłodniej = lepiej
    rows = list(a.export_rows(ev))
    assert sum(p["t_brak_danych"] for _, _, p in rows) == len(miss)

    from heatflow.server import create_app
    info = create_app(client=fake_overpass).test_client().get("/api/region").get_json()
    assert info["lst"]["scenes_used"] == 40


def test_missing_lst_neutral_in_hot_subarea(test_region, fake_overpass):  # noqa: F811
    """W gorącym osiedlu (+5..+8 °C) braki nie mogą dostać 30 °C miasta i wygrać rankingu „chłodniej = lepiej”."""
    cx, _ = TO_UTM.transform(LON0 + 0.01, LAT0 + 0.01)
    gap_x, _ = TO_UTM.transform(LON0 + 0.016, LAT0)
    layer = make_layer(lambda X, Y: 6.0 + (X - cx) / 500, measurable=lambda X, Y: X < gap_x)
    layer.save(test_region.path)
    a = Analysis(lst_cfg(), client=fake_overpass)
    a.run()
    miss = np.array(a.missing["t"])
    ok = np.setdiff1d(np.arange(a.grid.n_points), miss)
    vals = a.matrix[:, 0]
    assert len(miss) and vals[ok].min() > 34.0
    assert vals[ok].min() <= vals[miss[0]] <= vals[ok].max()
    assert np.allclose(vals[miss], np.median(vals[ok]))
    ev_cost = a.evaluate("spotis", {"mode": "equal"}, {"t": "cost"})
    ev_ben = a.evaluate("spotis", {"mode": "equal"}, {"t": "benefit"})
    assert min(ev_cost["ranks"][i] for i in miss) > 1
    assert min(ev_ben["ranks"][i] for i in miss) > 1
