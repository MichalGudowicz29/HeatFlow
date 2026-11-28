"""Import warstwy LST regionu: kompozyt letnich scen Landsata 8/9 (Collection 2, Level-2).

Przepis (szczegóły i weryfikacja: docs/lst.md):
  1. STAC (Microsoft Planetary Computer): sceny L8/L9 z czerwca–sierpnia, pokrywające cały region,
     jedna na dzień (sąsiednie rzędy WRS to ten sam przelot).
  2. Siatka referencyjna 30 m w układzie scen, wyrównana do krawędzi ich pikseli; z każdej sceny
     czytamy tylko okno regionu (COG: zapytania o zakresy bajtów).
  3. Maska stała: region bez wody (OSM) i pasa BUFFER_M przy wodzie (mieszanie piksela termicznego).
     Maska zmienna: QA_PIXEL bity 0–5 (fill, brzeg chmury, cirrus, chmura, cień, śnieg) i brak ST (nodata).
  4. Anomalia piksela = LST − mediana czystego lądu regionu tego dnia; dni z < MIN_CLEAR_SHARE
     czystego lądu pomijamy.
  5. Kompozyt = mediana anomalii po dniach; piksel ważny przy >= MIN_OBS obserwacjach.

Wymaga: pip install 'heatflow[eo]' (rasterio, pyproj, pystac-client, planetary-computer).
"""
from __future__ import annotations

import math
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import shapely

from .lst import LstLayer
from .region import LocalRegion

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "landsat-c2-l2"
PLATFORMS = ("landsat-8", "landsat-9")
SUMMER = (6, 7, 8)
FIRST_YEAR = 2019
PIXEL = 30.0
QA_BAD = 0b111111          # QA_PIXEL bity 0–5
BUFFER_M = 30.0            # 1 piksel przy brzegu wody (najsilniejsze mieszanie termiczne, ok. −3 °C na dachach)
MIN_CLEAR_SHARE = 0.30
MIN_OBS = 10
WATER = [("natural", ["water"]), ("waterway", ["riverbank"]), ("landuse", ["reservoir", "basin"])]
LIMITATIONS = [
    "Temperatura powierzchni (dachy, asfalt, korony drzew), nie powietrza; w słońcu bywa wyższa o 10–15 °C.",
    "Przeloty ok. 10:00 UTC: obraz letniego przedpołudnia, nie nocnej wyspy ciepła.",
    "Natywna rozdzielczość termiki ok. 100 m: przy rozstawie siatki poniżej 150 m sąsiednie punkty dzielą dane.",
    f"Pas {BUFFER_M:g} m (1 piksel) przy wodzie jest niemierzalny; w pasie 30–60 m od dużych akwenów "
    "temperatura może być lekko zaniżona przez mieszanie piksela termicznego z wodą.",
    "Fragmenty bez emisyjności w produkcie USGS nie mają temperatury w żadnej scenie (brak danych).",
    "Wartości są względne dla regionu: anomalia wobec typowego dnia w tym mieście.",
]


def _deps():
    try:
        import planetary_computer
        import pystac_client
        import rasterio
        from pyproj import Transformer
        from rasterio.features import rasterize
        from rasterio.transform import from_origin
        from rasterio.windows import Window, from_bounds
        from scipy.ndimage import distance_transform_edt
    except ImportError as exc:
        raise RuntimeError("Import LST wymaga dodatkowych pakietów: pip install 'heatflow[eo]'.") from exc
    return dict(pc=planetary_computer, stac=pystac_client, rio=rasterio, Transformer=Transformer,
                rasterize=rasterize, from_origin=from_origin, Window=Window, from_bounds=from_bounds,
                edt=distance_transform_edt)


def select_scenes(items, boundary_ll) -> list:
    """Letnie sceny L8/L9 Tier 1 z pełnym pokryciem regionu, jedna na dzień, w najczęstszym układzie."""
    cands = []
    for it in items:
        p = it.properties
        if p.get("platform") not in PLATFORMS or it.datetime.month not in SUMMER:
            continue
        if p.get("landsat:collection_category") != "T1":
            continue
        cover = shapely.geometry.shape(it.geometry).intersection(boundary_ll).area / boundary_ll.area
        if cover < 0.99:
            continue
        cands.append(it)
    if not cands:
        return []
    crs = Counter(i.properties["proj:code"] for i in cands).most_common(1)[0][0]

    def cloud(it) -> float:
        c = it.properties.get("eo:cloud_cover")
        return 100.0 if c is None else float(c)

    keep = {}
    for it in cands:
        if it.properties["proj:code"] != crs:
            continue
        day = it.datetime.date()
        if day not in keep or cloud(it) < cloud(keep[day]):
            keep[day] = it
    return sorted(keep.values(), key=lambda i: i.datetime)


def reference_grid(boundary_ll, scene, d) -> tuple:
    """Siatka 30 m obejmująca region, wyrównana do krawędzi pikseli sceny: (transform, (H, W), epsg)."""
    epsg = int(scene.properties["proj:code"].split(":")[1])
    tr = d["Transformer"].from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    b = shapely.transform(boundary_ll, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])))
    x0, y0, x1, y1 = b.bounds
    st = scene.properties["proj:transform"]
    ox, oy = st[2] % PIXEL, st[5] % PIXEL                       # krawędzie pikseli sceny: k·30 + offset
    gx0 = math.floor((x0 - ox) / PIXEL) * PIXEL + ox
    gy1 = math.ceil((y1 - oy) / PIXEL) * PIXEL + oy
    w = math.ceil((x1 - gx0) / PIXEL)
    h = math.ceil((gy1 - y0) / PIXEL)
    return d["from_origin"](gx0, gy1, PIXEL, PIXEL), (h, w), epsg, tr


def static_mask(region: LocalRegion, transform, shape, tr, d) -> np.ndarray:
    """Ląd mierzalny: wnętrze regionu bez wody i pasa BUFFER_M przy wodzie."""
    def utm(g):
        return shapely.transform(g, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])))

    inside = d["rasterize"]([(utm(region.boundary), 1)], out_shape=shape, transform=transform,
                            fill=0, dtype="uint8").astype(bool)
    w, s, e, n = region.boundary.bounds
    water_geoms = []
    for key, values in WATER:
        for g in region.layer_geoms(key, values, (s, w, n, e)):
            if g.geom_type == "LineString" and g.is_closed and len(g.coords) >= 4:
                g = shapely.Polygon(g.coords)
            if g.geom_type in ("Polygon", "MultiPolygon"):
                water_geoms.append(utm(g if g.is_valid else shapely.make_valid(g)))
    water = np.zeros(shape, bool)
    if water_geoms:
        water = d["rasterize"]([(g, 1) for g in water_geoms], out_shape=shape, transform=transform,
                               fill=0, dtype="uint8").astype(bool)
    near = (d["edt"](~water) * PIXEL <= BUFFER_M) if water.any() else np.zeros(shape, bool)
    return inside & ~water & ~near


def _read_window(item, transform, shape, d):
    item = d["pc"].sign(item)
    out = {}
    with d["rio"].Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        for key in ("qa_pixel", "lwir11"):
            with d["rio"].open(item.assets[key].href) as src:
                bounds = d["rio"].transform.array_bounds(*shape, transform)
                win = d["from_bounds"](*bounds, transform=src.transform)
                win = d["Window"](round(win.col_off), round(win.row_off), shape[1], shape[0])
                if not src.window_transform(win).almost_equals(transform):
                    raise RuntimeError(f"{item.id}: siatka sceny nie pasuje do siatki referencyjnej.")
                out[key] = src.read(1, window=win, boundless=True, fill_value=0)
    band = item.assets["lwir11"].extra_fields["raster:bands"][0]
    return out["lwir11"], out["qa_pixel"], band


def import_lst(region: LocalRegion, first_year: int = FIRST_YEAR, log=print, workers: int = 8) -> dict:
    d = _deps()
    t0 = time.time()
    bbox = region.boundary.bounds
    log("Wyszukiwanie scen Landsata (STAC)…")
    catalog = d["stac"].Client.open(STAC_URL)
    items = list(catalog.search(collections=[COLLECTION], bbox=bbox,
                                datetime=f"{first_year}-01-01/{date.today()}").items())
    scenes = select_scenes(items, region.boundary)
    if not scenes:
        raise RuntimeError("Brak letnich scen Landsata 8/9 pokrywających cały region.")
    log(f"Scen w katalogu: {len(items)}, letnich L8/L9 z całym regionem: {len(scenes)}")

    transform, shape, epsg, tr = reference_grid(region.boundary, scenes[0], d)
    measurable = static_mask(region, transform, shape, tr, d)
    n_meas = int(measurable.sum())
    log(f"Siatka {shape[0]} × {shape[1]} pikseli 30 m (EPSG:{epsg}); ląd mierzalny: {n_meas:,} pikseli")

    anomalies, levels, used = [], [], []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, (it, (dn, qa, band)) in enumerate(zip(scenes, ex.map(lambda s: _read_window(s, transform, shape, d),
                                                                   scenes)), start=1):
            nodata = band.get("nodata", 0)
            clean = measurable & (dn != nodata) & ((qa & QA_BAD) == 0)
            if k % 10 == 0 or k == len(scenes):
                log(f"Sceny: {k}/{len(scenes)}")
            if clean.sum() < MIN_CLEAR_SHARE * n_meas:
                continue
            lst = dn.astype("float32") * band["scale"] + band["offset"] - 273.15   # najpierw float, potem skala
            level = float(np.median(lst[clean]))
            anomalies.append(np.where(clean, lst - level, np.nan)[measurable].astype("float32"))
            levels.append(level)
            used.append(it.datetime.strftime("%Y-%m-%d"))
    if len(used) < MIN_OBS:
        raise RuntimeError(f"Za mało pogodnych dni ({len(used)}); potrzeba co najmniej {MIN_OBS}.")

    stack = np.vstack(anomalies)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # piksele bez obserwacji
        med = np.nanmedian(stack, axis=0)
    n_obs = np.isfinite(stack).sum(0)
    anomaly = np.full(shape, np.nan, "float32")
    anomaly[measurable] = np.where(n_obs >= MIN_OBS, med, np.nan)
    level_c = float(np.median(levels))
    valid = int(np.isfinite(anomaly).sum())
    meta = {
        "source": "Landsat 8/9 Collection 2 Level-2, ST_B10 + QA_PIXEL (USGS, Microsoft Planetary Computer)",
        "created": time.strftime("%Y-%m-%d"), "epsg": epsg, "pixel_m": PIXEL, "shape": list(shape),
        "months": list(SUMMER), "scenes_found": len(scenes), "scenes_used": len(used),
        "first_date": used[0], "last_date": used[-1], "dates": used,
        "level_c": round(level_c, 2), "valid_share": round(valid / max(n_meas, 1), 3),
        "params": {"qa_bad_bits": [0, 1, 2, 3, 4, 5], "water_buffer_m": BUFFER_M,
                   "min_clear_share": MIN_CLEAR_SHARE, "min_obs": MIN_OBS},
        "limitations": LIMITATIONS,
    }
    LstLayer(anomaly=anomaly, measurable=measurable, transform=tuple(transform)[:6], epsg=epsg,
             level_c=level_c, meta=meta).save(region.path)
    log(f"Gotowe w {time.time() - t0:.0f} s: {len(used)} dni, ważne {valid / max(n_meas, 1):.0%} lądu mierzalnego, "
        f"typowa temperatura powierzchni {level_c:.1f} °C")
    return meta
