"""Temperatura powierzchni (LST) z Landsata 8/9: warstwa regionu i jej odczyt w punktach siatki.

Warstwę tworzy jednorazowo `heatflow import-lst` (moduł `lst_import`): kompozyt letnich scen,
w którym każdy piksel 30 m ma medianę anomalii LST (różnicy względem mediany miasta tego samego dnia).
Ten moduł tylko czyta warstwę i przypisuje wartości punktom analizy.

Odczyt w punkcie:
  komórka punktu   = piksele, których środek leży w kwadracie rozstaw × rozstaw wokół punktu
                     (najbliższe temu punktowi), co najmniej MIN_CELL_M × MIN_CELL_M,
  ląd mierzalny    = piksele komórki poza wodą, pasem przy wodzie i granicą regionu,
  wartość          = mediana pikseli z obserwacjami, jeśli jest ich >= MIN_SHARE lądu mierzalnego
                     i >= MIN_PX; inaczej brak danych (NaN).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LAYER_FILE = "lst.npz"
META_FILE = "lst.json"
MIN_CELL_M = 150.0   # termika Landsata widzi natywnie ok. 100 m; mniejsza komórka nie ma sensu
MIN_SHARE = 0.5
MIN_PX = 13          # połowa najmniejszej komórki (5 × 5 pikseli)


class LstError(ValueError):
    """Błąd warstwy LST zgłaszany użytkownikowi."""


@dataclass(frozen=True)
class LstLayer:
    anomaly: np.ndarray       # (H, W) float32 [°C]; NaN = brak obserwacji albo teren niemierzalny
    measurable: np.ndarray    # (H, W) bool; ląd w regionie poza wodą i pasem przy wodzie
    transform: tuple          # (a, b, c, d, e, f) jak w rasterio.Affine; b = d = 0
    epsg: int                 # układ siatki (UTM sceny Landsata)
    level_c: float            # typowa temperatura powierzchni regionu [°C] (mediana dziennych median)
    meta: dict = field(default_factory=dict)

    @property
    def pixel_m(self) -> float:
        return float(self.transform[0])

    def save(self, region_path: Path) -> None:
        region_path = Path(region_path)
        np.savez_compressed(region_path / LAYER_FILE, anomaly=self.anomaly.astype("float32"),
                            measurable=self.measurable.astype(bool), transform=np.asarray(self.transform, float),
                            epsg=self.epsg, level_c=self.level_c)
        (region_path / META_FILE).write_text(json.dumps(self.meta, ensure_ascii=False, indent=1), encoding="utf-8")


def summary(region_path: Path) -> dict | None:
    """Metadane warstwy (bez wczytywania rastra) albo None, gdy region nie ma LST."""
    f = Path(region_path) / META_FILE
    if not f.exists() or not (Path(region_path) / LAYER_FILE).exists():
        return None
    return json.loads(f.read_text(encoding="utf-8"))


def load(region_path: Path) -> LstLayer | None:
    region_path = Path(region_path)
    if not (region_path / LAYER_FILE).exists():
        return None
    z = np.load(region_path / LAYER_FILE)
    return LstLayer(anomaly=z["anomaly"], measurable=z["measurable"], transform=tuple(z["transform"]),
                    epsg=int(z["epsg"]), level_c=float(z["level_c"]), meta=summary(region_path) or {})


def _to_layer_xy(layer: LstLayer, lon, lat):
    try:
        from pyproj import Transformer
    except ImportError as exc:  # pragma: no cover – zależy od instalacji
        raise LstError("Kryterium temperatury wymaga pakietu pyproj: pip install 'heatflow[eo]'.") from exc
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{layer.epsg}", always_xy=True)
    x, y = tr.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x), np.asarray(y)


def sample(layer: LstLayer, lon, lat, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Anomalia LST [°C] w punktach (NaN = brak danych) i liczba pikseli z obserwacją w komórce."""
    a, _, c, _, e, f = layer.transform
    h, w = layer.anomaly.shape
    x, y = _to_layer_xy(layer, lon, lat)
    half = max(float(spacing), MIN_CELL_M) / 2
    col_f, row_f = (x - c) / a, (y - f) / e                     # odwrotna transformacja afiniczna
    k = int(half // a) + 2                                      # okno z zapasem, potem odsiew
    dr, dc = (m.ravel() for m in np.mgrid[-k:k + 1, -k:k + 1])
    rr = np.floor(row_f).astype(int)[:, None] + dr
    cc = np.floor(col_f).astype(int)[:, None] + dc
    in_raster = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    rr, cc = np.clip(rr, 0, h - 1), np.clip(cc, 0, w - 1)
    xc, yc = c + (cc + 0.5) * a, f + (rr + 0.5) * e             # środki pikseli
    inside = in_raster & (xc > x[:, None] - half) & (xc <= x[:, None] + half) \
        & (yc > y[:, None] - half) & (yc <= y[:, None] + half)
    land = inside & layer.measurable[rr, cc]
    vals = layer.anomaly[rr, cc]
    clean = land & np.isfinite(vals)
    n_land, n_clean = land.sum(1), clean.sum(1)
    out = np.full(len(x), np.nan)
    ok = (n_clean >= MIN_SHARE * n_land) & (n_clean >= MIN_PX)
    if ok.any():
        out[ok] = np.nanmedian(np.where(clean[ok], vals[ok], np.nan), axis=1)
    return out, n_clean
